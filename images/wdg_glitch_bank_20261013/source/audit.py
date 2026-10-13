"""Independent NumPy replay of the bounded WDG glitch extraction pilot.

Reads prepared development/calibration arrays only. Main denoiser/recovery
helpers are not used for numerical references. The sole production import
tests validation perturbation isolation; it never writes production outputs.
No detector likelihood or real-noise calibration claim follows from this audit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal.windows import tukey
from wdm_transform import TimeSeries, WDM
import wdm_transform

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'out_wdg_glitch_bank_20261013'
FS, N, NL, NT = 4096, 2048, 16384, 64
RANKS = (4, 8, 16, 32)
GATE = 1e-8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def write(path, value):
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temporary.replace(path)


def error(actual, reference):
    a, b = np.asarray(actual), np.asarray(reference)
    return float(np.max(abs(a-b))/max(float(np.max(abs(b))), 1e-300))


def pack(c):
    return np.concatenate((c[..., :, 1:-1].reshape(c.shape[:-2]+(1984,)),
                           np.sqrt(2)*c[..., :32, 0], np.sqrt(2)*c[..., :32, -1]), axis=-1)


def unpack(q):
    dc, ny = q[..., 1984:2016]/np.sqrt(2), q[..., 2016:]/np.sqrt(2)
    return np.concatenate((np.concatenate((dc, dc), axis=-1)[..., None],
                           q[..., :1984].reshape(q.shape[:-1]+(64, 31)),
                           np.concatenate((ny, ny), axis=-1)[..., None]), axis=-1)


def forward(x):
    w = TimeSeries(np.asarray(x), dt=1/FS, backend='numpy').to_wdm(
        nt=NT, window='gaussian', nu=.5, support=16)
    return pack(np.asarray(w.coeffs))/np.sqrt(N)


def inverse(q):
    return np.asarray(WDM(unpack(np.asarray(q)*np.sqrt(N)), dt=1/FS,
        backend='numpy', window='gaussian', nu=.5, support=16).to_time_series().data)


def physical_grid(q, inactive=0.):
    g = np.full(q.shape[:-1]+(64, 33), inactive, dtype=float)
    g[..., :, 1:-1] = q[..., :1984].reshape(q.shape[:-1]+(64, 31))
    g[..., ::2, 0] = q[..., 1984:2016]
    g[..., ::2, -1] = q[..., 2016:]
    return g


def from_grid(g):
    return np.concatenate((g[..., :, 1:-1].reshape(g.shape[:-2]+(1984,)),
                           g[..., ::2, 0], g[..., ::2, -1]), axis=-1)


def variance(white, peak):
    frames = np.stack([x[int(p+d)-1024:int(p+d)+1024]
        for x, p in zip(white, peak) for d in (-4096, -2458, 2458, 4096)])
    q = forward(frames).reshape(len(white), 4, N)
    g = physical_grid(np.mean(q*q, axis=1), np.nan)
    active = np.isfinite(g)
    v = gaussian_filter(np.where(active, g, 0.), (0, 2., .6), mode='wrap')
    v /= np.maximum(gaussian_filter(active.astype(float), (0, 2., .6), mode='wrap'), 1e-12)
    v = from_grid(v)
    return np.maximum(v, np.maximum(v.mean(axis=1, keepdims=True)*1e-6, 1e-12)), q


def load_model(path):
    with np.load(path, allow_pickle=False) as f:
        model = {k: f[k].copy() for k in ('time_basis', 'gaussian_basis', 'time_singular',
                                         'gaussian_singular', 'global_signal_variance')}
        model['local'] = [{k: f[f'block{i}_{k}'].copy() for k in
            ('indices', 'basis', 'signal_variance')} for i in range(int(f['local_count']))]
        model['training_count'] = int(f['training_count'])
    return model


def denoise(x, v, model):
    q = forward(x)
    result = {'identity': x.copy()}
    for r in RANKS:
        bt, bq = model['time_basis'][:r], model['gaussian_basis'][:r]
        result[f'time_pca{r}'] = x@bt.T@bt
        result[f'wdg_global_pca{r}'] = inverse(q@bq.T@bq)
    b = model['gaussian_basis'][:8]
    s = model['global_signal_variance'][:8]
    result['wdg_global_shrink8'] = inverse((q@b.T*s/(s+v@(b*b).T+1e-30))@b)
    for r in (4, 8):
        total, count = np.zeros_like(q), np.zeros(N)
        for block in model['local']:
            ids, b, s = block['indices'], block['basis'][:r], block['signal_variance'][:r]
            total[:, ids] += ((q[:, ids]@b.T*s/(s+v[:, ids]@(b*b).T+1e-30))@b)
            count[ids] += 1
        if np.any(count == 0):
            raise ValueError('Independent local coordinates omitted')
        result[f'wdg_local{r}'] = inverse(total/count)
    return result


def synthesis(x, gain, mask, starts):
    x = np.atleast_2d(x)
    gain = np.broadcast_to(gain, (len(x), NL//2+1))
    mask = np.broadcast_to(mask, gain.shape)
    starts = np.broadcast_to(starts, (len(x),)).astype(int)
    padded = np.zeros((len(x), NL))
    for j, first in enumerate(starts):
        if first < 0 or first+N > NL:
            raise ValueError('Invalid exact crop index')
        padded[j, first:first+N] = x[j]
    supported = np.fft.rfft(padded, axis=1)*mask
    band_white = np.fft.irfft(supported, n=NL, axis=1)
    spec = np.zeros_like(supported)
    np.divide(supported, gain, out=spec, where=mask & (gain > 0))
    full = np.fft.irfft(spec, n=NL, axis=1)
    frames = np.stack([h[first:first+N] for h, first in zip(full, starts)])
    loss = np.sum((band_white-padded)**2, axis=1)/np.maximum(np.sum(padded*padded, axis=1), 1e-300)
    tail = 1-np.sum(frames*frames, axis=1)/np.maximum(np.sum(full*full, axis=1), 1e-300)
    return frames, full, loss, tail


def array_checks(path, schema):
    failures = []
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(schema):
            failures.append('array name set')
        for k, m in schema.items():
            a = f[k]
            if list(a.shape) != m['shape'] or str(a.dtype) != m['dtype'] or a.nbytes != m['bytes'] or array_sha(a) != m['sha256']:
                failures.append(k)
    return dict(count=len(schema), failures=failures, passed=not failures)


def model_digest(m):
    h = hashlib.sha256()
    for key in sorted(k for k in m if isinstance(m[k], np.ndarray)):
        h.update(key.encode()); h.update(array_sha(m[key]).encode())
    for block in m['local']:
        for key in sorted(block):
            h.update(key.encode()); h.update(array_sha(block[key]).encode())
    return h.hexdigest()


def isolation(x, v, roles, model):
    # Production API is used only for the validation perturbation test.
    sys.path.insert(0, str(HERE))
    import denoising as production
    train = np.flatnonzero(roles == 'train')
    validation = np.flatnonzero(roles == 'validation')
    changed_x, changed_v = x.copy(), v.copy()
    changed_x[validation] = np.random.default_rng(2026101341).normal(size=changed_x[validation].shape)*1e9
    changed_v[validation] = 1e20
    a = production.fit_denoisers(x[train], v[train])
    b = production.fit_denoisers(changed_x[train], changed_v[train])
    sample = np.r_[train[:3], validation[:3]]
    predictions = [denoise(x[sample], v[sample], m) for m in (a, b, model)]
    perturb_error = max(error(predictions[0][k], predictions[1][k]) for k in predictions[0])
    refit_error = max(error(predictions[0][k], predictions[2][k]) for k in predictions[0])
    return dict(training_count=len(train), validation_count=len(validation),
        training_inputs_byte_identical_after_perturbation=bool(np.array_equal(x[train], changed_x[train]) and np.array_equal(v[train], changed_v[train])),
        fitted_predictions_identical_within_gate=perturb_error < GATE,
        saved_refit_predictions_match_within_gate=refit_error < GATE,
        perturbation_prediction_relative_max_error=perturb_error,
        saved_refit_prediction_relative_max_error=refit_error,
        refit_model_digest_byte_identical=model_digest(a) == model_digest(b),
        saved_model_digest_byte_identical=model_digest(a) == model_digest(model),
        limitation='Tests fitting isolation; validation reconstruction and later compressor selection can depend on validation.')


def raw_condition(raw, gain, window):
    return np.fft.irfft(np.fft.rfft((raw-raw.mean(axis=-1, keepdims=True))*window,
        axis=-1)*gain, n=NL, axis=-1)


def measures(prediction, target):
    denom = max(float(target@target), 1e-300)
    dot, energy = float(prediction@target), float(prediction@prediction)
    return dict(sqerr=float((prediction-target)@(prediction-target))/denom,
        mismatch=1-abs(dot)/np.sqrt(max(energy*denom, 1e-300)), signed_gain=dot/denom)


def recovery_checks(out, model):
    needed = ('recovery.csv', 'source_floors.csv', 'overlap.csv', 'recovery.json')
    missing = [k for k in needed if not (out/k).exists()]
    if missing:
        return dict(complete=False, missing=missing)
    rows = list(csv.DictReader((out/'recovery.csv').open()))
    floors = list(csv.DictReader((out/'source_floors.csv').open()))
    lookup = {(r['context'], r['background'], r['shape'], int(r['polarity']), float(r['nominal_snr']), r['method']): r for r in rows}
    floor_lookup = {(r['context'], r['background'], r['shape'], int(r['polarity']), float(r['nominal_snr'])): r for r in floors}
    with np.load(out/'calibration_noise.npz', allow_pickle=False) as f:
        noise = {k: f[k] for k in ('ids', 'raw_long', 'psd_long', 'primary_gain_long',
                                   'primary_mask_long', 'window_long', 'crop_start')}
    maxima = dict(physical_relative_sqerr=0., physical_mismatch=0., physical_signed_gain=0.,
                  white_relative_sqerr=0., white_mismatch=0., white_signed_gain=0.,
                  support_loss=0., tail_energy=0., source_floor_relative_sqerr=0.)
    count = 0; roles_ok = True; floor_values = []
    shapes = (('morlet', 150., .003, 1, .001137),
              ('morlet', 650., .012, -1, -.002731),
              ('dog', 300., 1/(2*np.pi*300), -1, -.002731))
    # Fixed representative rows from both detectors, roles and noise types.
    for i in (0, 2, 4, 6):
        gain = noise['primary_gain_long'][i] if noise['primary_gain_long'].ndim == 2 else noise['primary_gain_long']
        mask = noise['primary_mask_long'][i] if noise['primary_mask_long'].ndim == 2 else noise['primary_mask_long']
        window = noise['window_long'][i] if noise['window_long'].ndim == 2 else noise['window_long']
        start, identity = int(noise['crop_start'][i]), str(noise['ids'][i])
        scale = np.sqrt(NL/(2*int(mask[1:-1].sum())))
        expected_role = 'calibration' if i % 4 < 2 else 'confirmation'
        for kind in ('real', 'gaussian'):
            raw = noise['raw_long'][i] if kind == 'real' else np.fft.irfft(
                np.fft.rfft(np.random.default_rng(2026101330+i).standard_normal(NL))*
                np.sqrt(FS*noise['psd_long'][i]/2), n=NL)
            white = raw_condition(raw, gain, window)
            v, _ = variance(white[None, :], np.array([8192]))
            observed, targets, whites, descriptors = [], [], [], []
            for family, freq, width, sign, shift in shapes:
                t = (np.arange(NL)-NL//2)/FS-shift
                h = np.exp(-.5*(t/width)**2)
                h *= np.cos(2*np.pi*freq*t+.31) if family == 'morlet' else t/width
                h *= sign
                wh = raw_condition(h, gain, window)
                for snr in (8., 32.):
                    factor = snr/(np.linalg.norm(wh)/scale)
                    truth = np.fft.irfft(np.fft.rfft((h*factor-(h*factor).mean())*window)*mask, n=NL)
                    observed.append((white+factor*wh)[start:start+N])
                    targets.append(truth[start:start+N]); whites.append(factor*wh[start:start+N])
                    descriptors.append((f'{family}_{freq:g}_{width:g}', sign, snr))
            x, target, wt = np.asarray(observed), np.asarray(targets), np.asarray(whites)
            predictions = denoise(x, np.broadcast_to(v, x.shape), model)
            floor, _, _, _ = synthesis(wt, gain, mask, start)
            for j, desc in enumerate(descriptors):
                key = (identity, kind, *desc)
                actual = float(floor_lookup[key]['source_floor_relative_sqerr'])
                reference = measures(floor[j], target[j])['sqerr']
                maxima['source_floor_relative_sqerr'] = max(maxima['source_floor_relative_sqerr'], abs(actual-reference)/max(1., abs(reference)))
                floor_values.append(reference)
            for method, estimate in predictions.items():
                physical, _, loss, tail = synthesis(estimate, gain, mask, start)
                for j, desc in enumerate(descriptors):
                    recorded = lookup[(identity, kind, *desc, method)]
                    roles_ok &= recorded['role'] == expected_role
                    pm, wm = measures(physical[j], target[j]), measures(estimate[j], wt[j])
                    expected = dict(physical_relative_sqerr=pm['sqerr'], physical_mismatch=pm['mismatch'],
                        physical_signed_gain=pm['signed_gain'], white_relative_sqerr=wm['sqerr'],
                        white_mismatch=wm['mismatch'], white_signed_gain=wm['signed_gain'],
                        support_loss=float(loss[j]), tail_energy=float(tail[j]))
                    for k, value in expected.items():
                        maxima[k] = max(maxima[k], abs(float(recorded[k])-value)/max(1., abs(value)))
                    count += 1
    overlap = list(csv.DictReader((out/'overlap.csv').open()))
    identities = [r for r in overlap if r['method'] == 'identity']
    overlap_error = max(abs(float(r[k])-1.) for r in identities for k in
        ('signal_absorption', 'removed_signal_relative_energy'))
    meta = json.loads((out/'recovery.json').read_text())
    sources_match = all(sha(HERE/k) == v for k, v in meta['sources'].items())
    return dict(complete=True, total_recorded_rows=len(rows), audited_method_rows=count,
        normalized_error_maxima=maxima, selected_source_floor_median=float(np.median(floor_values)),
        selected_source_floor_maximum=float(np.max(floor_values)), calibration_confirmation_roles_match=bool(roles_ok),
        overlap_identity_response_max_error=overlap_error, recovery_sources_match_hashes=sources_match,
        recovery_denoiser_matches_hash=sha(out/'denoiser.npz') == meta['denoiser_sha256'],
        limitations=['Selected analytic rows replayed; not every recovery row.',
                    'Known crop position is fixed; noisy peak-selection robustness is not tested.',
                    'Overlap statistic is denoiser linear response, not joint evidence or full separation.',
                    'Independent archived backgrounds are not asserted to follow the saved Gaussian PSD.'])


def run(out=OUT):
    out = Path(out); began = time.perf_counter()
    manifest = json.loads((out/'data_manifest.json').read_text())
    denmeta = json.loads((out/'denoising.json').read_text())
    inputs = {str(p.resolve()): sha(p) for p in (HERE/'PROTOCOL.md', HERE/'data.py',
        HERE/'denoising.py', HERE/'recovery.py', Path(__file__), out/'data_manifest.json',
        out/'prepared.npz', out/'calibration_noise.npz', out/'denoiser.npz', out/'bank_arrays.npz', out/'denoising.json')}
    report = dict(status='audit started', numerical_gate=GATE, input_hashes=inputs,
        source_scope='Prepared O3a development and original-calibration noise only; no raw bundle or sealed/final evaluation reads',
        preserved_initial_audit='audit_initial_schema_failure: audit treated a shared band mask as batched and used an overly strict bitwise refit gate; original code/report/log retained',
        independent_reference='NumPy Wilson transforms and explicit linear projections/long-grid FFT synthesis. Parent helpers used only for isolation test.')
    write(out/'audit_inputs.json', report)
    try:
        archives = dict(prepared=sha(out/'prepared.npz') == manifest['prepared_sha256'],
            noise=sha(out/'calibration_noise.npz') == manifest['calibration_noise_sha256'],
            denoiser=sha(out/'denoiser.npz') == denmeta['denoiser_sha256'],
            bank=sha(out/'bank_arrays.npz') == denmeta['bank_arrays_sha256'],
            denoising_sources=all(sha(HERE/k) == v for k, v in denmeta['core_sources'].items()),
            prepared_matches_denoising=sha(out/'prepared.npz') == denmeta['data_sha256'])
        report['array_checks'] = dict(prepared=array_checks(out/'prepared.npz', manifest['array_schema']),
            noise=array_checks(out/'calibration_noise.npz', manifest['calibration_noise_array_schema']), archives=archives)
        with np.load(out/'prepared.npz', allow_pickle=False) as f:
            data = {k: f[k] for k in ('primary_white_frame', 'primary_white_long', 'primary_gain_long',
                'primary_mask_long', 'crop_start', 'peak_index', 'event_ids', 'roles', 'raw_long', 'window_long')}
        x, roles = data['primary_white_frame'], data['roles']
        v, quiet = variance(data['primary_white_long'], data['peak_index'])
        model = load_model(out/'denoiser.npz')
        q = forward(x); reconstructed = inverse(q)
        report['transform'] = dict(frame_dimension=N, independent_dimension=q.shape[-1],
            roundtrip_relative_error=float(np.linalg.norm(reconstructed-x)/np.linalg.norm(x)),
            inner_product_relative_error=error(q@q.T, x@x.T),
            physical_edge_sites='Unique edges occupy even rows; public repeats reconstructed only for inverse')
        train = np.flatnonzero(roles == 'train'); validation = np.flatnonzero(roles == 'validation')
        _, st, bt = np.linalg.svd(x[train], full_matrices=False)
        _, sq, bq = np.linalg.svd(q[train], full_matrices=False)
        reference = denoise(x, v, model)
        report['global_pca'] = {str(r): dict(time_refit_projection_relative_error=error(x@bt[:r].T@bt[:r], reference[f'time_pca{r}']),
            gaussian_refit_projection_relative_error=error(inverse(q@bq[:r].T@bq[:r]), reference[f'wdg_global_pca{r}']),
            time_gaussian_prediction_relative_error=error(reference[f'wdg_global_pca{r}'], reference[f'time_pca{r}'])) for r in RANKS}
        report['training_isolation'] = isolation(x, v, roles, model)
        report['role_integrity'] = dict(train=len(train), validation=len(validation),
            unique_physical_events=len(set(data['event_ids'])),
            train_validation_event_ids_disjoint=not bool(set(data['event_ids'][train]) & set(data['event_ids'][validation])),
            saved_training_ids_match=denmeta['training_event_ids'] == data['event_ids'][train].tolist(),
            source_context_disjoint=manifest['overlap_audit']['same_detector_context_disjoint'])
        conditioned = raw_condition(data['raw_long'], data['primary_gain_long'], data['window_long'])
        report['conditioning'] = dict(full_long_white_relative_error=error(conditioned, data['primary_white_long']),
            exact_crop_relative_error=error(np.stack([h[s:s+N] for h,s in zip(conditioned, data['crop_start'])]), x))
        methods = {}; quiet_errors = {}
        with np.load(out/'bank_arrays.npz', allow_pickle=False) as bank:
            quiet_errors = dict(diagonal_variance_relative_error=error(v, bank['noise_variance']),
                quiet_coordinates_relative_error=error(quiet, bank['quiet_coefficients']))
            for method, estimate in reference.items():
                physical, full, loss, tail = synthesis(estimate, data['primary_gain_long'],
                                                      data['primary_mask_long'], data['crop_start'])
                methods[method] = dict(white_relative_error=error(estimate, bank['white_'+method]),
                    physical_relative_error=error(physical, bank['physical_'+method]),
                    support_loss_max_error=float(np.max(abs(loss-bank['support_loss_'+method]))),
                    tail_max_error=float(np.max(abs(tail-bank['tail_'+method]))),
                    median_synthesis_tail_fraction=float(np.median(tail)))
                if 'full_physical_'+method in bank.files:
                    methods[method]['full_physical_relative_error'] = error(full, bank['full_physical_'+method])
        report['quiet_variance'] = quiet_errors; report['bank_methods'] = methods
        report['recovery'] = recovery_checks(out, model)
        numeric = [report['transform'][k] for k in ('roundtrip_relative_error','inner_product_relative_error')]
        numeric += list(report['conditioning'].values()) + list(quiet_errors.values())
        numeric += [report['training_isolation'][k] for k in ('perturbation_prediction_relative_max_error','saved_refit_prediction_relative_max_error')]
        numeric += [v for m in report['global_pca'].values() for v in m.values()]
        numeric += [v for m in methods.values() for k,v in m.items() if k != 'median_synthesis_tail_fraction']
        if report['recovery']['complete']:
            numeric += list(report['recovery']['normalized_error_maxima'].values())
            numeric.append(report['recovery']['overlap_identity_response_max_error'])
        report['maximum_control_error'] = max(numeric)
        report['numerical_passed'] = max(numeric) < GATE
        report['integrity_passed'] = (all(archives.values()) and all(v['passed'] for k,v in report['array_checks'].items() if k != 'archives')
            and all(report['training_isolation'][k] for k in ('training_inputs_byte_identical_after_perturbation',
                'fitted_predictions_identical_within_gate','saved_refit_predictions_match_within_gate'))
            and all(report['role_integrity'][k] for k in ('train_validation_event_ids_disjoint','saved_training_ids_match','source_context_disjoint')))
        if report['recovery']['complete']:
            report['integrity_passed'] &= all(report['recovery'][k] for k in
                ('calibration_confirmation_roles_match','recovery_sources_match_hashes','recovery_denoiser_matches_hash'))
        report['status'] = ('PASS' if report['recovery']['complete'] else 'INCOMPLETE: recovery outputs pending') if report['numerical_passed'] and report['integrity_passed'] else 'FAIL'
        package = Path(wdm_transform.__file__).resolve().parent
        report['package_source_hashes'] = {str(p): sha(p) for p in package.rglob('*.py')}
        report['versions'] = {p: importlib.metadata.version(p) for p in ('numpy','scipy','jax')}
        report['unchanged_inputs'] = all(sha(p) == h for p,h in inputs.items())
        if not report['unchanged_inputs']:
            report['status'] = 'FAIL: audit inputs changed during run'
    except Exception as exc:
        report['status'] = 'FAIL'; report['exception'] = repr(exc)
        raise
    finally:
        report['wall_seconds'] = time.perf_counter()-began
        write(out/'audit.json', report)
    print(json.dumps({k: report[k] for k in ('status','maximum_control_error','wall_seconds')}, indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--outdir', type=Path, default=OUT)
    args = p.parse_args(); result = run(args.outdir)
    if result['status'] != 'PASS':
        raise SystemExit(2)
