"""Post-protocol PCA64/96 capacity controls on the unchanged recovery cohort.

Local extraction has a larger conditional operator trace than PCA8/32. This
bounded follow-up adds stronger exact training-only controls without choosing
new denoising settings, replacing banks, or selecting cases. Noise-weighted
metrics are stationary Fourier diagnostics, not calibrated likelihoods.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np

import audit as independent
import recovery
import denoising

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/'out_wdg_glitch_bank_20261013'
RANKS = (64, 96)
BANDS = {'primary30_1024': (30., 1024.), 'secondary300_800': (300., 800.)}
FS, N, NL = 4096, 2048, 16384


def write(path, value):
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weighted(rec, truth, psd, low, high):
    bins = np.flatnonzero((np.fft.rfftfreq(N, 1/FS) >= low) &
                          (np.fft.rfftfreq(N, 1/FS) <= high))
    p = np.fft.rfft(rec, axis=-1)[..., bins]/FS
    t = np.fft.rfft(truth, axis=-1)[..., bins]/FS
    weight = 4*(FS/N)/psd[bins]
    tt = np.sum(abs(t)**2*weight, axis=-1)
    pp = np.sum(abs(p)**2*weight, axis=-1)
    cross = np.sum((p*np.conj(t)).real*weight, axis=-1)
    overlap = np.clip(cross/np.sqrt(np.maximum(tt*pp, 1e-300)), -1., 1.)
    return dict(relative_sqerr=np.sum(abs(p-t)**2*weight, axis=-1)/np.maximum(tt, 1e-300),
        mismatch=1-abs(overlap), signed_gain=cross/np.maximum(tt, 1e-300),
        prediction_energy=pp, truth_energy=tt)


def direct_weighted(rec, truth, psd, low, high):
    bins = np.flatnonzero((np.fft.rfftfreq(N, 1/FS) >= low) &
                          (np.fft.rfftfreq(N, 1/FS) <= high))
    angle = 2*np.pi*bins[:, None]*np.arange(N)[None, :]/N
    weight = np.sqrt(4*(FS/N)/psd[bins])/FS
    op = np.r_[np.cos(angle)*weight[:, None], -np.sin(angle)*weight[:, None]]
    r, t = np.asarray(rec)@op.T, np.asarray(truth)@op.T
    denominator = np.sum(t*t, axis=-1)
    return np.sum((r-t)**2, axis=-1)/np.maximum(denominator, 1e-300)


def conditional_trace(method, variance, model):
    if method == 'identity':
        return float(N)
    if method.startswith('time_pca'):
        return float(int(method.removeprefix('time_pca')))
    if method.startswith('wdg_global_pca'):
        return float(int(method.removeprefix('wdg_global_pca')))
    if method == 'wdg_global_shrink8':
        b, s = model['gaussian_basis'][:8], model['global_signal_variance'][:8]
        return float(np.sum(s/(s+variance@(b*b).T+1e-30)))
    rank = int(method.removeprefix('wdg_local'))
    counts = np.zeros(N)
    for block in model['local']:
        counts[block['indices']] += 1
    result = 0.
    for block in model['local']:
        ids, b, s = block['indices'], block['basis'][:rank], block['signal_variance'][:rank]
        gain = s/(s+variance[ids]@(b*b).T+1e-30)
        result += np.sum((gain@(b*b))/counts[ids])
    return float(result)


def pca_audit(x, roles, bases):
    train = x[roles == 'train']
    # Independent sample-Gram eigendecomposition versus feature-space SVD.
    values, vectors = np.linalg.eigh(train@train.T)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    q = independent.forward(train)
    _, _, bq = np.linalg.svd(q, full_matrices=False)
    sample = x[np.r_[np.flatnonzero(roles == 'train')[:4], np.flatnonzero(roles == 'validation')[:4]]]
    changed = x.copy()
    changed[roles == 'validation'] = np.random.default_rng(2026101351).normal(size=changed[roles == 'validation'].shape)*1e12
    _, _, unchanged = np.linalg.svd(changed[roles == 'train'], full_matrices=False)
    report = {}
    for rank in RANKS:
        b = bases[rank]
        eigen_basis = (train.T@vectors[:, :rank]/np.sqrt(values[:rank])[None, :]).T
        p = sample@b.T@b
        g = independent.inverse(independent.forward(sample)@bq[:rank].T@bq[:rank])
        report[str(rank)] = dict(
            time_gaussian_projection_relative_error=independent.error(g, p),
            sample_gram_refit_projection_relative_error=independent.error(sample@eigen_basis.T@eigen_basis, p),
            validation_perturbation_projection_relative_error=independent.error(sample@unchanged[:rank].T@unchanged[:rank], p),
            orthogonality_max_error=float(np.max(abs(b@b.T-np.eye(rank)))),
            conditional_trace=float(np.trace(b@b.T)))
    return report


def summarize(records):
    summaries = []
    for role in ('calibration', 'confirmation'):
        for background in ('real', 'gaussian'):
            for method in sorted({r['method'] for r in records}):
                for snr in recovery.SNRS:
                    rows = [r for r in records if r['role'] == role and r['background'] == background and
                            r['method'] == method and r['nominal_snr'] == snr]
                    values = dict(role=role, background=background, method=method, nominal_snr=snr, n=len(rows))
                    for key in ('physical_relative_sqerr', 'white_relative_sqerr', 'white_mismatch',
                                'primary30_1024_relative_sqerr', 'secondary300_800_relative_sqerr'):
                        values['median_'+key] = float(np.median([r[key] for r in rows]))
                    summaries.append(values)
    return summaries


def run(out=OUT):
    out = Path(out); began = time.perf_counter()
    files = [HERE/'PROTOCOL.md', HERE/'denoising.py', HERE/'recovery.py', HERE/'audit.py', Path(__file__),
             out/'prepared.npz', out/'calibration_noise.npz', out/'denoiser.npz',
             out/'data_manifest.json', out/'denoising.json', out/'recovery.csv',
             out/'source_floors.csv', out/'overlap.csv', out/'denoiser_capacity.json']
    frozen = {str(p.resolve()): sha(p) for p in files}
    input_meta = dict(status='Registered before capacity fitting', post_protocol=True,
        reason='Local conditional extraction trace91.1/142.5 exceeds original globalPCA8/32 capacity. Add exact training-only PCA64/96 as stronger controls.',
        ranks=list(RANKS), training='Same97 physical-event primary-whitened frames; zero mean; no validation fitting',
        assessment='Same768 analytic injections,16noise contexts and original CCSN overlap controls. No selection of new hyperparameters or cases.',
        preserved_original_banks=True, sources_and_inputs=frozen,
        noise_weighted_metric='Untapered stationary short-frame real/imag Fourier reference norm using each donor PSD; bands30–1024 and300–800Hz. Diagnostic only, not full-covariance likelihood calibration.')
    write(out/'capacity_inputs.json', input_meta)
    report = dict(input_meta)
    try:
        denmeta = json.loads((out/'denoising.json').read_text())
        manifest = json.loads((out/'data_manifest.json').read_text())
        if sha(out/'prepared.npz') != manifest['prepared_sha256'] or sha(out/'calibration_noise.npz') != manifest['calibration_noise_sha256']:
            raise ValueError('Frozen prepared/noise input changed')
        if sha(out/'denoiser.npz') != denmeta['denoiser_sha256']:
            raise ValueError('Frozen original denoiser changed')
        with np.load(out/'prepared.npz', allow_pickle=False) as f:
            x, roles, ids = f['primary_white_frame'].copy(), f['roles'].copy(), f['event_ids'].copy()
        train = roles == 'train'
        if sum(train) != 97 or sum(roles == 'validation') != 25 or len(set(ids)) != 122:
            raise ValueError('Unexpected grouped roles')
        _, singular, basis = np.linalg.svd(x[train], full_matrices=False)
        bases = {r: basis[:r].copy() for r in RANKS}
        np.savez(out/'capacity_pca_models.npz', pca64=bases[64], pca96=bases[96],
            training_event_ids=ids[train], singular_values=singular, mean=np.zeros(N))
        controls = pca_audit(x, roles, bases)
        model = recovery.load_model(out/'denoiser.npz')
        with np.load(out/'calibration_noise.npz', allow_pickle=False) as f:
            noise = {k: f[k].copy() for k in f.files}
        ctx = recovery.contexts(noise)
        with (out/'source_floors.csv').open() as f:
            original_floor = {(r['context'], r['background'], r['shape'], int(r['polarity']), float(r['nominal_snr'])):
                              float(r['source_floor_relative_sqerr']) for r in csv.DictReader(f)}
        with (out/'recovery.csv').open() as f:
            original_rows = {(r['context'], r['background'], r['shape'], int(r['polarity']), float(r['nominal_snr']), r['method']): r
                             for r in csv.DictReader(f)}
        records, overlaps, trace_rows = [], [], []
        source_floor_error = existing_metric_error = weighted_metric_error = direct_projection_error = 0.
        for c in ctx:
            rows, targets, whites, descriptors = [], [], [], []
            for family, freq, width in recovery.SHAPES:
                for sign, shift in ((1., .001137), (-1., -.002731)):
                    rawshape = recovery.analytic_waveform(family, freq, width, sign, shift)
                    white = recovery.condition(rawshape, c['gain'], c['window'])
                    nominal = np.linalg.norm(white)/c['band_scale']
                    for snr in recovery.SNRS:
                        h, w = rawshape*(snr/nominal), white*(snr/nominal)
                        truth = np.fft.irfft(np.fft.rfft((h-h.mean())*c['window'])*c['mask'], n=NL)
                        start = c['start']
                        rows.append((c['white']+w)[start:start+N]); targets.append(truth[start:start+N]); whites.append(w[start:start+N])
                        descriptors.append(dict(context=c['identity'], background=c['kind'], role=c['role'],
                            shape=f'{family}_{freq:g}_{width:g}', polarity=int(sign), shift_seconds=shift, nominal_snr=snr))
            observed, truth, wt = np.asarray(rows), np.asarray(targets), np.asarray(whites)
            outputs = recovery.apply_denoisers(model, observed, np.broadcast_to(c['variance'], observed.shape))
            for rank, b in bases.items():
                outputs[f'time_pca{rank}'] = observed@b.T@b
                reference = (observed@b.T)@b
                direct_projection_error = max(direct_projection_error, independent.error(reference, outputs[f'time_pca{rank}']))
            floor, _, _, _ = recovery.synthesize(wt, c['gain'], c['mask'], c['start'])
            psd = noise['psd_long'][c['index']][::NL//N]
            traces = {method: conditional_trace(method, c['variance'], model) for method in outputs}
            for j, desc in enumerate(descriptors):
                key = (desc['context'], desc['background'], desc['shape'], desc['polarity'], desc['nominal_snr'])
                value = recovery.metrics(floor[j], truth[j])['relative_sqerr']
                source_floor_error = max(source_floor_error, abs(value-original_floor[key]))
            for method, estimate in outputs.items():
                physical, _, lost, tail = recovery.synthesize(estimate, c['gain'], c['mask'], c['start'])
                weighted_values = {name: weighted(physical, truth, psd, *band) for name, band in BANDS.items()}
                for name, band in BANDS.items():
                    direct = direct_weighted(physical[:2], truth[:2], psd, *band)
                    weighted_metric_error = max(weighted_metric_error, independent.error(direct, weighted_values[name]['relative_sqerr'][:2]))
                for j, desc in enumerate(descriptors):
                    pm, wm = recovery.metrics(physical[j], truth[j]), recovery.metrics(estimate[j], wt[j])
                    record = desc | dict(method=method, post_protocol_added_method=method in ('time_pca64', 'time_pca96'),
                        physical_relative_sqerr=pm['relative_sqerr'], physical_mismatch=pm['mismatch'], physical_signed_gain=pm['signed_gain'],
                        white_relative_sqerr=wm['relative_sqerr'], white_mismatch=wm['mismatch'], white_signed_gain=wm['signed_gain'],
                        support_loss=float(lost[j]), tail_energy=float(tail[j]), conditional_trace=traces[method])
                    for name, values in weighted_values.items():
                        for key in ('relative_sqerr', 'mismatch', 'signed_gain'):
                            record[name+'_'+key] = float(values[key][j])
                    if not record['post_protocol_added_method']:
                        key = (desc['context'], desc['background'], desc['shape'], desc['polarity'], desc['nominal_snr'], method)
                        reference = original_rows[key]
                        existing_metric_error = max(existing_metric_error, max(abs(record[k]-float(reference[k]))/max(1., abs(float(reference[k])))
                            for k in ('physical_relative_sqerr','white_relative_sqerr','support_loss','tail_energy')))
                    records.append(record)
            noise_input = c['white'][c['start']:c['start']+N][None, :]
            noise_output = recovery.apply_denoisers(model, noise_input, c['variance'][None, :])
            for rank, b in bases.items(): noise_output[f'time_pca{rank}'] = noise_input@b.T@b
            identity, _, _, _ = recovery.synthesize(noise_input, c['gain'], c['mask'], c['start'])
            for method, estimate in noise_output.items():
                physical, _, _, _ = recovery.synthesize(estimate, c['gain'], c['mask'], c['start'])
                values = {name: weighted(physical, identity, psd, *band) for name, band in BANDS.items()}
                trace = conditional_trace(method, c['variance'], model)
                record = dict(context=c['identity'], background=c['kind'], role=c['role'], shape='noise_only',
                    polarity=0, shift_seconds=0., nominal_snr=0., method=method,
                    post_protocol_added_method=method in ('time_pca64','time_pca96'), conditional_trace=trace,
                    noise_white_energy_ratio=float(np.sum(estimate*estimate)/np.sum(noise_input*noise_input)),
                    noise_physical_energy=float(np.sum(physical*physical)),
                    noise_physical_vs_identity_energy_ratio=float(np.sum(physical*physical)/np.sum(identity*identity)))
                for name, value in values.items():
                    record['noise_'+name+'_energy_ratio'] = float(value['prediction_energy'][0]/value['truth_energy'][0])
                records.append(record)
                trace_rows.append(dict(context=c['identity'], background=c['kind'], role=c['role'], method=method, conditional_trace=trace))
            print('CAPACITY', c['role'], c['kind'], c['identity'], flush=True)
        # Existing overlap cohort; PCA response is linear, with unchanged nuisance.
        cc, names, ccmeta = recovery.cc_sources()
        for c in [v for v in ctx if v['role'] == 'confirmation']:
            for family, freq, width in recovery.SHAPES:
                h = recovery.analytic_waveform(family, freq, width, 1., .001137)
                wg = recovery.condition(h, c['gain'], c['window']); wg *= 16/(np.linalg.norm(wg)/c['band_scale'])
                for ci, signal in enumerate(cc):
                    white = recovery.condition(signal, c['gain'], c['window'])
                    for ratio in (1., .5):
                        ws = white*(16*ratio/(np.linalg.norm(white)/c['band_scale']))
                        start = c['start']; s = ws[start:start+N]
                        baseline = (c['white']+wg)[start:start+N]
                        for rank, b in bases.items():
                            delta = (baseline+s)@b.T@b-baseline@b.T@b
                            direct = s@b.T@b
                            direct_projection_error = max(direct_projection_error, independent.error(delta, direct))
                            overlaps.append(dict(context=c['identity'], background=c['kind'], shape=f'{family}_{freq:g}',
                                ccsn=names[ci], signal_to_glitch_norm=ratio, method=f'time_pca{rank}',
                                signal_absorption=float(delta@s/(s@s)), removed_signal_relative_energy=float(delta@delta/(s@s))))
        fields = sorted(set().union(*(r.keys() for r in records)))
        with (out/'capacity_controls.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fields); writer.writeheader(); writer.writerows(records)
        with (out/'capacity_overlap.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, list(overlaps[0])); writer.writeheader(); writer.writerows(overlaps)
        numerical = [v for row in controls.values() for k,v in row.items() if k != 'conditional_trace']
        numerical += [weighted_metric_error, source_floor_error, existing_metric_error, direct_projection_error]
        report.update(status='PASS' if max(numerical) < 1e-8 else 'FAIL', pca_independent_audit=controls,
            weighted_fft_vs_direct_real_imag_relative_error=weighted_metric_error,
            original_method_recovery_max_normalized_difference=existing_metric_error,
            source_floor_unchanged_max_absolute_difference=source_floor_error,
            direct_projection_relative_error=direct_projection_error, maximum_control_error=max(numerical),
            training_count=97, validation_count=25, analytic_cases=768, methods=len({r['method'] for r in records}),
            added_analytic_method_rows=1536, added_noise_method_rows=32, total_rows=len(records),
            overlap_rows=len(overlaps), ccsn_source=ccmeta, summaries=summarize(records), conditional_trace_rows=trace_rows,
            noise_only_summary=[dict(role=role, background=background, method=method,
                count=len(selected), median_white_energy_ratio=float(np.median([r['noise_white_energy_ratio'] for r in selected])),
                median_primary_weighted_energy_ratio=float(np.median([r['noise_primary30_1024_energy_ratio'] for r in selected])),
                median_secondary_weighted_energy_ratio=float(np.median([r['noise_secondary300_800_energy_ratio'] for r in selected])))
                for role in ('calibration','confirmation') for background in ('real','gaussian')
                for method in sorted({r['method'] for r in records})
                for selected in [[r for r in records if r['shape']=='noise_only' and r['role']==role and r['background']==background and r['method']==method]]],
            limitations=['Post-protocol controls prompted by inspected local capacity; no model/hyperparameter or cohort selected from these results.',
                'GlobalPCA96 is near maximum available97 training sample rank; local8 conditional trace can still exceed96.',
                'Conditional trace is not independent noise rank, bank dimension or calibrated effective likelihood degrees of freedom.',
                'Known crop recovery; noisy peak selection remains outside scope.',
                'Noise-weighted diagnostics use stationary diagonal Fourier norm, not the full tapered/cropped noise covariance.'],
            output_hashes={name: sha(out/name) for name in ('capacity_controls.csv','capacity_overlap.csv','capacity_pca_models.npz')},
            versions={p: importlib.metadata.version(p) for p in ('numpy','scipy','jax')},
            unchanged_inputs=all(sha(p)==value for p,value in frozen.items()))
        if not report['unchanged_inputs']: report['status'] = 'FAIL: original frozen inputs changed'
    except Exception as exc:
        report['status']='FAIL'; report['exception']=repr(exc)
        raise
    finally:
        report['wall_seconds']=time.perf_counter()-began
        write(out/'capacity_controls.json', report)
    print('CAPACITY_COMPLETE', report['status'], report['maximum_control_error'], report['wall_seconds'], flush=True)
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--outdir',type=Path,default=OUT)
    result=run(parser.parse_args().outdir)
    if result['status']!='PASS': raise SystemExit(1)
