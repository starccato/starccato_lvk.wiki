"""Original-observation finite-bank evidence screen with fixed proper priors.

The learned encoder coordinates label a finite empirical event bank only.
Neither a continuous neural prior nor real-noise/search validity is asserted.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import quad
from scipy.linalg import cholesky, cho_solve, solve_triangular, matmul_toeplitz, toeplitz
from scipy.signal.windows import tukey
from scipy.special import logsumexp
from scipy.stats import beta as beta_distribution, chi2

import denoising

HERE = Path(__file__).resolve().parent
LVK = HERE.parents[1]
OUT = LVK / 'out_wdg_glitch_bank_20261013'
DEST = OUT / 'evidence_screen'
SIGNAL_OUT = LVK / 'out_wgd_training_20261013'
FS, N, N_LONG = 4096, 2048, 16384
SHIFTS = np.arange(-16, 17, dtype=int)
SIGMA_H = 1e-21 * np.sqrt(407 / FS)
BINS = np.arange(150, 401)
N_NOISE_PER_PSD = 32
NOMINAL_SNRS = (6., 10., 20.)
SIG_SHIFT, GLITCH_SHIFT = 7, -5
CAL_GROUPS = (0, 2, 4, 6)
CONF_GROUPS = (1, 3, 5, 7)
PARITY_REQUIRED, PARITY_ASPIRATION = .01, 1e-8
TRUTH_AMPLITUDE_SIGMA_GATE = 3.
TARGETS = {'globalPCA8': 'time_pca8', 'localWDGPCA8': 'wdg_local8'}
COMPRESSED = [f'pca{rank}' for rank in (4, 8, 16, 32)] + [
    f'{domain}_beta1_d8_s{seed}' for domain in ('time', 'meyer', 'gaussian') for seed in (0, 1)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256(str((array.dtype.str, array.shape)).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def stable_seed(name):
    return int.from_bytes(hashlib.sha256(('wdg_finite_bank_20261013/' + name).encode()).digest()[:4], 'little')


def read(path):
    return json.loads(Path(path).read_text())


def json_scalar(value):
    if isinstance(value, np.generic): return value.item()
    raise TypeError(f'Unsupported JSON object: {type(value).__name__}')


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=json_scalar) + '\n')
    temporary.replace(path)


def csv_write(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def geometry_module():
    path = LVK / 'studies/wgd_training_20261013/geometry.py'
    spec = importlib.util.spec_from_file_location('bank_screen_training_geometry', path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def zero_shift(values, shift):
    """Translate a declared finite physical frame without wrapping or rescaling."""
    values = np.asarray(values); result = np.zeros_like(values)
    if shift == 0: return values.copy()
    if shift > 0: result[..., shift:] = values[..., :-shift]
    else: result[..., :shift] = values[..., -shift:]
    return result


@dataclass
class Bank:
    name: str
    family: str
    version: str
    templates: np.ndarray
    original_norm: np.ndarray
    event_ids: np.ndarray
    metadata: dict

    @property
    def units(self):
        if self.metadata.get('unit_hrss_shape_estimate'):
            return self.templates
        return self.templates / self.original_norm[:, None]


def load_inputs():
    gm = geometry_module()
    manifest, frozen = read(OUT / 'data_manifest.json'), read(OUT / 'bank_freeze.json')
    if sha(OUT / 'prepared.npz') != manifest['prepared_sha256'] or sha(OUT / 'calibration_noise.npz') != manifest['calibration_noise_sha256']:
        raise ValueError('Prepared original observations/noise changed')
    if sha(OUT / 'bank_arrays.npz') != frozen['bank_arrays_sha256']:
        raise ValueError('Predetermined target banks changed')
    if sha(HERE / 'denoising.py') != frozen['sources']['denoising.py']:
        raise ValueError('Signed Gaussian transform changed from the target-bank freeze')
    with np.load(OUT / 'prepared.npz', allow_pickle=False) as f:
        data = {key: np.asarray(f[key]) for key in ('event_ids', 'roles', 'detectors', 'raw_frame', 'psd_short', 'psd_long', 'peak_epochs')}
    with np.load(OUT / 'calibration_noise.npz', allow_pickle=False) as f:
        noise = {key: np.asarray(f[key]) for key in ('ids', 'detectors', 'raw_frame', 'psd_short', 'psd_long', 'gps')}
    train = data['roles'] == 'train'
    if train.sum() != 97 or (~train).sum() != 25 or len(noise['ids']) != 8:
        raise ValueError('Predetermined source/noise roster changed')
    with np.load(OUT / 'bank_arrays.npz', allow_pickle=False) as f:
        if not np.array_equal(f['event_ids'], data['event_ids']) or not np.array_equal(f['roles'], data['roles']):
            raise ValueError('Denoised bank indices differ from original observations')
        originals = {tag: np.asarray(f['physical_' + target], dtype=float)[train] for tag, target in TARGETS.items()}
    banks, input_hashes = [], {}
    for tag, original in originals.items():
        norm = np.sqrt(np.sum(original * original, axis=1) / FS)
        if np.any(~np.isfinite(norm)) or np.any(norm <= 0):
            raise ValueError('Original bank contains a null physical shape; do not discard prior mass')
        banks.append(Bank(tag + '__original', tag, 'original', original, norm,
                          data['event_ids'][train].copy(), dict(original=True)))
        folder = OUT / ('compression_' + tag + '_shape')
        prepare, freeze, assessment = (read(folder / name) for name in
                                      ('compression_prepare.json', 'compression_frozen.json', 'compression_assessment.json'))
        if assessment['freeze_sha256'] != sha(folder / 'compression_frozen.json') or assessment['prepare_sha256'] != sha(folder / 'compression_prepare.json'):
            raise ValueError('Compression freeze/assessment identity differs')
        if sha(folder / 'compression_predictions.npz') != assessment['predictions_sha256']:
            raise ValueError('Frozen reconstructed bank changed')
        if freeze['prepare_sha256'] != sha(folder / 'compression_prepare.json'):
            raise ValueError('Shape compression preparation changed after freeze')
        expected_fits = {f'{d}_beta{b}_d8_s{s}' for d in ('time', 'meyer', 'gaussian') for b in (0, 1) for s in (0, 1)}
        if {f['method'] for f in freeze['fits']} != expected_fits or len(freeze['pca']) != 4 or prepare['original_training_count'] != 97:
            raise ValueError('Compression matrix incomplete')
        if sha(folder / 'compression_inputs.npz') != prepare['inputs_sha256']:
            raise ValueError('Frozen shape inputs changed')
        for fit in freeze['fits']:
            path = folder / ('compression_' + fit['method'] + '_fit.json')
            details = read(path)
            params = folder / ('compression_' + fit['method'] + '_params.npz')
            history = folder / ('compression_' + fit['method'] + '_history.csv')
            if (sha(path) != fit['fit_sha256'] or sha(params) != fit['params_sha256'] or
                sha(history) != details['history_sha256'] or details['prepare_sha256'] != freeze['prepare_sha256']):
                raise ValueError('A shape fit/checkpoint/history changed')
            for item in (path, params, history): input_hashes[str(item)] = sha(item)
        for pc in freeze['pca']:
            if sha(pc['path']) != pc['sha256']: raise ValueError('Training-only shape PCA changed')
            input_hashes[pc['path']] = pc['sha256']
        with np.load(folder / 'compression_inputs.npz', allow_pickle=False) as f:
            if not np.array_equal(f['train_ids'], data['event_ids'][train]):
                raise ValueError('Compression template-index prior is not aligned')
            expected_shapes = original / norm[:, None]
            shape_error = float(np.max(abs(f['train_source_original'] - expected_shapes)))
            if shape_error > 1e-7:
                raise ValueError('Primary compression was not fitted to the original unit-hRSS shapes')
        with np.load(folder / 'compression_predictions.npz', allow_pickle=False) as f:
            for method in COMPRESSED:
                value = np.asarray(f[method + '__train'], dtype=float)
                if value.shape != original.shape or not np.isfinite(value).all():
                    raise ValueError('Invalid reconstructed97-event bank')
                banks.append(Bank(tag + '__' + method, tag, method, value, norm,
                                  data['event_ids'][train].copy(), dict(compressed=True, unit_hrss_shape_estimate=True)))
        for name in ('compression_prepare.json', 'compression_frozen.json', 'compression_assessment.json', 'compression_predictions.npz', 'compression_inputs.npz'):
            input_hashes[str(folder / name)] = sha(folder / name)
    signal_geometry = gm.TrainingGeometry.load(SIGNAL_OUT / 'geometry.npz')
    source_manifest = read(LVK / 'out_faithful_pca_vae/manifest.json')
    waveforms = {}
    for role in ('train', 'checkpoint_validation'):
        path = LVK / 'out_faithful_pca_vae' / f'waveforms_{role}.npz'
        if sha(path) != source_manifest['artifacts'][path.name]:
            raise ValueError('Targeted signal waveform archive changed')
        with np.load(path, allow_pickle=False) as f:
            waveforms[role] = (np.asarray(f['x'], dtype=float), np.asarray(f['time']), np.asarray(f['names']))
        input_hashes[str(path)] = sha(path)
    if not np.array_equal(waveforms['train'][1], signal_geometry.source_time):
        raise ValueError('Signal source grid differs from frozen geometry')
    selected = np.linspace(0, len(waveforms['train'][0]) - 1, 32, dtype=int)
    source = signal_geometry.native_to_source(waveforms['train'][0][selected])
    physical = source @ signal_geometry.source_basis.T
    norm = np.sqrt(np.sum(physical * physical, axis=1) / FS)
    ids = waveforms['train'][2][selected]
    banks.append(Bank('signal__original', 'signal', 'original', physical, norm, ids,
                      dict(selected_packed_training_indices=selected.tolist())))
    assessment = read(SIGNAL_OUT / 'assessment_manifest.json')
    if sha(SIGNAL_OUT / 'predictions_source.npz') != assessment['outputs']['predictions_source.npz'] or not assessment['passed']:
        raise ValueError('Signal reconstruction assessment changed or failed')
    with np.load(SIGNAL_OUT / 'predictions_source.npz', allow_pickle=False) as f:
        for method in ('pca_hybrid16', 'gaussian_dense_beta1_d8_s0'):
            physical = np.asarray(f[method + '__train'], dtype=float)[selected] @ signal_geometry.source_basis.T
            banks.append(Bank('signal__' + method, 'signal', method, physical, norm, ids,
                              dict(selected_packed_training_indices=selected.tolist(), same_original_norm=True)))
    truth_signal = signal_geometry.native_to_source(waveforms['checkpoint_validation'][0][:1])[0] @ signal_geometry.source_basis.T
    truth_signal /= np.sqrt(np.sum(truth_signal * truth_signal) / FS)
    time_grid = (np.arange(N) - N // 2) / FS
    truth_glitch = np.exp(-.5 * (time_grid / .008) ** 2) * np.cos(2 * np.pi * 450. * time_grid + np.pi / 3)
    truth_glitch /= np.sqrt(np.sum(truth_glitch * truth_glitch) / FS)
    for path in (OUT / 'data_manifest.json', OUT / 'bank_freeze.json', OUT / 'prepared.npz', OUT / 'calibration_noise.npz',
                 OUT / 'bank_arrays.npz', HERE / 'denoising.py', LVK / 'studies/wgd_training_20261013/geometry.py',
                 SIGNAL_OUT / 'geometry.npz', SIGNAL_OUT / 'assessment_manifest.json', SIGNAL_OUT / 'predictions_source.npz'):
        input_hashes[str(path)] = sha(path)
    return gm, data, noise, banks, truth_signal, truth_glitch, input_hashes, selected


def raw_features(raw, bins=BINS):
    raw = np.asarray(raw, dtype=float)
    spectrum = np.fft.rfft((raw - raw.mean(axis=-1, keepdims=True)) * tukey(N, .2), axis=-1) / FS
    value = spectrum[..., bins]
    return np.concatenate([value.real, value.imag], axis=-1)


def template_features(bank):
    return np.concatenate([raw_features(zero_shift(bank.units * SIGMA_H, shift)) for shift in SHIFTS], axis=0)


def observation_matrix(bins=BINS):
    phase = 2 * np.pi * np.asarray(bins)[:, None] * np.arange(N)[None, :] / N
    rows = np.r_[np.cos(phase), -np.sin(phase)] * tukey(N, .2)[None, :]
    return (rows - rows.mean(axis=1, keepdims=True)) / FS


def metric(psd, psd_long, bins=BINS, *, dense_control=False):
    """Native 4 s stationary covariance, cropped before the mean/window/FFT."""
    began = time.perf_counter()
    psd, psd_long = np.asarray(psd), np.asarray(psd_long)
    if psd.shape != (N // 2 + 1,) or psd_long.shape != (N_LONG // 2 + 1,) or np.any(psd <= 0) or np.any(psd_long <= 0):
        raise ValueError('Require positive native 4 s and weighting 0.5 s PSD grids')
    rows = observation_matrix(bins)
    lags = np.fft.irfft(FS * psd_long / 2, n=N_LONG)[:N]
    time_product = matmul_toeplitz((lags, lags), rows.T, check_finite=True)
    weights = np.tile(np.sqrt(4 * (FS / N) / np.asarray(psd)[bins]), 2)
    covariance = (rows @ time_product) * weights[:, None] * weights[None, :]
    asymmetry = float(np.max(abs(covariance - covariance.T)))
    covariance = (covariance + covariance.T) / 2
    # SciPy1.18's batched LAPACK path can leave the unused upper triangle
    # populated despite clean=True. Explicitly clear it before replay/cache.
    chol = np.tril(cholesky(covariance, lower=True))
    residual = float(np.linalg.norm(chol @ chol.T - covariance) / np.linalg.norm(covariance))
    if residual > 1e-10: raise ValueError('Native crop Cholesky replay failed')
    direct_error = None
    if dense_control:
        direct = (rows @ toeplitz(lags) @ rows.T) * weights[:, None] * weights[None, :]
        direct_error = float(np.max(abs(direct - covariance)))
        if direct_error > 1e-8: raise ValueError('FFT Toeplitz covariance does not match dense native crop covariance')
    return chol, weights, dict(setup_seconds=time.perf_counter() - began, rank=len(weights),
                               covariance_replay_relative=residual, covariance_sha256=digest(covariance),
                               covariance_asymmetry_max=asymmetry, dense_toeplitz_max_error=direct_error,
                               native_psd_sha256=digest(psd_long), weighting_psd_sha256=digest(psd),
                               model='Crop of stationary periodic 4 s native-PSD process; exact crop/mean/Tukey/all-source leakage',
                               real_noise_adequacy_validated=False)


def white(features, chol, weights):
    return solve_triangular(chol, (np.atleast_2d(features) * weights).T, lower=True).T


def gaussian_supported_map():
    phase = 2 * np.pi * np.arange(N)[:, None] * BINS[None, :] / N
    embed = np.sqrt(2 / N) * np.concatenate([np.cos(phase), -np.sin(phase)], axis=1)
    operator = denoising.forward(embed.T).T
    gram = operator.T @ operator
    chol = np.tril(cholesky(gram, lower=True))
    reduction = cho_solve((chol, True), operator.T)
    identity_error = float(np.max(abs(reduction @ operator - np.eye(len(gram)))))
    if identity_error > 1e-8:
        raise ValueError('Gaussian supported inverse control failed')
    return embed, operator, reduction, dict(
        coordinate_count=N, supported_rank=len(gram), dependent_directions=N - len(gram),
        left_inverse_max_error=identity_error, raw_gram_identity_max_error=float(np.max(abs(gram - np.eye(len(gram))))),
        covariance='B B.T supported covariance; exact B+ metric, no diagonal pixel likelihood',
        operator_sha256=digest(operator), reduction_sha256=digest(reduction))


def amplitude_terms(products, norms):
    precision = 1. + np.asarray(norms)
    return .5 * np.asarray(products) ** 2 / precision - .5 * np.log1p(norms)


def finite_evidence(templates, observations):
    products = templates @ observations.T
    norms = np.sum(templates * templates, axis=1)
    terms = amplitude_terms(products, norms[:, None])
    return logsumexp(terms, axis=0) - np.log(len(templates)), norms


def joint_evidence(signal, glitch, observations):
    """Two Gaussian amplitudes, including cross terms; equal finite indices."""
    gs, gg = np.sum(signal * signal, axis=1), np.sum(glitch * glitch, axis=1)
    cross = signal @ glitch.T
    ps = 1. + gs[:, None]; pg = 1. + gg[None, :]
    l11 = np.sqrt(ps)
    l21 = cross / l11
    l22sq = pg - l21 * l21
    if np.any(l22sq <= 0):
        raise ValueError('Joint amplitude precision is not positive; no covariance repair')
    l22 = np.sqrt(l22sq)
    logdet = 2 * (np.log(l11) + np.log(l22))
    bs = signal @ observations.T; bg = glitch @ observations.T
    values = []
    for first in range(0, len(observations), 32):
        b1 = bs[:, None, first:first + 32] / l11[..., None]
        b2 = (bg[None, :, first:first + 32] - l21[..., None] * b1) / l22[..., None]
        terms = .5 * (b1 * b1 + b2 * b2) - .5 * logdet[..., None]
        values.extend(logsumexp(terms.reshape((-1, terms.shape[-1])), axis=0) - np.log(len(signal) * len(glitch)))
    return np.asarray(values)


def gaussian_raw_noise(psd_long, seed):
    """Full 4 s periodic real Gaussian process matching native PSD Toeplitz."""
    rng = np.random.default_rng(seed)
    spectrum = np.zeros(N_LONG // 2 + 1, dtype=complex)
    scale = np.sqrt(N_LONG * FS * np.asarray(psd_long)[1:-1] / 4)
    spectrum[1:-1] = scale * (rng.normal(size=N_LONG // 2 - 1) + 1j * rng.normal(size=N_LONG // 2 - 1))
    spectrum[0] = np.sqrt(N_LONG * FS * psd_long[0] / 2) * rng.normal()
    spectrum[-1] = np.sqrt(N_LONG * FS * psd_long[-1] / 2) * rng.normal()
    return np.fft.irfft(spectrum, n=N_LONG)


def synthetic_cases(psd_index, psd_long, chol, weights, truth_signal, truth_glitch):
    signal = zero_shift(truth_signal, SIG_SHIFT)
    glitch = zero_shift(truth_glitch, GLITCH_SHIFT)
    signal_unit = white(raw_features(signal[None, :]), chol, weights)[0]
    glitch_unit = white(raw_features(glitch[None, :]), chol, weights)[0]
    ns, ng = np.linalg.norm(signal_unit), np.linalg.norm(glitch_unit)
    if min(ns, ng) <= 0: raise ValueError('Known truth has no retained-band support')
    role = 'calibration' if psd_index in CAL_GROUPS else 'confirmation'
    arrays, metadata = [], []
    for repeat in range(N_NOISE_PER_PSD):
        long_noise = gaussian_raw_noise(psd_long, stable_seed(f'noise_group{psd_index}_repeat{repeat}'))
        raw = long_noise[N_LONG // 2 - N // 2:N_LONG // 2 + N // 2]
        sign_s = -1. if repeat % 2 else 1.; sign_g = -1. if (repeat // 2) % 2 else 1.
        arrays.append(raw)
        metadata.append(dict(case=f'gaussian_p{psd_index}_r{repeat}_noise', kind='noise', role=role,
                             psd_group=psd_index, repeat=repeat, nominal_snr=0., signal_amplitude_sigma=0., glitch_amplitude_sigma=0.,
                             injected_total_snr=0., fixed_crop=True))
        for snr in NOMINAL_SNRS:
            hs = signal * (sign_s * snr / ns); hg = glitch * (sign_g * snr / ng)
            for kind, injected in [('signal', hs), ('glitch', hg), ('overlap', hs + hg)]:
                arrays.append(raw + injected)
                metadata.append(dict(case=f'gaussian_p{psd_index}_r{repeat}_{kind}{snr:g}', kind=kind, role=role,
                    psd_group=psd_index, repeat=repeat, nominal_snr=snr,
                    signal_amplitude_sigma=sign_s * snr / (ns * SIGMA_H) if kind in ('signal', 'overlap') else 0.,
                    glitch_amplitude_sigma=sign_g * snr / (ng * SIGMA_H) if kind in ('glitch', 'overlap') else 0.,
                    injected_total_snr=float(np.linalg.norm(white(raw_features(injected[None, :]), chol, weights)[0])), fixed_crop=True))
    return np.asarray(arrays), metadata, signal_unit, glitch_unit


def quadrature_controls():
    rows = []
    for b, g in [(0., 0.), (.3, .7), (8., 12.), (40., 1000.)]:
        mu, sd = b / (1 + g), 1 / np.sqrt(1 + g)
        peak = .5 * b * b / (1 + g)
        value, error = quad(lambda a: np.exp(b * a - .5 * g * a * a - .5 * a * a - peak) / np.sqrt(2 * np.pi),
                            mu - 12 * sd, mu + 12 * sd, epsabs=1e-12, epsrel=1e-12)
        logvalue = np.log(value) + peak
        expected = float(amplitude_terms(b, g))
        difference = abs(logvalue - expected)
        if difference > 1e-8: raise ValueError('Independent amplitude quadrature failed')
        rows.append(dict(b=b, g=g, direct_quadrature_logB=float(logvalue), analytical_logB=expected,
                         absolute_difference=difference, quadrature_error=float(error), posterior_tail_bound='12-sigma integration, omitted mass below1e-32'))
    rng = np.random.default_rng(stable_seed('finite_reference'))
    templates, data = rng.normal(size=(9, 12)), rng.normal(size=(4, 12))
    value, _ = finite_evidence(templates, data)
    duplication, _ = finite_evidence(np.r_[templates, -templates], data)
    duplication_error = float(np.max(abs(value - duplication)))
    if duplication_error > 1e-10: raise ValueError('Symmetric sign-duplication prior invariance failed')
    s, g = templates[:3], templates[3:7]
    joint = joint_evidence(s, g, data)
    explicit = []
    for d in data:
        terms = []
        for one in s:
            for two in g:
                h = np.array([one, two]); precision = np.eye(2) + h @ h.T
                chol = cholesky(precision, lower=True); whitened = solve_triangular(chol, h @ d, lower=True)
                terms.append(.5 * (whitened @ whitened) - np.log(np.diag(chol)).sum())
        explicit.append(logsumexp(terms) - np.log(len(terms)))
    joint_error = float(np.max(abs(joint - explicit)))
    if joint_error > 1e-10: raise ValueError('Independent joint cross-term reference failed')
    return dict(passed=True, scalar_amplitude_quadrature=rows, sign_duplication_max_error=duplication_error,
                joint_direct_cholesky_reference_max_error=joint_error, discrete_weights_normalized=True)


def fraction_interval(successes, trials):
    lo = 0. if successes == 0 else beta_distribution.ppf(.025, successes, trials - successes + 1)
    hi = 1. if successes == trials else beta_distribution.ppf(.975, successes + 1, trials - successes)
    return float(lo), float(hi)


def evidence_records(case_meta, name, values, wdg_values, elapsed):
    return [dict(**meta, model=name, logBF=float(value), logBF_wdg=float(gvalue),
                 coordinate_absolute_difference=abs(float(value - gvalue)),
                 coordinate_parity_passed=abs(float(value - gvalue)) <= PARITY_REQUIRED,
                 noise_relative=True, elapsed_model_seconds=elapsed)
            for meta, value, gvalue in zip(case_meta, values, wdg_values)]


def score_context(psd, psd_long, raw, metadata, banks, features, gaussian, *, joint=True, prepared_metric=None, truths=None):
    chol, weights, metric_meta = metric(psd, psd_long) if prepared_metric is None else prepared_metric
    observed = white(raw_features(raw), chol, weights)
    embed, operator, reduction = gaussian
    # Actual signed Gaussian transform of observations, not assigned B@d.
    wdg_observed = denoising.forward(observed @ embed.T) @ reduction.T
    coordinate_error = float(np.max(abs(wdg_observed - observed)))
    values, records, coverage, point = {}, [], [], {}
    for bank in banks:
        began = time.perf_counter()
        whitened = white(features[bank.name], chol, weights)
        wdg_templates = whitened @ (reduction @ operator).T
        logbf, norms = finite_evidence(whitened, observed)
        g_logbf, _ = finite_evidence(wdg_templates, wdg_observed)
        elapsed = time.perf_counter() - began
        values[bank.name] = logbf
        records.extend(evidence_records(metadata, bank.name, logbf, g_logbf, elapsed))
        if bank.family == 'signal' or bank.version in ('original', 'pca8', 'time_beta1_d8_s0'):
            shift = SIG_SHIFT if bank.family == 'signal' else GLITCH_SHIFT
            index = int(np.flatnonzero(SHIFTS == shift)[0])
            point[bank.name] = whitened.reshape((len(SHIFTS), len(bank.event_ids), -1))[index]
        coverage_row = dict(model=bank.name, prior_std_norm_min=float(np.sqrt(norms).min()),
                             prior_std_norm_median=float(np.median(np.sqrt(norms))), prior_std_norm_p90=float(np.quantile(np.sqrt(norms), .9)),
                             prior_std_norm_max=float(np.sqrt(norms).max()), frame_hrss_ratio_median=float(np.median(np.sqrt(np.sum(bank.units ** 2, axis=1) / FS))))
        if truths is not None:
            for name, truth in truths.items():
                denominator = np.sqrt(norms) * np.linalg.norm(truth)
                cosine = np.divide(abs(whitened @ truth), denominator, out=np.zeros_like(denominator), where=denominator > 0)
                coverage_row[name + '_best_absolute_overlap'] = float(cosine.max())
        coverage.append(coverage_row)
    joint_rows = []
    if joint and 'signal__original' in point:
        for bank in banks:
            if bank.family == 'signal' or bank.version not in ('original', 'pca8', 'time_beta1_d8_s0'):
                continue
            joint_logbf = joint_evidence(point['signal__original'], point[bank.name], observed)
            for meta, val in zip(metadata, joint_logbf):
                joint_rows.append(dict(**meta, signal_model='signal__original', glitch_model=bank.name,
                                       logBF_joint=float(val), signal_arrival_samples=SIG_SHIFT, glitch_arrival_samples=GLITCH_SHIFT,
                                       arrival_prior='Known-arrival point-mass reference; not33x33arrival mixture'))
    noise_audit = [dict(**meta, dd=float(d @ d), rank=len(d), dd_ratio=float((d @ d) / len(d)),
                        wdg_coordinate_max_error=coordinate_error,
                        real_noise_adequacy_validated=False) for meta, d in zip(metadata, observed)]
    return records, joint_rows, noise_audit, coverage, metric_meta


def summarize_acceptance(records):
    synthetic = [r for r in records if r['case'].startswith('gaussian_')]
    by_case = {}
    for row in synthetic: by_case.setdefault(row['case'], {})[row['model']] = row
    signals = sorted({r['model'] for r in synthetic if r['model'].startswith('signal__')})
    glitches = sorted({r['model'] for r in synthetic if not r['model'].startswith('signal__')})
    summaries = []
    for signal in signals:
        for glitch in glitches:
            rows = []
            for case in by_case.values():
                s, g = case[signal], case[glitch]
                value = s['logBF'] - np.logaddexp(np.log(.5), np.log(.5) + g['logBF'])
                rows.append(dict(**{k: s[k] for k in ('case', 'kind', 'role', 'psd_group', 'repeat', 'nominal_snr')}, statistic=float(value)))
            calibration = np.asarray([r['statistic'] for r in rows if r['kind'] == 'noise' and r['role'] == 'calibration'])
            allowed = int(np.floor(.1 * len(calibration)))
            threshold = float(np.sort(calibration)[len(calibration) - allowed - 1])
            calibration_count = int(np.sum(calibration > threshold))
            for kind, snr in [('noise', 0.)] + [(kind, snr) for kind in ('signal', 'glitch', 'overlap') for snr in NOMINAL_SNRS]:
                selected = [r for r in rows if r['role'] == 'confirmation' and r['kind'] == kind and r['nominal_snr'] == snr]
                accepted = sum(r['statistic'] > threshold for r in selected)
                lo, hi = fraction_interval(accepted, len(selected))
                group_rates = {str(group): sum(r['statistic'] > threshold for r in selected if r['psd_group'] == group) /
                               sum(r['psd_group'] == group for r in selected) for group in CONF_GROUPS}
                summaries.append(dict(signal_model=signal, glitch_model=glitch, kind=kind, nominal_snr=snr,
                    threshold=threshold, strict_exceedance=True, calibration_noise_trials=len(calibration),
                    calibration_noise_accepts=calibration_count, calibration_noise_acceptance=calibration_count / len(calibration),
                    confirmation_trials=len(selected), confirmation_accepts=accepted, confirmation_fraction=accepted / len(selected),
                    descriptive_conditional_binomial95_low=lo, descriptive_conditional_binomial95_high=hi,
                    confirmation_psd_group_rates=json.dumps(group_rates, sort_keys=True),
                    scope='Fixed8PSD/knownGaussian conditions; repeated paired noise, one clean signal/glitch morphology; not FAR or population sensitivity'))
    return summaries


def paired_differences(records):
    """Descriptive paired changes; repeated cases are not independent fits."""
    originals = {(r['case'], r['model'].split('__')[0]): r for r in records if r['model'].endswith('__original')}
    groups = {}
    for row in records:
        if row['model'].endswith('__original'): continue
        baseline = originals[(row['case'], row['model'].split('__')[0])]
        key = row['model'], row['kind'], row['role'], row['nominal_snr']
        groups.setdefault(key, []).append(row['logBF'] - baseline['logBF'])
    return [dict(model=key[0], kind=key[1], role=key[2], nominal_snr=key[3], paired_cases=len(delta),
                 delta_logBF_median=float(np.median(delta)), delta_logBF_p10=float(np.quantile(delta, .1)),
                 delta_logBF_p90=float(np.quantile(delta, .9)), absolute_delta_logBF_p90=float(np.quantile(abs(np.asarray(delta)), .9)),
                 delta_logBF_min=float(min(delta)), delta_logBF_max=float(max(delta)),
                 scope='Descriptive paired finite-bank difference from same-family original; shared noise/PSD and one truth morphology')
            for key, delta in sorted(groups.items())]


def main():
    began = time.perf_counter()
    gm, data, noise, banks, truth_s, truth_g, inputs, selected = load_inputs()
    DEST.mkdir(parents=True, exist_ok=True)
    plan = dict(scoring_source_sha256=sha(__file__), scoring_document_sha256=sha(HERE / 'SCORING.md'), input_sha256=inputs,
                sigma_H=SIGMA_H, amplitude_units='strain sqrt(s)', signal_training_indices=selected.tolist(),
                signal_truth='First frozen checkpoint-validation CCSN waveform', glitch_truth='450Hz Gaussian envelope width8ms phasepi/3',
                shift_samples=SHIFTS.tolist(), template_index_counts={b.name: len(b.event_ids) for b in banks},
                original_norm_sha256={b.name: digest(b.original_norm) for b in banks},
                compression_target='Amplitude-factored original unit-hRSS shapes; predictions used directly without another normalization',
                calibration_psd_groups=list(CAL_GROUPS), confirmation_psd_groups=list(CONF_GROUPS),
                gaussian_noise_draws_per_psd=N_NOISE_PER_PSD, nominal_component_snrs=list(NOMINAL_SNRS),
                likelihood_band_hz=[300, 800], synthetic_known_arrivals=[SIG_SHIFT, GLITCH_SHIFT],
                raw_noise_model='Stationary periodic native 4 s process, cropped to central 0.5 s before mean/Tukey/FFT',
                crop_covariance='Toeplitz(irfft(fs*PSD_long/2,n16384)[:2048]); A Ctime A.T',
                gaussian_power_mean_gate='Expected rank502 within5*sqrt(2*rank/256)',
                injected_truth_amplitude_sigma_required_max=TRUTH_AMPLITUDE_SIGMA_GATE,
                actual_noise_power_diagnostic='Per-crop chi-square502 central99.8% interval; no real-noise calibration claim',
                real_training_scope='Original glitch target banks only; reused training observations',
                real_validation_scope='All original and selected compressed versions,25 observed-peak-conditioned crops',
                empirical_bank_prior=True, continuous_vae_latent_prior=False, real_noise_adequacy_validated=False)
    plan_path = DEST / 'plan.json'
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError('Frozen evidence screen changed; preserve previous attempt')
    write(plan_path, plan)
    controls = quadrature_controls()
    kernel_rng = np.random.default_rng(stable_seed('observation_operator_control'))
    kernel_probes = kernel_rng.normal(size=(4, N))
    fft_operator_error = float(np.max(abs(raw_features(kernel_probes) - kernel_probes @ observation_matrix().T)))
    if fft_operator_error > 1e-12: raise ValueError('Original mean/Tukey Fourier operator replay failed')
    controls['observation_operator_max_error'] = fft_operator_error
    first_metric = metric(noise['psd_short'][0], noise['psd_long'][0], dense_control=True)
    controls['native_crop_covariance_dense_control'] = first_metric[2]
    embed, operator, reduction, gaussian_audit = gaussian_supported_map()
    controls['gaussian_supported_map'] = gaussian_audit
    write(DEST / 'controls.json', controls)
    features = {bank.name: template_features(bank) for bank in banks}
    gaussian = (embed, operator, reduction)
    records, joint_records, noise_audits, coverage, setup, noise_metrics, wide_audit, failures = [], [], [], [], [], {}, [], []
    for group, (psd, psd_long) in enumerate(zip(noise['psd_short'], noise['psd_long'])):
        current_metric = first_metric if group == 0 else metric(psd, psd_long)
        noise_metrics[group] = current_metric
        chol, weights, _ = current_metric
        periodic = gm._window_covariance(psd, tukey(N, .2), BINS)
        current_metric[2]['short_periodic_covariance_relative_difference'] = float(np.linalg.norm(periodic - chol @ chol.T) / np.linalg.norm(chol @ chol.T))
        raw, metadata, signal_truth, glitch_truth = synthetic_cases(group, psd_long, chol, weights, truth_s, truth_g)
        result = score_context(psd, psd_long, raw, metadata, banks, features, gaussian, joint=True, prepared_metric=current_metric,
                               truths={'signal_truth': signal_truth, 'analytic_glitch_truth': glitch_truth})
        rr, jj, nn, cc, ss = result
        records.extend(rr); joint_records.extend(jj); noise_audits.extend(nn)
        coverage.extend([dict(psd_group=group, **c) for c in cc]); setup.append(dict(context=f'gaussian_psd{group}', **ss))
        write(DEST / f'gaussian_group{group}.json', dict(status='complete', cases=len(metadata), models=len(banks),
              coordinate_max_error=max(r['coordinate_absolute_difference'] for r in rr), all_parity_passed=all(r['coordinate_parity_passed'] for r in rr)))
        print('GAUSSIAN_GROUP', group, 'cases', len(metadata), 'models', len(banks), 'seconds', round(time.perf_counter() - began, 2), flush=True)
    for i, (raw, psd, psd_long, event, role, detector) in enumerate(zip(data['raw_frame'], data['psd_short'], data['psd_long'], data['event_ids'], data['roles'], data['detectors'])):
        chosen = banks if role == 'validation' else [b for b in banks if b.family == 'signal' or b.version == 'original']
        meta = [dict(case='observed_' + str(event), kind='observed_blip', role=str(role), psd_group=-1, repeat=-1,
                     nominal_snr=-1., signal_amplitude_sigma=0., glitch_amplitude_sigma=0., injected_total_snr=-1., fixed_crop=False)]
        try:
            rr, jj, nn, cc, ss = score_context(psd, psd_long, raw[None, :], meta, chosen, features, gaussian, joint=False)
        except np.linalg.LinAlgError as failure:
            failures.append(dict(context='observed_' + str(event), role=str(role), status='covariance_factorization_failed', failure=str(failure),
                                 selected_models=[b.name for b in chosen], results_omitted_for_numerical_failure=True))
            print('OBSERVED_COVARIANCE_FAILED', event, str(failure), flush=True)
            continue
        records.extend(rr); noise_audits.extend(nn); setup.append(dict(context='observed_' + str(event), **ss))
        if i % 20 == 0: print('OBSERVED', i + 1, '/122', 'seconds', round(time.perf_counter() - began, 2), flush=True)
    for group, (raw, psd, psd_long, event) in enumerate(zip(noise['raw_frame'], noise['psd_short'], noise['psd_long'], noise['ids'])):
        meta = [dict(case='real_noise_' + str(event), kind='real_noise', role='original_calibration_development', psd_group=group,
                     repeat=-1, nominal_snr=-1., signal_amplitude_sigma=0., glitch_amplitude_sigma=0., injected_total_snr=-1., fixed_crop=True)]
        rr, jj, nn, cc, ss = score_context(psd, psd_long, raw[None, :], meta, banks, features, gaussian, joint=False, prepared_metric=noise_metrics[group])
        records.extend(rr); noise_audits.extend(nn); setup.append(dict(context='real_noise_' + str(event), **ss))
        wide_bins = np.arange(15, 513)
        try:
            wide_chol, wide_weights, wide_meta = metric(psd, psd_long, wide_bins)
            wide_observed = white(raw_features(raw[None, :], wide_bins), wide_chol, wide_weights)[0]
            dd = float(wide_observed @ wide_observed)
            wide_audit.append(dict(psd_group=group, event_id=str(event), band_hz=[30, 1024], supported_rank=len(wide_observed), dd=dd,
                                   dd_ratio=dd / len(wide_observed), covariance=wide_meta, status='computed', real_noise_adequacy_validated=False))
        except np.linalg.LinAlgError as failure:
            wide_audit.append(dict(psd_group=group, event_id=str(event), band_hz=[30, 1024], status='covariance_factorization_failed',
                                   failure=str(failure), real_noise_adequacy_validated=False))
    acceptance = summarize_acceptance(records)
    csv_write(DEST / 'scores.csv', records); csv_write(DEST / 'joint_reference.csv', joint_records)
    csv_write(DEST / 'noise_audit.csv', noise_audits); csv_write(DEST / 'prior_predictive.csv', coverage)
    csv_write(DEST / 'acceptance.csv', acceptance)
    csv_write(DEST / 'paired_differences.csv', paired_differences(records))
    write(DEST / 'failures.json', failures)
    gaussian_noise = [r for r in noise_audits if r['kind'] == 'noise']
    real_noise = [r for r in noise_audits if r['kind'] == 'real_noise']
    gaussian_mean = float(np.mean([r['dd'] for r in gaussian_noise]))
    gaussian_mean_gate = bool(abs(gaussian_mean - len(weights)) <= 5 * np.sqrt(2 * len(weights) / len(gaussian_noise)))
    truth_amplitude_max = max(max(abs(r['signal_amplitude_sigma']), abs(r['glitch_amplitude_sigma'])) for r in records if r['case'].startswith('gaussian_'))
    truth_prior_gate = truth_amplitude_max <= TRUTH_AMPLITUDE_SIGMA_GATE
    power_lo, power_hi = map(float, chi2.ppf([.001, .999], len(weights)))
    real_power_rows = [dict(case=r['case'], dd=r['dd'], dd_ratio=r['dd_ratio'],
                           central_99p8_chi_square_interval=[power_lo, power_hi],
                           within_conditional_gaussian_interval=power_lo <= r['dd'] <= power_hi) for r in real_noise]
    parity = all(r['coordinate_parity_passed'] for r in records)
    summary = dict(status='Finite-bank screen complete; search/real-noise validity remains unvalidated',
        cases=len({r['case'] for r in records}), evidence_rows=len(records), joint_rows=len(joint_records),
        intended_case_count=8 * 320 + 122 + 8, failed_context_count=len(failures),
        exact_gaussian_noise_draws=len(gaussian_noise), exact_gaussian_dd_mean=gaussian_mean,
        exact_gaussian_dd_expected=len(weights), exact_gaussian_mean_power_gate_passed=gaussian_mean_gate,
        injected_truth_amplitude_sigma_max=truth_amplitude_max, injected_truth_prior_width_gate_passed=truth_prior_gate,
        all_coordinate_parity_passed=parity, maximum_coordinate_logBF_difference=max(r['coordinate_absolute_difference'] for r in records),
        float64_aspiration_reached=all(r['coordinate_absolute_difference'] <= PARITY_ASPIRATION for r in records),
        real_noise_dd_ratio_min=min(r['dd_ratio'] for r in real_noise), real_noise_dd_ratio_max=max(r['dd_ratio'] for r in real_noise),
        actual_noise_power_diagnostics=real_power_rows, wide_band_actual_noise_power_diagnostics=wide_audit,
        real_noise_adequacy_validated=False, real_peak_conditioning_modelled=False, search_performance_validated=False,
        prior_coverage='Reported prior-predictive norms and truth amplitude/sigma; empirical bank need not cover every morphology',
        runtime_seconds=time.perf_counter() - began, setup=setup,
        scope='Proper finite-bank Gaussian conditional model; exact simulated controls and historically exposed/observed-peak-conditioned original data are distinct')
    write(DEST / 'summary.json', summary)
    write(DEST / 'completion.json', dict(status='complete', plan_sha256=sha(plan_path), source_sha256=sha(__file__),
        outputs={p.name: sha(p) for p in DEST.iterdir() if p.name not in ('completion.json',) and p.suffix in ('.json', '.csv')},
        numerical_passed=parity and gaussian_mean_gate and truth_prior_gate and controls['passed'] and not failures, search_performance_validated=False))
    print(json.dumps(summary, indent=2, default=json_scalar))


if __name__ == '__main__':
    main()
