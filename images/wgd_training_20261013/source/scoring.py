"""Fixed-amplitude synthetic scoring cost/parity, separate from evidence.

All draws and observations are predetermined and common across methods. No
FFT, PSD fit, source renormalization, amplitude fit or latent integration is
performed per draw. Dense deployments fold their final affine output into
the native source range; local deployments retain an explicitly counted
optional source-map cache. Large geometry/measurement caches are never free.
Only training inputs are opened by this module; no heldout arrays are read.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from geometry import TrainingGeometry, array_sha
import models


N_DRAWS = 65536
CHUNK = 256
WARM_REPEATS = 3
FLOAT32_SCORE_GATE = .01
FLOAT64_SCORE_GATE = 1e-8
SEED_NAMESPACE = 'wgd_training_20261013_scoring_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def seed(label):
    text = f'{SEED_NAMESPACE}/{label}'.encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4], 'little')


def common_draws(dimension, count=N_DRAWS):
    """Identical float32 latent points for every method of this dimension."""
    return np.random.default_rng(seed(f'latent_dimension_{dimension}')).standard_normal(
        (count, dimension)).astype(np.float32)


def _json_scalar(value):
    return float(np.asarray(value))


@dataclass
class Context:
    name: str
    operator: np.ndarray  # measurement x source, includes physical sigma
    data: np.ndarray      # exact-supported whitened synthetic observation
    metadata: dict


def make_contexts(geometry, truth_source, secondary_psd):
    """Four prescribed physical measurement maps, sharing one noise realization.

    The white coordinates have identity noise covariance by construction of
    the complete PSD/mean/taper supported map. This synthetic observation is
    not archived detector strain and does not validate real-noise adequacy.
    """
    truth = np.asarray(truth_source, dtype=np.float64)
    if truth.shape != (geometry.source_rank,) or not np.all(np.isfinite(truth)):
        raise ValueError('Expected one finite fixed training-source truth vector')
    noise = np.random.default_rng(seed('supported_synthetic_noise')).standard_normal(502)
    contexts = []
    specs = [('reference_delay0', None, 0.),
             ('reference_delay0p003173', None, .003173),
             ('reference_delay0p02', None, .02),
             ('secondary_delay0', np.asarray(secondary_psd), 0.)]
    for name, psd, delay in specs:
        began = time.perf_counter()
        operator = np.asarray(geometry.measurement_operator(psd, delay), dtype=np.float64)
        data = operator @ truth + noise
        if operator.shape != (502, geometry.source_rank):
            raise ValueError('Measurement map differs from the declared 502-source support')
        contexts.append(Context(name, operator, data, dict(
            delay_seconds=delay, psd_role='reference' if psd is None else 'secondary',
            physical_source_sigma=geometry.metadata['physical_source_sigma'],
            setup_seconds=time.perf_counter() - began,
            optional_measurement_operator_float64_bytes=int(operator.nbytes),
            optional_measurement_operator_float32_bytes=int(operator.size * 4),
            observed_data_float64_bytes=int(data.nbytes),
            operator_sha256=array_sha(operator), data_sha256=array_sha(data),
            full_psd_sha256=array_sha(geometry.reference_psd if psd is None else psd),
            noise_seed=seed('supported_synthetic_noise'), noise_sha256=array_sha(noise),
            truth_source_sha256=array_sha(truth), truth_training_row=0,
            truth_reference_snr=float(np.linalg.norm(operator @ truth)),
            scope='Synthetic exact-supported Gaussian observation; scoring cost/parity only',
        )))
    return contexts


def _relative_scores(source, operator, data):
    measurement = source @ operator.T
    return measurement @ data - .5 * jnp.sum(measurement * measurement, axis=-1)


def affine_cache(weight_source, bias_source, context):
    """Last hidden/latent quadratic; build in float64, deploy float32."""
    began = time.perf_counter()
    weight = np.asarray(weight_source, dtype=np.float64)
    bias = np.asarray(bias_source, dtype=np.float64)
    columns = weight @ context.operator.T
    offset = bias @ context.operator.T
    b = columns @ (context.data - offset)
    gram = columns @ columns.T
    constant = float(offset @ context.data - .5 * (offset @ offset))
    cache = dict(b_h=b.astype(np.float32), G_h=gram.astype(np.float32),
                 constant=np.asarray(constant, dtype=np.float32))
    return cache, dict(setup_seconds=time.perf_counter() - began,
                       optional_score_cache_float32_bytes=sum(v.nbytes for v in cache.values()),
                       cached_coordinate_dimension=len(b),
                       quadratic_gram_sha256=array_sha(cache['G_h']),
                       original_source_weight_shape=list(weight.shape))


def quadratic_score(activations, cache):
    return (cache['constant'] + activations @ cache['b_h']
            - .5 * jnp.sum((activations @ cache['G_h']) * activations, axis=-1))


def _timed_kernel(kernel, draws):
    """Compile one bounded scan, then time three complete warm passes."""
    chunks = jnp.asarray(draws.reshape((-1, CHUNK, draws.shape[-1])))
    fn = jax.jit(lambda z: jax.lax.map(kernel, z).reshape((-1,)))
    started = time.perf_counter()
    scores = fn(chunks)
    jax.block_until_ready(scores)
    first = time.perf_counter() - started
    times = []
    for _ in range(WARM_REPEATS):
        started = time.perf_counter()
        scores = fn(chunks)
        jax.block_until_ready(scores)
        times.append(time.perf_counter() - started)
    values = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError('Nonfinite synthetic score retained as a benchmark failure')
    median = float(np.median(times))
    return values, dict(
        compile_plus_first_complete_pass_seconds=first,
        warm_complete_pass_seconds=times, median_warm_complete_pass_seconds=median,
        median_warm_microseconds_per_draw=median * 1e6 / len(draws),
        draws_per_second=len(draws) / median, draws=len(draws), chunk=CHUNK,
        warm_repeats=WARM_REPEATS, score_min=float(values.min()), score_max=float(values.max()),
    )


def _float64_affine_control(activations, weight_source, bias_source, context):
    """Independent direct measurement and source-Gram algebra in float64."""
    x = np.asarray(activations, dtype=np.float64)
    w = np.asarray(weight_source, dtype=np.float64)
    b = np.asarray(bias_source, dtype=np.float64)
    physical = x @ w + b
    h = physical @ context.operator.T
    direct = h @ context.data - .5 * np.einsum('bi,bi->b', h, h)
    source_linear = context.operator.T @ context.data
    source_gram = context.operator.T @ context.operator
    hidden_linear = w @ (source_linear - source_gram @ b)
    hidden_gram = w @ source_gram @ w.T
    constant = b @ source_linear - .5 * (b @ source_gram @ b)
    cached = constant + x @ hidden_linear - .5 * np.einsum('bi,ij,bj->b', x, hidden_gram, x)
    error = float(np.max(abs(direct - cached)))
    return dict(max_absolute_score_difference=error, gate=FLOAT64_SCORE_GATE,
                passed=error <= FLOAT64_SCORE_GATE, independent_source_gram_kernel=True,
                tested_draws=len(x), dtype='float64',
                scope='Arithmetic parity conditional on fixed learned activations/physical decoder tensors')


def _float64_source_control(source, context):
    source = np.asarray(source, dtype=np.float64)
    h = source @ context.operator.T
    direct = h @ context.data - .5 * np.sum(h * h, axis=-1)
    linear = context.operator.T @ context.data
    gram = context.operator.T @ context.operator
    cached = source @ linear - .5 * np.einsum('bi,ij,bj->b', source, gram, source)
    error = float(np.max(abs(direct - cached)))
    return dict(max_absolute_score_difference=error, gate=FLOAT64_SCORE_GATE,
                passed=error <= FLOAT64_SCORE_GATE, independent_source_gram_kernel=True,
                tested_draws=len(source), dtype='float64',
                scope='Arithmetic parity conditional on fixed projected float32 source vectors')


def _dirs(dirs):
    return dict(dirs) if isinstance(dirs, dict) else dict(output_dir=Path(dirs))


def _training_inputs(dirs, domain=None):
    """Load named training keys only, never validation/development values."""
    needed = ['train_source', 'mean_source', 'scale', 'secondary_psd']
    if domain is not None:
        needed.append('train_' + domain)
    if all(key in dirs for key in needed):
        return {key: dirs[key] for key in needed}
    path = Path(dirs.get('prepared_path', Path(dirs['output_dir']) / 'features.npz'))
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in needed}


def _configuration(geometry, fit, kind):
    return dict(
        kind=kind, domain=fit.get('domain', 'compact'),
        architecture=fit.get('architecture', 'affine_pca'),
        dimension=int(fit['dimension']), source_rank=geometry.source_rank,
        physical_source_sigma=geometry.metadata['physical_source_sigma'],
        mean_scale_folded_into_dense_output=kind == 'folded_dense',
        source_geometry=geometry.metadata,
        source_grid=geometry.source_time.tolist(),
        optional_cache_policy='Analytic geometry regeneration or explicitly counted local matrices; no free inverse map',
        source_basis_cache_float64_bytes=int(geometry.source_basis.nbytes),
        source_basis_cache_float32_bytes=int(geometry.source_basis.size * 4),
        code_sha256=sha(__file__), models_code_sha256=sha(models.__file__),
        score_definition='h.T*d-0.5*h.T*h in exact-supported white coordinates at fixed physical sigma; noise-relative Gaussian score only',
        scientific_scope='No evidence integral, prior validity, amplitude marginalization or detection-performance claim',
    )


def _bank_summary(predicted_source, true_source, context):
    """Lossy reconstruction score differences, not a numerical-parity gate."""
    predicted = np.asarray(predicted_source, dtype=np.float64)
    truth = np.asarray(true_source, dtype=np.float64)
    ph = predicted @ context.operator.T
    th = truth @ context.operator.T
    predicted_score = ph @ context.data - .5 * np.sum(ph * ph, axis=1)
    true_score = th @ context.data - .5 * np.sum(th * th, axis=1)
    delta = predicted_score - true_score
    return dict(
        templates=len(truth), score_difference_definition='compressed minus original training template',
        median_signed_score_difference=float(np.median(delta)),
        median_absolute_score_difference=float(np.median(abs(delta))),
        p90_absolute_score_difference=float(np.quantile(abs(delta), .9)),
        p99_absolute_score_difference=float(np.quantile(abs(delta), .99)),
        max_absolute_score_difference=float(np.max(abs(delta))),
        original_score_min=float(true_score.min()), original_score_max=float(true_score.max()),
        scope='Descriptive score changes for the1065 correlated training templates and one synthetic observation; no search calibration',
    )


def _identity(method, fit, geometry, dirs, train, dimension):
    root = Path(dirs['output_dir'])
    input_paths = [root / name for name in ('prepare.json', 'features.npz', 'geometry.npz', 'models_frozen.json')]
    return dict(method=method, dimension=dimension,
                scoring_sha256=sha(__file__), models_sha256=sha(models.__file__),
                geometry_sha256=sha(Path(__file__).with_name('geometry.py')),
                train_source_sha256=array_sha(np.asarray(train['train_source'])),
                source_mean_sha256=array_sha(np.asarray(train['mean_source'])),
                scale=float(train['scale']),
                input_sha256={p.name: sha(p) for p in input_paths if p.exists()},
                fitted_params_sha256=fit.get('params_sha256'),
                draw_count=int(dirs.get('draw_count', N_DRAWS)),
                seed_namespace=SEED_NAMESPACE)


def score_model(method, fit, params, source_mean, scale, geometry, dirs):
    """Benchmark one selected checkpoint; root owns fit/freeze/heldout policy.

    ``dirs`` is a dictionary with output_dir; optional prepared_path,
    train_source, train_DOMAIN, secondary_psd and contexts avoid repeated I/O.
    Returns a scalar JSON-compatible record and writes deployment/scoring
    artifacts under output_dir/scoring/METHOD. All source arrays stay local.
    """
    dirs = _dirs(dirs)
    domain = fit['domain']
    dimension = int(fit['dimension'])
    train = _training_inputs(dirs, domain)
    if not np.array_equal(np.asarray(source_mean), np.asarray(train['mean_source'])) or float(scale) != float(train['scale']):
        raise ValueError('Scoring mean/scale differs from frozen training preparation')
    count = int(dirs.get('draw_count', N_DRAWS))
    if count % CHUNK or count < CHUNK:
        raise ValueError('Draw count must be a positive multiple of256')
    folder = Path(dirs['output_dir']) / 'scoring' / method
    folder.mkdir(parents=True, exist_ok=True)
    contexts = dirs.get('contexts')
    if contexts is None:
        contexts = make_contexts(geometry, train['train_source'][0], train['secondary_psd'])
    identity = _identity(method, fit, geometry, dirs, train, dimension)
    identity['parameter_tree_sha256'] = models.tree_hash(params)
    identity['actual_context_sha256'] = {c.name: dict(operator=array_sha(c.operator), data=array_sha(c.data)) for c in contexts}
    result_path = folder / 'result.json'
    if result_path.exists():
        old = json.loads(result_path.read_text())
        if old.get('identity') != identity:
            raise ValueError('Completed scoring artifact belongs to changed inputs/source')
        for name, value in old.get('artifact_sha256', {}).items():
            if sha(folder / name) != value:
                raise ValueError('Existing scoring/deployment artifact changed')
        return old
    began = time.perf_counter()
    reduction = np.asarray(geometry.to_source_matrix(domain), dtype=np.float32)
    mean = np.asarray(source_mean, dtype=np.float32)
    scalar = np.asarray(scale, dtype=np.float32)
    local = isinstance(params['decoder'], dict)
    if local:
        deployment = {'decoder': params['decoder']}
        kind = 'raw_local_with_optional_source_map'
        def generate(z):
            return models.decode(deployment, z) @ jnp.asarray(reduction) * jnp.asarray(scalar) + jnp.asarray(mean)
        np.savez(folder / 'optional_source_map.npz', reduction=reduction)
        optional_source_map_bytes = int(reduction.nbytes)
    else:
        decoder = params['decoder']
        # Float64 setup then quantize actual deployed affine tensors to float32.
        w = (float(scale) * np.asarray(decoder[-1]['w'], dtype=np.float64)
             @ np.asarray(geometry.to_source_matrix(domain), dtype=np.float64)).astype(np.float32)
        b = (float(scale) * np.asarray(decoder[-1]['b'], dtype=np.float64)
             @ np.asarray(geometry.to_source_matrix(domain), dtype=np.float64)
             + np.asarray(source_mean, dtype=np.float64)).astype(np.float32)
        deployment = {'decoder': [decoder[0], decoder[1], dict(w=jnp.asarray(w), b=jnp.asarray(b))]}
        kind = 'folded_dense'
        generate = lambda z: models.decode(deployment, z)
        optional_source_map_bytes = 0
    arrays = models.flat_params(deployment, decoder_only=True)
    arrays.update(source_mean=mean, feature_scale=scalar)
    np.savez(folder / 'decoder.npz', **arrays)
    config = _configuration(geometry, fit, kind)
    write(folder / 'configuration.json', config)
    setup_seconds = time.perf_counter() - began
    draws = common_draws(dimension, count)
    # Training encodings are bank coefficients, never a declared inference prior.
    started = time.perf_counter()
    bank_z, _ = jax.jit(models.encode)(params, jnp.asarray(train['train_' + domain], dtype=jnp.float32))
    jax.block_until_ready(bank_z)
    encoding_seconds = time.perf_counter() - started
    bank_z = np.asarray(bank_z, dtype=np.float32)
    bank_source = np.asarray(generate(jnp.asarray(bank_z)), dtype=np.float32)
    np.savez(folder / 'training_latents.npz', latent=bank_z)
    report = dict(method=method, status='complete', kind=kind, identity=identity,
                  domain=domain, architecture=fit['architecture'], dimension=dimension,
                  beta=int(fit['beta']), seed=int(fit['seed']),
                  checkpoint_selected_update=fit.get('selected_update'),
                  deployment_setup_seconds=setup_seconds,
                  training_encoding_compile_plus_pass_seconds=encoding_seconds,
                  decoder_float32_payload_bytes=sum(v.nbytes for v in models.flat_params(deployment, True).values()),
                  stored_source_mean_scale_float32_bytes=int(mean.nbytes + scalar.nbytes),
                  training_bank_latent_float32_bytes=int(bank_z.nbytes),
                  actual_decoder_archive_bytes=(folder / 'decoder.npz').stat().st_size,
                  actual_latent_archive_bytes=(folder / 'training_latents.npz').stat().st_size,
                  mandatory_configuration_file_bytes=(folder / 'configuration.json').stat().st_size,
                  optional_local_source_map_float32_bytes=optional_source_map_bytes,
                  optional_local_source_map_archive_bytes=(folder / 'optional_source_map.npz').stat().st_size if local else 0,
                  raw_training_parameter_report=models.parameter_report(params),
                  latent_draw_seed=seed(f'latent_dimension_{dimension}'),
                  latent_draw_sha256=array_sha(draws), draw_count=count, contexts=[],
                  amplitude_fitted=False, source_renormalized_per_draw=False,
                  evidence_or_search_performance_validated=False,
                  scope='Synthetic fixed-amplitude conditional Gaussian scoring benchmark; development training bank only')
    for context in contexts:
        op = jnp.asarray(context.operator, dtype=jnp.float32)
        data = jnp.asarray(context.data, dtype=jnp.float32)
        direct_kernel = lambda z: _relative_scores(generate(z), op, data)
        if local:
            started = time.perf_counter()
            linear = (context.operator.T @ context.data).astype(np.float32)
            gram = (context.operator.T @ context.operator).astype(np.float32)
            cache = dict(b_source=linear, G_source=gram)
            cache_meta = dict(setup_seconds=time.perf_counter() - started,
                              optional_score_cache_float32_bytes=int(linear.nbytes + gram.nbytes),
                              cached_coordinate_dimension=geometry.source_rank)
            def optimized_kernel(z):
                source = generate(z)
                return source @ jnp.asarray(linear) - .5 * jnp.sum((source @ jnp.asarray(gram)) * source, axis=-1)
            control = _float64_source_control(np.asarray(generate(jnp.asarray(draws[:512]))), context)
        else:
            cache, cache_meta = affine_cache(w, b, context)
            device_cache = jax.tree.map(jnp.asarray, cache)
            optimized_kernel = lambda z: quadratic_score(models.decoder_activations(deployment, z), device_cache)
            control = _float64_affine_control(np.asarray(models.decoder_activations(deployment, draws[:512])), w, b, context)
        np.savez(folder / f'cache_{context.name}.npz', **cache)
        direct, direct_time = _timed_kernel(direct_kernel, draws)
        optimized, optimized_time = _timed_kernel(optimized_kernel, draws)
        error = float(np.max(abs(direct - optimized)))
        report['contexts'].append(dict(
            name=context.name, measurement=context.metadata, optional_cache=cache_meta,
            optional_score_cache_archive_bytes=(folder / f'cache_{context.name}.npz').stat().st_size,
            direct=direct_time, optimized=optimized_time,
            direct_over_optimized_warm_speed_ratio=direct_time['median_warm_complete_pass_seconds'] / optimized_time['median_warm_complete_pass_seconds'],
            float32_score_max_absolute_difference=error, float32_score_gate=FLOAT32_SCORE_GATE,
            float32_score_parity_passed=error <= FLOAT32_SCORE_GATE,
            float64_independent_control=control,
            static_training_bank=_bank_summary(bank_source, train['train_source'], context),
        ))
    report['numerical_parity_passed'] = all(c['float32_score_parity_passed'] and c['float64_independent_control']['passed'] for c in report['contexts'])
    if not report['numerical_parity_passed']:
        report['status'] = 'complete_with_parity_failure'
    report['artifact_sha256'] = {p.name: sha(p) for p in folder.iterdir() if p.suffix in ('.npz', '.json') and p.name != 'result.json'}
    write(result_path, report)
    return report


def score_pca(method, pca, geometry, dirs):
    """Affine PCA scoring with empirical training Gaussian scales, not evidence."""
    dirs = _dirs(dirs)
    train = _training_inputs(dirs)
    dimension = int(np.asarray(pca['basis_source']).shape[1])
    count = int(dirs.get('draw_count', N_DRAWS))
    if count % CHUNK or count < CHUNK:
        raise ValueError('Draw count must be a positive multiple of256')
    folder = Path(dirs['output_dir']) / 'scoring' / method
    folder.mkdir(parents=True, exist_ok=True)
    fit = dict(dimension=dimension, domain='compact', architecture='affine_pca')
    identity = _identity(method, fit, geometry, dirs, train, dimension)
    contexts = dirs.get('contexts')
    if contexts is None:
        contexts = make_contexts(geometry, train['train_source'][0], train['secondary_psd'])
    identity['actual_context_sha256'] = {c.name: dict(operator=array_sha(c.operator), data=array_sha(c.data)) for c in contexts}
    identity['pca_arrays_sha256'] = {k: array_sha(np.asarray(pca[k])) for k in ('mean_source', 'basis_source', 'training_scores', 'gaussian_prior_basis', 'singular_values')}
    result_path = folder / 'result.json'
    if result_path.exists():
        old = json.loads(result_path.read_text())
        if old.get('identity') != identity:
            raise ValueError('Completed PCA scoring inputs changed')
        for name, value in old.get('artifact_sha256', {}).items():
            if sha(folder / name) != value:
                raise ValueError('Existing PCA scoring artifact changed')
        return old
    began = time.perf_counter()
    mean = np.asarray(pca['mean_source'], dtype=np.float32)
    basis = np.asarray(pca['basis_source'], dtype=np.float32)
    coordinate_scale = (np.asarray(pca['singular_values']) / np.sqrt(len(train['train_source']) - 1)).astype(np.float32)
    gaussian_weight = (basis * coordinate_scale[None, :]).T.astype(np.float32)
    gaussian_basis_replay = float(np.max(abs(np.asarray(pca['gaussian_prior_basis'], dtype=np.float64) - np.asarray(basis * coordinate_scale[None, :], dtype=np.float64))))
    bank_z = np.asarray(pca['training_scores'], dtype=np.float32)
    np.savez(folder / 'decoder.npz', mean_source=mean, basis_source=basis, gaussian_coordinate_scale=coordinate_scale)
    np.savez(folder / 'training_latents.npz', latent=bank_z)
    write(folder / 'configuration.json', _configuration(geometry, fit, 'affine_pca'))
    generate = lambda z: jnp.asarray(z) @ jnp.asarray(gaussian_weight) + jnp.asarray(mean)
    bank_source = bank_z @ basis.T + mean
    draws = common_draws(dimension, count)
    report = dict(method=method, status='complete', kind='affine_pca', identity=identity,
                  dimension=dimension, metric=method.removeprefix('pca_').removesuffix(str(dimension)),
                  deployment_setup_seconds=time.perf_counter() - began,
                  basis_mean_scale_float32_payload_bytes=int(mean.nbytes + basis.nbytes + coordinate_scale.nbytes),
                  training_bank_latent_float32_bytes=int(bank_z.nbytes),
                  actual_decoder_archive_bytes=(folder / 'decoder.npz').stat().st_size,
                  actual_latent_archive_bytes=(folder / 'training_latents.npz').stat().st_size,
                  mandatory_configuration_file_bytes=(folder / 'configuration.json').stat().st_size,
                  gaussian_prior_basis_quantization_max_absolute=gaussian_basis_replay,
                  gaussian_coordinate_scale_definition='Training singular value/sqrt(ntrain-1); benchmark common Normal coordinates, no prior-validity claim',
                  latent_draw_seed=seed(f'latent_dimension_{dimension}'), latent_draw_sha256=array_sha(draws),
                  draw_count=count, contexts=[], evidence_or_search_performance_validated=False,
                  scope='Synthetic fixed-amplitude conditional Gaussian affine scoring benchmark; training PCA only')
    for context in contexts:
        op = jnp.asarray(context.operator, dtype=jnp.float32)
        data = jnp.asarray(context.data, dtype=jnp.float32)
        cache, cache_meta = affine_cache(gaussian_weight, mean, context)
        np.savez(folder / f'cache_{context.name}.npz', **cache)
        device_cache = jax.tree.map(jnp.asarray, cache)
        direct, direct_time = _timed_kernel(lambda z: _relative_scores(generate(z), op, data), draws)
        optimized, optimized_time = _timed_kernel(lambda z: quadratic_score(z, device_cache), draws)
        error = float(np.max(abs(direct - optimized)))
        control = _float64_affine_control(draws[:512], gaussian_weight, mean, context)
        report['contexts'].append(dict(
            name=context.name, measurement=context.metadata, optional_cache=cache_meta,
            optional_score_cache_archive_bytes=(folder / f'cache_{context.name}.npz').stat().st_size,
            direct=direct_time, optimized=optimized_time,
            direct_over_optimized_warm_speed_ratio=direct_time['median_warm_complete_pass_seconds'] / optimized_time['median_warm_complete_pass_seconds'],
            float32_score_max_absolute_difference=error, float32_score_gate=FLOAT32_SCORE_GATE,
            float32_score_parity_passed=error <= FLOAT32_SCORE_GATE,
            float64_independent_control=control,
            static_training_bank=_bank_summary(bank_source, train['train_source'], context),
        ))
    report['numerical_parity_passed'] = all(c['float32_score_parity_passed'] and c['float64_independent_control']['passed'] for c in report['contexts'])
    if not report['numerical_parity_passed']:
        report['status'] = 'complete_with_parity_failure'
    report['artifact_sha256'] = {p.name: sha(p) for p in folder.iterdir() if p.suffix in ('.npz', '.json') and p.name != 'result.json'}
    write(result_path, report)
    return report


def kernel_controls():
    """Small synthetic arithmetic controls; no training/archive/benchmark I/O."""
    rng = np.random.default_rng(seed('independent_kernel_controls'))
    operator = rng.standard_normal((502, 405)) / np.sqrt(405)
    data = rng.standard_normal(502)
    context = Context('independent_synthetic', operator, data, {})
    rows = []
    for dimension in (4, 8, 16, 32, 64, 405):
        weight = (rng.standard_normal((dimension, 405)) / np.sqrt(dimension)).astype(np.float32)
        bias = (rng.standard_normal(405) / 10).astype(np.float32)
        x = rng.standard_normal((256, dimension)).astype(np.float32)
        cache, _ = affine_cache(weight, bias, context)
        direct = np.asarray(jax.jit(lambda a: _relative_scores(
            a @ jnp.asarray(weight) + jnp.asarray(bias),
            jnp.asarray(operator, dtype=jnp.float32), jnp.asarray(data, dtype=jnp.float32)))(jnp.asarray(x)))
        optimized = np.asarray(jax.jit(lambda a: quadratic_score(a, jax.tree.map(jnp.asarray, cache)))(jnp.asarray(x)))
        error = float(np.max(abs(direct - optimized)))
        double = _float64_affine_control(x, weight, bias, context)
        source_double = _float64_source_control(x.astype(np.float64) @ weight.astype(np.float64) + bias.astype(np.float64), context)
        assert error <= FLOAT32_SCORE_GATE and double['passed'] and source_double['passed']
        rows.append(dict(coordinate_dimension=dimension, float32_max_absolute_error=error,
                         float64_affine=double, float64_source_gram=source_double))
    z4 = common_draws(4, CHUNK)
    z8 = common_draws(8, CHUNK)
    assert np.array_equal(z4, common_draws(4, CHUNK))
    assert not np.array_equal(z4, z8[:, :4])
    return dict(passed=True, scoring_sha256=sha(__file__), rows=rows,
                draws_repeat_exactly=True, draw_seed_separated_by_dimension=True,
                scope='Independent synthetic measurement/Gram arithmetic only; no checkpoint, source pool or timed throughput benchmark')


def scalar_rows(record):
    """One compact reporting row per method/context; all failures retained."""
    rows = []
    for context in record['contexts']:
        rows.append(dict(
            method=record['method'], kind=record['kind'], domain=record.get('domain', 'compact'),
            dimension=record['dimension'], beta=record.get('beta', ''), seed=record.get('seed', ''),
            context=context['name'], status=record['status'], draws=record['draw_count'],
            direct_warm_us_per_draw=context['direct']['median_warm_microseconds_per_draw'],
            optimized_warm_us_per_draw=context['optimized']['median_warm_microseconds_per_draw'],
            direct_over_optimized_speed_ratio=context['direct_over_optimized_warm_speed_ratio'],
            direct_compile_plus_first_s=context['direct']['compile_plus_first_complete_pass_seconds'],
            optimized_compile_plus_first_s=context['optimized']['compile_plus_first_complete_pass_seconds'],
            decoder_or_basis_float32_payload_bytes=record.get('decoder_float32_payload_bytes', record.get('basis_mean_scale_float32_payload_bytes')),
            training_latent_float32_bytes=record['training_bank_latent_float32_bytes'],
            actual_decoder_npz_bytes=record['actual_decoder_archive_bytes'],
            actual_latent_npz_bytes=record['actual_latent_archive_bytes'],
            mandatory_configuration_bytes=record['mandatory_configuration_file_bytes'],
            optional_source_map_float32_bytes=record.get('optional_local_source_map_float32_bytes', 0),
            optional_score_cache_float32_bytes=context['optional_cache']['optional_score_cache_float32_bytes'],
            optional_score_cache_actual_npz_bytes=context['optional_score_cache_archive_bytes'],
            optional_score_cache_setup_s=context['optional_cache']['setup_seconds'],
            common_measurement_operator_float32_bytes=context['measurement']['optional_measurement_operator_float32_bytes'],
            common_measurement_setup_s=context['measurement']['setup_seconds'],
            float32_score_max_absolute_difference=context['float32_score_max_absolute_difference'],
            float32_score_parity_passed=context['float32_score_parity_passed'],
            float64_score_max_absolute_difference=context['float64_independent_control']['max_absolute_score_difference'],
            float64_score_parity_passed=context['float64_independent_control']['passed'],
            static_bank_median_signed_score_difference=context['static_training_bank']['median_signed_score_difference'],
            static_bank_p90_absolute_score_difference=context['static_training_bank']['p90_absolute_score_difference'],
            static_bank_max_absolute_score_difference=context['static_training_bank']['max_absolute_score_difference'],
            evidence_or_search_performance_validated=False,
        ))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[2] / 'out_wgd_training_20261013')
    parser.add_argument('--controls-only', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    if args.controls_only:
        result = kernel_controls()
        write(out / 'scoring_controls.json', result)
        print(json.dumps(result, indent=2))
        return
    frozen_path = out / 'models_frozen.json'
    if not frozen_path.exists():
        raise ValueError('Freeze all60 checkpoints/PCA before final benchmark')
    frozen = json.loads(frozen_path.read_text())
    if len(frozen['fits']) != 60:
        raise ValueError('Expected the full predeclared60-fit matrix')
    geometry = TrainingGeometry.load(out / 'geometry.npz')
    dirs = dict(output_dir=out)
    train = _training_inputs(dirs)
    contexts = make_contexts(geometry, train['train_source'][0], train['secondary_psd'])
    dirs.update(train, contexts=contexts)
    write(out / 'scoring' / 'contexts.json', [dict(name=c.name, **c.metadata) for c in contexts])
    records, table = [], []
    for entry in frozen['fits']:
        folder = out / 'models' / entry['method']
        if sha(folder / 'fit.json') != entry['fit_sha256'] or sha(folder / 'params.npz') != entry['params_sha256']:
            raise ValueError('Frozen checkpoint/config changed')
        fit = json.loads((folder / 'fit.json').read_text())
        record = score_model(entry['method'], fit, models.read_params(folder / 'params.npz'),
                             train['mean_source'], float(train['scale']), geometry, dirs)
        records.append(dict(method=entry['method'], status=record['status'],
                            numerical_parity_passed=record['numerical_parity_passed'],
                            result_sha256=sha(out / 'scoring' / entry['method'] / 'result.json')))
        table.extend(scalar_rows(record))
        print('SCORED', entry['method'], record['status'], flush=True)
    if len(frozen['pca']) != 12:
        raise ValueError('Expected all12 predeclared PCA controls')
    for entry in frozen['pca']:
        path = out / 'pca' / (entry['method'] + '.npz')
        if sha(path) != entry['artifact_sha256']:
            raise ValueError('Frozen PCA artifact changed')
        with np.load(path, allow_pickle=False) as archive:
            pca = {key: np.asarray(archive[key]) for key in ('mean_source', 'basis_source', 'training_scores', 'gaussian_prior_basis', 'singular_values')}
        record = score_pca(path.stem, pca, geometry, dirs)
        records.append(dict(method=path.stem, status=record['status'],
                            numerical_parity_passed=record['numerical_parity_passed'],
                            result_sha256=sha(out / 'scoring' / path.stem / 'result.json')))
        table.extend(scalar_rows(record))
        print('SCORED', path.stem, record['status'], flush=True)
    if len(records) != 72:
        raise ValueError('Missing predeclared VAE/PCA scoring methods')
    with (out / 'scoring' / 'benchmarks.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write(out / 'scoring' / 'completion.json', dict(
        status='complete', methods=records, method_count=len(records),
        all_numerical_parity_passed=all(r['numerical_parity_passed'] for r in records),
        scoring_sha256=sha(__file__), frozen_manifest_sha256=sha(frozen_path),
        benchmarks_csv_sha256=sha(out / 'scoring' / 'benchmarks.csv'),
        evidence_or_search_performance_validated=False,
        no_heldout_or_final_pool_reads=True,
        scope='72 methods x4 synthetic geometry controls; conditional fixed-amplitude scoring, not evidence or search validation'))


if __name__ == '__main__':
    main()
