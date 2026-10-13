"""Direct signed-WDM VAE development experiment; frozen source splits only.

Use the existing wdm_psd environment (JAX/Optax/wdm_transform); no installation
or production edits. Checkpoints use checkpoint-validation exclusively. The
evidence-validation features are read only after all 12 selected fits freeze.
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

import jax
import jax.numpy as jnp
import numpy as np
import optax
import wdm_transform

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'studies/wdm_bank_20261010'))
from sparsity_probe import embed, shapes, forward, inverse, sha

FROZEN = REPO / 'out_faithful_pca_vae'
OLD = REPO / 'out_compressed_bank_20261010'
OUT = REPO / 'out_wdm_vae_20261010'
N, FS, NT, K = 2048, 4096, 64, 576
UPDATES, CHUNK, BATCH = 8000, 100, 128
SEEDS, DIMENSIONS, BETAS = (0, 1, 2), (4, 8), (0, 1)
jax.config.update('jax_enable_x64', True)
schedule = optax.cosine_decay_schedule(1e-3, UPDATES, alpha=0.1)
optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def eos(name):
    from re import sub
    return sub(r'^A[^_]+_', '', str(name)).split('_ecapture_')[0]


def load_source(role):
    if role not in ('train', 'checkpoint_validation', 'evidence_validation'):
        raise ValueError('No sealed source role is permitted')
    path = FROZEN / f'waveforms_{role}.npz'
    expected = json.loads((FROZEN / 'manifest.json').read_text())['artifacts'][path.name]
    if sha(path) != expected:
        raise ValueError(f'Frozen source hash mismatch for {role}')
    with np.load(path) as f:
        return shapes(f['x']), np.asarray(f['time']), f['names'].copy()


def weighted(x, gain):
    return np.fft.irfft(np.fft.rfft(x, axis=1) * gain[None, :], n=N, axis=1)


def qfeatures(x, source_time, gain):
    return forward(weighted(embed(x, source_time), gain), NT)


def package_hashes():
    root = Path(wdm_transform.__file__).parent
    files = ('windows.py', 'signal_processing.py', 'datatypes/series.py', 'datatypes/wdm.py', 'backends/jax_backend.py', 'transforms/__init__.py', 'transforms/xp_backend.py', 'transforms/jax_backend.py')
    return {p: sha(root / p) for p in files}


def prepare():
    OUT.mkdir(exist_ok=True)
    protocol = HERE / 'PROTOCOL.md'
    if not protocol.exists():
        raise ValueError('Freeze PROTOCOL.md before creating training inputs')
    dest = OUT / 'prepare.json'
    if dest.exists():
        meta = json.loads(dest.read_text())
        if sha(protocol) != meta['protocol_sha256'] or sha(__file__) != meta['script_sha256']:
            raise ValueError('Protocol/script changed after training-input freeze')
        if sha(OUT / 'features.npz') != meta['features_sha256'] or sha(REPO / 'studies/wdm_bank_20261010/sparsity_probe.py') != meta['prior_wdm_helper_sha256']:
            raise ValueError('Frozen feature file or preprocessing helper changed')
        if sha(REPO / 'studies/wdm_bank_20261010/parity_probe.py') != meta['parity_helper_sha256'] or package_hashes() != meta['wdm_package_source_sha256']:
            raise ValueError('Frozen packing helper or WDM package source changed')
        return meta
    parity_report = REPO / 'out_wdm_bank_20261010/parity_probe.json'
    parity = json.loads(parity_report.read_text())
    source_hashes = package_hashes()
    if not parity['numerical_passed'] or source_hashes != parity['provenance']['package_source_sha256']:
        raise ValueError('WDM package source no longer matches the passed parity audit')
    train, source_time, names_train = load_source('train')
    validation, validation_time, names_validation = load_source('checkpoint_validation')
    if not np.array_equal(source_time, validation_time):
        raise ValueError('Source grids differ')
    if set(names_train) & set(names_validation) or {eos(n) for n in names_train} & {eos(n) for n in names_validation}:
        raise ValueError('Training/checkpoint groups overlap')
    plan = json.loads((OLD / 'plan.json').read_text())
    a = plan['assignments'][0]
    if a['cohort'] != 'calibration' or a['episode']['event']['split'] != 'calibration':
        raise ValueError('Fixed PSD reference must be the same calibration episode')
    archive = REPO.parent / a['episode']['path']
    if sha(archive) != a['episode']['sha256']:
        raise ValueError('Reference archive hash mismatch')
    frequency = np.fft.rfftfreq(N, 1 / FS)
    band = (frequency >= 300) & (frequency <= 800)
    with np.load(archive) as f:
        psd = np.interp(frequency, np.fft.rfftfreq(16384, 1 / FS), f['noise_H1_psd'])
    gain = np.zeros(len(frequency))
    gain[band] = np.sqrt(np.median(psd[band]) / psd[band])
    qtrain = qfeatures(train, source_time, gain)
    qvalidation = qfeatures(validation, source_time, gain)
    importance = np.mean(qtrain**2, axis=0)
    mask = np.argsort(-importance, kind='stable')[:K].astype(np.uint16)
    mean = qtrain[:, mask].mean(axis=0)
    scale = float(np.sqrt(np.mean((qtrain[:, mask] - mean)**2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Degenerate global feature scale')
    floor = np.sum(qtrain[:, mask]**2, axis=1) / np.sum(qtrain**2, axis=1)
    np.savez(OUT / 'features.npz', train=qtrain, checkpoint_validation=qvalidation,
             source_train=train, source_time=source_time, mask=mask,
             mean=mean.astype(np.float32), scale=np.asarray(scale, dtype=np.float32),
             gain=gain.astype(np.float32), exact_gain=gain, band=band,
             names_train=names_train, names_checkpoint_validation=names_validation)
    meta = dict(
        status='Training inputs frozen before any model fit or evidence-validation read',
        n_train=len(train), n_checkpoint_validation=len(validation), n=N, fs=FS, nt=NT, nf=N // NT, mask_count=K,
        preprocessing='Time-domain Tukey0.2 energy normalization; fractional-grid embedding in 2048samples; fixed300–800Hz/calibrationPSD gain; signed independent WDM coefficients divided by sqrt(N)',
        mask_selection='K576 stable top mean squared coefficient energy across training canonical-time waveforms only; no checkpoint/evidence waveform influences selection; prior training-only support audit determined count before fits',
        scale_definition='One scalar s=sqrt(mean_i,k((q_mask_ik-training_mean_k)^2)); no per-cell scaling',
        feature_global_scale=scale,
        objective='batch mean[0.5*sum_k((q_k-qhat_k)/s)^2 + beta*sum_j KL(N(mu_j,exp(logvar_j))||N(0,1))]; no feature-count division, capacity or hidden KL rescaling',
        beta_values=list(BETAS), latent_dimensions=list(DIMENSIONS), seeds=list(SEEDS), updates=UPDATES,
        architecture='Encoder K576->64tanh->32tanh->mu/logvar Dense; decoder z->32tanh->64tanh->576 linear; no LayerNorm/dropout/output-energy normalization',
        logvar_clip=[-12.0, 8.0], batch_size=BATCH,
        optimizer='Adam, globalgradient clip1, cosine lr1e-3 to1e-4 over8000updates',
        checkpoint='Every100updates: lowest deterministic encoder-mean masked feature SSE on177 existing checkpoint-validation waveforms only; ties retain earlier checkpoint',
        training_mask_floor_full_q_residual=dict(median=float(np.median(1 - floor)), p90=float(np.quantile(1 - floor, .9)), maximum=float((1 - floor).max())),
        reference_episode=a['episode']['event']['id'], reference_detector='H1',
        eos_train=sorted({eos(n) for n in names_train}), eos_checkpoint_validation=sorted({eos(n) for n in names_validation}),
        protocol_sha256=sha(protocol), script_sha256=sha(__file__), features_sha256=sha(OUT / 'features.npz'),
        source_hashes={role: sha(FROZEN / f'waveforms_{role}.npz') for role in ('train', 'checkpoint_validation')},
        reference_archive_sha256=sha(archive), source_manifest_sha256=sha(FROZEN / 'manifest.json'),
        prior_wdm_helper_sha256=sha(REPO / 'studies/wdm_bank_20261010/sparsity_probe.py'),
        parity_helper_sha256=sha(REPO / 'studies/wdm_bank_20261010/parity_probe.py'),
        parity_report_sha256=sha(parity_report), wdm_package_source_sha256=source_hashes,
        versions={p: importlib.metadata.version(p) for p in ('wdm-transform', 'jax', 'optax', 'numpy')},
        devices=[str(d) for d in jax.devices()], dtype_training='float32', dtype_reference='float64',
        evaluation_scope='Representation study, no continuous-latent prior/evidence or search validation',
    )
    write_json(dest, meta)
    print(json.dumps({k: meta[k] for k in ('n_train', 'n_checkpoint_validation', 'feature_global_scale', 'training_mask_floor_full_q_residual')}), flush=True)
    return meta


def dense_init(key, nin, nout):
    limit = np.sqrt(6 / (nin + nout))
    return dict(w=jax.random.uniform(key, (nin, nout), dtype=jnp.float32, minval=-limit, maxval=limit), b=jnp.zeros(nout, dtype=jnp.float32))


def init(seed, dimension):
    keys = jax.random.split(jax.random.PRNGKey(2026101000 + seed), 7)
    return dict(
        encoder=[dense_init(keys[0], K, 64), dense_init(keys[1], 64, 32)],
        mu=dense_init(keys[2], 32, dimension), logvar=dense_init(keys[3], 32, dimension),
        decoder=[dense_init(keys[4], dimension, 32), dense_init(keys[5], 32, 64), dense_init(keys[6], 64, K)],
    )


def layer(p, x):
    return x @ p['w'] + p['b']


def encode(params, x):
    for p in params['encoder']:
        x = jnp.tanh(layer(p, x))
    return layer(params['mu'], x), jnp.clip(layer(params['logvar'], x), -12.0, 8.0)


def decode(params, z):
    for p in params['decoder'][:-1]:
        z = jnp.tanh(layer(p, z))
    return layer(params['decoder'][-1], z)


def objective(params, batch, key, beta):
    mu, logvar = encode(params, batch)
    z = mu + jnp.exp(0.5 * logvar) * jax.random.normal(key, mu.shape, dtype=jnp.float32)
    reconstruction = decode(params, z)
    rec = jnp.mean(0.5 * jnp.sum((batch - reconstruction)**2, axis=1))
    kl = jnp.mean(0.5 * jnp.sum(mu**2 + jnp.exp(logvar) - 1 - logvar, axis=1))
    return rec + beta * kl, (rec, kl, jnp.mean(mu**2), jnp.mean(logvar))


@jax.jit
def train_chunk(params, state, key, x, beta):
    def step(carry, _):
        p, s, rng = carry
        rng, index_key, sample_key = jax.random.split(rng, 3)
        batch = x[jax.random.randint(index_key, (BATCH,), 0, len(x))]
        (loss, diagnostics), gradients = jax.value_and_grad(objective, has_aux=True)(p, batch, sample_key, beta)
        updates, s = optimizer.update(gradients, s, p)
        p = optax.apply_updates(p, updates)
        return (p, s, rng), jnp.asarray((loss, *diagnostics))
    (params, state, key), history = jax.lax.scan(step, (params, state, key), None, length=CHUNK)
    return params, state, key, jnp.mean(history, axis=0)


@jax.jit
def validation_score(params, x):
    mu, _ = encode(params, x)
    return jnp.mean(jnp.sum((x - decode(params, mu))**2, axis=1))


def flat_params(params, decoder_only=False):
    values = {}
    groups = ('decoder',) if decoder_only else ('encoder', 'mu', 'logvar', 'decoder')
    for group in groups:
        tree = params[group]
        if isinstance(tree, list):
            for i, p in enumerate(tree):
                for k, v in p.items():
                    values[f'{group}_{i}_{k}'] = np.asarray(v, dtype=np.float32)
        else:
            for k, v in tree.items():
                values[f'{group}_{k}'] = np.asarray(v, dtype=np.float32)
    return values


def tree_hash(params):
    h = hashlib.sha256()
    for k, v in sorted(flat_params(params).items()):
        h.update(k.encode()); h.update(str(v.shape).encode()); h.update(v.tobytes())
    return h.hexdigest()


def read_params(path):
    with np.load(path) as f:
        return dict(
            encoder=[{k: jnp.asarray(f[f'encoder_{i}_{k}']) for k in ('w', 'b')} for i in range(2)],
            mu={k: jnp.asarray(f[f'mu_{k}']) for k in ('w', 'b')},
            logvar={k: jnp.asarray(f[f'logvar_{k}']) for k in ('w', 'b')},
            decoder=[{k: jnp.asarray(f[f'decoder_{i}_{k}']) for k in ('w', 'b')} for i in range(3)],
        )


def name(beta, dimension, seed):
    return f'beta{beta}_d{dimension}_s{seed}'


def train(meta):
    with np.load(OUT / 'features.npz') as f:
        mask, mean, scale = f['mask'], f['mean'], float(f['scale'])
        x = jnp.asarray((f['train'][:, mask] - mean) / scale, dtype=jnp.float32)
        validation = jnp.asarray((f['checkpoint_validation'][:, mask] - mean) / scale, dtype=jnp.float32)
    for dimension in DIMENSIONS:
        for seed in SEEDS:
            for beta in BETAS:
                key_name = name(beta, dimension, seed)
                folder = OUT / 'models' / key_name
                folder.mkdir(parents=True, exist_ok=True)
                fit_path = folder / 'fit.json'
                if fit_path.exists():
                    fit = json.loads(fit_path.read_text())
                    if fit['protocol_sha256'] != meta['protocol_sha256'] or fit['script_sha256'] != meta['script_sha256'] or fit['features_sha256'] != meta['features_sha256']:
                        raise ValueError('Existing fit belongs to another frozen protocol')
                    if sha(folder / 'params.npz') != fit['params_sha256'] or sha(folder / 'history.csv') != fit['history_sha256']:
                        raise ValueError('Existing selected checkpoint/history changed')
                    print('reuse', key_name, flush=True)
                    continue
                started = time.monotonic()
                params = init(seed, dimension)
                initial_hash = tree_hash(params)
                state = optimizer.init(params)
                random_seed = 2026102000 + seed
                rng = jax.random.PRNGKey(random_seed)
                best, best_score, best_step = params, np.inf, -1
                history = []
                for step in range(CHUNK, UPDATES + 1, CHUNK):
                    params, state, rng, diagnostics = train_chunk(params, state, rng, x, jnp.asarray(beta, dtype=jnp.float32))
                    diagnostics = np.asarray(diagnostics)
                    score = float(validation_score(params, validation))
                    if not np.all(np.isfinite(diagnostics)) or not np.isfinite(score):
                        write_json(folder / 'failure.json', dict(model=key_name, update=step, diagnostics=diagnostics.tolist(), validation_sse=score))
                        raise ValueError('Nonfinite fit; retain failure and stop')
                    if score < best_score:
                        best, best_score, best_step = params, score, step
                    history.append(dict(update=step, loss=float(diagnostics[0]), reconstruction_half_sse=float(diagnostics[1]), kl_total=float(diagnostics[2]), batch_mu_squared_mean=float(diagnostics[3]), batch_logvar_mean=float(diagnostics[4]), checkpoint_validation_sse=score, best_validation_sse=best_score, best_update=best_step))
                    if step % 1000 == 0:
                        print(f'{key_name} {step}/{UPDATES} validation={score:.5g} best={best_score:.5g} rec={diagnostics[1]:.5g} KL={diagnostics[2]:.5g} seconds={time.monotonic()-started:.2f}', flush=True)
                np.savez(folder / 'params.npz', **flat_params(best))
                np.savez(folder / 'last_params.npz', **flat_params(params))
                with (folder / 'history.csv').open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
                replay = float(validation_score(read_params(folder / 'params.npz'), validation))
                if abs(replay - best_score) > 1e-5:
                    raise ValueError('Selected checkpoint replay failed')
                mu, logvar = encode(best, validation)
                fit = dict(model=key_name, beta=beta, dimension=dimension, seed=seed, updates=UPDATES, selected_update=best_step, checkpoint_validation_sse=best_score, checkpoint_replay_sse=replay,
                           initial_tree_sha256=initial_hash, random_stream_seed=random_seed,
                           checkpoint_validation_latent=dict(mean_kl_total=float(jnp.mean(.5*jnp.sum(mu**2+jnp.exp(logvar)-1-logvar,axis=1))), mean_mu_squared=float(jnp.mean(mu**2)), mean_encoder_variance=float(jnp.mean(jnp.exp(logvar))), mean_logvar=float(jnp.mean(logvar))),
                           protocol_sha256=meta['protocol_sha256'], script_sha256=meta['script_sha256'], features_sha256=meta['features_sha256'], params_sha256=sha(folder/'params.npz'), last_params_sha256=sha(folder/'last_params.npz'), history_sha256=sha(folder/'history.csv'), training_seconds=time.monotonic()-started)
                write_json(fit_path, fit)
                print(json.dumps(fit), flush=True)
    fits = []
    for dimension in DIMENSIONS:
        for seed in SEEDS:
            pair = []
            for beta in BETAS:
                path = OUT / 'models' / name(beta, dimension, seed) / 'fit.json'
                fit = json.loads(path.read_text()); pair.append(fit); fits.append(dict(model=fit['model'], fit_sha256=sha(path), params_sha256=fit['params_sha256']))
            if pair[0]['initial_tree_sha256'] != pair[1]['initial_tree_sha256'] or pair[0]['random_stream_seed'] != pair[1]['random_stream_seed']:
                raise ValueError('Beta comparisons lack matched initialization/random streams')
    frozen = dict(status='All12 selected fits frozen before evidence-validation read', protocol_sha256=meta['protocol_sha256'], script_sha256=meta['script_sha256'], fits=fits, checkpoint_selection='177 checkpoint-validation only')
    write_json(OUT / 'models_frozen.json', frozen)


def deployment_record(method, arrays, **extra):
    folder = OUT / 'deployment'; folder.mkdir(exist_ok=True)
    path = folder / f'{method}.npz'
    np.savez(path, **arrays)
    return dict(method=method, payload_bytes=sum(a.nbytes for a in arrays.values()), artifact_bytes=path.stat().st_size, sha256=sha(path), array_payload_bytes={k: v.nbytes for k, v in arrays.items()}, **extra)


def assess(meta):
    frozen_path = OUT / 'models_frozen.json'
    frozen = json.loads(frozen_path.read_text())
    if len(frozen['fits']) != 12 or frozen['protocol_sha256'] != meta['protocol_sha256'] or frozen['script_sha256'] != meta['script_sha256']:
        raise ValueError('Freeze all selected models before evidence-validation read')
    expected_names = {name(beta, dimension, seed) for dimension in DIMENSIONS for seed in SEEDS for beta in BETAS}
    if {entry['model'] for entry in frozen['fits']} != expected_names or sha(OUT/'features.npz') != meta['features_sha256']:
        raise ValueError('Frozen model identities or features changed before assessment')
    for entry in frozen['fits']:
        folder = OUT / 'models' / entry['model']
        fit_path = folder / 'fit.json'
        if sha(fit_path) != entry['fit_sha256'] or sha(folder/'params.npz') != entry['params_sha256']:
            raise ValueError('Frozen fit/checkpoint changed before evidence-validation read')
        fit = json.loads(fit_path.read_text())
        if any(fit[field] != meta[field] for field in ('features_sha256', 'protocol_sha256', 'script_sha256')):
            raise ValueError('Frozen fit has inconsistent input/protocol provenance')
    held, source_time, names_held = load_source('evidence_validation')
    with np.load(OUT / 'features.npz') as f:
        train_source, gain, band = f['source_train'], f['exact_gain'], f['band']
        mask, mean, scale = f['mask'], f['mean'], f['scale']
        qtrain, qvalidation = f['train'], f['checkpoint_validation']
        if not np.array_equal(source_time, f['source_time']): raise ValueError('Heldout source grid changed')
    eos_held = {eos(n) for n in names_held}
    if eos_held & (set(meta['eos_train']) | set(meta['eos_checkpoint_validation'])):
        raise ValueError('Evidence source groups overlap model selection groups')
    qheld = qfeatures(held, source_time, gain)
    truths = dict(train=qtrain, checkpoint_validation=qvalidation, evidence_validation=qheld)
    predictions, metrics, deployments = {}, [], []
    validation_checks = []
    shared = dict(mask=mask, mean=np.asarray(mean, dtype=np.float32), scale=np.asarray(scale, dtype=np.float32), reference_gain=gain.astype(np.float32))

    def record(method, by_role):
        for role, truth in truths.items():
            prediction = np.asarray(by_role[role], dtype=np.float32).astype(float)
            target_time = inverse(truth, NT)
            pred_time = inverse(prediction, NT)
            # Arbitrary masked/learned coefficients can leave the original
            # Fourier band subspace: project again before physical-band norm.
            pred_band = weighted(pred_time, band.astype(float))
            norm = np.sum(target_time**2, axis=1)
            pnorm = np.sum(pred_band**2, axis=1)
            cross = np.sum(target_time * pred_band, axis=1)
            mismatch = 1 - abs(cross) / np.sqrt(norm * np.maximum(pnorm, 1e-300))
            signed_mismatch = 1 - cross / np.sqrt(norm * np.maximum(pnorm, 1e-300))
            mismatch[pnorm / norm < 1e-24] = 1
            signed_mismatch[pnorm / norm < 1e-24] = 1
            full_error = np.sum((truth-prediction)**2, axis=1) / np.sum(truth**2, axis=1)
            band_error = np.sum((target_time-pred_band)**2, axis=1) / norm
            retained_error = np.sum((truth[:, mask]-prediction[:, mask])**2, axis=1) / np.sum(truth[:, mask]**2, axis=1)
            outside_fraction = np.sum((pred_time-pred_band)**2, axis=1) / np.maximum(np.sum(pred_time**2, axis=1), 1e-300)
            for i in range(len(truth)):
                metrics.append(dict(method=method, role=role, waveform=i, psd_mismatch=float(mismatch[i]), signed_psd_mismatch=float(signed_mismatch[i]), weighted_full_q_residual_fraction=float(full_error[i]), weighted_band_residual_fraction=float(band_error[i]), retained_feature_residual_fraction=float(retained_error[i]), generated_out_of_band_energy_fraction=float(outside_fraction[i]), band_prediction_energy_ratio=float(pnorm[i]/norm[i])))
            if role == 'evidence_validation': predictions[method] = prediction.astype(np.float32)

    record('dense_reference', truths)
    mask_only = {role: np.zeros_like(q) for role, q in truths.items()}
    for role, q in truths.items(): mask_only[role][:, mask] = q[:, mask]
    record('mask_only', mask_only)
    # Exact same-feature PCA: same discarded mask floor as every WDM VAE.
    origin = qtrain[:, mask].mean(axis=0)
    centered = qtrain[:, mask] - origin
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    for rank in (4, 8, 16, 32):
        basis = vt[:rank].T
        by_role = {role: np.zeros_like(q) for role, q in truths.items()}
        for role, q in truths.items(): by_role[role][:, mask] = origin + ((q[:, mask]-origin) @ basis) @ basis.T
        method = f'roi_pca{rank}'
        stored_basis, stored_mean = basis.astype(np.float32), origin.astype(np.float32)
        coefficients = ((qtrain[:, mask]-stored_mean) @ stored_basis).astype(np.float32)
        deployments.append(deployment_record(method, dict(basis=stored_basis, mean=stored_mean, coefficients=coefficients, mask=mask, reference_gain=gain.astype(np.float32)), rank=rank, role='exact training-only same-feature PCA'))
        # Score float32 deployment projection, including rounded basis/mean.
        for role, q in truths.items(): by_role[role][:, mask] = stored_mean + ((q[:, mask]-stored_mean) @ stored_basis).astype(np.float32) @ stored_basis.T
        record(method, by_role)
    # Strong full weighted PCA. Lift its orthonormal full-feature basis back
    # to the 407-source-sample representation for honest compact storage.
    qorigin = qtrain.mean(axis=0)
    u, singular, vt = np.linalg.svd(qtrain - qorigin, full_matrices=False)
    source_mean = train_source.mean(axis=0)
    for rank in (4, 8, 16, 32):
        source_basis = (train_source-source_mean).T @ u[:, :rank] / singular[:rank]
        basis = vt[:rank].T
        replay = qfeatures(source_basis.T + source_mean, source_time, gain) - qfeatures(source_mean[None, :], source_time, gain)
        error = float(np.max(abs(replay-basis.T)))
        if error > 1e-8: raise ValueError('Full weighted PCA source-basis replay failed')
        validation_checks.append(dict(check='full_weighted_pca_source_basis_replay', rank=rank, maximum_error=error))
        stored_mean = source_mean.astype(np.float32)
        stored_basis = source_basis.astype(np.float32)
        coefftrain = ((qtrain-qorigin) @ basis).astype(np.float32)
        method = f'full_weighted_pca{rank}'
        deployments.append(deployment_record(method, dict(mean=stored_mean, basis=stored_basis, coefficients=coefftrain), rank=rank, common_analysis_reference_gain_bytes=gain.astype(np.float32).nbytes, role='exact training-only full weighted PCA with407sample source basis; fixed analysis PSD common downstream'))
        by_role = {}
        for role, q in truths.items():
            coeff = ((q-qorigin) @ basis).astype(np.float32)
            source = stored_mean.astype(float) + coeff.astype(float) @ stored_basis.astype(float).T
            by_role[role] = qfeatures(source, source_time, gain)
        record(method, by_role)
    for dimension in DIMENSIONS:
        for seed in SEEDS:
            for beta in BETAS:
                method = name(beta, dimension, seed)
                folder = OUT / 'models' / method
                fit = json.loads((folder / 'fit.json').read_text())
                if sha(folder / 'params.npz') != fit['params_sha256']: raise ValueError('Frozen model changed')
                params = read_params(folder / 'params.npz')
                by_role = {}
                latents = None
                for role, q in truths.items():
                    standardized = jnp.asarray((q[:, mask]-mean)/float(scale), dtype=jnp.float32)
                    mu, logvar = encode(params, standardized)
                    prediction = np.asarray(decode(params, mu), dtype=np.float32) * float(scale) + mean
                    full = np.zeros_like(q); full[:, mask] = prediction
                    by_role[role] = full
                    if role == 'train': latents = np.asarray(mu, dtype=np.float32)
                arrays = dict(shared, latents=latents, **flat_params(params, decoder_only=True))
                decoder_fn = jax.jit(lambda z: decode(params, z))
                np.asarray(decoder_fn(jnp.asarray(latents)))
                timings = []
                for _ in range(7):
                    start = time.perf_counter(); np.asarray(decoder_fn(jnp.asarray(latents))); timings.append(time.perf_counter()-start)
                decoder_bytes = sum(v.nbytes for v in flat_params(params, decoder_only=True).values())
                encoder_bytes = sum(v.nbytes for k, v in flat_params(params).items() if not k.startswith('decoder'))
                deployments.append(deployment_record(method, arrays, rank=dimension, beta=beta, seed=seed, decoder_bytes=decoder_bytes, encoder_bytes_excluded_static_bank=encoder_bytes, warm_decoder_seconds=float(np.median(timings)), selected_update=fit['selected_update'], fit_sha256=sha(folder/'fit.json'), role='direct signed-WDM-trained stochastic VAE; deterministic encoder-mean static bank'))
                record(method, by_role)
    with (OUT / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0])); writer.writeheader(); writer.writerows(metrics)
    np.savez(OUT / 'predictions.npz', evidence_validation_truth=qheld.astype(np.float32), **predictions)
    write_json(OUT / 'deployments.json', deployments)
    manifest = dict(
        status='All12 direct WDM fits and exact masked/full PCA assessed after checkpoint freeze',
        n_train=len(qtrain), n_checkpoint_validation=len(qvalidation), n_evidence_validation=len(qheld),
        eos_evidence_validation=sorted(eos_held), no_sealed_evaluation=True,
        validation_checks=validation_checks, preparation_sha256=sha(OUT/'prepare.json'), models_frozen_sha256=sha(frozen_path),
        evidence_validation_source_sha256=sha(FROZEN/'waveforms_evidence_validation.npz'), metrics_sha256=sha(OUT/'metrics.csv'), predictions_sha256=sha(OUT/'predictions.npz'), deployments_sha256=sha(OUT/'deployments.json'),
        source_hashes={str(p.relative_to(REPO)): sha(p) for p in (HERE/'PROTOCOL.md', Path(__file__), REPO/'studies/wdm_bank_20261010/sparsity_probe.py')},
        limitations='Fixed reference PSD, canonical-time reconstruction; K576 mask floor retained; arbitrary learned coefficients band-projected before PSD fidelity; no real-noise adequacy, continuous latent prior, posterior or search evidence claim',
        payload_convention='float32 decoder and1065latents+maskedmean+globalscale+uint16mask+1025float32referencegain; encoder excluded static deployment but reported; full weightedPCA407source mean+basis+coeffs preserves stronger compact storage comparator',
        metric_scope='Feature SSE/full-Q residual includes generated out-of-band energy; physical300–800Hz metric inverse-transforms and reapplies band mask',
    )
    write_json(OUT/'manifest.json', manifest)
    print(json.dumps(manifest), flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('prepare', 'train', 'assess', 'all'), default='all')
    args = parser.parse_args()
    started = time.monotonic()
    meta = prepare()
    if args.stage in ('train', 'all'): train(meta)
    if args.stage in ('assess', 'all'): assess(meta)
    write_json(OUT/f'run_{args.stage}.json', dict(stage=args.stage, wall_seconds=time.monotonic()-started, script_sha256=sha(__file__), protocol_sha256=meta['protocol_sha256']))


if __name__ == '__main__': main()
