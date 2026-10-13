"""Synthetic model/serialization controls; no source data or fits are loaded.

Run with the LVK uv environment, e.g. ``uv run --no-sync python
studies/wgd_training_20261013/model_controls.py --out /private/tmp/controls.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

import models


def run_controls():
    rows = []
    with tempfile.TemporaryDirectory(prefix='wgd_model_controls_') as folder:
        for architecture, feature_dim in [('dense', 2048), ('gaussian_local', 2048),
                                           ('dense', 407)]:
            for dimension in (4, 8):
                params = models.init(0, dimension, architecture, feature_dim)
                z = jax.random.normal(jax.random.PRNGKey(7), (4, dimension), dtype=jnp.float32)
                x = jax.random.normal(jax.random.PRNGKey(8), (4, feature_dim), dtype=jnp.float32)
                y = jax.jit(models.decode)(params, z)
                mu, logvar = jax.jit(models.encode)(params, x)
                (loss, diagnostics), grad = jax.jit(
                    jax.value_and_grad(models.objective, has_aux=True))(
                        params, x, jax.random.PRNGKey(9), 1.0)
                assert y.shape == (4, feature_dim)
                assert mu.shape == logvar.shape == (4, dimension)
                assert all(np.all(np.isfinite(np.asarray(v)))
                           for v in jax.tree.leaves((y, mu, logvar, loss, grad)))
                full = Path(folder) / f'{architecture}{feature_dim}_{dimension}.npz'
                deployed = full.with_name(full.stem + '_decoder.npz')
                np.savez(full, **models.flat_params(params))
                np.savez(deployed, **models.flat_params(params, decoder_only=True))
                replay = float(np.max(abs(np.asarray(models.decode(models.read_params(full), z))
                                           - np.asarray(y))))
                decoder_replay = float(np.max(abs(np.asarray(models.decode(models.read_params(deployed), z))
                                                   - np.asarray(y))))
                assert max(replay, decoder_replay) < 1e-5
                assert models.tree_hash(models.read_params(full)) == models.tree_hash(params)
                changed = jax.tree.map(lambda a: a, params)
                final = changed['decoder']['final'] if architecture == 'gaussian_local' else changed['decoder'][-1]
                final['b'] = final['b'] + 2.0
                linear_error = float(np.max(abs(np.asarray(models.decode(changed, z)
                                                           - models.decode(params, z)) - 2.0)))
                assert linear_error < 1e-5
                callback = lambda prediction, truth: .25 * jnp.sum((prediction - truth) ** 2, axis=-1)
                _, custom_diagnostics = models.objective(params, x, jax.random.PRNGKey(9), 0.0, callback)
                assert abs(float(custom_diagnostics[0]) - .5 * float(diagnostics[0])) < 1e-4
                operator = jax.random.normal(jax.random.PRNGKey(11),
                                             (feature_dim, 7), dtype=jnp.float32) / np.sqrt(feature_dim)
                projected = jax.jit(models.decode_operator)(params, z, operator)
                projection_error = float(np.max(abs(np.asarray(projected)
                                                    - np.asarray(models.decode(params, z) @ operator))))
                assert projection_error < 1e-5
                direct_grad = jax.grad(lambda p: jnp.sum((models.decode(p, z) @ operator) ** 2))(params)
                projected_grad = jax.grad(lambda p: jnp.sum(models.decode_operator(p, z, operator) ** 2))(params)
                projection_gradient_error = max(float(np.max(abs(np.asarray(a) - np.asarray(b))))
                                                for a, b in zip(jax.tree.leaves(direct_grad),
                                                                jax.tree.leaves(projected_grad)))
                assert projection_gradient_error < 1e-5
                activations = models.decoder_activations(params, z)
                expected_shape = (4, 64, 33, 13) if architecture == 'gaussian_local' else (4, 64)
                assert activations.shape == expected_shape
                row = models.parameter_report(params)
                row.update(full_npz_bytes=full.stat().st_size, decoder_npz_bytes=deployed.stat().st_size,
                           reload_max_absolute=replay, decoder_reload_max_absolute=decoder_replay,
                           loss=float(loss), linear_final_shift_max_error=linear_error,
                           operator_projection_max_error=projection_error,
                           operator_projection_gradient_max_error=projection_gradient_error,
                           decoder_last_hidden_shape=list(activations.shape))
                rows.append(row)
    for dimension in (4, 8):
        dense = models.init(0, dimension, 'dense', 2048)
        local = models.init(0, dimension, 'gaussian_local', 2048)
        for group in ('encoder', 'mu', 'logvar'):
            assert all(np.array_equal(np.asarray(a), np.asarray(b))
                       for a, b in zip(jax.tree.leaves(dense[group]), jax.tree.leaves(local[group])))
        assert models.tree_hash(dense) == models.tree_hash(models.init(0, dimension, 'dense', 2048))
    channels = np.asarray(models.local_position_channels())
    assert channels.shape == (64, 33, 5) and channels[..., 4].sum() == 2048
    grid = np.arange(64 * 33, dtype=np.float32).reshape(64, 33)
    expected = np.concatenate([grid[:, 1:-1].ravel(), grid[::2, 0], grid[::2, -1]])
    assert np.array_equal(np.asarray(models.local_grid_to_packed(grid)), expected)
    return {
        'passed': True,
        'models_sha256': hashlib.sha256(Path(models.__file__).read_bytes()).hexdigest(),
        'control_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'Synthetic shape, finite gradient, linear final, loss callback, packing and float32 reload; no source data/training',
        'shared_encoder_initialization_verified': True,
        'beta_independent_initialization_verified': True,
        'packed_active_cells': 2048,
        'records': rows,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = run_controls()
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)
