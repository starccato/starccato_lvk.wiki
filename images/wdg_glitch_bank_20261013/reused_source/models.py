"""Functional VAE models for the frozen time/Gaussian representation study.

The dense encoder is shared across decoder ablations. Outputs are linear and
unconstrained; preprocessing, source normalization, supported-coordinate
projection and reconstruction metrics belong to the study geometry/runner.
No weights or source examples are loaded or fitted on import.

``dense`` uses z -> 32 tanh -> 64 tanh -> feature_dim linear. ``gaussian_local``
uses z -> 8*4*8 tanh, progressive 16*9 and 32*17 bilinear interpolation/shared
3*3 conv8/tanh stages, then 64*33 interpolation and a linear 1*1 conv. Fixed position/phase/mask channels
allow different signs at Wilson parity sites without learned pixelwise biases.
Its packed output contains 64*31 interior cells and 32 cells at each edge;
the edge cells sit at even physical time rows. This is a small locality
ablation, not an assertion of equivalent expressiveness or a noise model.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


LOGVAR_MIN = -12.0
LOGVAR_MAX = 8.0
GRID_NT = 64
GRID_NF = 32
LOCAL_CHANNELS = 8
LOCAL_SEED_SHAPE = (8, 4, LOCAL_CHANNELS)
INIT_SEED_OFFSET = 2026101300


def _dense_init(key, nin: int, nout: int):
    limit = np.sqrt(6.0 / (nin + nout))
    return {
        'w': jax.random.uniform(key, (nin, nout), dtype=jnp.float32,
                                minval=-limit, maxval=limit),
        'b': jnp.zeros(nout, dtype=jnp.float32),
    }


def _conv_init(key, nin: int, nout: int, size: int):
    fan_in, fan_out = size * size * nin, size * size * nout
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return {
        'w': jax.random.uniform(key, (size, size, nin, nout), dtype=jnp.float32,
                                minval=-limit, maxval=limit),
        'b': jnp.zeros(nout, dtype=jnp.float32),
    }


def init(seed: int, dimension: int, architecture: str = 'dense',
         feature_dim: int = 2048):
    """Initialize float32 weights; beta is deliberately absent for paired fits.

    The first four keys initialize the identical encoder for either decoder.
    The runner must also pair stochastic minibatch/reparameterization streams
    across beta values. This function does not initialize an optimizer.
    """
    if not isinstance(dimension, int) or dimension < 1:
        raise ValueError('dimension must be a positive integer')
    if not isinstance(feature_dim, int) or feature_dim < 1:
        raise ValueError('feature_dim must be a positive integer')
    keys = jax.random.split(jax.random.PRNGKey(INIT_SEED_OFFSET + int(seed)), 7)
    params = {
        'encoder': [_dense_init(keys[0], feature_dim, 64),
                    _dense_init(keys[1], 64, 32)],
        'mu': _dense_init(keys[2], 32, dimension),
        'logvar': _dense_init(keys[3], 32, dimension),
    }
    if architecture == 'dense':
        params['decoder'] = [_dense_init(keys[4], dimension, 32),
                             _dense_init(keys[5], 32, 64),
                             _dense_init(keys[6], 64, feature_dim)]
    elif architecture in ('gaussian_local', 'local'):
        if feature_dim != GRID_NT * GRID_NF:
            raise ValueError('gaussian_local requires packed 64*32=2048 features')
        dkeys = jax.random.split(keys[4], 4)
        params['decoder'] = {
            'seed': _dense_init(dkeys[0], dimension, int(np.prod(LOCAL_SEED_SHAPE))),
            'conv1': _conv_init(dkeys[1], LOCAL_CHANNELS + 5, LOCAL_CHANNELS, 3),
            'conv2': _conv_init(dkeys[2], LOCAL_CHANNELS + 5, LOCAL_CHANNELS, 3),
            'final': _conv_init(dkeys[3], LOCAL_CHANNELS + 5, 1, 1),
        }
    else:
        raise ValueError(f'Unknown architecture {architecture!r}')
    return params


def _layer(params, x):
    return x @ params['w'] + params['b']


def encode(params, x):
    """Return encoder mean and clipped log variance; supports arbitrary batches."""
    x = jnp.asarray(x, dtype=jnp.float32)
    for layer in params['encoder']:
        x = jnp.tanh(_layer(layer, x))
    return (_layer(params['mu'], x),
            jnp.clip(_layer(params['logvar'], x), LOGVAR_MIN, LOGVAR_MAX))


def local_position_channels(dtype=jnp.float32, height: int = GRID_NT,
                            width: int = GRID_NF + 1):
    """Deterministic t/f, phase parity, modulation sign and active-cell mask.

    Canonical edge storage has a repeated half-grid. The physical grid here
    instead places its independent edge values at rows 0,2,...,62, matching
    study geometry. Edge coefficients are already independently normalized;
    this module applies no extra sqrt(2) factor. Intermediate grids use phase
    and activity tags at the nearest final-grid site; they are neural feature
    channels, not additional measured Wilson coordinates.
    """
    if height < 2 or width < 2:
        raise ValueError('Position grid must have at least two sites per axis')
    time_index, frequency_index = jnp.meshgrid(jnp.arange(height), jnp.arange(width),
                                              indexing='ij')
    time = 2.0 * time_index / (height - 1) - 1.0
    frequency = 2.0 * frequency_index / (width - 1) - 1.0
    n = jnp.rint(time_index * ((GRID_NT - 1) / (height - 1))).astype(jnp.int32)
    m = jnp.rint(frequency_index * (GRID_NF / (width - 1))).astype(jnp.int32)
    phase_parity = jnp.where((n + m) % 2 == 0, 1.0, -1.0)
    modulation = jnp.where((n * m) % 2 == 0, 1.0, -1.0)
    active = jnp.where(((m == 0) | (m == GRID_NF)) & (n % 2 != 0),
                       0.0, 1.0)
    return jnp.stack([time, frequency, phase_parity, modulation, active],
                     axis=-1).astype(dtype)


def local_grid_to_packed(grid):
    """Gather the declared 2048 independent sites, without enforcing range rank."""
    grid = jnp.asarray(grid)
    if grid.shape[-2:] != (GRID_NT, GRID_NF + 1):
        raise ValueError('Expected final grid shape (64,33)')
    interior = grid[..., :, 1:-1].reshape(grid.shape[:-2] + (GRID_NT * (GRID_NF - 1),))
    return jnp.concatenate([interior, grid[..., ::2, 0], grid[..., ::2, -1]], axis=-1)


def _conv(params, x):
    values = jax.lax.conv_general_dilated(
        x, params['w'], window_strides=(1, 1), padding='SAME',
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
    return values + params['b']


def _with_position_channels(x):
    height, width = x.shape[-3:-1]
    position = jnp.broadcast_to(local_position_channels(x.dtype, height, width),
                                x.shape[:-1] + (5,))
    return jnp.concatenate([x, position], axis=-1)


def decoder_activations(params, z):
    """Last hidden activations: dense [...,64], local [...,64,33,13].

    Fixed position channels are included in the local final-convolution input.
    This function applies neither the final linear layer nor geometry/scaling.
    """
    z = jnp.asarray(z, dtype=jnp.float32)
    decoder = params['decoder']
    if isinstance(decoder, list):
        for layer in decoder[:-1]:
            z = jnp.tanh(_layer(layer, z))
        return z
    leading = z.shape[:-1]
    z = z.reshape((-1, z.shape[-1]))
    x = jnp.tanh(_layer(decoder['seed'], z)).reshape((-1,) + LOCAL_SEED_SHAPE)
    x = jax.image.resize(x, (x.shape[0], 16, 9, LOCAL_CHANNELS),
                         method='linear', antialias=False)
    x = jnp.tanh(_conv(decoder['conv1'], _with_position_channels(x)))
    x = jax.image.resize(x, (x.shape[0], 32, 17, LOCAL_CHANNELS),
                         method='linear', antialias=False)
    x = jnp.tanh(_conv(decoder['conv2'], _with_position_channels(x)))
    x = jax.image.resize(x, (x.shape[0], GRID_NT, GRID_NF + 1, LOCAL_CHANNELS),
                         method='linear', antialias=False)
    return _with_position_channels(x).reshape(leading + (GRID_NT, GRID_NF + 1, LOCAL_CHANNELS + 5))


def decode(params, z):
    """Return linear feature-space outputs; no taper or per-example scaling."""
    activations = decoder_activations(params, z)
    decoder = params['decoder']
    if isinstance(decoder, list):
        return _layer(decoder[-1], activations)
    leading = activations.shape[:-3]
    activations = activations.reshape((-1, GRID_NT, GRID_NF + 1, LOCAL_CHANNELS + 5))
    grid = _conv(decoder['final'], activations)[..., 0]
    return local_grid_to_packed(grid).reshape(leading + (GRID_NT * GRID_NF,))


def decode_operator(params, z, operator):
    """Exact final affine output composed with a fixed [feature,measure] map.

    For a dense decoder, this computes a 64*measure projected final matrix
    and bias without materializing an output batch of feature_dim samples.
    Geometry may supply a source, measurement or reconstruction-loss map.
    Algebraically this is decode(params,z)@operator; float32 association can
    produce normal roundoff differences. The local fallback retains exactly
    the same map, without claiming a contraction-speed advantage.
    """
    operator = jnp.asarray(operator)
    if operator.ndim != 2:
        raise ValueError('operator must have shape (feature_dim, measurement_dim)')
    decoder = params['decoder']
    if isinstance(decoder, list):
        final = decoder[-1]
        if operator.shape[0] != final['b'].shape[0]:
            raise ValueError('operator feature count differs from decoder output')
        activations = decoder_activations(params, z)
        return activations @ (final['w'] @ operator) + final['b'] @ operator
    if operator.shape[0] != GRID_NT * GRID_NF:
        raise ValueError('local operator requires 2048 packed features')
    return decode(params, z) @ operator


def objective(params, batch, key, beta,
              reconstruction_loss: Callable | None = None):
    """Literal beta KL objective with stochastic Normal reparameterization.

    ``reconstruction_loss(prediction, truth)`` must return either a scalar
    batch-mean loss or one scalar per example, including its desired 1/2
    factor. The default is mean half squared Euclidean feature error. The
    runner owns normalization and exact geometry weighting; a physical ELBO
    interpretation requires an independently specified observation density.
    Diagnostics are reconstruction, total latent KL, mean(mu**2), mean(logvar).
    """
    batch = jnp.asarray(batch, dtype=jnp.float32)
    mu, logvar = encode(params, batch)
    z = mu + jnp.exp(0.5 * logvar) * jax.random.normal(key, mu.shape, dtype=jnp.float32)
    prediction = decode(params, z)
    if reconstruction_loss is None:
        reconstruction = jnp.mean(0.5 * jnp.sum((prediction - batch) ** 2, axis=-1))
    else:
        reconstruction = jnp.mean(reconstruction_loss(prediction, batch))
    kl = jnp.mean(0.5 * jnp.sum(mu ** 2 + jnp.exp(logvar) - 1.0 - logvar, axis=-1))
    return reconstruction + beta * kl, (
        reconstruction, kl, jnp.mean(mu ** 2), jnp.mean(logvar))


def flat_params(params, decoder_only: bool = False):
    """Float32 arrays for NPZ deployment; encoder can be explicitly excluded."""
    output = {}
    groups = ('decoder',) if decoder_only else ('encoder', 'mu', 'logvar', 'decoder')
    for group in groups:
        tree = params[group]
        if isinstance(tree, list):
            for index, layer in enumerate(tree):
                for key, value in layer.items():
                    output[f'{group}_{index}_{key}'] = np.asarray(value, dtype=np.float32)
        elif group == 'decoder':
            for name, layer in tree.items():
                for key, value in layer.items():
                    output[f'decoder_{name}_{key}'] = np.asarray(value, dtype=np.float32)
        else:
            for key, value in tree.items():
                output[f'{group}_{key}'] = np.asarray(value, dtype=np.float32)
    return output


def read_params(path: str | Path):
    """Read a full or decoder-only NPZ, inferring architecture from array keys."""
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        def layer(prefix):
            return {key: jnp.asarray(archive[f'{prefix}_{key}'], dtype=jnp.float32)
                    for key in ('w', 'b')}
        if 'decoder_seed_w' in keys:
            decoder = {name: layer(f'decoder_{name}')
                       for name in ('seed', 'conv1', 'conv2', 'final')}
        else:
            decoder = [layer(f'decoder_{index}') for index in range(3)]
        params = {'decoder': decoder}
        if 'encoder_0_w' in keys:
            params.update(encoder=[layer(f'encoder_{index}') for index in range(2)],
                          mu=layer('mu'), logvar=layer('logvar'))
    return params


def tree_hash(params, decoder_only: bool = False):
    """Hash parameter names, dtypes, shapes and exact stored float32 bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(flat_params(params, decoder_only).items()):
        digest.update(name.encode('utf-8'))
        digest.update(str(value.dtype).encode('ascii'))
        digest.update(str(value.shape).encode('ascii'))
        digest.update(value.tobytes(order='C'))
    return digest.hexdigest()


def parameter_report(params):
    """Actual float32 tensor payload; serialized NPZ/config bytes are separate."""
    all_arrays = flat_params(params, decoder_only='encoder' not in params)
    decoder_arrays = flat_params(params, decoder_only=True)
    encoder_names = set(all_arrays) - set(decoder_arrays)
    encoder_arrays = {key: all_arrays[key] for key in encoder_names}
    count = lambda arrays: int(sum(value.size for value in arrays.values()))
    size = lambda arrays: int(sum(value.nbytes for value in arrays.values()))
    local = isinstance(params['decoder'], dict)
    return {
        'architecture': 'gaussian_local' if local else 'dense',
        'latent_dimension': int(params['decoder']['seed']['w'].shape[0] if local
                                else params['decoder'][0]['w'].shape[0]),
        'feature_dim': GRID_NT * GRID_NF if local else int(params['decoder'][-1]['b'].shape[0]),
        'decoder_parameters': count(decoder_arrays),
        'decoder_float32_payload_bytes': size(decoder_arrays),
        'encoder_parameters_excluded_from_decoder_deployment': count(encoder_arrays),
        'encoder_float32_payload_bytes_excluded': size(encoder_arrays),
        'full_model_float32_payload_bytes': size(all_arrays),
        'decoder_tensor_count': len(decoder_arrays),
        'dtype': 'float32',
        'serialized_file_bytes_included': False,
        'local_grid_shape': [GRID_NT, GRID_NF + 1] if local else None,
        'local_seed_shape': list(LOCAL_SEED_SHAPE) if local else None,
        'local_progressive_grids': [[16, 9], [32, 17], [64, 33]] if local else None,
        'fixed_position_channels': ['time', 'frequency', 'Wilson_phase_parity',
                                    'Wilson_modulation_sign', 'active_site'] if local else [],
        'fixed_position_channels_storage': 'Reconstructed from declared grid; no learned pixelwise array',
        'intermediate_position_phase_convention': 'Nearest final-grid site' if local else None,
        'local_padding': 'SAME zero padding' if local else None,
        'final_activation': 'linear',
        'logvar_clip': [LOGVAR_MIN, LOGVAR_MAX],
        'initialization_seed_offset': INIT_SEED_OFFSET,
    }
