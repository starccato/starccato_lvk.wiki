"""Normalized finite-template evidence with an analytic amplitude integral.

This development study compares reconstructions of the same finite template
bank. It does not assign a continuous prior to PCA or VAE coordinates.
The noise likelihood and its inner product are supplied by the experiment.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def gaussian_amplitude_log_bayes_factor(b, q, amplitude_sigma):
    """Integrate ``exp(A*b - A**2*q/2)`` over ``A ~ N(0, sigma**2)``.

    ``b = (data | template)`` and ``q = (template | template)`` may have
    broadcastable shapes. The result is relative to the same noise model.
    The signed Gaussian prior includes both signs exactly once.
    """
    sigma = float(amplitude_sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("amplitude_sigma must be finite and positive")
    b, q = np.broadcast_arrays(
        np.asarray(b, dtype=np.float64), np.asarray(q, dtype=np.float64)
    )
    if not np.all(np.isfinite(b)) or not np.all(np.isfinite(q)):
        raise ValueError("b and q must be finite")
    if np.any(q < 0):
        raise ValueError("template squared norm q must be nonnegative")
    # Scale before squaring: physical strain units can make b and q large.
    scaled_q = (sigma * np.sqrt(q)) ** 2
    scaled_b = sigma * b
    return -0.5 * np.log1p(scaled_q) + 0.5 * scaled_b**2 / (1 + scaled_q)


def normalized_trapezoid_weights(grid):
    """Weights for a normalized uniform prior over a strictly increasing grid.

    The first and last points define the integration interval. Nonuniform
    grids are allowed; the two endpoint weights are half their adjacent
    intervals. A single point represents a fixed nuisance parameter.
    """
    grid = np.asarray(grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)):
        raise ValueError("grid must be a nonempty finite one-dimensional array")
    if grid.size == 1:
        return np.ones(1)
    gaps = np.diff(grid)
    if np.any(gaps <= 0):
        raise ValueError("grid must be strictly increasing")
    weights = np.empty_like(grid)
    weights[0], weights[-1] = gaps[0] / 2, gaps[-1] / 2
    weights[1:-1] = (gaps[:-1] + gaps[1:]) / 2
    return weights / (grid[-1] - grid[0])


def _normalized_weights(weights, size, name):
    if weights is None:
        return np.full(size, 1 / size)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"{name} must have positive finite total weight")
    return weights / total


def finite_bank_log_bayes_factor(
    b,
    q,
    amplitude_sigma,
    template_weights=None,
    nuisance_weights=None,
):
    """Sum amplitude-marginal likelihood ratios over a fixed finite bank.

    After broadcasting, the final two axes are ``(template, nuisance)``.
    Leading axes, such as separate injected/noise cases, are retained.
    Weights define independent normalized template and nuisance priors.
    Flatten a time/polarization product grid into the nuisance axis and pass
    the corresponding outer-product weights. Uniform weights are the default.
    """
    log_bf = gaussian_amplitude_log_bayes_factor(b, q, amplitude_sigma)
    if log_bf.ndim < 2 or 0 in log_bf.shape[-2:]:
        raise ValueError("b and q must broadcast to template x nuisance axes")
    template_prior = _normalized_weights(
        template_weights, log_bf.shape[-2], "template_weights"
    )
    nuisance_prior = _normalized_weights(
        nuisance_weights, log_bf.shape[-1], "nuisance_weights"
    )
    with np.errstate(divide="ignore"):
        log_prior = np.log(template_prior[:, None]) + np.log(
            nuisance_prior[None, :]
        )
    return logsumexp(log_bf + log_prior, axis=(-2, -1))
