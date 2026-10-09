"""Independent checks of the study's finite-bank evidence calculation."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp

from bank_math import (
    finite_bank_log_bayes_factor,
    gaussian_amplitude_log_bayes_factor,
    normalized_trapezoid_weights,
)


@pytest.mark.parametrize("b,q,sigma", [(0.0, 1.2, 0.7), (2.3, 4.1, 0.7), (-2.3, 4.1, 0.7), (0.5, 0.01, 2.0)])
def test_amplitude_integral_against_independent_quadrature(b, q, sigma):
    # Numerical integration of the normalized amplitude prior, independently
    # of the closed form used in the implementation.
    def integrand(a):
        exponent = a * b - 0.5 * a * a * (q + sigma**-2)
        return np.exp(exponent) / (np.sqrt(2 * np.pi) * sigma)

    integral, error = quad(integrand, -np.inf, np.inf, epsabs=1e-11, epsrel=1e-11)
    assert error < 1e-9
    np.testing.assert_allclose(
        gaussian_amplitude_log_bayes_factor(b, q, sigma), np.log(integral),
        rtol=1e-11, atol=1e-11,
    )


def test_direct_sum_and_leading_case_axes():
    b = np.array([[[0.2, 1.5, -0.7], [1.1, -0.3, 0.0]], [[-0.4, 0.2, 1.0], [0.1, 0.8, -0.6]]])
    q = np.array([[0.5, 1.0, 1.5], [2.0, 1.2, 0.3]])
    template_weights = np.array([2.0, 3.0])
    nuisance_weights = np.array([1.0, 4.0, 2.0])
    sigma = 0.8
    # Direct arithmetic (not logsumexp or another call to the analytic helper).
    ratio = np.exp(sigma**2 * b**2 / (2 * (1 + sigma**2 * q))) / np.sqrt(1 + sigma**2 * q)
    expected = np.log(np.sum(ratio * (template_weights / 5)[None, :, None] * (nuisance_weights / 7)[None, None, :], axis=(1, 2)))
    actual = finite_bank_log_bayes_factor(b, q, sigma, template_weights, nuisance_weights)
    assert actual.shape == (2,)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_duplicate_template_split_weight_invariance():
    b = np.array([[0.2, 1.5], [1.1, -0.3]])
    q = np.array([[0.5, 1.0], [2.0, 1.2]])
    original = finite_bank_log_bayes_factor(b, q, 0.8, [0.4, 0.6])
    split = finite_bank_log_bayes_factor(b[[0, 0, 1]], q[[0, 0, 1]], 0.8, [0.1, 0.3, 0.6])
    np.testing.assert_allclose(split, original, rtol=0, atol=2e-15)


def test_streamed_template_chunks_preserve_global_prior_mass():
    rng = np.random.default_rng(318)
    b = rng.normal(size=(3, 17, 11))
    q = rng.uniform(0.2, 3.0, size=(17, 11))
    weights = rng.uniform(0.1, 2.0, size=17)
    weights /= weights.sum()
    whole = finite_bank_log_bayes_factor(b, q, 0.9, weights)
    parts = []
    for indices in np.array_split(np.arange(17), 4):
        conditional = finite_bank_log_bayes_factor(
            b[:, indices], q[indices], 0.9, weights[indices]
        )
        parts.append(conditional + np.log(weights[indices].sum()))
    streamed = logsumexp(parts, axis=0)
    np.testing.assert_allclose(streamed, whole, rtol=0, atol=1e-15)


def test_time_grid_against_continuous_numerical_integral():
    # A varying likelihood with a genuinely independent continuous integral.
    # This checks the normalized interval convention as well as endpoint mass.
    sigma, q = 0.8, 3.0

    def ratio(t):
        b = 2.5 * np.cos(7.0 * t) + 0.2 * t
        return np.exp(sigma**2 * b**2 / (2 * (1 + sigma**2 * q))) / np.sqrt(1 + sigma**2 * q)

    expected_integral, _ = quad(ratio, -0.25, 0.25, epsabs=1e-11, epsrel=1e-11)
    time = np.linspace(-0.25, 0.25, 4097)
    b = 2.5 * np.cos(7.0 * time) + 0.2 * time
    actual = finite_bank_log_bayes_factor(
        b[None, :], np.full((1, time.size), q), sigma,
        nuisance_weights=normalized_trapezoid_weights(time),
    )
    np.testing.assert_allclose(actual, np.log(expected_integral / 0.5), atol=1e-8)


def test_zero_signal_and_normalized_nonuniform_time_quadrature():
    time = np.array([-0.25, -0.1, 0.0, 0.2, 0.25])
    weights = normalized_trapezoid_weights(time)
    np.testing.assert_allclose(weights.sum(), 1.0, rtol=0, atol=1e-15)
    # A constant likelihood must integrate to itself, even on a nonuniform
    # time grid and with arbitrary unnormalized template weights.
    log_bf = finite_bank_log_bayes_factor(np.zeros((3, 5)), np.zeros((3, 5)), 1e-22, [2, 0, 4], weights)
    np.testing.assert_allclose(log_bf, 0.0, rtol=0, atol=1e-15)
    constant = finite_bank_log_bayes_factor(np.ones((3, 5)), np.full((3, 5), 2.0), 0.7, [2, 0, 4], weights)
    np.testing.assert_allclose(constant, gaussian_amplitude_log_bayes_factor(1.0, 2.0, 0.7), rtol=0, atol=1e-15)


def test_uniform_time_interval_and_periodic_polarization_weights():
    time = np.linspace(-0.25, 0.25, 17)
    time_weights = normalized_trapezoid_weights(time)
    np.testing.assert_allclose(time_weights[[0, -1]], [1 / 32, 1 / 32])
    np.testing.assert_allclose(time_weights[1:-1], np.full(15, 1 / 16))
    polarization_weights = np.full(8, 1 / 8)  # periodic grid excludes endpoint
    nuisance_weights = np.outer(time_weights, polarization_weights).ravel()
    result = finite_bank_log_bayes_factor(np.zeros((2, nuisance_weights.size)), np.zeros((2, nuisance_weights.size)), 1.0, nuisance_weights=nuisance_weights)
    np.testing.assert_allclose(result, 0.0, atol=1e-15)


def test_physical_strain_unit_rescaling_invariance():
    # Changing the amplitude coordinate and inverse-changing template units
    # preserves the normalized evidence.
    b = np.array([[1.5, -0.4]])
    q = np.array([[0.5, 2.0]])
    expected = finite_bank_log_bayes_factor(b, q, 0.8)
    actual = finite_bank_log_bayes_factor(b * 1e22, q * 1e44, 0.8e-22)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("weights", [[-1, 2], [0, 0], [np.nan, 1], [1, 2, 3]])
def test_invalid_template_priors_rejected(weights):
    with pytest.raises(ValueError):
        finite_bank_log_bayes_factor(np.zeros((2, 3)), np.ones((2, 3)), 1.0, template_weights=weights)


@pytest.mark.parametrize("grid", [[], [0, 0], [1, 0], [0, np.inf], [[0, 1]]])
def test_invalid_time_grids_rejected(grid):
    with pytest.raises(ValueError):
        normalized_trapezoid_weights(grid)


def test_invalid_sufficient_statistics_rejected():
    for b, q, sigma in [(0, -1, 1), (np.inf, 1, 1), (0, 1, 0), (0, 1, np.nan)]:
        with pytest.raises(ValueError):
            gaussian_amplitude_log_bayes_factor(b, q, sigma)
