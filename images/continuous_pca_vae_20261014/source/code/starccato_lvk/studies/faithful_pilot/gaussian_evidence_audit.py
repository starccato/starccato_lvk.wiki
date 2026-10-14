"""Independent, fixed-nuisance Gaussian PCA evidence benchmark.

Run as ``python -m faithful_pilot.gaussian_evidence_audit`` from studies/.
This deliberately uses dense linear algebra and Dynesty, not the JAX study
target, so it can detect determinant and prior-normalization errors.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from dynesty import NestedSampler
from scipy.integrate import quad
from scipy.special import ndtri
from scipy.stats import invgamma

from .likelihood import gaussian_coefficients, noise_relative_loglike
from .common import DEFAULT_OUT, write_json


def gram_products(data, mean, basis):
    columns = np.column_stack([mean, basis])
    return columns.T @ data, columns.T @ columns


def dense_exact(data, mean, basis):
    covariance = np.eye(len(data)) + basis @ basis.T
    chol = np.linalg.cholesky(covariance)
    logdet = 2*np.log(np.diag(chol)).sum()
    residual = data - mean
    whitened = np.linalg.solve(chol, residual)
    return float(-.5 * (whitened @ whitened
                          + logdet - data @ data))


def scale_integral(data, mean, basis, shape=100., scale=99.):
    """Integrate the exact Gaussian coefficient evidence over p(eta|d,N)."""
    products, gram = gram_products(data, mean, basis)
    dd, bins = data @ data, len(data) // 2
    posterior_shape, posterior_scale = shape + bins, scale + dd / 2
    def integrand(log_eta):
        eta = np.exp(log_eta)
        logz, _, _ = gaussian_coefficients(products / eta, gram / eta)
        return np.exp(logz + invgamma.logpdf(eta, posterior_shape,
                                             scale=posterior_scale) + log_eta)
    value = quad(integrand, -8, 8, epsrel=1e-10, limit=200)[0]
    return float(np.log(value))


def nested(data, mean, basis, *, marginal_scale, seed, nlive=400):
    products, gram = gram_products(data, mean, basis)
    dd, bins = data @ data, len(data) // 2
    def loglike(z):
        alpha = np.r_[1., z]
        delta = alpha @ products - .5 * alpha @ gram @ alpha
        return (noise_relative_loglike(delta, dd, bins) if marginal_scale else delta)
    start = time.monotonic()
    sampler = NestedSampler(loglike, ndtri, len(basis.T), nlive=nlive,
                            rstate=np.random.default_rng(seed), bound="multi",
                            sample="rwalk")
    sampler.run_nested(dlogz=.03, print_progress=False)
    result = sampler.results
    weights = np.exp(result.logwt - result.logz[-1])
    return dict(logz=float(result.logz[-1]), logzerr=float(result.logzerr[-1]),
                posterior_mean=(weights @ result.samples).tolist(),
                seconds=time.monotonic() - start, calls=int(np.sum(result.ncall)))


def run():
    rng = np.random.default_rng(719)
    rows = []
    for rho, geometry, difficult in [(0, "balanced", False), (4, "balanced", False),
                                      (8, "weak", False), (16, "weak", True)]:
        # Twelve independent real coordinates represent six complex Whittle bins.
        basis = rng.normal(size=(12, 2))
        basis /= np.linalg.norm(basis, axis=0)
        basis *= 1.8
        if geometry == "weak":
            basis[6:] *= .25
        mean = np.zeros(12)
        if difficult:
            mean = rng.normal(size=12) * .2
        truth = mean + basis @ np.array([1.0, -1.5])
        truth *= rho / np.linalg.norm(truth) if rho else 0.
        data = rng.normal(size=12) + truth
        products, gram = gram_products(data, mean, basis)
        fixed_analytic = gaussian_coefficients(products, gram)[0]
        fixed_dense = dense_exact(data, mean, basis)
        scale_analytic = scale_integral(data, mean, basis)
        rows.append(dict(rho=rho, geometry=geometry, difficult=difficult,
                         fixed_analytic=fixed_analytic, fixed_dense=fixed_dense,
                         scale_analytic=scale_analytic,
                         fixed_ns=[nested(data, mean, basis, marginal_scale=False,
                                          seed=seed) for seed in [101, 202]],
                         scale_ns=[nested(data, mean, basis, marginal_scale=True,
                                          seed=seed) for seed in [303, 404]]))
    output = Path(DEFAULT_OUT) / "normalization_audit" / "gaussian_evidence_audit.json"
    write_json(output, rows)
    print(json.dumps(dict(output=str(output), cases=len(rows)), indent=2))


if __name__ == "__main__":
    run()
