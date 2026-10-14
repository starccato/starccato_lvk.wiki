"""Check the actual custom JAXNS path against a fixed exact Gaussian target."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from .common import DEFAULT_OUT, write_json, sha
from .gaussian_evidence_audit import dense_exact, nested

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from .sampling import run_nested
import covariance_slice_sampler


def run():
    jax.config.update('jax_enable_x64', True)
    rng = np.random.default_rng(9318)
    basis = rng.normal(size=(12, 2))
    basis /= np.linalg.norm(basis, axis=0)
    basis *= 1.8
    signal = basis@np.array([1., -1.5])
    signal *= 8/np.linalg.norm(signal)
    data = rng.normal(size=12)+signal
    b, g = jnp.asarray(basis.T@data), jnp.asarray(basis.T@basis)
    def model():
        z = numpyro.sample('latent', dist.Normal(jnp.zeros(2), jnp.ones(2)).to_event(1))
        numpyro.factor('likelihood', z@b-.5*z@g@z)
    exact = dense_exact(data, np.zeros(12), basis)
    rows = []
    output = DEFAULT_OUT/'normalization_audit'/'actual_sampler_reference.json'
    for live in (200, 800):
        for seed in (501, 502, 503):
            start = time.monotonic()
            diagnostics, _ = run_nested(model, seed, live, 10, .03, 30000)
            rows.append(dict(sampler='custom_jaxns', live=live, seed=seed,
                             diagnostics=diagnostics, seconds=time.monotonic()-start,
                             error_from_exact=diagnostics['logZ']-exact))
            write_json(output, dict(exact=exact, rows=rows,
                                    proposal_sha256=sha(covariance_slice_sampler.__file__)))
    for seed in (601, 602, 603):
        result = nested(data, np.zeros(12), basis, marginal_scale=False, seed=seed, nlive=800)
        rows.append(dict(sampler='dynesty', live=800, seed=seed,
                         result=result, error_from_exact=result['logz']-exact))
        write_json(output, dict(exact=exact, rows=rows,
                                proposal_sha256=sha(covariance_slice_sampler.__file__)))
    print(json.dumps(dict(exact=exact, rows=rows), indent=2))


if __name__ == '__main__':
    run()
