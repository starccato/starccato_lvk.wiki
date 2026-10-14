"""Development evidence with original weighted samples and explicit validity."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
import time
from types import SimpleNamespace

import jax
import numpy as np
from scipy.special import logsumexp

from .common import (check_hash, object_sha, read_json, save_npz, sha, verify, write_json)


def run_nested(model, seed, nlive, slices, dlogz, budget):
    """Use the existing study sampler, retaining weighted rather than just resampled draws."""
    import jax.numpy as jnp
    from numpyro.contrib.nested_sampling import NestedSampler
    import numpyro.contrib.nested_sampling as ns_module
    from covariance_slice_sampler import CovarianceSliceSampler
    from starccato_lvk.analysis.jim_likelihood import _nested_diagnostics

    original = ns_module.DefaultNestedSampler
    def factory(*args, **kwargs):
        nested = original(*args, **kwargs)
        old = nested._nested_sampler.sampler
        nested._nested_sampler.sampler = CovarianceSliceSampler(
            model=old.model, num_slices=old.model.U_ndims*slices,
            num_phantom_save=old.num_phantom_save, midpoint_shrink=False, perfect=True)
        return nested
    ns_module.DefaultNestedSampler = factory
    try:
        sampler = NestedSampler(model, constructor_kwargs=dict(num_live_points=nlive,
            max_samples=budget, gradient_guided=False, difficult_model=True, verbose=False),
            termination_kwargs=dict(dlogZ=dlogz, max_samples=budget))
        sampler.run(jax.random.PRNGKey(seed))
        result = sampler._results
        diagnostics = _nested_diagnostics(result, dlogz=dlogz)
        draws, weights = sampler.get_weighted_samples()
        n = int(result.total_num_samples)
        samples = {key: np.asarray(value)[:n] for key, value in draws.items()}
        weights = np.asarray(weights)[:n]
        if not np.isfinite(logsumexp(weights)):
            raise FloatingPointError("No finite posterior mass")
        samples["log_weights"] = weights-logsumexp(weights)
        samples["log_likelihood"] = np.asarray(result.log_L_samples)[:n]
        diagnostics["posterior_weight_ess"] = float(np.exp(-logsumexp(2*samples["log_weights"])))
        diagnostics["max_posterior_weight"] = float(np.exp(samples["log_weights"].max()))
        diagnostics["converged"] = diagnostics["converged"] and not diagnostics["sample_budget_reached"]
        return diagnostics, samples
    finally:
        ns_module.DefaultNestedSampler = original


def load_projection(out, case):
    out = Path(out)
    entry = read_json(out / "preflight_index.json")[case["id"]]
    path = out / entry["path"]
    check_hash(path, entry["sha256"])
    record = read_json(path)
    if not record["passed"] or record["manifest_sha256"] != sha(out / "manifest.json"):
        raise ValueError("Projection has not passed parity for these frozen inputs")
    path = out / record["artifact_path"]
    check_hash(path, record["artifact_sha256"])
    projections = {}
    with np.load(path) as a:
        for d in ["H1", "L1"]:
            segment = SimpleNamespace(data=a[d+"_data"], frequency=a[d+"_frequency"],
                weight=a[d+"_weight"], dd=float(np.sum(abs(a[d+"_data"])**2*a[d+"_weight"])),
                start_seconds=float(a[d+"_start_seconds"]), fs=4096, nfft=16384)
            projections[d] = SimpleNamespace(root=a[d+"_root"], table=a[d+"_table"],
                first=int(a[d+"_first"]), spacing=float(a[d+"_spacing"]), segment=segment, times=a["time"])
    return projections, record


def sample_development(out, index, family, dimension, training_seed=0, repeat=0,
                       common_amplitude=False, sampled_gaussian=False, nlive=None):
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from .inference import build_target
    from .models import load_linear
    from .preflight import freeze_preflight
    from .train import load_vae
    from . import inference, likelihood
    import covariance_slice_sampler
    out = Path(out)
    verify(out)
    cfg = read_json(out / "protocol.json")
    case = freeze_preflight(out)["cases"][index]
    projections, projection_record = load_projection(out, case)
    linear, decoder, weights = None, None, None
    if family == "vae":
        decision = out / f"extension_d{dimension}.json"
        updates = 16000 if decision.exists() and read_json(decision)["extend_all_seeds"] else 8000
        fit_path = out / "models" / f"vae_d{dimension}_seed{training_seed}" / f"fit_{updates}.json"
        model, params, metadata = load_vae(out, fit_path)
        if metadata["smoke"]:
            raise ValueError("Smoke checkpoint cannot supply scientific evidence")
        decoder = lambda z: model.apply({"params": params}, z[None], method=model.generate)[0]
        model_digest = metadata["artifact_sha256"]
    else:
        linear, metadata = load_linear(out / "models" / f"{family}_d{dimension}.npz")
        model_digest = metadata["artifact_sha256"]
    target, properties = build_target(projections, projection_record["response"], cfg,
        linear=linear, decoder=decoder, latent_dimension=dimension,
        common_amplitude=common_amplitude, sampled_gaussian=sampled_gaussian)
    evidence = cfg["evidence"]
    live = evidence["nlive"] if nlive is None else nlive
    if live < 20 or repeat < 0:
        raise ValueError("Invalid development sampling configuration")
    seed = cfg["seed"]+index*1000+repeat*10+100000
    identity = dict(case=case, family=family, dimension=dimension, training_seed=training_seed,
        repeat=repeat, seed=seed, nlive=live, slices=evidence["slices"], dlogz=evidence["dlogz"],
        max_samples=evidence["max_samples"], properties=properties, model_sha256=model_digest,
        projection_sha256=projection_record["artifact_sha256"], manifest_sha256=sha(out / "manifest.json"),
        implementation_sha256=object_sha({"sampling":sha(__file__), "target":sha(inference.__file__), "projection":sha(likelihood.__file__),
                                          "proposal":sha(covariance_slice_sampler.__file__)}),
        proposal_sha256=sha(covariance_slice_sampler.__file__),
        versions={p:importlib.metadata.version(p) for p in ['jax','jaxlib','numpyro','jaxns','numpy','scipy']})
    digest = object_sha(identity)
    base = out / "development_evidence" / digest[:20]
    if base.with_suffix(".json").exists():
        record = read_json(base.with_suffix(".json"))
        if record["identity"] != identity:
            raise ValueError("Evidence identity collision")
        check_hash(base.with_suffix(".npz"), record["samples_sha256"])
        return record
    start = time.monotonic()
    write_json(base.with_suffix(".running.json"), dict(identity=identity, state="running"))
    try:
        diagnostics, samples = run_nested(target, seed, live, evidence["slices"], evidence["dlogz"], evidence["max_samples"])
        save_npz(base.with_suffix(".npz"), **samples)
        record = dict(identity=identity, diagnostics=diagnostics, seconds=time.monotonic()-start,
                      log_bayes_factor_signal_noise=diagnostics["logZ"],
                      log_bayes_factor_error=diagnostics["logZ_err"],
                      absolute_log_evidence_signal=None,
                      samples_sha256=sha(base.with_suffix(".npz")),
                      state="sampler_converged" if diagnostics["converged"] else "incomplete",
                      independently_validated=False,
                      meaning="logZ is the integral of the noise-relative target, i.e. log B(signal/noise); absolute signal evidence not computed. Independent validation pending.")
        write_json(base.with_suffix(".json"), record)
        write_json(base.with_suffix(".running.json"), dict(identity=identity, state=record["state"]))
        return record
    except Exception as error:
        write_json(base.with_suffix(".failure.json"), dict(identity=identity, seconds=time.monotonic()-start, error=repr(error)))
        write_json(base.with_suffix(".running.json"), dict(identity=identity, state="failed"))
        raise
