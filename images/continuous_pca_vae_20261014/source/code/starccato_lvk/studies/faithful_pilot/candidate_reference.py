"""Bounded same-target repeats of the corrected continuous-prior likelihood.

Every attempted target stays separate. The incomplete full reference set cannot
release model selection, calibration or evaluation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from .common import read_json, write_json, save_npz, sha, object_sha, WORKSPACE
from .candidate_gate import target_fingerprint


def load_metric(out, case, detector, kind):
    path = out/"preflight_metrics"/f"{case['id']}_{detector}_{kind}.npz"
    meta = read_json(path.with_suffix(".json"))
    if meta["artifact_sha256"] != sha(path) or not meta["audit"]["passed"]:
        raise ValueError("Unvalidated or modified metric")
    if meta["configuration_sha256"] != sha(out/"resolved_config.json"):
        raise ValueError("Metric belongs to another configuration")
    with np.load(path) as a:
        p = SimpleNamespace(root=a["root"], table=a["b"], gram_table=a["g"],
                            first=int(a["first"]), spacing=float(a["spacing"]),
                            gram_first=int(a["gfirst"]), gram_spacing=float(a["gspacing"]),
                            dd=float(a["dd"]), segment=SimpleNamespace(data=np.zeros(int(a["bins"]))))
    return p, meta


def targets(out):
    cfg = read_json(out/"resolved_config.json")
    candidates = [r for r in read_json(out/"model_selection.json")["considered"] if r["shortlisted"]]
    cases = read_json(out/"reference_cases.json")
    records = []
    for case in cases:
        for model in candidates:
            records.append(dict(case=case, kind="signal", detector=None, model=model))
        for detector in ["H1", "L1"]:
            records.append(dict(case=case, kind="glitch", detector=detector,
                                model=dict(family="pca_gaussian", dimension=8, seed=0, model_sha256=cfg["glitch"]["sha256"])))
    for record in records:
        metric_hashes = {}
        for name in [record["detector"]] if record["detector"] else ["H1", "L1"]:
            p = out/"preflight_metrics"/f"{record['case']['id']}_{name}_{record['kind']}.npz"
            metric_hashes[name] = sha(p)
        record["target_fingerprint"] = target_fingerprint(data=dict(case=record["case"], metrics=metric_hashes),
            psd=cfg["split_identities"]["development.json"], model=record["model"]["model_sha256"],
            conditioning=cfg["conditioning"], priors=dict(amplitude=cfg["amplitude_prior"], nuisance=cfg["nuisance_priors"], glitch=cfg["glitch"]),
            hypothesis=record["kind"]+str(record["detector"]), source=cfg["source_sha256"], precision=cfg["numerical"]["precision"])
    # Fixed metadata priority: high-SNR geometry first, then other cases. This
    # cannot prefer a model based on evidence or observed score.
    return sorted(records, key=lambda r: (0 if r["case"]["category"] == "signal" and r["case"]["snr"] == 12 else 1,
                                          r["case"]["id"], r["kind"], r["model"]["family"], r["model"]["dimension"], str(r["detector"])))


def make_target(out, record, sampled_gaussian=False):
    import jax
    import jax.numpy as jnp
    from .models import load_linear, LinearPrior
    from .train import load_vae
    from .window_metric import build_window_target
    from .common import DEFAULT_OUT
    jax.config.update("jax_enable_x64", True)
    cfg = read_json(out/"resolved_config.json")
    model_record = record["model"]
    projections, meta = {}, None
    for name in [record["detector"]] if record["detector"] else ["H1", "L1"]:
        projections[name], meta = load_metric(out, record["case"], name, record["kind"])
    linear, decoder = None, None
    if record["kind"] == "glitch":
        with np.load(Path(cfg["glitch"]["path"])) as a:
            linear = LinearPrior(a["mean"], a["basis"], "normal", np.full(8, -np.inf), np.full(8, np.inf))
    elif model_record["family"] == "vae":
        d = model_record["dimension"]
        updates = 16000 if read_json(DEFAULT_OUT/f"extension_d{d}.json")["extend_all_seeds"] else 8000
        model, params, _ = load_vae(DEFAULT_OUT, DEFAULT_OUT/f"models/vae_d{d}_seed{model_record['seed']}/fit_{updates}.json")
        if {str(p.dtype) for p in jax.tree.leaves(params)} != {"float32"}:
            raise ValueError("Checkpoint precision changed")
        decoder = lambda z: model.apply({"params": params}, z[None], method=model.generate)[0]
    else:
        linear, _ = load_linear(DEFAULT_OUT/f"models/{model_record['family']}_d{model_record['dimension']}.npz")
    model, props = build_window_target(projections, meta["response"], cfg["historical_contract"], linear=linear, decoder=decoder,
                                       latent_dimension=model_record["dimension"], detector=record["detector"], sampled_gaussian=sampled_gaussian)
    return model, props, projections, linear


def dynesty_functions(model, properties, projections, linear, cfg):
    """Distinct integrator; normalized physical priors match NumPyro exactly."""
    import jax
    import jax.numpy as jnp
    from numpyro.infer.util import log_density
    from scipy.special import ndtri, gammainccinv
    coherent, analytic, dimension = properties["coherent"], properties["analytic_gaussian_coefficients"], properties["dimension"]
    names = ["amplitude", "time"] + (["psi"] if coherent else [])
    if analytic: names += ["eta_"+d for d in projections]
    ndim = len(names) + (0 if analytic else dimension)
    def transform(u):
        u = np.clip(u, np.nextafter(0., 1.), np.nextafter(1., 0.))
        values = [float(-ndtri((1-u[0])/2)) if coherent else float(ndtri(u[0])), -.01+.02*u[1]]
        at = 2
        if coherent: values.append(np.pi*u[at]); at += 1
        if analytic:
            for p in projections.values():
                shape = cfg["noise_scale_prior"]["shape"]+len(p.segment.data)
                rate = cfg["noise_scale_prior"]["scale"]+p.dd/2
                values.append(rate/gammainccinv(shape, u[at])); at += 1
        else:
            z = linear.lower+u[at:]*(linear.upper-linear.lower) if linear is not None and linear.prior == "uniform" else ndtri(u[at:])
            values.extend(z)
        return np.array(values)
    @jax.jit
    def factor(x):
        params = {n: x[i] for i, n in enumerate(names)}
        if not analytic: params["latent"] = x[len(names):]
        _, trace = log_density(model, (), {}, params)
        site = trace["noise_relative_log_likelihood"]
        return site["fn"].log_prob(site["value"]).sum()
    def likelihood(x):
        if not np.isfinite(x).all(): return -np.inf
        value = float(factor(jnp.asarray(x)))
        return value if np.isfinite(value) else -np.inf
    return transform, likelihood, ndim, names


def worker(out, task_file):
    task = read_json(task_file)
    record, profile = task["target"], task["profile"]
    started = time.monotonic()
    model, properties, projections, linear = make_target(out, record, task.get("sampled_gaussian", False))
    prefix = out/"reference_attempts"/task["attempt_id"]
    if task["method"] == "jaxns":
        from .sampling import run_nested
        diagnostic, samples = run_nested(model, task["seed"], profile["nlive"], profile["slices"], profile["dlogz"], profile["max_samples"])
        value, error, complete = diagnostic["logZ"], diagnostic["logZ_err"], diagnostic["converged"]
    else:
        from dynesty import NestedSampler
        from scipy.special import logsumexp
        cfg = read_json(out/"resolved_config.json")["historical_contract"]
        prior, likelihood, ndim, names = dynesty_functions(model, properties, projections, linear, cfg)
        sampler = NestedSampler(likelihood, prior, ndim, nlive=profile["nlive"], bound="multi", sample="rwalk",
                                periodic=[2] if properties["coherent"] else None, walks=40,
                                rstate=np.random.default_rng(task["seed"]))
        sampler.run_nested(dlogz=profile["dlogz"], maxiter=profile["max_samples"], print_progress=False)
        result = sampler.results
        samples = {n: result.samples[:, i] for i, n in enumerate(names)}
        if not properties["analytic_gaussian_coefficients"]: samples["latent"] = result.samples[:, len(names):]
        samples["log_weights"] = result.logwt-logsumexp(result.logwt)
        samples["log_likelihood"] = result.logl
        value, error = float(result.logz[-1]), float(result.logzerr[-1])
        complete = len(result.samples) < profile["max_samples"]
        diagnostic = dict(logZ=value, logZ_err=error, calls=int(result.ncall.sum()), converged=complete)
    save_npz(prefix.with_suffix(".npz"), **samples)
    result = dict(target_fingerprint=record["target_fingerprint"], attempt_id=task["attempt_id"],
                  integration_method=task["method"], seed=task["seed"], profile=profile, properties=properties,
                  state="complete" if complete else "incomplete", log_bayes_factor=value, error=error,
                  seconds=time.monotonic()-started, diagnostics=diagnostic,
                  posterior_path=str(prefix.with_suffix(".npz")), posterior_sha256=sha(prefix.with_suffix(".npz")),
                  likelihood_validated=True, mode_coverage_checked=False,
                  direct_error=max(load_metric(out, record["case"], d, record["kind"])[1]["audit"]["maximum_direct_loglike_error"] for d in projections),
                  refinement_error=None, meaning="Numerical candidate reference; not a ranking or a validated release")
    write_json(prefix.with_suffix(".json"), result)
    print(f"{task['attempt_id']}: log B={value:.6f} +/- {error:.6f}, {result['seconds']:.1f}s", flush=True)


def reference(out):
    from .continuous import check_study, table
    from .candidate_gate import full_odds_gate
    cfg = check_study(out)
    pre = read_json(out/"preflight.json")
    if not pre["passed"]:
        return dict(status="blocked", reasons=pre["reasons"])
    tasks = targets(out)
    write_json(out/"reference_targets.json", tasks)
    started = time.monotonic()
    previous_attempt_seconds = sum(read_json(p).get("seconds", 0.) for p in (out/"reference_attempts").glob("*.json") if not p.name.endswith(".task.json"))
    remaining_budget = cfg["resources"]["local_wall_seconds"]-pre["seconds"]-sum(cfg["resources"].get("previous_preflight_seconds", {}).values())-previous_attempt_seconds
    attempts = []
    stop = False
    # Repeats, refinement and one distinct integration check for each target.
    profiles = cfg["numerical"]["profiles"]
    schedules = [("jaxns", p, rep) for p in profiles for rep in range(p["repeats"])]
    schedules += [("dynesty", profiles[1], 0)]
    for ti, target in enumerate(tasks):
        for ai, (method, profile, repeat) in enumerate(schedules):
            identity = dict(target=target["target_fingerprint"], method=method, profile=profile, repeat=repeat)
            task = dict(target=target, profile=profile, method=method, seed=2026101405+ti*100+ai,
                        attempt_id=object_sha(identity)[:24])
            dest = out/"reference_attempts"/task["attempt_id"]
            if dest.with_suffix(".json").exists():
                result = read_json(dest.with_suffix(".json"))
                if result.get("posterior_path"):
                    if sha(Path(result["posterior_path"])) != result["posterior_sha256"]: raise ValueError("Posterior changed")
                attempts.append(result); continue
            elapsed = time.monotonic()-started
            if elapsed >= remaining_budget:
                stop = True; break
            task_file = dest.with_suffix(".task.json"); write_json(task_file, task)
            cap = min(cfg["resources"]["per_attempt_wall_seconds"], remaining_budget-elapsed)
            with dest.with_suffix(".log").open("w") as log:
                try:
                    subprocess.run([sys.executable, "-m", "studies.faithful_pilot.candidate_reference", "--worker", str(out), str(task_file)],
                                   cwd=WORKSPACE/"starccato_lvk", stdout=log, stderr=subprocess.STDOUT, check=True, timeout=cap)
                    result = read_json(dest.with_suffix(".json"))
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                    result = dict(target_fingerprint=target["target_fingerprint"], attempt_id=task["attempt_id"],
                                  integration_method=method, seed=task["seed"], profile=profile, state="failed",
                                  error_reason=str(error), seconds=time.monotonic()-started-elapsed)
                    write_json(dest.with_suffix(".json"), result)
            attempts.append(result)
            print(f"reference {ti+1}/{len(tasks)} {method} live{profile['nlive']}: {result['state']} error={result.get('error')}", flush=True)
        if stop: break
    grouped = {}
    for a in attempts: grouped.setdefault(a["target_fingerprint"], []).append(a)
    # Missing deterministic refinement or checked mode coverage remains a failure.
    # Never turn attractive repeated values into a certified passing record.
    normalized = [{**a, "refinement_error": a.get("refinement_error") if a.get("refinement_error") is not None else float("nan")} for a in attempts]
    grouped = {k: [a for a in normalized if a["target_fingerprint"] == k] for k in grouped}
    gate = full_odds_gate([t["target_fingerprint"] for t in tasks], grouped,
                          tolerance=cfg["numerical"]["reference_disagreement"], reference_error=cfg["numerical"]["final_evidence_error"])
    result = dict(status="numerically unresolved", passed=gate["passed"], required_targets=len(tasks),
                  attempted_targets=len(grouped), attempts=len(attempts), seconds=time.monotonic()-started,
                  gate=gate, evaluation_scores_opened=False, reason="bounded references; incomplete terms, precision/refinement/mode gates remain")
    write_json(out/"numerical_gate.json", result)
    table(out/"raw_evidence_attempts.csv", [dict(target=a["target_fingerprint"], method=a["integration_method"], seed=a["seed"],
                                                  nlive=a["profile"]["nlive"], state=a["state"], log_bayes_factor=a.get("log_bayes_factor", ""),
                                                  error=a.get("error", ""), seconds=a["seconds"], posterior=a.get("posterior_path", "")) for a in attempts])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    worker(*args.worker)
