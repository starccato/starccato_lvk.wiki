"""Amended continuous-prior study, extending the faithful pilot in place.

Audit and preflight are executable without opening evaluation scores. Subsequent
stages enforce the full-odds gate; a failed likelihood gate is a stopping result,
not a reason to use historical scores or to silently fall back to diagonal PSDs.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
import importlib.metadata
import inspect
import io
import os
from pathlib import Path
import platform
import resource
import subprocess
import time

import h5py
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.signal.windows import tukey

from .common import (DEFAULT_OUT, REPO, WORKSPACE, check_hash, object_sha,
                     read_json, sha, verify, write_bytes, write_json)
from .candidate_statistics import dependency_groups

DEFAULT_CONTINUOUS = REPO / "out_continuous_pca_vae_20261014_v5"


def table(path, rows, fields=None):
    fields = fields or list(rows[0]) if rows else fields or ["status", "reason"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    write_bytes(path, stream.getvalue().encode())


def git_identity(path):
    def run(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    return dict(commit=run("rev-parse", "HEAD"), branch=run("branch", "--show-current"),
                status=run("status", "--short"), tracked_diff_sha256=object_sha(run("diff", "HEAD")))


def source_identity():
    from starccato_jax.vae.core import model, loss
    files = list((REPO/"studies/faithful_pilot").glob("*.py"))
    files += [REPO/"studies/faithful_pca_vae.py", REPO/"studies/covariance_slice_sampler.py",
              REPO/"src/starccato_lvk/analysis/multidet_data_prep.py",
              REPO/"src/starccato_lvk/analysis/noise_evidence.py",
              WORKSPACE/"starccato_jax/src/starccato_jax/data/training_data.py",
              Path(inspect.getfile(model)), Path(inspect.getfile(loss))]
    return {str(p.relative_to(WORKSPACE)): sha(p) for p in sorted(set(files))}


def configuration():
    historical = read_json(DEFAULT_OUT/"protocol.json")
    previous_costs = {f"v{v}": read_json(REPO/f"out_continuous_pca_vae_20261014_v{v}/preflight.json")["seconds"] for v in [1, 2, 3]}
    return dict(
        schema_version=2, study="continuous_pca_vae_20261014_v5", historical_contract=historical,
        amendments=dict(v1="historical diagonal vs covariance error up to 34.75571290507635 nat",
                        v2="33-node timing Gram error up to .16082565791839443 nat",
                        v3="129-node timed Gram still exceeds .01 nat at audited loud prior points",
                        v4="final prescribed 257-node Gram refinement; no further automatic grid expansion; audit-only version",
                        v5="same 257-node metric; enforce resume accounting of all prior evidence attempts and distinct estimator seeds before any new runs"),
        original_manifest_sha256=sha(DEFAULT_OUT/"manifest.json"),
        split_identities={p: sha(DEFAULT_OUT/p) for p in ["waveform_split.json", "cases.json", "episodes.json", "development.json"]},
        conditioning=dict(fs=4096, duration=4., band=[300., 800.], data_tukey_alpha=.2,
                          template_tukey_alpha=.2, demean=True, line_threshold=8., line_width_bins=3,
                          saved_strain_filter="no second highpass; faithful adapter", psd="saved off-source full grid"),
        amplitude_prior=dict(coherent="HalfNormal", local_glitch="Normal", sigma=1e-22,
                             justification="Exact faithful protocol; coherent sign quotient preserves signed Normal with Uniform polarization. No log-amplitude bounds are specified by this prepared protocol."),
        nuisance_priors=dict(time=[-.01, .01], polarization=[0., float(np.pi)], known_sky=True,
                             plus_only=True, noise_scale=dict(distribution="inverse_gamma", shape=100., scale=99.)),
        score=dict(local_noise_weight=.5, local_glitch_weight=.5, top_level_odds=1.,
                   independent_ccsn_terms=False, gaussian_coefficient_radius_normalized=False),
        statistics=dict(alpha_bg=.1, delta_eff=.05, background_class_weights=dict(glitch=.5, noise=.5),
                        background_host_weights=dict(H1=.5, L1=.5), signal_snr_weights={str(s): .25 for s in [4, 6, 8, 12]},
                        signal_host_weights=dict(H1=.5, L1=.5), geometry="retain original design, report actual weak-partner SNR",
                        intervals=.95, bootstrap_replicates=2000, bootstrap_seed=2026101401,
                        grouping="connected episode, waveform and donor dependencies; stratify group membership signatures; conditional on represented catalogue"),
        selection=dict(rule="bounded task fallback", shortlist_metric="existing checkpoint-validation flat-PSD 300-800 Hz mismatch",
                       shortlist="best median and smallest dimension within .01; at most two per family", vae_seed="checkpoint MSE then seed ID",
                       evidence="highest valid development efficiency at .10 mixed acceptance; within .05 use validated full-candidate cost, dimension, seed",
                       development_cases="reference_cases.json", seed_robustness_cases="first two metadata-selected development injections",
                       primary_models=None, status="not selected; no evaluation exposure"),
        prior_predictive=dict(seed=2026101403, draws=128, catalogue_role="evidence_validation",
                              reference_metric="flat-PSD 300-800 Hz; sign-optimized, timing fixed", purpose="catalogue-support diagnostic; no universal physical-validity claim"),
        glitch=dict(path=str(WORKSPACE/"blip_train_grouped/pca8.npz"),
                    sha256=sha(WORKSPACE/"blip_train_grouped/pca8.npz"), family="continuous empirical Gaussian PCA8",
                    latent_prior="Normal(0,I8)", shape_samples=512, shape_fs=4096, mean_preserved=True,
                    conditioning="original grouped O3a signed physical shapes, no extra shape taper; native scale",
                    prior_provenance="blip_train_grouped/selection.json; Gaussian coefficient scale from training only"),
        numerical=dict(direct_tolerance=.01, deterministic_refinement=.02, reference_disagreement=.1,
                       final_evidence_error=.05, full_score_disagreement=.5, precision="float64 likelihood/evidence; original float32 VAE weights and decoder",
                       likelihood="shared finite-grid window covariance with mean correction and timed Gram matrices; historical diagonal target invalidated",
                       gram_nodes=257, correlation_oversample=32, projection_half_time=.028, covariance_control_z_limit=5.,
                       profiles=[dict(nlive=500, repeats=2, slices=10, dlogz=.1, max_samples=80000),
                                 dict(nlive=1000, repeats=2, slices=20, dlogz=.05, max_samples=160000),
                                 dict(nlive=2000, repeats=1, slices=20, dlogz=.025, max_samples=320000)],
                       independent_method="Dynesty on identical validated target", covariance_simulations=256, covariance_seed=2026101402),
        resources=dict(local_wall_seconds=900, per_attempt_wall_seconds=180, memory_gib=8,
                       previous_preflight_seconds=previous_costs,
                       workers=1, omp_threads=1, openblas_threads=1, remote_submission=False,
                       on_gate_failure="stop dependent evidence/ranking; finish independent checks and report"),
        exposure=dict(new_evaluation_scores_opened=False, historical_archive="development-exposed",
                      waveform_roles="training/checkpoint/evidence/evaluation as original; later development used evidence-validation inputs",
                      confirmation="archive-specific benchmark only"),
        source_sha256=source_identity())


def check_study(out):
    cfg = read_json(out/"resolved_config.json")
    check_hash(out/"resolved_config.json", read_json(out/"run_manifest.json")["config_sha256"])
    for p, digest in cfg["source_sha256"].items():
        check_hash(WORKSPACE/p, digest)
    if sha(DEFAULT_OUT/"manifest.json") != cfg["original_manifest_sha256"]:
        raise ValueError("Historical campaign changed")
    verify(DEFAULT_OUT, sources=True)
    for p, digest in read_json(out/"artifact_manifest.json").items():
        check_hash(Path(p), digest)
    return cfg


def reference_cases():
    """Prespecified eight-case fallback: both hosts, low/high planned SNR."""
    prior = read_json(DEFAULT_OUT/"preflight_cases.json")["cases"]
    episodes = read_json(DEFAULT_OUT/"development.json")
    cases = []
    # Original three-H1 preflight is not adequate for the requested host coverage.
    for episode_id in ["H1_409", "L1_1122"]:
        episode = next(e for e in episodes if e["id"] == episode_id)
        template = deepcopy(next(c for c in prior if c["episode"] == "H1_409" and c["category"] == "noise"))
        template.update(episode=episode_id, host=episode["host"], waveform=None,
                        virtual_gps=episode["bundles"]["noise"]["H1"]["source_gps"])
        for category in ["noise", "glitch"]:
            case = dict(template, category=category, id=f"reference_{episode_id}_{category}")
            cases.append(case)
    for episode_id in ["H1_409", "H1_838"]:
        template = deepcopy(next(c for c in prior if c["episode"] == episode_id and c["category"] == "signal"))
        for snr in [4, 12]:
            cases.append(dict(template, host="H1", snr=snr, id=f"reference_{episode_id}_signal_{snr}"))
    if len(cases) != 8 or any(c["role"] != "development" for c in cases):
        raise ValueError("Invalid independent reference set")
    return cases


def checkpoint_shortlist(out):
    records = read_json(DEFAULT_OUT/"pca_candidates.json") + read_json(DEFAULT_OUT/"vae_candidates.json")
    curves, considered = [], []
    for r in records:
        curves.append(dict(family=r.get("family", "vae"), dimension=r["dimension"], seed=r.get("seed", 0),
                           checkpoint_mse=r["checkpoint_validation"]["mean_mse"],
                           mismatch_median=r["checkpoint_validation"]["mismatch_median"],
                           mismatch_p90=r["checkpoint_validation"]["mismatch_p90"], model_sha256=r["artifact_sha256"]))
    for family in ["pca_smee", "pca_gaussian", "vae"]:
        candidates = [r for r in curves if r["family"] == family]
        if family == "vae":
            candidates = [min((r for r in candidates if r["dimension"] == d), key=lambda r: (r["checkpoint_mse"], r["seed"]))
                          for d in sorted({r["dimension"] for r in candidates})]
        best = min(candidates, key=lambda r: (r["mismatch_median"], r["dimension"], r["seed"]))
        small = min((r for r in candidates if r["mismatch_median"] <= best["mismatch_median"] + .01),
                    key=lambda r: (r["dimension"], r["seed"]))
        selected = {(best["dimension"], best["seed"]), (small["dimension"], small["seed"])}
        for r in curves:
            if r["family"] == family:
                eligible = (r["dimension"], r["seed"]) in selected
                considered.append(dict(r, shortlisted=eligible, reason="checkpoint-only shortlist" if eligible else "bounded shortlist rule; no evidence examined"))
    table(out/"representation_curves.csv", curves)
    table(out/"model_selection.csv", considered)
    write_json(out/"model_selection.json", dict(status="shortlisted; primary models not selected", considered=considered,
                                               evaluation_scores_exposed=False))
    return [r for r in considered if r["shortlisted"]]


def audit(out):
    out = Path(out)
    if (out/"run_manifest.json").exists():
        check_study(out)
        return read_json(out/"audit.json")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty unsealed output; use a fresh versioned directory")
    verify(DEFAULT_OUT, sources=True)
    out.mkdir(parents=True, exist_ok=True)
    cfg = configuration()
    rows = read_json(DEFAULT_OUT/"waveform_split.json")
    episodes = read_json(DEFAULT_OUT/"episodes.json")
    cases = read_json(DEFAULT_OUT/"cases.json")
    from .data import assert_no_overlap, parse_identity, source_intervals
    intervals = source_intervals(episodes); assert_no_overlap(intervals)
    role_eos = {}
    for row in rows:
        eos, a, omega = parse_identity(row["name"])
        if (eos, a, omega) != (row["eos"], row["a_km"], row["omega"]):
            raise ValueError("Source parameter identity mismatch")
        if eos in role_eos and role_eos[eos] != row["role"]:
            raise ValueError("Canonical EOS leakage")
        role_eos[eos] = row["role"]
    if len({r["name"] for r in rows}) != len(rows):
        raise ValueError("Duplicate catalogue group identity")
    # Fixed integrity checks are permitted for evaluation: no fit, metric or score.
    physical_hashes, duplicate_groups = {}, []
    import hashlib
    identity_checks = []
    for role in ["train", "checkpoint_validation", "evidence_validation", "evaluation"]:
        with np.load(DEFAULT_OUT/f"waveforms_{role}.npz", allow_pickle=False) as a:
            expected = [r for r in rows if r["role"] == role]
            if a["names"].tolist() != [r["name"] for r in expected] or a["source_rows"].tolist() != [r["row"] for r in expected]:
                raise ValueError("Array catalogue identities disagree with manifest")
            if not np.isfinite(a["raw"]).all() or not np.isfinite(a["x"]).all():
                raise ValueError("Nonfinite catalogue waveforms")
            for name, raw in zip(a["names"], a["raw"]):
                canonical = raw if raw[np.argmax(abs(raw))] >= 0 else -raw
                digest = hashlib.sha256(canonical.tobytes()).hexdigest()
                if digest in physical_hashes:
                    duplicate_groups.append(dict(name=str(name), role=role, previous=physical_hashes[digest]))
                else:
                    physical_hashes[digest] = dict(name=str(name), role=role)
            identity_checks.append(dict(role=role, waveforms=len(expected), identity_verified=True))
    leakage = [d for d in duplicate_groups if d["role"] != d["previous"]["role"]]
    if leakage:
        raise ValueError("Exact/sign-duplicate waveform leakage across roles")
    glitch_root = WORKSPACE/"blip_train_grouped"
    gm = read_json(glitch_root/"blip_o3a_grouped.json")
    selection = read_json(glitch_root/"selection.json")
    pca = next(r for r in selection["pca"] if r["rank"] == 8)
    check_hash(glitch_root/"pca8.npz", pca["sha256"])
    if set(gm["train_event_ids"]) & set(gm["validation_event_ids"]):
        raise ValueError("Glitch physical-event leakage")
    with np.load(glitch_root/"blip_o3a_grouped.npz") as a:
        raw_train = a["train"]
        if set(a["train_groups"]) != set(gm["train_event_ids"]) or set(a["val_groups"]) != set(gm["validation_event_ids"]):
            raise ValueError("Glitch group identities do not match provenance")
    with np.load(glitch_root/"pca8.npz") as a:
        mean, basis = a["mean"], a["basis"]
    # TrainValData._load_fixed_split standardizes each signed row in float64,
    # then historically materializes JAX float32 arrays before the PCA SVD.
    # Reproduce the actual fitted target, preserving original artifact precision.
    train = ((raw_train-raw_train.mean(1, keepdims=True))/raw_train.std(1, keepdims=True)).astype(np.float32).astype(np.float64)
    centered = train-train.mean(0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    expected_cov = (vt[:8].T*(singular[:8]/np.sqrt(len(train)-1)))
    covariance_error = float(np.linalg.norm(basis@basis.T-expected_cov@expected_cov.T)/np.linalg.norm(expected_cov@expected_cov.T))
    mean_error = float(np.max(abs(mean-train.mean(0))))
    if covariance_error > 1e-10 or mean_error > 1e-10:
        raise ValueError("Glitch PCA artifact is not the declared training-only Gaussian prior")
    artefacts = {}
    pcas = read_json(DEFAULT_OUT/"pca_candidates.json")
    vaes = read_json(DEFAULT_OUT/"vae_candidates.json")
    from .train import implementation_hash
    for r in pcas+vaes:
        path = DEFAULT_OUT/(r["best_params"] if "best_params" in r else f"models/{r['family']}_d{r['dimension']}.npz")
        check_hash(path, r["artifact_sha256"])
        if r["manifest_sha256"] != cfg["original_manifest_sha256"]:
            raise ValueError("Model fit uses different split contract")
        if "best_params" in r and r["implementation_sha256"] != implementation_hash():
            raise ValueError("VAE architecture/objective implementation changed")
        artefacts[str(path)] = sha(path)
    for path in [glitch_root/"pca8.npz", glitch_root/"selection.json", glitch_root/"blip_o3a_grouped.npz", glitch_root/"blip_o3a_grouped.json"]:
        artefacts[str(path)] = sha(path)
    donor_rows = []
    for e in episodes:
        for key, s in e["sources"].items():
            if not s["dq_values"] or not all(v & 1 for v in s["dq_values"]) or not all(v & 7 == 7 for v in s["injection_flag_values"]):
                raise ValueError("Archived DATA/hardware injection flags fail original acquisition rule")
            donor_rows.append(dict(episode=e["event"]["id"], role=e["event"]["split"], detector=key.rsplit("_", 1)[1],
                                   category=key.rsplit("_", 1)[0], source_gps=s["source_gps"], virtual_gps=s["virtual_gps"],
                                   lag=s["lag"], psd_start=s["source_gps"]-66.5, psd_end=s["source_gps"]-2.5,
                                   frame_gps=s["frame_gps"], sample_first=s["sample_range"][0], sample_last=s["sample_range"][1],
                                   dq_values=str(s["dq_values"]), injection_flags=str(s["injection_flag_values"])))
    table(out/"donor_manifest.csv", donor_rows)
    table(out/"split_manifest.csv", rows)
    table(out/"case_manifest.csv", [dict(id=c["id"], episode=c["episode"], host=c["host"], role=c["role"], category=c["category"],
                                         snr=c["snr"], waveform=c["waveform"]["name"] if c["waveform"] else "", virtual_gps=c["virtual_gps"])
                                    for c in cases])
    group_counts = {role: len(np.unique(dependency_groups([r for r in cases if r["role"] == role]))) for role in ["calibration", "evaluation"]}
    cohort_counts = Counter((c["role"], c["category"], c["host"], c["snr"]) for c in cases)
    cfg["counts"] = {"/".join(map(str, k)): v for k, v in sorted(cohort_counts.items())}
    cfg["reference_case_ids"] = [c["id"] for c in reference_cases()]
    write_json(out/"reference_cases.json", reference_cases())
    write_json(out/"resolved_config.json", cfg)
    write_json(out/"artifact_manifest.json", artefacts)
    for p, digest in cfg["source_sha256"].items():
        check_hash(WORKSPACE/p, digest)
        write_bytes(out/"source_snapshot"/p, (WORKSPACE/p).read_bytes())
    env = dict(versions={p: importlib.metadata.version(p) for p in ["numpy", "scipy", "jax", "jaxlib", "numpyro", "jaxns", "dynesty", "starccato-jax", "starccato-lvk"]},
               platform=platform.platform(), processor=platform.machine(), logical_cpus=os.cpu_count(),
               environment_threads={k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
               actual_model_source=str(WORKSPACE/"starccato_jax/src/starccato_jax/vae/core/model.py"))
    write_json(out/"run_manifest.json", dict(config_sha256=sha(out/"resolved_config.json"), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                            environment=env, repositories={p: git_identity(WORKSPACE/p) for p in ["starccato_lvk", "starccato_jax", "manuscript"]},
                                            notebook_path=str(WORKSPACE/"WIKI/lab_notebook.md"), notebook_sha256=sha(WORKSPACE/"WIKI/lab_notebook.md"),
                                            supplied_snapshot_matches=sha(WORKSPACE/"WIKI/lab_notebook.md") == "047cd30256d7b999e0bc655e20087cb2072def576aa052ac9e129367c559c7df"))
    reusable = [
        dict(status="completed/reusable", resource="faithful catalogue and case manifests", path=str(DEFAULT_OUT), reason="Hash verified; split and source/PSD intervals rechecked"),
        dict(status="completed/reusable", resource="36 PCA and 21 VAE fits", path=str(DEFAULT_OUT/"models"), reason="Checkpoint identities verified; no training repeated"),
        dict(status="completed/reusable", resource="grouped O3a continuous Gaussian PCA8", path=str(glitch_root/"pca8.npz"), reason="Hash, event split, training-only empirical covariance independently verified"),
        dict(status="numerically provisional", resource="one-case covariance PCA4 reference", path=str(DEFAULT_OUT/"normalization_audit"), reason="Historical error ~.099 nat exceeds preserved .05; different model/case and not full odds"),
        dict(status="invalid for new target", resource="diagonal PSD/noise-scale evidences and fixed-polarization IS pilot", path=str(DEFAULT_OUT/"development_evidence"), reason="No full covariance or complete shared denominator validation"),
        dict(status="pending", resource="primary model selection and calibration/evaluation rankings", path=str(out), reason="Complete likelihood/full-odds numerical gate required"),
        dict(status="unavailable", resource="validated historical complete-candidate timings", path="", reason="Conditional/concurrent/cached timings cannot establish deployment cost"),
    ]
    table(out/"audit_reuse.csv", reusable)
    summary = dict(status="audit complete", waveform_counts=dict(Counter(r["role"] for r in rows)),
                   cases=len(cases), episodes=len(episodes), cohort_counts=cfg["counts"], independent_connected_groups=group_counts,
                   source_interval_overlaps=0, psd_donor_cross_role_overlaps=0, identity_checks=identity_checks,
                   exact_sign_duplicate_groups=duplicate_groups, glitch_train_events=len(gm["train_event_ids"]),
                   glitch_validation_events=len(gm["validation_event_ids"]), glitch_gaussian_covariance_relative_error=covariance_error,
                   glitch_mean_max_error=mean_error, evaluation_scores_opened=False, historical_exposure="development archive",
                   glitch_fit_preprocessing="TrainValData fixed-split row standardization; float32 materialization, float64 SVD; sign augmentation stays in groups",
                   catalogue_units=read_json(WORKSPACE/"starccato_jax/docs/studies/nonlinear_manifold/inputs/richers_verified.json")["preprocessing"],
                   unresolved=["full covariance likelihood adapter/reference across all continuous priors", "full-odds independent evidence validation"])
    write_json(out/"audit.json", summary)
    checkpoint_shortlist(out)
    write_protocol(out)
    return summary


def prior_predictive(out, cfg):
    from .models import load_linear
    from .train import load_vae
    import jax
    import jax.numpy as jnp
    # Loading preserves the serialized parameter dtype. Only reductions are f64.
    selected = [r for r in read_json(out/"model_selection.json")["considered"] if r["shortlisted"]]
    rng = np.random.default_rng(cfg["prior_predictive"]["seed"])
    with np.load(DEFAULT_OUT/"waveforms_evidence_validation.npz") as a:
        development, times = a["x"], a["time"]
    n = cfg["prior_predictive"]["draws"]
    window = tukey(len(times), cfg["conditioning"]["template_tukey_alpha"])
    freq = np.fft.rfftfreq(4096, 1/4096)
    mask = (freq >= 300) & (freq <= 800)
    reference = np.fft.rfft(development*window, n=4096, axis=1)[:, mask]
    reference_norm = np.sqrt(np.sum(abs(reference)**2, axis=1))
    records, precision = [], []
    for r in selected:
        start = time.monotonic()
        d = r["dimension"]
        if r["family"] == "vae":
            decision = read_json(DEFAULT_OUT/f"extension_d{d}.json")
            updates = 16000 if decision["extend_all_seeds"] else 8000
            model, params, record = load_vae(DEFAULT_OUT, DEFAULT_OUT/f"models/vae_d{d}_seed{r['seed']}/fit_{updates}.json")
            z = jnp.asarray(rng.normal(size=(n, d)), dtype=jnp.float32)
            raw = np.asarray(model.apply({"params": params}, z, method=model.generate))
            replay = np.asarray(model.apply({"params": params}, z, method=model.generate))
            precision.append(dict(family=r["family"], dimension=d, seed=r["seed"],
                                  parameter_dtypes=str(sorted({str(v.dtype) for v in jax.tree.leaves(params)})),
                                  decoder_dtype=str(raw.dtype), deterministic=np.array_equal(raw, replay),
                                  objective="capacity loss; beta=0 argument inactive; capacity12 beta_capacity5", model_sha256=record["artifact_sha256"]))
        else:
            model, record = load_linear(DEFAULT_OUT/f"models/{r['family']}_d{d}.npz")
            z = rng.normal(size=(n, d)) if model.prior == "normal" else rng.uniform(model.lower, model.upper, size=(n, d))
            raw = model.generate(z)
            precision.append(dict(family=r["family"], dimension=d, seed=r["seed"], parameter_dtypes=str(raw.dtype),
                                  decoder_dtype=str(raw.dtype), deterministic=True, objective="exact training-only SVD", model_sha256=record["artifact_sha256"]))
        raw = np.asarray(raw, dtype=np.float64)
        wave = raw*window
        full = np.fft.rfft(wave, n=4096, axis=1)
        band = full[:, mask]
        power = abs(full)**2
        total = power.sum(1)
        centroid = np.sum(power*freq, axis=1)/total
        bandwidth = np.sqrt(np.sum(power*(freq-centroid[:, None])**2, axis=1)/total)
        norms = np.sqrt(np.sum(wave**2, axis=1)/4096)
        cross = abs(np.real(band.conj()@reference.T))
        denominator = np.sqrt(np.sum(abs(band)**2, axis=1))[:, None]*reference_norm[None, :]
        nearest = 1-np.max(cross/np.maximum(denominator, np.finfo(float).tiny), axis=1)
        amplitude = abs(rng.normal(size=n))*cfg["amplitude_prior"]["sigma"]
        for i in range(n):
            records.append(dict(family=r["family"], dimension=d, seed=r["seed"], draw=i, waveform_norm=norms[i],
                                physical_hrss=amplitude[i]*norms[i], bandwidth_hz=bandwidth[i],
                                peak_time=float(times[np.argmax(abs(wave[i]))]),
                                raw_edge_energy_fraction=float((np.sum(raw[i, :20]**2)+np.sum(raw[i, -20:]**2))/np.sum(raw[i]**2)),
                                nearest_development_mismatch=nearest[i], model_sha256=r["model_sha256"]))
        from .common import save_npz
        save_npz(out/"prior_predictive"/f"{r['family']}_d{d}_s{r['seed']}.npz", raw=raw)
        print(f"prior predictive {r['family']} d{d} seed{r['seed']}: {n} continuous draws, {time.monotonic()-start:.2f}s", flush=True)
    table(out/"prior_predictive_draws.csv", records)
    table(out/"checkpoint_precision.csv", precision)
    write_json(out/"prior_predictive.json", dict(status="completed catalogue-support diagnostic", draws_per_candidate=n,
                                                candidates=len(selected), all_deterministic=all(r["deterministic"] for r in precision),
                                                scope=cfg["prior_predictive"]["purpose"]))


def write_protocol(out):
    text = """# Continuous PCA–VAE candidate study — frozen amendment v5

14 October 2026. Archive-specific known-sky H1/L1 rotating-collapse follow-up.
No blind confirmation, search FAR, broader CCSN or signal-plus-glitch claim.
The local notebook matches the supplied SHA256 exactly. Historical experiments
used these archives for development. New evaluation scores remain sealed.

| Rule | Prepared faithful protocol | This amendment |
|---|---|---|
| Endpoint | Main SNR 6/8; broader diagnostics | Equal SNR 4/6/8/12 weights at 10% mixed-background acceptance |
| Denominator | 0.5 noise + 0.25 glitch + 0.25 independent CCSN | 0.5 noise + 0.5 common glitch per detector |
| Models | Evidence-regret curves over grid | At most two dimensions/family, checkpoint-only shortlist, bounded task fallback |
| Seed | Development-evidence seed choice | Checkpoint MSE then seed ID; other seeds only fixed robustness cases |
| Controls | Population mixture/physical amplitude and joint overlap | Off critical path; no new joint injections or model families |
| Reference set | 12 cases, all H1 hosts | Eight metadata-selected cases; both hosts, SNR4/12 and weak response |
| Covariance | Diagonal saved PSD; later exact development reference | Require exact finite-grid covariance control; invalidate diagonal caches |
| Numerical tolerance | .01 likelihood, .1 evidence disagreement, .05 reference error | Preserve all three stricter tolerances; .02 refinement and .5 full-score checks |
| Interpretation | Pilot | Five-point non-inferiority screen; paired 95% intervals with 2000 grouped draws |
| Amplitude | Signed Normal sigma 1e-22; corrected coherent HalfNormal quotient | Preserve exact faithful native prior, sign quotient and original noise priors |
| Window metric repair | v1 controls found up to 34.7557 nat disagreement | v2 uses the shared full-covariance metric with timed Gram products; repeat independent direct checks |
| Timing refinement | v2 33-node Gram grid failed at .160826 nat | v3 freezes 129 nodes before new evidence; unchanged covariance and priors |
| Final bounded refinement | v3 still exceeded .01 nat | v4 freezes 257 nodes; stop and report if unresolved, charge previous failed controls to budget |
| Resume accounting | v4 audit only | v5 keeps 257 nodes; debit saved attempts on resume and require distinct estimator seeds |

Amplitude is taken from the faithful machine-readable protocol, not the separate
conditional importance pilot. This prepared study does not specify a log-amplitude
prior. No log bounds are invented and no Gaussian prior is substituted to enable
an analytic shortcut. The Gaussian coefficient integral applies only to the
unnormalized empirical Gaussian PCA model; bounded PCA and VAE remain continuous
sampled priors. Full Uniform(0,pi) polarization is required. VAE weights/decoder
remain float32; likelihood and evidence arithmetic use float64.

Coherent source: shared waveform, amplitude, geocentric time and polarization;
known sky and source cross=0. Local glitches: independent signed amplitudes and
times, Gaussian PCA8 latent prior, no antenna factor or source delay. The score is
`log B_C - sum_d logaddexp(0,log B_G,d) + 2 log(2)`, with unit top-level odds.
The empirical background mix is a separate 50:50 weighting. Signal/noise is a
diagnostic. Paired score differences cancel the shared denominator exactly.

The original 96 episodes and 384 cases are unchanged. Preserve source GPS, virtual
epoch, time slides, PSD donor intervals, source blocks and acquisition flags.
Canonical EOS defines waveform roles; sign augmentations remain within glitch
events. Evaluation arrays receive only fixed identity/finite integrity checks.
Raw catalogue waveforms, with original shape standardization and the declared
external amplitude, supply injections. No decoder reconstructions are injected.

The primary ROC endpoint interpolates whole tied score blocks to exactly .10;
report its adjacent deterministic points and separate noise/blip acceptances.
Calibration uses the smallest observed threshold with weighted acceptance <=.10,
strict `score > threshold`; it requires every eligible calibration score. Freeze
before evaluation summaries. Recalibrate within bootstrap calibration resamples.
Use paired connected components of episode, waveform and donor dependencies,
stratified by component membership signatures; retained weights restore planned
class/host/SNR proportions. Conditional catalogue uncertainty is not unseen-EOS
generalization. Failed cases abstain and remain in raw and weighted bounds.

All decisions, identities, seeds, resource caps and original priors are in
`resolved_config.json`. Primary models are explicitly pending, not automatic.
The local execution cap is 900 seconds, one worker, one BLAS thread, 8 GiB; each
attempt is capped at 180 seconds. Nested profiles are 500x2, 1000x2 then 2000x1,
with explicit slice/sample settings. Independent Dynesty validation is required.
Do not execute dependent stages after a failed covariance/likelihood gate.
No public wiki, manuscript, checkpoint, dependency or Git publication changes.
"""
    write_bytes(out/"PROTOCOL.md", text.encode())


def full_psd(episode, category, detector):
    if episode.get("format") == "hdf5":
        p = WORKSPACE/episode["bundles"][category][detector]["path"]
        with h5py.File(p) as a:
            return a["psd/values"][:]
    with np.load(WORKSPACE/episode["path"]) as a:
        return a[category+"_"+detector+"_psd"]


def preflight(out):
    """Replay direct/compact and independently simulate the actual tapered map.

    Diagnose the current adapter against exact covariance on the same data and
    waveform priors. Do not count a passing covariance reference as promotion of
    the diagonal target. Model selection is blocked when these differ materially.
    """
    cfg = check_study(out)
    if (out/"preflight.json").exists():
        return read_json(out/"preflight.json")
    prior_predictive(out, cfg)
    from .preflight import prepare_case
    from .likelihood import Projection, template_matrix, noise_relative_loglike
    from .full_window_reference import covariance, absolute_noise_log_evidence
    from .window_metric import WindowMetric
    from .common import save_npz
    cases = read_json(out/"reference_cases.json")
    development = {e["id"]: e for e in read_json(DEFAULT_OUT/"development.json")}
    historical = cfg["historical_contract"]
    with np.load(DEFAULT_OUT/"waveforms_checkpoint_validation.npz") as a:
        probes = a["x"][:3]
    prior_probes = []
    for p in sorted((out/"prior_predictive").glob("*.npz")):
        with np.load(p) as a: prior_probes.append(a["raw"][:8])
    corrected_probes = np.vstack([probes, *prior_probes])
    with np.load(WORKSPACE/"blip_train_grouped/pca8.npz") as a:
        glitch_probes = a["mean"] + np.random.default_rng(2026101404).normal(size=(16, 8))@a["basis"].T
    started = time.monotonic()
    likelihood_rows, covariance_rows, injection_rows = [], [], []
    covariance_cache = {}
    status = "running"
    for case in cases:
        if time.monotonic()-started > cfg["resources"]["local_wall_seconds"]:
            status = "resource cap"; break
        segments, times, responses, truth, powers = prepare_case(DEFAULT_OUT, case)
        if powers:
            total = sum(powers.values())
            injection_rows.append(dict(case=case["id"], episode=case["episode"], source=case["waveform"]["name"],
                                       requested_snr=case["snr"], achieved_network_snr=float(np.sqrt(total)),
                                       H1_snr=float(np.sqrt(powers["H1"])), L1_snr=float(np.sqrt(powers["L1"])),
                                       weak_partner_snr=float(np.sqrt(min(powers.values()))),
                                       weak_fraction=min(powers.values())/total, virtual_gps=case["virtual_gps"]))
        category = "glitch" if case["category"] == "glitch" else "noise"
        for detector, segment in segments.items():
            begin = time.monotonic()
            key = (case["episode"], category, detector)
            psd = full_psd(development[case["episode"]], category, detector)
            bins = np.rint(segment.frequency/(segment.fs/segment.nfft)).astype(int)
            window = tukey(segment.nfft, historical["data_tukey_alpha"])
            if key not in covariance_cache:
                # Retain only one detector factorization: deterministic recompute
                # costs are recorded, peak memory does not grow with the campaign.
                covariance_cache.clear()
                factor_started = time.monotonic()
                cov = covariance(psd, window, bins)
                chol = cholesky(cov, lower=True)
                factor_seconds = time.monotonic()-factor_started
                covariance_cache[key] = chol
                rng = np.random.default_rng(cfg["numerical"]["covariance_seed"])
                draws = cfg["numerical"]["covariance_simulations"]
                source = (rng.normal(size=(len(psd), draws))+1j*rng.normal(size=(len(psd), draws)))/np.sqrt(2)
                source[[0, -1]] = rng.normal(size=(2, draws))
                source *= np.sqrt(psd[:, None]/(2*(segment.fs/segment.nfft)))
                simulated = segment.fs*np.fft.irfft(source, n=segment.nfft, axis=0)
                simulated -= simulated.mean(0, keepdims=True)
                observed = np.fft.rfft(simulated*window[:, None], axis=0)/segment.fs
                scale = np.sqrt(segment.weight)
                real = np.r_[observed[bins].real*scale[:, None], observed[bins].imag*scale[:, None]]
                white = solve_triangular(chol, real, lower=True)
                quadratic = np.sum(white**2, axis=0)
                # Mean and selected covariance entries, using time-domain draws,
                # not sampling from the covariance being checked.
                rng2 = np.random.default_rng(cfg["numerical"]["covariance_seed"]+1)
                selected = rng2.choice(len(real), 24, replace=False)
                empirical = np.cov(white[selected])
                selected_mean = white[selected].mean(1)
                mean_z = float(np.max(abs(selected_mean))*np.sqrt(draws))
                cov_z = float(np.max(abs(empirical-np.eye(24)))/np.sqrt(2/(draws-1)))
                q_z = float(abs(quadratic.mean()-len(real))/np.sqrt(2*len(real)/draws))
                covariance_rows.append(dict(episode=case["episode"], category=category, detector=detector,
                                            real_dimension=len(real), draws=draws, mean_q=float(quadratic.mean()),
                                            expected_q=len(real), quadratic_mean_z=q_z, selected_mean_max_z=mean_z,
                                            selected_covariance_max_z=cov_z, passed=q_z<5 and mean_z<5 and cov_z<5,
                                            covariance_factor_seconds=factor_seconds,
                                            scope="stationary periodic coloured Gaussian preprocessing control; not real-noise calibration"))
                del cov, source, simulated, observed, real, white
            else:
                chol = covariance_cache[key]
            scale = np.sqrt(segment.weight)
            data = np.r_[segment.data.real*scale, segment.data.imag*scale]
            invdata = cho_solve((chol, True), data)
            exact_dd = float(data@invdata)
            projection = Projection(segment, times, historical["amplitude_sigma"], historical["template_tukey_alpha"])
            parity = projection.audit(probes, [-.0231, -.01017, 0., .01327, .02413])
            fd = template_matrix(segment, times, historical["amplitude_sigma"], historical["template_tukey_alpha"]) @ probes.T
            sums = tukey(len(times), historical["template_tukey_alpha"]) @ probes.T
            correction = historical["amplitude_sigma"]/segment.fs*(np.fft.fft(window)/segment.nfft)[bins, None]*sums[None, :]
            maximum = 0.
            for shift in [-.01+responses[detector]["delay"], responses[detector]["delay"], .01+responses[detector]["delay"]]:
                waves = fd*np.exp(-2j*np.pi*segment.frequency[:, None]*shift)-correction
                real = np.r_[waves.real*scale[:, None], waves.imag*scale[:, None]]
                solved = cho_solve((chol, True), real)
                b, g = real.T@invdata, np.sum(real*solved, axis=0)
                for amplitude in [-3., .5, 3.]:
                    exact_delta = amplitude*b-.5*amplitude**2*g
                    exact = noise_relative_loglike(exact_delta, exact_dd, len(bins))
                    old_b, old_g = projection.products(probes, shift)
                    old = noise_relative_loglike(amplitude*old_b-.5*amplitude**2*old_g, segment.dd, len(bins))
                    maximum = max(maximum, float(np.max(abs(exact-old))))
            edge = float(np.sum(data[:len(bins)]**2+data[len(bins):]**2))
            # Promote the existing exact covariance to a shared arbitrary-waveform
            # metric, and check generated shapes from every shortlisted family.
            settings = dict(gram_nodes=cfg["numerical"]["gram_nodes"], half_time=cfg["numerical"]["projection_half_time"],
                            oversample=cfg["numerical"]["correlation_oversample"], covariance_chol=chol)
            corrected = WindowMetric(segment, psd, times, **settings)
            corrected_audit = corrected.audit(corrected_probes, [-.02313, -.01017, .00131, .01327, .02413])
            local = WindowMetric(segment, psd, np.arange(512)/4096-512/(2*4096), template_alpha=0., **settings)
            local_audit = local.audit(glitch_probes, [-.01013, -.0031, .00731, .01017])
            for kind, metric in [("signal", corrected), ("glitch", local)]:
                dest = out/"preflight_metrics"/f"{case['id']}_{detector}_{kind}.npz"
                save_npz(dest, root=metric.root, b=metric.table, g=metric.gram_table, first=metric.first,
                         spacing=metric.spacing, gfirst=metric.gram_first, gspacing=metric.gram_spacing,
                         dd=metric.dd, bins=len(segment.data))
                write_json(dest.with_suffix(".json"), dict(case=case, detector=detector, kind=kind, artifact_sha256=sha(dest),
                    configuration_sha256=sha(out/"resolved_config.json"), response=responses,
                    source_sha256=cfg["source_sha256"], audit=corrected_audit if kind == "signal" else local_audit))
            likelihood_rows.append(dict(case=case["id"], category=case["category"], detector=detector,
                                        direct_compact_error=parity["maximum_noise_marginal_loglike_error"],
                                        parity_passed=parity["passed"], diagonal_vs_covariance_max_loglike_error=maximum,
                                        covariance_target_match=maximum<historical["evidence"]["direct_loglike_tolerance"],
                                        corrected_direct_error=corrected_audit["maximum_direct_loglike_error"],
                                        corrected_passed=corrected_audit["passed"],
                                        local_glitch_direct_error=local_audit["maximum_direct_loglike_error"],
                                        local_glitch_passed=local_audit["passed"],
                                        diagonal_dd=edge, covariance_dd=exact_dd, real_dimension=len(data),
                                        covariance_noise_scale_posterior_mean=(99+exact_dd/2)/(100+len(bins)-1),
                                        absolute_noise_log_evidence=absolute_noise_log_evidence(chol, exact_dd, segment.weight),
                                        seconds=time.monotonic()-begin))
            print(f"{case['id']} {detector}: old covariance difference={maximum:.4g}, corrected signal={corrected_audit['maximum_direct_loglike_error']:.3g}, local={local_audit['maximum_direct_loglike_error']:.3g} nat", flush=True)
        table(out/"likelihood_checks.csv", likelihood_rows)
        table(out/"covariance_controls.csv", covariance_rows)
        table(out/"injection_integrity.csv", injection_rows)
    reasons = []
    if len(likelihood_rows) != 16:
        reasons.append("reference set incomplete within resource cap")
    if any(not r["parity_passed"] for r in likelihood_rows):
        reasons.append("direct/compact likelihood parity failed")
    if any(not r["passed"] for r in covariance_rows):
        reasons.append("synthetic covariance control failed")
    if any(not r["corrected_passed"] or not r["local_glitch_passed"] for r in likelihood_rows):
        reasons.append("corrected signal/local-glitch metric failed direct window-covariance parity")
    result = dict(status="failed likelihood gate" if reasons else "likelihood controls passed; full odds still pending",
                  passed=not reasons, reasons=reasons, reference_cases_completed=len(likelihood_rows)//2,
                  direct_compact_max_error=max((r["direct_compact_error"] for r in likelihood_rows), default=None),
                  covariance_target_max_error=max((r["diagonal_vs_covariance_max_loglike_error"] for r in likelihood_rows), default=None),
                  corrected_target_max_error=max((max(r["corrected_direct_error"], r["local_glitch_direct_error"]) for r in likelihood_rows), default=None),
                  seconds=time.monotonic()-started, peak_process_memory_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  evaluation_scores_opened=False, numerical_reference_complete=False)
    write_json(out/"preflight.json", result)
    return result


def dependent_stage(out, stage):
    check_study(out)
    pre = read_json(out/"preflight.json") if (out/"preflight.json").exists() else None
    reason = "Preflight has not run" if pre is None else "; ".join(pre["reasons"])
    if pre is not None and pre["passed"]:
        reason = "Full-odds independent numerical gate is not complete; no valid primary configurations frozen"
        if stage == "reference":
            from .candidate_reference import reference
            return reference(out)
    record = dict(stage=stage, status="blocked", reason=reason, executed_targets=0,
                  evaluation_scores_opened=False, required="validated common covariance likelihood and every coherent/local term")
    write_json(out/(stage+"_status.json"), record)
    return record


def summarize(out):
    check_study(out)
    audit_record = read_json(out/"audit.json")
    pre = read_json(out/"preflight.json") if (out/"preflight.json").exists() else None
    failures = []
    if pre:
        failures = [dict(stage="preflight", kind="likelihood defect", reason=r, affected="all arms; dependent stages remain sealed") for r in pre["reasons"]]
    numerical = read_json(out/"numerical_gate.json") if (out/"numerical_gate.json").exists() else None
    if numerical and not numerical["passed"]:
        failures.append(dict(stage="reference", kind="numerical unresolved", reason=numerical["reason"], affected="full target set; no primary configurations selected"))
    for stage in ["select", "reference", "calibrate", "evaluate"]:
        path = out/(stage+"_status.json")
        if path.exists():
            failures.append(dict(stage=stage, kind="gate blocked", reason=read_json(path)["reason"], affected="all planned cases"))
    table(out/"failure_table.csv", failures)
    table(out/"runtime_table.csv", [dict(component="audit", seconds="unknown; not timed", scope="artifact verification"),
                                    dict(component="preflight", seconds=pre["seconds"] if pre else "not run", scope="conditioning/covariance/parity controls; not inference or deployment")])
    # Absence is explicit. Empty ranking tables are never presented as zero rates.
    absent = dict(raw_evidence_attempts="blocked before a valid statistical target", scores="evaluation sealed",
                  thresholds="calibration blocked", paired_metrics="no complete paired evidence cohort",
                  background_ranking_figure="no validated rankings", efficiency_figure="no valid endpoint",
                  evidence_stability_figure="no compatible full-odds reference", posterior_figure="no same-target posterior")
    write_json(out/"deliverables_status.json", absent)
    if numerical:
        absent["raw_evidence_attempts"] = "executed candidate attempts saved; full gate unresolved"
        write_json(out/"deliverables_status.json", absent)
    for name in ["scores", "thresholds", "paired_metrics"] + ([] if numerical else ["raw_evidence_attempts"]):
        table(out/(name+".csv"), [dict(status="unavailable", reason=absent[name])])
    maximum = pre["covariance_target_max_error"] if pre else None
    report = f"""# Continuous PCA–VAE execution assessment

Status: full-odds numerical validation unresolved; primary comparison not executed.

Verified {audit_record['episodes']} archived episodes and {audit_record['cases']} frozen cases.
Catalogue roles: {audit_record['waveform_counts']}. The notebook is identical to the
supplied snapshot. Source commits, dirty paths, code, packages and model hashes
are saved in run_manifest.json, resolved_config.json and artifact_manifest.json.
The grouped O3a Gaussian PCA8 empirical covariance agrees with its training-only
SVD at relative error {audit_record['glitch_gaussian_covariance_relative_error']:.3g}.
The checkpoint shortlist is preparation, not a selected inference configuration.

Development preflight: {pre['reference_cases_completed'] if pre else 0}/8 cases.
Maximum historical-diagonal versus full-window-covariance log-likelihood
difference: {maximum} nat, against .01 nat. Corrected shared-metric controls
{'passed' if pre and pre['passed'] else 'remain unresolved'}. See likelihood_checks.csv for each
detector/case and covariance_controls.csv for independent coloured time-domain
simulations. Loud transient power is not used to exclude backgrounds. These
controls identify a statistical-target defect; they do not demonstrate a
classification failure of any waveform family. No data rows have been removed.

The VAE is not validated for full odds here. Its efficiency and five-point
criterion against either SMEE-style or Gaussian PCA remain unresolved.
Validated cold/warm complete-candidate costs and same-target posterior examples
remain unavailable. Runtime_table.csv charges executed setup/audits only.
Historical decoder/conditional timings cannot answer the deployment question.
The paper can describe the prepared priors, provenance and failed covariance
gate, and reuse representation/domain controls with their original scope. It
cannot claim VAE inferiority, superiority, equivalence, calibrated probability,
search FAR or posterior coverage from this run.

No new calibration/evaluation score has been inspected. Failure/abstention rows,
all eligible denominators and unavailable deliverables are explicit. The four
requested paper-facing ranking/evidence/posterior figures are blocked by missing
validated results; plotting fictional data would not complete those deliverables.

Reproduce from starccato_lvk:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python studies/faithful_pca_vae.py continuous audit
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python studies/faithful_pca_vae.py continuous preflight
uv run --no-sync python studies/faithful_pca_vae.py continuous summarize
uv run --no-sync pytest -q tests/test_continuous_candidate.py tests/test_faithful_pilot.py tests/test_faithful_likelihood_normalization.py tests/test_window_covariance_reference.py
```

The corrected shared window metric now supports arbitrary continuous generators,
timing-dependent Gram products and both signal/glitch supports. Its generated-shape
direct-check maximum is {pre.get('corrected_target_max_error') if pre else None} nat.
Independent full-odds references, deterministic refinement and mode coverage remain
required. Correctness changes need a new versioned target/config and compatible
references. Historical diagonal evidences remain invalidated. Candidate reference
attempts, if executed, are retained in raw_evidence_attempts.csv and numerical_gate.json.
The full reference set has {numerical['attempted_targets'] if numerical else 0} attempted
targets of {numerical['required_targets'] if numerical else 'pending'} required targets.
Dependent selection/calibration/evaluation stages remain sealed.
"""
    write_bytes(out/"ASSESSMENT.md", report.encode())
    return dict(status="unresolved numerical feasibility", assessment=str(out/"ASSESSMENT.md"),
                evaluation_scores_opened=False, omitted_deliverables=absent)


def run(stage, out=DEFAULT_CONTINUOUS):
    out = Path(out)
    if stage == "audit": return audit(out)
    if stage == "preflight": return preflight(out)
    if stage == "summarize": return summarize(out)
    return dependent_stage(out, stage)
