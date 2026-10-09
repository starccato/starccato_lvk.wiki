"""Summarize the frozen finite-bank study without selecting VAE seeds.

Run from starccato_lvk with ``uv run --no-sync python
studies/compressed_bank_20261010/summarize.py`` after run.py completes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/starccato_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parents[1] / "out_compressed_bank_20261010"
METHODS = ["original", "pca4", "pca8", "pca16", "pca32"] + [
    f"vae{d}_s{s}" for d in (4, 8) for s in (0, 1, 2)
]
SNRS = (4, 6, 8, 12)
LABELS = {m: ("Original" if m == "original" else
               f"PCA {m[3:]}" if m.startswith("pca") else
               f"VAE {m[3:].split('_')[0]}, seed {m[-1]}") for m in METHODS}
NOTES = [
    "Historical targeted-candidate development; no blind confirmation or search false-alarm rate.",
    "Calibration and evaluation use disjoint source blocks, but all cohorts have prior development exposure.",
    "Noise and blip backgrounds share episodes; injections at different SNRs reuse each episode and waveform.",
    "Eight evaluation episodes per SNR give coarse descriptive detection counts, not a precise sensitivity estimate.",
    "Fidelity rows reuse waveforms across PSDs; quantiles describe these rows and are not independent-sample confidence intervals.",
    "Storage counts float32 decoder/basis plus all bank coordinates; shared identity and weight metadata cancel.",
    "Static VAE deployment excludes the encoder. Decoded waveform/FFT caches and shared PSD projection setup are additional costs.",
    "Ranking is signal-bank versus Gaussian noise, not a coherent-versus-incoherent/glitch odds ratio.",
    "The periodic Gaussian Fourier likelihood is a working model; real-noise finite-window covariance and PSD uncertainty have not been validated.",
    "Real-noise conditioning validation FAILED/PENDING: ranking counts are diagnostic only and cannot establish usable search performance.",
    "The noise norm/PSD ratio >10 flag is a posthoc diagnostic, not a predeclared exclusion or performance cut. All episodes are retained.",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def threshold(values, acceptance=.1):
    """Largest permitted number of strict exceedances, including ties.

    At n=16, k=floor(.1*16)=1. The second-largest calibration score
    is the threshold, giving at most one strict exceedance (6.25%).
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Calibration scores must be a finite nonempty vector")
    allowed = int(np.floor(acceptance * len(values)))
    cutoff = float(np.sort(values)[::-1][allowed])
    accepted = int(np.sum(values > cutoff))
    if accepted > allowed:
        raise AssertionError("Strict empirical calibration target exceeded")
    return cutoff, allowed, accepted


def metric_quantiles(values, prefix=""):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {prefix + k: None for k in ("median", "p10", "p90", "p95", "p99", "maximum")}
    return {prefix + k: float(v) for k, v in zip(
        ("median", "p10", "p90", "p95", "p99", "maximum"),
        [*np.quantile(values, [.5, .1, .9, .95, .99]), np.max(values)])}


def load_inputs(out, allow_partial=False):
    required = ["completion.json", "scores.csv", "fidelity.csv", "models.json", "audits.json", "plan.json"]
    absent = [n for n in required if not (out / n).exists()]
    if absent:
        raise RuntimeError("Run is not complete; missing " + ", ".join(absent))
    completion = json.loads((out / "completion.json").read_text())
    if completion["episodes"] != 16 and not allow_partial:
        raise RuntimeError("Only a partial/smoke run exists. Complete all 16 episodes before summarizing.")
    for name in ("scores.csv", "fidelity.csv", "audits.json"):
        if sha(out / name) != completion["result_sha256"][name]:
            raise RuntimeError("Completion record is stale or a run is still writing: " + name)
    if sha(out / "models.json") != completion["model_records_sha256"]:
        raise RuntimeError("Model records changed after completion")
    if sha(out / "plan.json") != completion["plan_sha256"]:
        raise RuntimeError("Plan changed after completion")
    scores = pd.read_csv(out / "scores.csv")
    fidelity = pd.read_csv(out / "fidelity.csv")
    models = json.loads((out / "models.json").read_text())
    audits = json.loads((out / "audits.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    if set(scores.method) != set(METHODS) or set(m["method"] for m in models) != set(METHODS):
        raise ValueError("Candidate bank methods do not match the declared grid")
    if scores.duplicated(["case", "method"]).any():
        raise ValueError("Repeated case/method score")
    if not np.isfinite(scores.log_bf).all() or not np.isfinite(fidelity.mismatch).all():
        raise ValueError("Nonfinite score/fidelity")
    if not (scores.groupby("case").method.nunique() == len(METHODS)).all():
        raise ValueError("Incomplete paired case")
    if len(scores) != completion["score_rows"] or scores.case.nunique() != completion["cases"]:
        raise ValueError("Completion case counts do not match score table")
    if completion["episodes"] == 16:
        for method in METHODS:
            per = scores[scores.method == method]
            for cohort in ("calibration", "evaluation"):
                group = per[per.cohort == cohort]
                if len(group) != 48 or group.episode.nunique() != 8:
                    raise ValueError("Expected eight episodes/six cases per cohort")
                for category in ("noise", "glitch", "signal"):
                    if len(group[group.category == category]) != (32 if category == "signal" else 8):
                        raise ValueError("Unexpected cohort/category denominator")
                if set(group[group.category == "signal"].snr) != set(SNRS):
                    raise ValueError("Signal SNR grid changed")
    return completion, scores, fidelity, models, audits, plan


def ranking_tables(scores):
    thresholds, rates = [], []
    annotated = scores.copy()
    annotated["detected"] = False
    annotated["calibration_numerically_valid"] = False
    for method in METHODS:
        per = annotated[annotated.method == method]
        background = per[(per.cohort == "calibration") & (per.category != "signal")]
        cutoff, allowed, accepted = threshold(background.log_bf)
        valid_calibration = bool(background.valid.all())
        thresholds.append(dict(method=method, threshold_log_bf=cutoff,
            calibration_n=int(len(background)), target_acceptance=.1,
            allowed_strict_exceedances=allowed, calibration_accepted=accepted,
            calibration_acceptance=accepted / len(background), numerically_valid=valid_calibration))
        annotated.loc[annotated.method == method, "detected"] = per.log_bf > cutoff
        annotated.loc[annotated.method == method, "calibration_numerically_valid"] = valid_calibration
        per = annotated[annotated.method == method]
        for cohort in ("calibration", "evaluation"):
            for category in ("background", "noise", "glitch", "signal"):
                selected = per[per.cohort == cohort]
                selected = selected[selected.category != "signal"] if category == "background" else selected[selected.category == category]
                for snr in (SNRS if category == "signal" else (0,)):
                    group = selected[selected.snr == snr]
                    if len(group) == 0:
                        continue
                    count = int(group.detected.sum())
                    rates.append(dict(method=method, cohort=cohort, category=category, snr=snr,
                        n=int(len(group)), accepted=count, acceptance=count / len(group),
                        numerically_valid=bool(valid_calibration and group.valid.all()),
                        invalid_cases=int((~group.valid).sum())))
    original = annotated[annotated.method == "original"][["case", "log_bf", "detected", "valid", "calibration_numerically_valid"]].rename(
        columns={"log_bf": "original_log_bf", "detected": "original_detected", "valid": "original_valid", "calibration_numerically_valid": "original_calibration_valid"})
    paired = annotated.merge(original, on="case", validate="many_to_one")
    paired["delta_log_bf"] = paired.log_bf - paired.original_log_bf
    paired["signed_regret_nats"] = -paired.delta_log_bf
    paired["positive_regret_nats"] = paired.signed_regret_nats.clip(lower=0)
    paired["lost_detection"] = paired.original_detected & ~paired.detected
    paired["gained_detection"] = ~paired.original_detected & paired.detected
    pair_summary = []
    for keys, group in paired.groupby(["method", "cohort", "category", "snr"], sort=False):
        method, cohort, category, snr = keys
        pair_summary.append(dict(method=method, cohort=cohort, category=category, snr=int(snr),
            n=int(len(group)),
            **metric_quantiles(group.delta_log_bf, "delta_log_bf_"),
            **metric_quantiles(group.signed_regret_nats, "signed_regret_"),
            **metric_quantiles(group.positive_regret_nats, "positive_regret_"),
            lost_detection=int(group.lost_detection.sum()), gained_detection=int(group.gained_detection.sum()),
            both_detected=int((group.original_detected & group.detected).sum()),
            neither_detected=int((~group.original_detected & ~group.detected).sum()),
            numerically_valid=bool(group.valid.all() and group.original_valid.all()),
            detection_comparison_numerically_valid=bool(group.valid.all() and group.original_valid.all()
                and group.calibration_numerically_valid.all() and group.original_calibration_valid.all())))
    return pd.DataFrame(thresholds), pd.DataFrame(rates), paired, pd.DataFrame(pair_summary)


def fidelity_table(fidelity):
    records = []
    for (role, method), group in fidelity.groupby(["role", "method"], sort=False):
        # A second summary keeps one descriptive value per waveform. PSD spread
        # and waveform spread are deliberately not presented as uncertainty.
        across_psd = group.groupby("waveform").mismatch.median().to_numpy()
        records.append(dict(role=role, method=method, row_count=int(len(group)),
            waveform_count=int(group.waveform.nunique()), psd_pair_count=int(group.episode.nunique()),
            **metric_quantiles(group.mismatch, "pooled_mismatch_"),
            **metric_quantiles(across_psd, "waveform_median_mismatch_"),
            dependence="Same waveforms repeated over PSD pairs; descriptive quantiles only"))
    return pd.DataFrame(records)


def storage_table(models, plan):
    # All deployment arrays were serialized at float32 precision. Original's
    # declared width and payload therefore recover the exact bank membership.
    original = next(m for m in models if m["method"] == "original")
    width = original["rank"]
    bank_n = original["payload_bytes"] // (4 * width)
    if bank_n != 1065:
        raise ValueError("Unexpected finite bank membership")
    rows, break_even = [], []
    by_method = {m["method"]: m for m in models}
    for model in models:
        rank = model["rank"]
        overhead = 0 if model["method"] == "original" else model["payload_bytes"] - 4 * bank_n * rank
        rows.append(dict(**model, bank_size=bank_n, float_bytes=4, waveform_width=width,
            fixed_payload_bytes=overhead,
            payload_ratio_to_original=model["payload_bytes"] / original["payload_bytes"],
            artifact_ratio_to_original=model["artifact_bytes"] / original["artifact_bytes"],
            warm_decode_ms=model["decode_seconds"] * 1000,
            coordinate_payload_bytes=0 if model["method"] == "original" else bank_n * rank * 4,
            payload_with_encoder_bytes=model["payload_bytes"] + model["encoder_bytes"],
            payload_with_encoder_ratio=(model["payload_bytes"] + model["encoder_bytes"]) / original["payload_bytes"]))
        if model["method"].startswith("vae"):
            for comparator in ("original", "pca4", "pca8", "pca16", "pca32"):
                other = by_method[comparator]
                other_fixed = 0 if comparator == "original" else other["payload_bytes"] - 4 * bank_n * other["rank"]
                slope = 4 * (other["rank"] - rank)
                difference = overhead - other_fixed
                if slope > 0:
                    minimum, maximum, status = max(1, math.floor(difference / slope) + 1), None, "above_minimum"
                elif slope == 0:
                    minimum, maximum, status = (1, None, "all_positive_bank_sizes") if difference < 0 else (None, None, "never")
                elif difference < 0:
                    minimum, maximum, status = 1, math.ceil(difference / slope) - 1, "below_maximum"
                else:
                    minimum, maximum, status = None, None, "never"
                break_even.append(dict(method=model["method"], comparator=comparator,
                    strictly_smaller_payload_minimum_bank_n=minimum,
                    strictly_smaller_payload_maximum_bank_n=maximum, status=status,
                    comparison="float32 fixed decoder/basis plus N coordinates; no encoder, metadata or caches",
                    smaller_at_current_n=bool(model["payload_bytes"] < other["payload_bytes"])))
    return pd.DataFrame(rows), pd.DataFrame(break_even)


def audit_summary(audits, scores):
    errors = {"gaussian": [], "noise_marginal": []}
    adequacy = []
    for audit in audits:
        for detector in ("H1", "L1"):
            part = audit[detector]
            errors["gaussian"].append(part["maximum_gaussian_loglike_error"])
            errors["noise_marginal"].append(part["maximum_noise_marginal_loglike_error"])
        if "original_bank_fixed_time_best_mismatch" in audit:
            adequacy.append(dict(episode=audit["episode"], cohort=audit["cohort"],
                mismatch=audit["original_bank_fixed_time_best_mismatch"]))
    unique_cases = scores.drop_duplicates("case")
    return dict(parity_max_gaussian_loglike_error=max(errors["gaussian"]),
        parity_max_noise_marginal_loglike_error=max(errors["noise_marginal"]),
        all_case_grid_refinement_passed=bool(scores.valid.all()),
        maximum_final_grid_change=float(unique_cases.max_grid_delta.max()),
        invalid_cases=unique_cases.loc[~unique_cases.valid, "case"].tolist(),
        setup_seconds_all_models=float(sum(a["setup_seconds"] for a in audits)),
        scoring_seconds_all_models=float(unique_cases.scoring_seconds_all_methods.sum()),
        original_bank_fixed_time_adequacy=adequacy,
        original_bank_fixed_time_adequacy_quantiles=metric_quantiles([a["mismatch"] for a in adequacy]),
        timing_scope="Bank decoding timed separately; scoring times jointly include every model and adaptive grids")


def noise_audit_table(audits):
    records = []
    for audit in audits:
        for detector in ("H1", "L1"):
            part = audit[detector]
            ratio = part.get("band_power_to_gaussian_expectation")
            records.append(dict(episode=audit["episode"], cohort=audit["cohort"],
                category=audit["category"], detector=detector,
                band_power_to_gaussian_expectation=ratio,
                median_whitened_power=part.get("median_whitened_power"),
                ratio_gt10_posthoc_diagnostic=None if ratio is None else bool(ratio > 10),
                used_for_exclusion=False,
                interpretation="Posthoc conditioning diagnostic; all episodes retained"))
    table = pd.DataFrame(records)
    grouped = []
    for category, group in table.groupby("category", sort=False):
        ratio = group.band_power_to_gaussian_expectation.dropna().to_numpy(dtype=float)
        power = group.median_whitened_power.dropna().to_numpy(dtype=float)
        grouped.append(dict(category=category, detector_segments=int(len(group)),
            diagnostics_available=int(len(ratio)),
            band_power_ratio_minimum=float(np.min(ratio)) if len(ratio) else None,
            band_power_ratio_median=float(np.median(ratio)) if len(ratio) else None,
            band_power_ratio_maximum=float(np.max(ratio)) if len(ratio) else None,
            detector_segments_ratio_gt10=int(np.sum(ratio > 10)),
            median_whitened_power_minimum=float(np.min(power)) if len(power) else None,
            median_whitened_power_maximum=float(np.max(power)) if len(power) else None))
    return table, grouped


def make_figure(out, fidelity, storage, rates, thresholds, smoke, numerically_valid, detection_validity):
    colors = {m: "#5c6268" if m == "original" else "#2f6b9a" if m.startswith("pca") else "#c17632" for m in METHODS}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), constrained_layout=True)
    ax = axes[0, 0]
    methods = METHODS[1:]
    held = fidelity[fidelity.role == "heldout"].set_index("method")
    for i, method in enumerate(methods):
        vals = held.loc[method]
        y = len(methods) - 1 - i
        median, p90, p99 = [max(1e-8, float(vals[f"pooled_mismatch_{k}"])) for k in ("median", "p90", "p99")]
        ax.plot([median, p99], [y, y], color=colors[method], alpha=.45, linewidth=1.3)
        ax.plot(median, y, "o", color=colors[method], markersize=5)
        ax.plot(p90, y, "|", color=colors[method], markersize=9)
        ax.plot(p99, y, "x", color=colors[method], markersize=5)
    ax.set_yticks(np.arange(len(methods)), [LABELS[m] for m in methods[::-1]])
    ax.set_xscale("log")
    ax.set_xlabel("Fixed-time, sign-optimized PSD mismatch")
    ax.set_title("A  Heldout fidelity: median / p90 / p99")
    ax.grid(axis="x", color="#d9dde1", linewidth=.6)
    ax.text(.02, -.19, "194 waveforms reused across PSD pairs; descriptive spread", transform=ax.transAxes, fontsize=9)

    ax = axes[0, 1]
    storage = storage.set_index("method")
    for i, method in enumerate(METHODS):
        y = len(METHODS) - 1 - i
        fraction = float(storage.loc[method, "payload_ratio_to_original"])
        ax.barh(y, fraction, height=.58, color=colors[method])
        timing = "stored directly" if method == "original" else f"{storage.loc[method, 'warm_decode_ms']:.2f} ms"
        ax.text(fraction+.012, y, timing, va="center", fontsize=9)
    ax.set_yticks(np.arange(len(METHODS)), [LABELS[m] for m in METHODS[::-1]])
    ax.set_xlim(0, 1.24)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Float32 deployment payload / original bank")
    ax.set_title("B  Storage; labels give warm whole-bank decoding")
    ax.grid(axis="x", color="#d9dde1", linewidth=.6)
    ax.set_axisbelow(True)

    ax = axes[1, 0]
    detections = rates[(rates.cohort == "evaluation") & (rates.category == "signal")]
    matrix = detections.pivot(index="method", columns="snr", values="accepted").reindex(index=METHODS, columns=SNRS)
    cmap = LinearSegmentedColormap.from_list("detection_counts", ["#f3f7fa", "#2f6b9a"])
    if len(detections):
        ax.imshow(matrix, vmin=0, vmax=8, aspect="auto", cmap=cmap)
        for i in range(len(METHODS)):
            for j in range(len(SNRS)):
                value = matrix.iloc[i, j]
                if pd.notna(value):
                    denominator = int(detections[(detections.method == METHODS[i]) & (detections.snr == SNRS[j])].iloc[0]["n"])
                    ax.text(j, i, f"{int(value)}/{denominator}", ha="center", va="center", color="white" if value >= 6 else "#222a31")
    else:
        ax.text(.5, .5, "Evaluation absent in smoke run", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylim(len(METHODS)-.5, -.5)
    ax.set_xticks(range(len(SNRS)), SNRS)
    ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
    ax.set_xlabel("Injected network SNR")
    all_positives_invalid = detection_validity["accepted_rows"] > 0 and detection_validity["numerically_valid_accepted_rows"] == 0
    ax.set_title("C  Diagnostic counts; all positives fail numerical checks" if all_positives_invalid else
        "C  Diagnostic detection counts; search validation pending")

    ax = axes[1, 1]
    for i, method in enumerate(METHODS):
        y = len(METHODS) - 1 - i
        selected = rates[rates.method == method]
        for cohort, category, offset, marker, color, label in [
            ("calibration", "background", 0, "s", "#6f777e", "Calibration pooled"),
            ("evaluation", "noise", -.15, "o", "#2f6b9a", "Evaluation noise"),
            ("evaluation", "glitch", .15, "^", "#c17632", "Evaluation blips")]:
            row = selected[(selected.cohort == cohort) & (selected.category == category)]
            if len(row):
                ax.plot(float(row.iloc[0].acceptance), y+offset, marker, color=color,
                    markersize=5, label=label if i == 0 else None)
    ax.axvline(.1, color="#4e565c", linestyle=":", linewidth=1)
    ax.set_xlim(-.02, 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks(np.arange(len(METHODS)), [LABELS[m] for m in METHODS[::-1]])
    ax.set_xlabel("Empirical background acceptance")
    cal_n = int(thresholds.iloc[0].calibration_n)
    eval_rows = rates[(rates.method == "original") & (rates.cohort == "evaluation") & (rates.category == "noise")]
    eval_n = str(int(eval_rows.iloc[0]["n"])) if len(eval_rows) else "absent"
    ax.set_title(f"D  Diagnostic background counts: {cal_n} calibration / {eval_n} per class")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(axis="x", color="#d9dde1", linewidth=.6)
    flag = "SMOKE ONLY — " if smoke else "NUMERICAL GATE FAILED — " if not numerically_valid else ""
    fig.suptitle(flag + "Compressed CCSN template bank — historical development\n"
        "Ranking panels are diagnostics only: real-noise conditioning validation FAILED/PENDING", fontsize=12)
    fig.savefig(out / "summary.png", dpi=180)
    fig.savefig(out / "summary.pdf")
    plt.close(fig)


def make_compression_figure(out, fidelity, storage):
    """Independent representation/storage result without diagnostic rankings."""
    colors = {m: "#5c6268" if m == "original" else "#2f6b9a" if m.startswith("pca") else "#c17632" for m in METHODS}
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), constrained_layout=True)
    ax = axes[0]
    methods = METHODS[1:]
    held = fidelity[fidelity.role == "heldout"].set_index("method")
    for i, method in enumerate(methods):
        vals = held.loc[method]
        y = len(methods) - 1 - i
        median, p90, p99 = [max(1e-8, float(vals[f"pooled_mismatch_{k}"])) for k in ("median", "p90", "p99")]
        ax.plot([median, p99], [y, y], color=colors[method], alpha=.45, linewidth=1.3)
        ax.plot(median, y, "o", color=colors[method], markersize=5)
        ax.plot(p90, y, "|", color=colors[method], markersize=9)
        ax.plot(p99, y, "x", color=colors[method], markersize=5)
    ax.set_yticks(np.arange(len(methods)), [LABELS[m] for m in methods[::-1]])
    ax.set_xscale("log")
    ax.set_xlabel("Fixed-time, sign-optimized PSD mismatch")
    ax.set_title("Heldout fidelity in actual PSDs")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", linestyle="None", color="#4d555c", label="Median", markersize=5),
        Line2D([0], [0], marker="|", linestyle="None", color="#4d555c", label="p90", markersize=9),
        Line2D([0], [0], marker="x", linestyle="None", color="#4d555c", label="p99", markersize=5)],
        loc="upper left", frameon=False, fontsize=9)
    ax.grid(axis="x", color="#d9dde1", linewidth=.6)
    ax.text(.02, -.19, "194 waveforms × 16 PSD pairs; correlated, descriptive quantiles", transform=ax.transAxes, fontsize=9)
    ax = axes[1]
    store = storage.set_index("method")
    for i, method in enumerate(METHODS):
        y = len(METHODS) - 1 - i
        fraction = float(store.loc[method, "payload_ratio_to_original"])
        ax.barh(y, fraction, height=.58, color=colors[method])
        timing = "stored directly" if method == "original" else f"{store.loc[method, 'warm_decode_ms']:.2f} ms"
        ax.text(fraction+.012, y, timing, va="center", fontsize=9)
    ax.set_yticks(np.arange(len(METHODS)), [LABELS[m] for m in METHODS[::-1]])
    ax.set_xlim(0, 1.24)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Float32 deployment payload / original bank")
    ax.set_title("Storage; labels give warm whole-bank decoding")
    ax.grid(axis="x", color="#d9dde1", linewidth=.6)
    ax.set_axisbelow(True)
    ax.text(.02, -.19, "1,065 templates; decoder/basis + coordinates; encoder excluded", transform=ax.transAxes, fontsize=9)
    fig.suptitle("Compression and fidelity — search performance not validated", fontsize=14)
    fig.savefig(out / "compression.png", dpi=180)
    fig.savefig(out / "compression.pdf")
    plt.close(fig)


def write_readme(out, summary, storage, rates, paired):
    smoke = summary["episodes"] != 16
    cut = summary["tables"]["thresholds"][0]
    noise = next((r for r in summary["noise_diagnostics"] if r["category"] == "noise"), {})
    noise_note = (f"- **Noise/PSD audit:** {noise['detector_segments_ratio_gt10']}/{noise['detector_segments']} detector segments have band-power/PSD ratio >10; "
        f"ratio range {noise['band_power_ratio_minimum']:.3g}–{noise['band_power_ratio_maximum']:.3g}, "
        f"median-whitened-power range {noise['median_whitened_power_minimum']:.3g}–{noise['median_whitened_power_maximum']:.3g}. "
        "The >10 flag is posthoc and excludes no episode." if noise.get("diagnostics_available", 0) else
        "- **Noise/PSD audit:** conditioning diagnostics unavailable in this older snapshot.")
    lines = ["# Compressed template-bank development results", "",
        "- **Status:** " + ("partial smoke run; no population conclusion." if smoke else "Numerical finite-bank control complete; real-noise conditioning validation **FAILED/PENDING**."),
        "- **Search performance:** **not validated**. Ranking and detection counts below are retained as conditioning diagnostics only.",
        noise_note,
        f"- **Numerical validity:** all score refinements passed = {summary['audits']['all_case_grid_refinement_passed']}.",
        "- **Comparison:** identical 1,065 training-bank indices and weights; original waveforms, exact training-only PCA4/8/16/32, VAE4/8 seeds 0/1/2.",
        f"- **Calibration:** strict score exceedance; at most {cut['allowed_strict_exceedances']} of {cut['calibration_n']} pooled noise/blip cases; the empirical target is at most 10%.",
        "- **Evaluation:** noise/blip acceptance and original-waveform detections are separate; a complete run has eight episodes per SNR.",
        "- **Interpretation:** these counts cannot establish a search false-alarm rate or precise sensitivity; retain all VAE seeds and negative comparisons.",
        "- **Conditioning:** see the amended [protocol](../studies/compressed_bank_20261010/PROTOCOL.md) for long-source filtering and the rectangular analysis window. Physical real-noise covariance has not been validated.",
        "- **Fidelity/storage:** representation comparisons remain useful independently of strain conditioning. Actual-PSD mismatch quantiles are descriptive; the same 194 heldout waveforms recur across PSD pairs.",
        "- **Cost:** float32 decoder/basis plus bank coordinates; encoder and decoded waveform/FFT caches are excluded from static-bank storage.",
        "", "![Development diagnostics](summary.png)", "", "**Detection counts are diagnostics; they are not validated search sensitivity.**", "", "| Bank | Payload / original | Warm decode [ms] | Diagnostic SNR4 | SNR6 | SNR8 | SNR12 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        item = storage[storage.method == method].iloc[0]
        detection = rates[(rates.method == method) & (rates.cohort == "evaluation") & (rates.category == "signal")]
        counts = []
        for snr in SNRS:
            row = detection[detection.snr == snr]
            counts.append(f"{int(row.iloc[0].accepted)}/{int(row.iloc[0]['n'])}" if len(row) else "—")
        timing = "stored" if method == "original" else f"{item.warm_decode_ms:.3f}"
        lines.append(f"| {LABELS[method]} | {item.payload_ratio_to_original:.2%} | {timing} | " + " | ".join(counts) + " |")
    validity = summary["diagnostic_detection_validity"]
    if validity["accepted_rows"] and not validity["numerically_valid_accepted_rows"]:
        lines += ["", "- **Apparent detections:** every accepted evaluation signal belongs to an episode that failed numerical checks: "
            + ", ".join(validity["accepted_episode_ids"]) + ". None establishes a validated recovery."]
    lines += ["", "- `thresholds.csv`: per-bank empirical cutoffs and denominators.",
        "- `ranking_summary.csv`: separate calibration/evaluation acceptance and SNR detection counts.",
        "- `paired_summary.csv` and `paired_scores.csv`: signed Δlog Bayes factor, original-minus-compressed regret, and lost/gained detections.",
        "- `fidelity_summary.csv`: descriptive mismatch distributions, including tail quantiles and waveform-median summaries.",
        "- `storage_summary.csv` and `storage_break_even.csv`: payload/archive sizes, encoder cost, decoding, and static storage break-even bank sizes.",
        "- `noise_audit.csv`: per-detector band-power/PSD ratios and median whitened powers. Ratio >10 is a posthoc diagnostic only; no episode is excluded.",
        "- `summary.json`: numerical audits, provenance hashes, scope qualifications, and complete summary tables.",
        "", "Regret is signed original-minus-compressed log B; negative regret means the compressed bank scored higher. Positive regret is also reported separately.",
        "", "Reproduce from `starccato_lvk/`:", "", "```bash", "uv run --no-sync python studies/compressed_bank_20261010/summarize.py", "```", ""]
    (out / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--allow-partial", action="store_true", help="Label a completed smoke run as partial; never infer population performance")
    args = parser.parse_args()
    out = args.out.resolve()
    completion, scores, fidelity, models, audits, plan = load_inputs(out, args.allow_partial)
    thresholds, rates, paired, pair_summary = ranking_tables(scores)
    fidelity_summary = fidelity_table(fidelity)
    storage, break_even = storage_table(models, plan)
    numerical = audit_summary(audits, scores)
    noise_audit, noise_diagnostics = noise_audit_table(audits)
    accepted_signals = paired[(paired.cohort == "evaluation") & (paired.category == "signal") & paired.detected]
    detection_validity = dict(accepted_rows=int(len(accepted_signals)),
        numerically_valid_accepted_rows=int(accepted_signals.valid.sum()),
        accepted_episode_ids=sorted(set(accepted_signals.episode)))
    tables = {"thresholds": thresholds, "ranking_summary": rates, "paired_scores": paired,
        "paired_summary": pair_summary, "fidelity_summary": fidelity_summary,
        "storage_summary": storage, "storage_break_even": break_even, "noise_audit": noise_audit}
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False)
    # JSON conversion replaces heterogeneous frame missing values with null.
    summary = dict(status="numerical_control_complete_conditioning_failed_pending" if completion["episodes"] == 16 else "partial_smoke_only",
        episodes=completion["episodes"], cases=completion["cases"],
        numerically_valid=bool(completion["all_grid_passed"] and scores.valid.all()),
        search_performance_validated=False,
        search_validation_status="Real-noise conditioning validation FAILED/PENDING; numerical ranking counts are diagnostics only",
        search_validation_reasons=[
            "Band-power/PSD ratios in several labelled noise segments are far above the stationary Gaussian expectation.",
            "Conditioning and physical finite-window covariance remain under investigation.",
            "This historical eight-episode evaluation cannot establish a precise search sensitivity or false-alarm rate."],
        threshold_definition="Each bank's descending calibration noise/blip score at zero-based index floor(0.1*n); accept strictly above it. Full n=16 gives <=1/16 acceptance",
        delta_definition="compressed minus original log B; signed regret is original minus compressed",
        audits=numerical, noise_diagnostics=noise_diagnostics,
        diagnostic_detection_validity=detection_validity, qualifications=NOTES,
        provenance=dict(completion_sha256=sha(out / "completion.json"),
            summarize_sha256=sha(__file__), input_sha256={n:sha(out / n) for n in ["scores.csv", "fidelity.csv", "models.json", "audits.json", "plan.json"]}),
        tables={name:json.loads(table.to_json(orient="records")) for name, table in tables.items() if name != "paired_scores"})
    write_json(out / "summary.json", summary)
    make_figure(out, fidelity_summary, storage, rates, thresholds, completion["episodes"] != 16, summary["numerically_valid"], detection_validity)
    make_compression_figure(out, fidelity_summary, storage)
    write_readme(out, summary, storage, rates, pair_summary)
    print(json.dumps(dict(status=summary["status"], numerically_valid=summary["numerically_valid"],
        episodes=completion["episodes"], cases=completion["cases"], outputs=str(out)), indent=2))


if __name__ == "__main__":
    main()
