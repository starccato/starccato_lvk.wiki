"""Source-backed WDM representation summary; no search ranking or speed claim."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/starccato_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parents[1] / "out_wdm_bank_20261010"
METRICS = ("mismatch", "psd_residual_fraction", "full_residual_fraction", "out_of_band_fraction", "out_of_band_residual_fraction")
GRID_LABELS = {"nt64_nf32": "7.8125 ms × 64 Hz", "nt32_nf64": "15.625 ms × 32 Hz"}
QUANTILES = ("median", "p90", "p95", "p99", "maximum")
QUALIFICATIONS = [
    "Representation preflight only: no strain likelihood, noise ranking, detection sensitivity, or search throughput is evaluated.",
    "White-Gaussian full-space parity does not validate a colored-noise diagonal WDM likelihood or sparse-cell evidence approximation.",
    "One archived calibration PSD weights 300–800 Hz; this is a conditional metric rather than evidence of broad PSD robustness.",
    "Shared masks use training waveforms only; per-template top-K retains each waveform's own largest physical coefficients, with index storage counted separately for every bank template.",
    "Existing VAEs are frozen source-waveform reconstructions; no VAE is trained on WDM coordinates in this preflight.",
    "Five-shift guards reuse the same 194 sources; shift-specific quantiles and worst-shift envelopes are descriptive and are not independent-source confidence intervals.",
    "Guard JSON contains quantiles, not raw shifted residuals; no pooled-across-shifts quantile is invented or calculated by averaging quantiles.",
    "Overlap mismatch is sign optimized at fixed time. Residual fractions retain the signed reconstruction and include amplitude attenuation.",
    "Out-of-band fraction is reconstructed power outside 300–800 Hz; it includes source power outside the band and is not solely newly introduced leakage.",
    "Payloads include float32 values and uint16 WDM locations; shared configuration and identities cancel. Deployment archive overhead, caches and operational costs are not counted.",
    "Native dense WDM stores the padded 2,048 coordinates; the original bank stores 407 source samples per template.",
    "Weighted PCA is fitted to the single reference PSD; the existing VAEs were previously trained without that weighting. This comparison does not isolate an architecture advantage.",
    "Shared masks are selected by physical energy across training shifts, rather than optimized for this reference PSD. These particular masks do not exhaust possible WDM representations.",
    "Band-degenerate reconstructions have effectively zero reference-band norm; their normalized overlaps are undefined, and the runner assigns mismatch 1 as an explicit failure convention.",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot serialize an empty summary table")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values):
    values = np.asarray(values, dtype=float)
    return {key: float(value) for key, value in zip(QUANTILES,
        [*np.quantile(values, [.5, .9, .95, .99]), np.max(values)])}


def method_info(method):
    for expression, family in ((r"shared_mask_k(\d+)", "shared_mask"),
                               (r"per_template_topk_k(\d+)", "per_template_topk"),
                               (r"weighted_pca(\d+)", "weighted_pca")):
        match = re.fullmatch(expression, method)
        if match:
            return dict(family=family, rank_or_cells=int(match.group(1)), seed=None)
    match = re.fullmatch(r"existing_vae(\d+)_s(\d+)", method)
    if match:
        return dict(family="existing_vae", rank_or_cells=int(match.group(1)), seed=int(match.group(2)))
    if method == "dense_wdm":
        return dict(family="dense_wdm", rank_or_cells=2048, seed=None)
    if method == "original":
        return dict(family="original", rank_or_cells=407, seed=None)
    raise ValueError("Unexpected representation method: " + method)


def load_inputs(out):
    parity = read_json(out / "parity_probe.json")
    sparsity = read_json(out / "sparsity_probe.json")
    if sha(out / "fidelity.csv") != sparsity["fidelity_csv_sha256"]:
        raise RuntimeError("Fidelity file changed or the runner is still writing")
    if sha(out / "training_masks.npz") != sparsity["training_masks_sha256"]:
        raise RuntimeError("Training mask artifact changed")
    for path, digest in sparsity["source_hashes"].items():
        if sha(path) != digest:
            raise RuntimeError("Source input/code changed after the preflight: " + path)
    if sha(HERE / "parity_probe.py") != parity["provenance"]["script_sha256"]:
        raise RuntimeError("Parity script changed after its recorded run")
    if (sparsity["n_train"], sparsity["n_heldout"], sparsity["n_padded"], sparsity["fs"], sparsity["source_samples"]) != (1065, 194, 2048, 4096, 407):
        raise ValueError("Declared source/frame membership changed")
    if set(sparsity.get("eos_train", [])) & set(sparsity.get("eos_heldout", [])):
        raise ValueError("Training and heldout source EOS groups overlap")
    for deployment in sparsity.get("deployments", []):
        path = out / "deployment" / (deployment["name"] + ".npz")
        if sha(path) != deployment["sha256"] or path.stat().st_size != deployment["artifact_bytes"]:
            raise RuntimeError("Local deployment artifact changed: " + str(path))
        with np.load(path, allow_pickle=False) as arrays:
            if sum(arrays[name].nbytes for name in arrays.files) != deployment["payload_bytes"]:
                raise ValueError("Deployment payload byte count does not replay")
    with (out / "fidelity.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = set()
    groups = {}
    for row in rows:
        for field in ("count", "payload_bytes", "waveform"):
            row[field] = int(row[field])
        for field in METRICS:
            row[field] = float(row[field])
            if not np.isfinite(row[field]):
                raise ValueError("Nonfinite representation metric")
        if row.get("band_degenerate") not in {"True", "False"}:
            raise ValueError("Missing or malformed band-degeneracy flag")
        row["band_degenerate"] = row["band_degenerate"] == "True"
        info = method_info(row["method"])
        if row["count"] != info["rank_or_cells"]:
            raise ValueError("Method count and declared rank/support disagree")
        key = (row["method"], row["tiling"], row["waveform"])
        if key in keys:
            raise ValueError("Duplicate waveform/method/tiling row")
        keys.add(key)
        groups.setdefault((row["method"], row["tiling"]), []).append(row)
    expected = {(f"weighted_pca{rank}", "source") for rank in (4, 8, 16, 32)}
    expected.add(("original", "source"))
    expected |= {(f"existing_vae{rank}_s{seed}", "source") for rank in (4, 8) for seed in (0, 1, 2)}
    for tiling in GRID_LABELS:
        expected.add(("dense_wdm", tiling))
        for count in sparsity["counts"]:
            for method in (f"shared_mask_k{count}", f"per_template_topk_k{count}"):
                expected.add((method, tiling))
    if set(groups) != expected:
        raise ValueError("Method/support grid is incomplete or unexpected")
    for key, group in groups.items():
        if len(group) != 194 or {r["waveform"] for r in group} != set(range(194)):
            raise ValueError("Expected the same 194 heldout sources for every arm: " + str(key))
        if len({r["payload_bytes"] for r in group}) != 1:
            raise ValueError("Payload varies within a bank")
        method, tiling = key
        family = method_info(method)["family"]
        rank = group[0]["count"]
        n, width = sparsity["n_train"], sparsity["source_samples"]
        expected_bytes = {"shared_mask": 4*n*rank + 2*rank,
            "per_template_topk": 6*n*rank, "weighted_pca": 4*(width*(rank+1)+n*rank),
            "original": 4*n*width, "dense_wdm": 4*n*sparsity["n_padded"]}.get(family)
        if expected_bytes is not None and group[0]["payload_bytes"] != expected_bytes:
            raise ValueError("Reported payload disagrees with float32/uint16 accounting")
    return parity, sparsity, groups


def summarize_fidelity(groups, sparsity):
    summary = []
    for (method, tiling), group in groups.items():
        info = method_info(method)
        payload = group[0]["payload_bytes"]
        row = dict(method=method, tiling=tiling, **info, waveform_count=len(group),
            payload_bytes=payload, payload_ratio_to_original=payload / sparsity["original_payload_bytes"],
            n_band_degenerate=sum(r["band_degenerate"] for r in group),
            count_role="retained independent WDM coordinates" if info["family"] in {"shared_mask", "per_template_topk", "dense_wdm"} else
                "source samples per waveform" if info["family"] == "original" else "source-model rank or latent dimension")
        for metric in METRICS:
            row.update({metric + "_" + key: value for key, value in quantiles([r[metric] for r in group]).items()})
        summary.append(row)
    return summary


def guard_tables(sparsity):
    rows, envelopes = [], []
    grouped = {}
    for guard in sparsity["guards"]:
        row = dict(tiling=guard["tiling"], retained_cells=guard["count"],
            shift_seconds=guard["shift_seconds"], waveform_count=sparsity["n_heldout"],
            dependence="Same heldout sources reused across all shifts")
        for metric in ("psd_residual_fraction", "full_residual_fraction"):
            for key in ("median", "p90", "maximum"):
                row[metric + "_" + key] = guard[metric][key]
        rows.append(row)
        grouped.setdefault((guard["tiling"], guard["count"]), []).append(row)
    expected = {(tiling, count) for tiling in GRID_LABELS for count in sparsity["counts"]}
    if set(grouped) != expected:
        raise ValueError("Shift guard support grid is incomplete")
    for (tiling, count), group in grouped.items():
        if len(group) != len(sparsity["heldout_shifts"]) or {r["shift_seconds"] for r in group} != set(sparsity["heldout_shifts"]):
            raise ValueError("Each shared mask requires all five heldout shifts")
        row = dict(tiling=tiling, retained_cells=count, distinct_sources=sparsity["n_heldout"],
            shifts=len(group), interpretation="Maximum of shift-specific quantiles; not a pooled quantile or confidence bound")
        for metric in ("psd_residual_fraction", "full_residual_fraction"):
            for quantile in ("median", "p90", "maximum"):
                row[metric + "_worst_shift_" + quantile] = max(r[metric + "_" + quantile] for r in group)
        envelopes.append(row)
    return rows, envelopes


def numerical_gates(parity, sparsity):
    failed = []
    if not parity.get("numerical_passed", False):
        failed.append("White-Gaussian full-space parity probe did not pass")
    for check in sparsity["validations"]:
        if check["check"] == "source_roundtrip":
            passed = check["max_error"] <= 1e-9 and check["norm_relative_error"] <= 1e-9
        elif check["check"] == "weighted_pca_source_replay":
            passed = check["max_error"] <= 1e-8
        else:
            passed = bool(check.get("passed", True))
        if not passed:
            failed.append("Source validation failed: " + json.dumps(check, sort_keys=True))
    return dict(white_gaussian_parity_passed=bool(parity.get("numerical_passed", False)),
        source_representation_checks_passed=not any(s.startswith("Source validation") for s in failed),
        numerical_preflight_passed=not failed, failed_checks=failed)


def comparison_figure(out, rows, sparsity, gates):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 11, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.5))
    fig.subplots_adjust(top=.73, bottom=.18, left=.065, right=.985, wspace=.17)
    colors = {"nt64_nf32": "#2f6b9a", "nt32_nf64": "#c17632"}
    floor = 1e-12
    for ax, quantile in zip(axes, ("median", "p90")):
        for tiling in GRID_LABELS:
            for family, linestyle, marker in (("shared_mask", "-", "o"), ("per_template_topk", "--", "s")):
                selected = sorted([r for r in rows if r["tiling"] == tiling and r["family"] == family], key=lambda r:r["rank_or_cells"])
                ax.plot([r["payload_bytes"] / 1024 for r in selected],
                    [max(floor, r["mismatch_" + quantile]) for r in selected],
                    linestyle=linestyle, marker=marker, markersize=3.4, linewidth=1.4,
                    color=colors[tiling])
        selected = sorted([r for r in rows if r["family"] == "weighted_pca"], key=lambda r:r["rank_or_cells"])
        ax.plot([r["payload_bytes"] / 1024 for r in selected],
            [max(floor, r["mismatch_" + quantile]) for r in selected],
            color="#3f464c", linestyle=":", marker="D", markersize=5, linewidth=1.4)
        for row in selected:
            ax.annotate(f"PCA{row['rank_or_cells']}",
                (row["payload_bytes"] / 1024, max(floor, row["mismatch_" + quantile])),
                xytext=(4, -12), textcoords="offset points", fontsize=8, color="#3f464c")
        for row in [r for r in rows if r["family"] == "existing_vae"]:
            ax.plot(row["payload_bytes"] / 1024, max(floor, row["mismatch_" + quantile]),
                marker=("o", "s", "^")[row["seed"]], color="#79569a", markeredgewidth=1.3,
                markersize=5.5, markerfacecolor="none", linestyle="None")
        selected = [r for r in rows if r["family"] == "existing_vae"]
        ax.annotate("Existing VAE4/8", (min(r["payload_bytes"] for r in selected) / 1024,
            max(floor, max(r["mismatch_" + quantile] for r in selected))),
            xytext=(5, 7), textcoords="offset points", fontsize=8, color="#79569a")
        for row in [r for r in rows if r["family"] == "dense_wdm"]:
            ax.plot(row["payload_bytes"] / 1024, max(floor, row["mismatch_" + quantile]),
                "x", color="#4d555c", markersize=7)
        ax.axvline(sparsity["original_payload_bytes"] / 1024, color="#8b9298", linestyle="-.", linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(floor / 2, 1.7)
        ax.set_xlabel("Total bank payload [KiB, logarithmic]")
        ax.set_ylabel("PSD-weighted overlap mismatch")
        ax.set_title("Median across 194 heldout waveforms" if quantile == "median" else
            "90th percentile across the same 194 waveforms")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.grid(color="#d9dde1", linewidth=.6, which="major")
    handles = []
    for tiling in GRID_LABELS:
        for family, linestyle, marker, support in (("shared_mask", "-", "o", "shared mask"),
                                                  ("per_template_topk", "--", "s", "individual indices")):
            handles.append(Line2D([0], [0], color=colors[tiling], linestyle=linestyle, marker=marker,
                markersize=4, label=f"WDM {GRID_LABELS[tiling]}, {support}"))
    handles += [Line2D([0], [0], color="#3f464c", linestyle=":", marker="D", markersize=5,
                    label="Exact weighted PCA4/8/16/32"),
                Line2D([0], [0], color="#79569a", marker="o", markerfacecolor="none", linestyle="None",
                    label="Existing VAE4/8, seeds 0/1/2 (○/□/△)"),
                Line2D([0], [0], color="#4d555c", marker="x", linestyle="None", label="Dense packed WDM"),
                Line2D([0], [0], color="#8b9298", linestyle="-.", label="Original 407-sample bank payload")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .915), ncol=2, frameon=False, fontsize=9)
    flag = "NUMERICAL PREFLIGHT FAILED — " if not gates["numerical_preflight_passed"] else ""
    fig.suptitle(flag + "WDM representation preflight — search performance not tested", fontsize=14, y=.985)
    fig.text(.065, .09, "One archived calibration PSD, 300–800 Hz; fixed time; signed physical coefficients; all retained-K values shown.", fontsize=9)
    fig.text(.065, .045, "Values ≤10⁻¹² plotted at 10⁻¹²; band-degenerate reconstructions assigned mismatch 1. Existing VAEs are source models.", fontsize=9)
    fig.savefig(out / "comparison.png", dpi=180)
    fig.savefig(out / "comparison.pdf")
    plt.close(fig)


def readme(out, summary):
    info = summary["representation"]
    gates = summary["numerical_gates"]
    rows = summary["fidelity_summary"]
    raw = info["original_payload_bytes"]
    dense_ratio = 2048 / 407
    lines = ["# WDM representation preflight", "",
        f"- **Status:** white-Gaussian parity passed = {gates['white_gaussian_parity_passed']}; source representation checks passed = {gates['source_representation_checks_passed']}.",
        "- **Scope:** representation only. Search performance, colored-noise likelihood validity and operational speed remain untested.",
        f"- **Data:** {info['n_train']:,} training sources; {info['n_heldout']} matched heldout sources. One H1 calibration PSD from `{info['reference_episode']}` weights 300–800 Hz; no strain is used.",
        "- **Storage:** signed unwhitened float32 coefficients plus uint16 locations. Shared support stores its indices once; individual support stores indices per template.",
        f"- **Reference:** original 407-sample bank = {raw / 1024:.1f} KiB; dense 2,048-coordinate WDM = {dense_ratio:.2f}× that payload, due to the padded frame.",
        "- **Controls:** exact training-only weighted PCA4/8/16/32; existing VAE4/8 at seeds 0/1/2. No model was retrained on WDM coordinates.",
        "- **Comparison limit:** PCA was fitted to this PSD; existing VAEs were not. Shared WDM masks use physical training energy, not PSD-optimized support. Results concern these tested representations.",
        "- **Metrics:** fixed-time sign-optimized overlap mismatch; signed residual fractions also retain amplitude loss. Outside-band residual measures reconstruction error; total outside-band power includes the source's original content.",
        "- **Degenerate band:** effectively zero reconstructed reference-band norm gives an undefined overlap; these cases are flagged and assigned mismatch 1 by the runner.",
        "- **Shift guards:** the same 194 sources at five shifts; worst-shift quantile envelopes are descriptive. They do not validate fast delay operations or a sparse likelihood.",
        "", "![Full representation comparison](comparison.png)", "",
        "All retained-K curves are shown. The source controls remain separate for every VAE seed:", "",
        "| Source control | Payload [KiB] | PSD mismatch median / p90 | PSD residual median / p90 |",
        "|---|---:|---:|---:|"]
    for row in rows:
        if row["family"] not in {"weighted_pca", "existing_vae"}:
            continue
        lines.append(f"| {row['method']} | {row['payload_bytes'] / 1024:.1f} | "
            f"{row['mismatch_median']:.4g} / {row['mismatch_p90']:.4g} | "
            f"{row['psd_residual_fraction_median']:.4g} / {row['psd_residual_fraction_p90']:.4g} |")
    lines += ["", "Illustrative shared-mask K256 shift diagnostic; all five shifts reuse the same 194 sources:", "",
        "| Tiling | Shift [ms] | PSD residual median / p90 / max |", "|---|---:|---:|"]
    for guard in summary["guards"]:
        if guard["retained_cells"] == 256:
            lines.append(f"| {guard['tiling']} | {guard['shift_seconds'] * 1000:g} | "
                f"{guard['psd_residual_fraction_median']:.4g} / {guard['psd_residual_fraction_p90']:.4g} / "
                f"{guard['psd_residual_fraction_maximum']:.4g} |")
    lines += ["", "- `fidelity_summary.csv`: every support size, tiling and source control; full-space/PSD residuals, mismatch tails and outside-band fractions.",
        "- Local `deployment/` arrays retain representative sparse K32/64/128 and PCA banks; archive size/hash and numerical payload are verified separately.",
        "- `guard_summary.csv`: all five shift-specific quantiles. `guard_envelope.csv`: worst-shift medians/p90s; these are not pooled quantiles.",
        "- `summary.json`: input/code hashes, numerical gates, metric definitions and scope qualifications.",
        "- [Protocol](../studies/wdm_bank_20261010/PROTOCOL.md); `sparsity_probe.json`, `parity_probe.json` and `fidelity.csv` retain the underlying evidence.",
        "", "Reproduce from the LVK checkout with the existing WDM environment:", "", "```bash",
        "UV_CACHE_DIR=/private/tmp/starccato_uv_cache uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bank_20261010/summarize.py",
        "```", ""]
    if gates["failed_checks"]:
        lines[2:2] = ["- **Numerical failures:** " + "; ".join(gates["failed_checks"])]
    (out / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    parity, sparsity, groups = load_inputs(out)
    fidelity = summarize_fidelity(groups, sparsity)
    guards, envelopes = guard_tables(sparsity)
    gates = numerical_gates(parity, sparsity)
    write_csv(out / "fidelity_summary.csv", fidelity)
    write_csv(out / "guard_summary.csv", guards)
    write_csv(out / "guard_envelope.csv", envelopes)
    comparison_figure(out, fidelity, sparsity, gates)
    summary = dict(status="source_representation_preflight_complete" if gates["numerical_preflight_passed"] else "numerical_preflight_failed",
        numerical_gates=gates, search_performance_validated=False, search_speed_measured=False,
        models_retrained=False, sparse_likelihood_validated=False,
        representation={key:sparsity[key] for key in ("n_train", "n_heldout", "n_padded", "fs", "source_samples", "band_hz", "original_payload_bytes", "reference_episode", "reference_detector", "reference_psd", "payload_note", "counts", "training_shifts", "heldout_shifts")},
        metric_definitions=dict(mismatch="1 minus absolute normalized PSD-weighted signed overlap at fixed time",
            psd_residual_fraction="PSD-weighted squared signed reconstruction residual / truth squared norm",
            full_residual_fraction="Full periodic time-domain squared residual / truth squared norm",
            out_of_band_fraction="Reconstructed time-domain power outside 300–800 Hz / its total power",
            out_of_band_residual_fraction="Power of reconstruction-minus-truth outside 300–800 Hz / truth's full-space power",
            guard_envelope="Maximum of the five shift-specific medians/p90s; not a pooled quantile"),
        qualifications=QUALIFICATIONS, fidelity_summary=fidelity,
        guards=guards, guard_envelopes=envelopes, deployments=sparsity.get("deployments", []),
        provenance=dict(summarize_sha256=sha(__file__), input_sha256={name:sha(out / name) for name in
            ("parity_probe.json", "sparsity_probe.json", "fidelity.csv", "training_masks.npz")},
            output_sha256={name:sha(out / name) for name in
                ("fidelity_summary.csv", "guard_summary.csv", "guard_envelope.csv", "comparison.png", "comparison.pdf")}))
    write_json(out / "summary.json", summary)
    readme(out, summary)
    print(json.dumps(dict(status=summary["status"], methods=len(fidelity), heldout=194,
        numerical_passed=gates["numerical_preflight_passed"], outputs=str(out)), indent=2))


if __name__ == "__main__":
    main()
