"""Summarize every frozen direct-WDM VAE fit; no seed or objective selection."""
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
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_OUT = REPO / "out_wdm_vae_20261010"
FROZEN = REPO / "out_faithful_pca_vae"
ROLES = {"train": 1065, "checkpoint_validation": 177, "evidence_validation": 194}
METRICS = ("psd_mismatch", "signed_psd_mismatch", "weighted_full_q_residual_fraction",
    "weighted_band_residual_fraction", "retained_feature_residual_fraction",
    "generated_out_of_band_energy_fraction", "band_prediction_energy_ratio")
VAE_NAMES = [f"beta{b}_d{d}_s{s}" for d in (4, 8) for s in (0, 1, 2) for b in (0, 1)]
METHODS = ["dense_reference", "mask_only"] + [f"roi_pca{d}" for d in (4, 8, 16, 32)] + [f"full_weighted_pca{d}" for d in (4, 8, 16, 32)] + VAE_NAMES
NOTES = [
    "Direct signed-WDM reconstruction and static-bank storage only; no normalized continuous latent prior, evidence, posterior, detector sensitivity or search throughput claim.",
    "Every model uses one fixed calibration PSD and canonical time. Cross-PSD deployment, fractional-delay operations and real-noise covariance remain unvalidated.",
    "All 12 selected model/parameter hashes are verified in models_frozen before the runner's assessment reads evidence-validation values; the final manifest binds that freeze. These historical development waveforms have prior exposure.",
    "Only 177 checkpoint-validation waveforms select checkpoints. All 194 development evidence-validation waveforms are assessed after that freeze; no seed or beta winner is selected.",
    "Beta 0 remains stochastic training with no KL penalty; low encoder variance or good deterministic reconstruction does not calibrate an N(0,I) generative prior.",
    "Beta 1 is literal for the stated globally scaled feature Gaussian objective, with summed features and latent KL; it is not a detector ELBO.",
    "Sign-optimized and signed mismatches are both retained. Signed residual fractions also capture amplitude error; feature/full-Q residual includes generated energy outside the original Fourier band.",
    "Static bank payload includes decoder, all 1065 latents, mean/scale, mask and stored reference gain. Encoder bytes and actual archive overhead are reported separately.",
    "Full weighted PCA uses a compact 407-sample source mean/basis and coordinates; its 4100-byte common analysis reference gain is held downstream, as stated in the runner's deployment metadata.",
    "Warm decoding times are whole-bank microbenchmarks, not inference or search costs.",
    "Late checkpoint and last-window improvement flags are posthoc fixed-budget diagnostics; neither flag certifies convergence or triggers model selection.",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def csv_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def quantiles(values):
    values = np.asarray(values, dtype=float)
    return dict(zip(("median", "p10", "p90", "p99", "maximum"),
        map(float, [*np.quantile(values, [.5, .1, .9, .99]), np.max(values)])))


def info(method):
    m = re.fullmatch(r"beta([01])_d([48])_s([012])", method)
    if m:
        b, d, s = map(int, m.groups()); return dict(family="wdm_vae", beta=b, rank=d, seed=s)
    m = re.fullmatch(r"(roi_pca|full_weighted_pca)(4|8|16|32)", method)
    if m:
        return dict(family=m.group(1), beta=None, rank=int(m.group(2)), seed=None)
    if method in ("dense_reference", "mask_only"):
        return dict(family=method, beta=None, rank=None, seed=None)
    raise ValueError("Unexpected method: " + method)


def load_inputs(out):
    meta, manifest, frozen = [read_json(out / name) for name in ("prepare.json", "manifest.json", "models_frozen.json")]
    for name, field in (("prepare.json", "preparation_sha256"), ("models_frozen.json", "models_frozen_sha256"),
            ("metrics.csv", "metrics_sha256"), ("predictions.npz", "predictions_sha256"), ("deployments.json", "deployments_sha256")):
        if sha(out / name) != manifest[field]: raise RuntimeError("Assessment artifact changed: " + name)
    if sha(out / "features.npz") != meta["features_sha256"]: raise RuntimeError("Training feature freeze changed")
    for path, digest in manifest["source_hashes"].items():
        if sha(REPO / path) != digest: raise RuntimeError("Runner/protocol changed after assessment: " + path)
    for role in ("train", "checkpoint_validation"):
        if sha(FROZEN / f"waveforms_{role}.npz") != meta["source_hashes"][role]: raise RuntimeError("Source split changed")
    if sha(FROZEN / "waveforms_evidence_validation.npz") != manifest["evidence_validation_source_sha256"]: raise RuntimeError("Evidence source split changed")
    if len(frozen["fits"]) != 12 or {entry["model"] for entry in frozen["fits"]} != set(VAE_NAMES): raise ValueError("All12 models must be frozen")
    if (meta["n_train"], meta["n_checkpoint_validation"], manifest["n_evidence_validation"], meta["mask_count"]) != (1065, 177, 194, 576): raise ValueError("Split/support membership changed")
    if frozen["protocol_sha256"] != meta["protocol_sha256"] or frozen["script_sha256"] != meta["script_sha256"]: raise ValueError("Freeze provenance mismatch")
    if set(meta["eos_train"]) & set(meta["eos_checkpoint_validation"]) or set(manifest["eos_evidence_validation"]) & (set(meta["eos_train"]) | set(meta["eos_checkpoint_validation"])): raise ValueError("EOS split overlap")
    fits, histories = {}, {}
    for entry in frozen["fits"]:
        folder = out / "models" / entry["model"]; fit = read_json(folder / "fit.json")
        if sha(folder / "fit.json") != entry["fit_sha256"] or sha(folder / "params.npz") != entry["params_sha256"]: raise RuntimeError("Frozen selected model changed")
        for name, field in (("params.npz", "params_sha256"), ("last_params.npz", "last_params_sha256"), ("history.csv", "history_sha256")):
            if sha(folder / name) != fit[field]: raise RuntimeError("Fit/learning history changed")
        for field in ("protocol_sha256", "script_sha256", "features_sha256"):
            if fit[field] != meta[field]: raise ValueError("Fit belongs to another preparation")
        history = [{key:float(value) for key, value in row.items()} for row in csv_rows(folder / "history.csv")]
        if [h["update"] for h in history] != list(range(100, 8001, 100)): raise ValueError("Incomplete8000update history")
        if not all(np.isfinite(list(h.values())).all() for h in history): raise ValueError("Nonfinite training history")
        best = min(history, key=lambda h:h["checkpoint_validation_sse"])
        if int(best["update"]) != fit["selected_update"] or abs(best["checkpoint_validation_sse"] - fit["checkpoint_validation_sse"]) > 1e-5: raise ValueError("Selected checkpoint does not replay validation minimum")
        fits[fit["model"]], histories[fit["model"]] = fit, history
    paired = []
    for dimension in (4, 8):
        for seed in (0, 1, 2):
            a, b = [fits[f"beta{beta}_d{dimension}_s{seed}"] for beta in (0, 1)]
            if a["initial_tree_sha256"] != b["initial_tree_sha256"] or a["random_stream_seed"] != b["random_stream_seed"]: raise ValueError("Beta pair initialization/RNG differs")
            paired.append(dict(dimension=dimension, seed=seed, matched_initialization=True, matched_random_stream_seed=a["random_stream_seed"]))
    deployment = read_json(out / "deployments.json")
    if {d["method"] for d in deployment} != set(METHODS) - {"dense_reference", "mask_only"}: raise ValueError("Incomplete deployment bank matrix")
    for d in deployment:
        path = out / "deployment" / (d["method"] + ".npz")
        if sha(path) != d["sha256"] or path.stat().st_size != d["artifact_bytes"]: raise RuntimeError("Deployment changed")
        with np.load(path, allow_pickle=False) as arrays:
            if sum(arrays[k].nbytes for k in arrays.files) != d["payload_bytes"]: raise ValueError("Payload count does not replay")
        if d["method"] in fits and d["fit_sha256"] != sha(out / "models" / d["method"] / "fit.json"): raise ValueError("Deployment is not bound to selected fit")
    groups, seen = {}, set()
    for row in csv_rows(out / "metrics.csv"):
        row["waveform"] = int(row["waveform"])
        for metric in METRICS:
            row[metric] = float(row[metric])
            if not np.isfinite(row[metric]): raise ValueError("Nonfinite assessment metric")
        key = (row["method"], row["role"], row["waveform"])
        if key in seen: raise ValueError("Duplicate paired waveform assessment")
        seen.add(key); groups.setdefault(key[:2], []).append(row)
    if set(groups) != {(method, role) for method in METHODS for role in ROLES}: raise ValueError("Incomplete assessment roles/methods")
    for (method, role), rows in groups.items():
        if len(rows) != ROLES[role] or {r["waveform"] for r in rows} != set(range(ROLES[role])): raise ValueError("Assessment waveform membership differs")
    return meta, manifest, frozen, fits, histories, paired, deployment, groups


def fidelity_table(groups):
    rows = []
    for (method, role), group in groups.items():
        row = dict(method=method, role=role, **info(method), waveform_count=len(group),
            band_degenerate_count=sum(r["band_prediction_energy_ratio"] < 1e-24 for r in group))
        for metric in METRICS:
            row.update({metric + "_" + k:v for k, v in quantiles([r[metric] for r in group]).items()})
        rows.append(row)
    return rows


def diagnostics(out, meta, fits, histories, deployments):
    by_method = {d["method"]:d for d in deployments}; rows = []
    with np.load(out / "features.npz") as f:
        x = ((f["checkpoint_validation"][:, f["mask"]] - f["mean"]) / float(f["scale"])).astype(np.float32)
    for method in VAE_NAMES:
        fit, history, deployment = fits[method], histories[method], by_method[method]
        with np.load(out / "models" / method / "params.npz") as p:
            hidden = x
            for i in range(2): hidden = np.tanh(hidden @ p[f"encoder_{i}_w"] + p[f"encoder_{i}_b"])
            mu = hidden @ p["mu_w"] + p["mu_b"]
            logvar = np.clip(hidden @ p["logvar_w"] + p["logvar_b"], -12, 8)
        kl = float(np.mean(.5 * np.sum(mu*mu + np.exp(logvar) - 1 - logvar, axis=1)))
        recorded = fit["checkpoint_validation_latent"]
        if not np.isclose(kl, recorded["mean_kl_total"], rtol=2e-4, atol=2e-4): raise ValueError("Latent KL diagnostic replay differs")
        before = np.mean([h["checkpoint_validation_sse"] for h in history if 6000 < h["update"] <= 7000])
        after = np.mean([h["checkpoint_validation_sse"] for h in history if h["update"] > 7000])
        improvement = float((before-after) / before)
        row = dict(method=method, **info(method), updates=fit["updates"], selected_update=fit["selected_update"],
            selected_checkpoint_validation_sse=fit["checkpoint_validation_sse"], last_checkpoint_validation_sse=history[-1]["checkpoint_validation_sse"],
            late_window_relative_validation_improvement=improvement, late_window_improvement_gt1pct=improvement > .01,
            selected_in_last1000updates=fit["selected_update"] > 7000,
            convergence_status="Fixed 8000-update screen; late-window flags are posthoc, convergence not established",
            checkpoint_mean_kl_total=recorded["mean_kl_total"], checkpoint_mean_mu_squared=recorded["mean_mu_squared"],
            checkpoint_mean_posterior_variance=recorded["mean_encoder_variance"],
            checkpoint_mean_variance_of_encoder_means=float(np.mean(np.var(mu, axis=0))),
            checkpoint_mean_logvar=recorded["mean_logvar"], payload_bytes=deployment["payload_bytes"],
            artifact_bytes=deployment["artifact_bytes"], decoder_bytes=deployment["decoder_bytes"],
            encoder_bytes_excluded_static_bank=deployment["encoder_bytes_excluded_static_bank"],
            warm_whole_bank_decoder_microseconds=deployment["warm_decoder_seconds"] * 1e6,
            training_seconds=fit["training_seconds"])
        rows.append(row)
    return rows


def paired_beta_table(groups):
    rows = []
    for dimension in (4, 8):
        for seed in (0, 1, 2):
            for role in ROLES:
                pair = [sorted(groups[(f"beta{beta}_d{dimension}_s{seed}", role)], key=lambda r:r["waveform"]) for beta in (0, 1)]
                row = dict(dimension=dimension, seed=seed, role=role, waveform_count=ROLES[role], direction="beta1 minus beta0; positive delta increases the named metric; energy ratio has no lower-is-better interpretation")
                for metric in METRICS:
                    delta = np.array([b[metric]-a[metric] for a, b in zip(*pair)])
                    row.update({metric + "_delta_" + k:v for k, v in quantiles(delta).items()})
                    row[metric + "_beta1_lower_count"] = int(np.sum(delta < 0))
                rows.append(row)
    return rows


def figures(out, fidelity, deployment, histories):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "pdf.fonttype":42,
        "axes.spines.top":False, "axes.spines.right":False})
    held = {r["method"]:r for r in fidelity if r["role"] == "evidence_validation"}
    banks = {d["method"]:d for d in deployment}; colors = {0:"#2f6b9a", 1:"#c17632"}; floor = 1e-6
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.1)); fig.subplots_adjust(top=.75, bottom=.18, wspace=.19, left=.065, right=.985)
    for ax, quantile in zip(axes, ("median", "p90")):
        metric = "psd_mismatch_" + quantile
        for family, color, style, marker in (("roi_pca", "#667784", "--", "s"), ("full_weighted_pca", "#3f464c", ":", "D")):
            names = [family+str(rank) for rank in (4, 8, 16, 32)]
            ax.plot([banks[n]["payload_bytes"]/1024 for n in names], [max(floor, held[n][metric]) for n in names], style, color=color, marker=marker, markersize=5)
            for n in names:
                ax.annotate(str(info(n)["rank"]), (banks[n]["payload_bytes"]/1024, max(floor, held[n][metric])), xytext=(3,-11), textcoords="offset points", fontsize=8, color=color)
        for method in VAE_NAMES:
            row = info(method)
            ax.plot(banks[method]["payload_bytes"]/1024, max(floor, held[method][metric]), marker=("o", "s", "^")[row["seed"]],
                color=colors[row["beta"]], markerfacecolor="none" if row["rank"] == 4 else colors[row["beta"]], markersize=6, linestyle="None")
        ax.axhline(max(floor, held["mask_only"][metric]), color="#879198", linestyle="-.", linewidth=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(floor*.65, 1.7)
        ax.set_title("Median heldout mismatch" if quantile == "median" else "90th percentile heldout mismatch")
        ax.set_xlabel("Actual static-bank deployment payload [KiB]"); ax.set_ylabel("Sign-optimized PSD mismatch at fixed time")
        ax.grid(color="#d9dde1", linewidth=.6)
    handles = [Line2D([0],[0],color=colors[b],marker="o",linestyle="None",label=f"Direct WDM VAE, β={b}") for b in (0,1)]
    handles += [Line2D([0],[0],color="#667784",linestyle="--",marker="s",label="Same-support PCA4/8/16/32"),
        Line2D([0],[0],color="#3f464c",linestyle=":",marker="D",label="Full weighted PCA4/8/16/32"),
        Line2D([0],[0],color="#879198",linestyle="-.",label="Mask-only floor (576 coordinates)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,.92), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Direct signed-WDM VAE compression — search performance not tested", fontsize=14, y=.985)
    fig.text(.065,.085,"194 checkpoint-excluded development sources; all 12 VAE fits shown. Seeds 0/1/2: ○/□/△; dimensions 4/8: open/filled.",fontsize=9)
    fig.text(.065,.04,"One fixed PSD, 300–800 Hz. Values ≤10⁻⁶ displayed at 10⁻⁶. Overlapping VAE points are separated in beta_effect.png.",fontsize=9)
    fig.savefig(out/"comparison.png",dpi=180); fig.savefig(out/"comparison.pdf"); plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(12,7.2),sharex=True,sharey="row",constrained_layout=True)
    for col, dimension in enumerate((4,8)):
        for seed in (0,1,2):
            for beta in (0,1):
                h=histories[f"beta{beta}_d{dimension}_s{seed}"]; x=[r["update"] for r in h]; style=("-","--",":")[seed]
                axes[0,col].plot(x,[r["checkpoint_validation_sse"] for r in h],style,color=colors[beta],linewidth=1)
                axes[1,col].plot(x,[r["kl_total"] for r in h],style,color=colors[beta],linewidth=1)
        axes[0,col].set_title(f"Latent dimension {dimension}"); axes[0,col].set_yscale("log")
        axes[1,col].set_xlabel("Training updates")
    axes[0,0].set_ylabel("Checkpoint-only deterministic feature SSE"); axes[1,0].set_ylabel("Stochastic-training batch mean total KL")
    for ax in axes.flat: ax.grid(color="#d9dde1",linewidth=.6)
    fig.suptitle("Fixed 8000-update diagnostics — β0 blue / β1 orange; seeds 0/1/2 solid/dashed/dotted\nCheckpoint minima select models; no convergence or prior-validity claim",fontsize=12)
    fig.savefig(out/"training_diagnostics.png",dpi=180);fig.savefig(out/"training_diagnostics.pdf");plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8))
    fig.subplots_adjust(top=.77, bottom=.22, left=.08, right=.985, wspace=.23)
    for ax, quantile in zip(axes, ("median", "p90")):
        for dimension in (4, 8):
            for beta in (0, 1):
                names = [f"beta{beta}_d{dimension}_s{seed}" for seed in (0, 1, 2)]
                ax.plot((0, 1, 2), [held[n]["psd_mismatch_"+quantile] for n in names],
                    color=colors[beta], linestyle="-" if dimension == 4 else "--",
                    marker="o" if dimension == 4 else "s", markersize=5,
                    markerfacecolor="none" if dimension == 4 else colors[beta],
                    label=f"β={beta}, d={dimension}")
        ax.set_title("Median heldout mismatch" if quantile == "median" else "90th percentile heldout mismatch")
        ax.set_xticks((0,1,2)); ax.set_xlabel("Paired initialization / random-stream seed")
        ax.set_ylabel("Sign-optimized PSD mismatch at fixed time"); ax.grid(color="#d9dde1",linewidth=.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5,.92), ncol=4, frameon=False)
    fig.suptitle("Direct WDM VAE: every β / dimension / seed result", fontsize=14, y=.99)
    fig.text(.08,.085,"194 development sources after checkpoint freeze; β0 training remains stochastic.",fontsize=9)
    fig.text(.08,.035,"One fixed reference PSD. These descriptive seed comparisons do not validate a latent prior or search performance.",fontsize=9)
    fig.savefig(out/"beta_effect.png",dpi=180);fig.savefig(out/"beta_effect.pdf");plt.close(fig)


def readme(out, summary):
    by_method = {r["method"]:r for r in summary["fidelity_summary"] if r["role"] == "evidence_validation"}
    banks = {d["method"]:d for d in summary["deployment_records"]}
    lines=["# Direct signed-WDM VAE compression", "",
        "- **Status:** all 12 fixed-budget fits selected on 177 checkpoint sources, frozen and assessed on 194 development evidence-validation sources. All seeds/objectives retained.",
        "- **Training:** signed reference-PSD-weighted WDM features; 576 training-selected coordinates; small tanh network and linear output; latent dimensions 4/8, β0/1, seeds 0/1/2, 8000 updates.",
        "- **Objective:** globally scaled summed feature reconstruction error plus literal summed latent KL. β0 remains stochastic; β1 is not a detector ELBO.",
        "- **Controls:** exact training-only same-support PCA and stronger full weighted PCA, ranks 4/8/16/32; mask-only floor reported separately.",
        "- **Storage:** actual decoder + 1065 latents + mean/scale + mask + gain; encoder excluded for the static bank and reported separately. Whole-bank decoding is a microbenchmark.",
        "- **PCA payload convention:** full weighted PCA stores a compact 407-sample mean/basis; the 4100-byte common analysis reference gain is held downstream. WDM deployments store that gain explicitly.",
        "- **Limits:** one PSD, canonical time, historical development sources. No validated generative prior, posterior, evidence, sensitivity, search speed or cross-PSD deployment.",
        "- **Convergence:** fixed 8000-update screen. Last-window improvement and late checkpoint flags are posthoc diagnostics; no fit is labelled converged.",
        "", "![Direct WDM comparison](comparison.png)", ""]
    for dimension in (4, 8):
        beta_ranges = []
        for beta in (0, 1):
            values = [by_method[f"beta{beta}_d{dimension}_s{seed}"] for seed in (0, 1, 2)]
            median = [r["psd_mismatch_median"] for r in values]
            p90 = [r["psd_mismatch_p90"] for r in values]
            beta_ranges.append(f"β{beta} median {min(median):.4g}–{max(median):.4g}, p90 {min(p90):.4g}–{max(p90):.4g}")
        control = by_method[f"roi_pca{dimension}"]
        lines.append(f"- **Dimension {dimension}, all seeds:** {'; '.join(beta_ranges)}. Matched PCA median / p90: {control['psd_mismatch_median']:.4g} / {control['psd_mismatch_p90']:.4g}.")
    lines += ["- **Regularization:** β1 lowers the aggregate median and p90 for every paired dimension/seed here. Waveform-level differences vary; the paired table preserves both directions. This is a reconstruction result for the stated feature objective.",
        "- **Stronger control:** full weighted PCA16 has lower median and p90 than every VAE at lower payload; PCA32 further reduces both errors. A useful search advantage remains untested.", "",
        "| Model | Payload [KiB] | Heldout mismatch median / p90 | Signed mismatch median / p90 |",
        "|---|---:|---:|---:|"]
    for method in METHODS:
        if method not in banks: continue
        r=by_method[method]; lines.append(f"| {method} | {banks[method]['payload_bytes']/1024:.1f} | {r['psd_mismatch_median']:.4g} / {r['psd_mismatch_p90']:.4g} | {r['signed_psd_mismatch_median']:.4g} / {r['signed_psd_mismatch_p90']:.4g} |")
    floor=by_method["mask_only"]
    lines += ["", f"- **Mask-only heldout floor:** full-Q residual median {floor['weighted_full_q_residual_fraction_median']:.4g}, p90 {floor['weighted_full_q_residual_fraction_p90']:.4g}; band residual median {floor['weighted_band_residual_fraction_median']:.4g}, p90 {floor['weighted_band_residual_fraction_p90']:.4g}.",
        "- `fidelity_summary.csv`: every role/model, signed and sign-optimized mismatch, amplitude-sensitive residuals and generated outside-band energy.",
        "- `model_diagnostics.csv`: selected checkpoint, late-window diagnostics, latent KL, mean posterior variance, variance of encoder means, encoder/decoder bytes and warm whole-bank decode time.",
        "- `paired_beta_summary.csv`: paired β1-minus-β0 differences; no winner selected.",
        "- [Protocol](../studies/wdm_vae_20261010/PROTOCOL.md), `models_frozen.json` and `manifest.json` bind model selection, assessments and input hashes. Source/feature/prediction arrays remain local.",
        "", "![Every paired beta seed result](beta_effect.png)", "", "![Checkpoint-only learning diagnostics](training_diagnostics.png)", ""]
    (out/"README.md").write_text("\n".join(lines))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,default=DEFAULT_OUT);args=parser.parse_args();out=args.out.resolve()
    meta,manifest,frozen,fits,histories,pairing,deployments,groups=load_inputs(out)
    fidelity=fidelity_table(groups);model_diagnostics=diagnostics(out,meta,fits,histories,deployments);paired=paired_beta_table(groups)
    write_csv(out/"fidelity_summary.csv",fidelity);write_csv(out/"model_diagnostics.csv",model_diagnostics);write_csv(out/"paired_beta_summary.csv",paired)
    figures(out,fidelity,deployments,histories)
    summary=dict(status="all12_direct_wdm_models_assessed_after_checkpoint_freeze",search_performance_validated=False,
        latent_prior_validated=False,evidence_validated=False,posterior_validated=False,search_speed_measured=False,
        preparation=meta,assessment=manifest,qualifications=NOTES,pairing_checks=pairing,
        freeze_validation=dict(all12_fit_hashes_checked=True,checkpoint_minima_replayed=True,checkpoint_sources=177,evidence_sources=194,
            ordering_evidence="Runner assess() validates complete models_frozen and 12 checkpoint hashes before load_source(evidence_validation); final manifest binds that freeze",
            artifact_mtimes_consistent=all((out/"models"/n/"fit.json").stat().st_mtime <= (out/"models_frozen.json").stat().st_mtime for n in VAE_NAMES) and (out/"models_frozen.json").stat().st_mtime <= (out/"metrics.csv").stat().st_mtime),
        fidelity_summary=fidelity,model_diagnostics=model_diagnostics,paired_beta_summary=paired,deployment_records=deployments,
        provenance=dict(summarize_sha256=sha(__file__),input_sha256={n:sha(out/n) for n in ("prepare.json","models_frozen.json","manifest.json","metrics.csv","deployments.json","features.npz","predictions.npz")},
            output_sha256={n:sha(out/n) for n in ("fidelity_summary.csv","model_diagnostics.csv","paired_beta_summary.csv","comparison.png","comparison.pdf","training_diagnostics.png","training_diagnostics.pdf","beta_effect.png","beta_effect.pdf")}))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");readme(out,summary)
    print(json.dumps(dict(status=summary["status"],models=12,heldout=194,outputs=str(out)),indent=2))


if __name__=="__main__":main()
