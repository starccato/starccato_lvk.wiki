"""Make meeting figures from saved results, without training or inference."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
WIKI = ROOT.parent.parent
WORKSPACE = WIKI.parent
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#555555"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, stem):
    fig.savefig(ROOT/f"{stem}.png", dpi=220, facecolor="white")
    fig.savefig(ROOT/f"{stem}.pdf", facecolor="white", metadata={"Title": stem, "Author": ""})
    plt.close(fig)


def regularisation(metrics, prior):
    methods = [("capacity", "Capacity VAE"), ("beta0", r"VAE $\beta=0$"), ("beta1", r"VAE $\beta=1$")]
    figure, axes = plt.subplots(1, 3, figsize=(11.6, 5.1), sharey=True)
    figure.subplots_adjust(left=.16, right=.98, bottom=.33, top=.72, wspace=.23)
    panels = [("chirp", "time_mse_median", metrics, "Chirp reconstruction", "Held-out median MSE"),
              ("chirp", "nearest_family_mismatch_median", prior, "Chirp prior draws", "Median nearest-family mismatch"),
              ("richers_SFHo_A300", "time_mse_median", metrics, "Richers reconstruction", "Held-out median MSE")]
    summaries = {}
    for ax, (family, field, rows, title, xlabel) in zip(axes, panels):
        for index, (method, label) in enumerate(methods):
            selected = sorted([r for r in rows if r["family"]==family and r["objective"]==method and int(r["dimension"])==4], key=lambda r:int(r["seed"]))
            assert len(selected)==2 and [int(r["seed"]) for r in selected]==[0,1]
            values = [float(r[field]) for r in selected]
            for seed, value in enumerate(values):
                ax.scatter(value, index+(-.10 if seed==0 else .10), color=BLUE,
                           marker="o" if seed==0 else "^", s=44, zorder=4)
            summaries[f"{family}/{field}/{method}"] = values
        ax.set_xscale("log")
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel(xlabel+"\n(logarithmic scale)")
        ax.set_yticks(range(3), [x[1] for x in methods])
        ax.set_ylim(2.55, -.55)
        ax.grid(axis="x", color="#dddddd", lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_xlim(.025, 3)
    axes[1].set_xlim(.007, 1.4)
    axes[2].set_xlim(.045, 1)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    axes[1].axvline(.01, ls=":", color=GRAY, lw=1.2)
    axes[1].text(.0107, 2.34, "0.01", fontsize=9, color=GRAY, va="center")
    # Training-only PCA is a reference in the reconstruction panels, not a prior-draw comparator.
    pca4 = float(next(r for r in metrics if r["family"]=="richers_SFHo_A300" and r["objective"]=="PCA" and int(r["dimension"])==4)["time_mse_median"])
    pca16 = float(next(r for r in metrics if r["family"]=="richers_SFHo_A300" and r["objective"]=="PCA" and int(r["dimension"])==16)["time_mse_median"])
    axes[2].axvline(pca4, ls="--", color=GRAY, lw=1.2, label="PCA4")
    axes[2].axvline(pca16, ls=":", color=GRAY, lw=1.5, label="PCA16")
    axes[2].legend(frameon=False, fontsize=9, loc="upper right")
    figure.suptitle("Reconstruction and prior draws answer different questions", fontsize=15, y=.98)
    figure.text(.5, .87, "VAE latent dimension 4 · each marker is one training seed · lower is better", ha="center", fontsize=10)
    figure.text(.16, .12, "● seed 0     ▲ seed 1        Chirp: 52 held-out waveforms; Richers: 7.", fontsize=10)
    figure.text(.16, .065, "Prior panel: 256 Gaussian draws per seed vs 4,096 exact chirps; dotted line marks mismatch 0.01.", fontsize=10)
    figure.text(.16, .025, "One data split; seed spread is not population uncertainty. These are not detector posteriors or ROC results.", fontsize=10)
    save(figure, "reconstruction_and_prior")
    return summaries


def pilot(scores):
    order = [("signal4_H1_838_CCSN1367", "Signal, SNR 4"), ("signal48_H1_838_CCSN1367", "Signal, SNR 48"),
             ("glitch_L1_315", "Glitch"), ("noise_L1_781", "Noise")]
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharex=True, sharey=True)
    figure.subplots_adjust(left=.18, right=.97, bottom=.27, top=.72, wspace=.12)
    output = []
    for ax, (family, title) in zip(axes, [("pca_gaussian", "PCA / PCA"), ("vae", "VAE / VAE")]):
        for i, (case, label) in enumerate(order):
            matches = [r for r in scores if r["case_id"]==case and r["domain"]=="gaussian" and r["family"]==family]
            assert len(matches)==1 and matches[0]["available"]
            row=matches[0]
            value=float(row["log_BCR"]); se=float(row["log_BCR_reported_SE_delta_nat"])
            ax.errorbar(value, i, xerr=se, fmt="o" if i<2 else "s", color=BLUE if i<2 else ORANGE,
                        capsize=3, ms=6, linewidth=1.2)
            output.append(dict(case_id=case, label=label, family=family, domain="gaussian", log_BCR=value, reported_internal_SE_nat=se))
        ax.set_title(title, fontsize=12, pad=10)
        ax.set_yticks(range(len(order)), [x[1] for x in order])
        ax.set_ylim(3.6,-.6)
        ax.set_xlabel("log BCR (natural-log units)")
        ax.grid(axis="x", color="#dddddd", lw=.7)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(-95, 2)
    axes[1].tick_params(axis="y", labelleft=False)
    figure.suptitle("WDG pilot: the SNR 4 signal ranked below these backgrounds", fontsize=14, y=.98)
    figure.text(.52,.87,"Four observations · one estimate per case and setup · not ROC curves",ha="center",fontsize=10)
    figure.text(.18,.13,"● injected signal     ■ background        Whiskers: reported internal numerical SE",fontsize=10)
    figure.text(.18,.075,"These examples do not establish false-alarm rates, population performance or global sampler convergence.",fontsize=10)
    save(figure,"wdg_pilot")
    with (ROOT/"wdg_pilot_scores.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(output[0]),lineterminator="\n")
        writer.writeheader(); writer.writerows(output)
    return output


if __name__ == "__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    paths = {"metrics": WIKI/"images/regularisation_20261010/metrics.csv",
             "prior": WIKI/"images/regularisation_20261010/prior_shape.csv",
             "scores": WORKSPACE/"starccato_lvk/out_native_roc_20261102_status_r1/returned_r1/extracted/deployment_cost/scores.json"}
    metrics,prior=read_csv(paths["metrics"]),read_csv(paths["prior"])
    scores=json.loads(paths["scores"].read_text())
    assert len(scores)==24
    results=regularisation(metrics,prior)
    pilot_rows=pilot(scores)
    for family in ("pca_gaussian","vae"):
        x={r["case_id"]:r["log_BCR"] for r in pilot_rows if r["family"]==family}
        assert x["signal4_H1_838_CCSN1367"] < x["glitch_L1_315"] and x["signal4_H1_838_CCSN1367"] < x["noise_L1_781"]
    manifest={k:{"source":str(path.relative_to(WORKSPACE)),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()} for k,path in paths.items()}
    (ROOT/"source_manifest.json").write_text(json.dumps({"inputs":manifest,"plotted_seed_values":results,"pilot_cases":len(pilot_rows),"scope":"Replots of existing results; no new fits or inference."},indent=2)+"\n")
