"""Replot existing study tables for the VAE meeting explainer; no new fits."""

from pathlib import Path
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(ROOT / f"{name}.png", dpi=220, facecolor="white")
    fig.savefig(ROOT / f"{name}.pdf", facecolor="white",
                metadata={"Title": name.replace("_", " "), "Author": ""})
    plt.close(fig)


def beta_figure():
    data = rows("regularisation_metrics.csv")
    summary = rows("regularisation_summary.csv")
    style = {
        "PCA": ("#333333", "o", "Exact PCA"),
        "capacity": ("#0072B2", "s", "Capacity VAE"),
        "beta0": ("#D55E00", "^", r"VAE $\beta=0$"),
        "beta1": ("#8B529D", "D", r"VAE $\beta=1$"),
    }
    families = [
        ("time_shift", "Time-shift toy", "52 held-out waveforms"),
        ("chirp", "Chirp toy", "52 held-out waveforms"),
        ("richers_SFHo_A300", "Richers SFHo / A300", "7 held-out waveforms"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 5.4))
    fig.subplots_adjust(left=.08, right=.98, bottom=.23, top=.66, wspace=.16)
    for ax, (family, title, sample) in zip(axes, families):
        for method, (color, marker, label) in style.items():
            selected = [r for r in data if r["family"] == family and r["objective"] == method]
            dims = sorted({int(r["dimension"]) for r in selected})
            points, low, high = [], [], []
            for dimension in dims:
                cells = [r for r in selected if int(r["dimension"]) == dimension]
                assert len(cells) == (1 if method == "PCA" else 2)
                assert all(int(r["n_test"]) == (7 if family.startswith("richers") else 52) for r in cells)
                values = np.array([float(r["time_mse_median"]) for r in cells])
                center = float(np.median(values))
                if method != "PCA":
                    saved = next(r for r in summary if r["family"] == family and r["objective"] == method and int(r["dimension"]) == dimension)
                    np.testing.assert_allclose(center, float(saved["time_mse_median_seed_median"]), rtol=1e-12)
                points.append(center)
                low.append(center-values.min())
                high.append(values.max()-center)
            ax.errorbar(dims, points, yerr=[low, high], color=color, marker=marker,
                        markersize=5, linewidth=1.5, elinewidth=1.1, capsize=3,
                        label=label, zorder=4 if method == "PCA" else 3)
        ax.set_title(f"{title}\n{sample}", fontsize=11, pad=9)
        ax.set_yscale("log")
        ax.set_ylim((3e-9 if family == "time_shift" else 8e-3), 3.1)
        ax.set_xlim(3, 17)
        ax.set_xticks([4, 8, 12, 16])
        ax.set_xlabel("Latent dimension / PCA rank")
        ax.grid(axis="y", which="major", color="#dddddd", linewidth=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Held-out median MSE (dimensionless)\nLower is better · logarithmic scale")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.53, .86),
               ncol=4, frameon=False, columnspacing=1.6, handlelength=1.8)
    fig.suptitle("Removing KL does not consistently improve reconstruction", fontsize=15, x=.53, y=.98)
    fig.text(.53, .90, "Matched objective screen · current default architecture · 3,000 training updates", ha="center", fontsize=10)
    fig.text(.08, .105, "VAE markers: median across two training seeds; whiskers: their full range, not confidence intervals.", fontsize=9)
    fig.text(.08, .065, "Logarithmic y-axes; the time-shift panel spans a wider range. Exact PCA uses training rows only.", fontsize=9)
    fig.text(.08, .025, "One data split per family. These are reconstruction measurements, not event-posterior or detection tests.", fontsize=9)
    save(fig, "beta_reconstruction")


def posterior_figure():
    data = rows("proposal_checks.csv")
    methods = [
        ("pca_gaussian", "PCA → encoder\nGaussian proposal", "#333333", 4),
        ("prior_gaussian", "Prior-pilot\nGaussian proposal", "#0072B2", 8),
        ("prior_student", "Prior-pilot\nStudent-t proposal", "#0072B2", 8),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.9), sharey=True)
    fig.subplots_adjust(left=.22, right=.97, bottom=.25, top=.72, wspace=.23)
    labels = []
    for y, (method, label, color, expected) in enumerate(methods):
        selected = sorted([r for r in data if r["method"] == method and int(r["n_per_batch"]) == 16384],
                          key=lambda r: (r["case"], int(r["pilot_repeat"])))
        assert len(selected) == 8
        assert len({(r["case"], r["pilot_repeat"]) for r in selected}) == 8
        assert {r["case"] for r in selected} == {"noise_0", "signal_0_snr4", "signal_0_snr6", "signal_0_snr8"}
        assert all(int(r["repeats"]) == 4 for r in selected)
        passed = sum(r["conditional_screen_passed"] == "True" for r in selected)
        assert passed == expected
        labels.append(f"{label}  ({passed}/8 pass)")
        for offset, row in zip(np.linspace(-.20, .20, len(selected)), selected):
            ok = row["conditional_screen_passed"] == "True"
            # Preserve every check, including failed estimates and both pilots.
            values = [abs(float(row["delta_logZ"])), float(row["max_weight"])]
            for ax, value in zip(axes, values):
                ax.scatter(value, y+offset, s=32, marker="o", edgecolors=color,
                           facecolors=color if ok else "white", linewidths=1.1, zorder=3)
    axes[0].set_yticks(range(3), labels)
    axes[0].set_ylim(2.5, -.65)
    axes[0].set_xlim(0, .025)
    axes[0].set_xticks([0, .01, .02])
    axes[0].set_xlabel(r"Absolute log-evidence error $|\Delta\ln Z|$ (nat)")
    axes[0].set_title("Agreement with independent reference", fontsize=11, pad=12)
    axes[1].set_xscale("log")
    axes[1].set_xlim(.00015, .13)
    axes[1].set_xticks([.001, .01, .1])
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:g}%"))
    axes[1].set_xlabel("Largest normalized weight · logarithmic scale")
    axes[1].set_title("Concentration of importance weights", fontsize=11, pad=12)
    axes[1].axvline(.01, color="#666666", linestyle="--", linewidth=1)
    axes[1].text(.01, -.43, "1% gate", fontsize=9, ha="center", va="bottom")
    for ax in axes:
        ax.grid(axis="x", which="major", color="#dddddd", linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], marker="o", color="none", markeredgecolor="#333333", markerfacecolor=fc,
                      markersize=5, label=label) for fc, label in [("#333333", "Passed declared checks"), ("white", "Failed ≥1 check")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.57, .84), ncol=2, frameon=False)
    fig.suptitle("PCA encoding did not outperform simpler proposals", fontsize=15, x=.53, y=.98)
    fig.text(.53, .90, "Importance-sampling diagnostic — not a direct comparison of posterior distributions", ha="center", fontsize=10)
    fig.text(.06, .10, "Each dot: one case / pilot. Four conditional cases × two pilots; four batches of 16,384 evaluation draws.", fontsize=9)
    fig.text(.06, .055, "All errors are below 0.1 nat; weight, ESS, repeat-scatter and time-grid checks are also required.", fontsize=9)
    save(fig, "posterior_proposal_check")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "pdf.fonttype": 42, "ps.fonttype": 42})
    beta_figure()
    posterior_figure()
    (ROOT / "figure_checks.json").write_text(json.dumps({
        "scope": "Replotting archived results only; no new training or inference",
        "beta_checks": "All plotted neural medians reproduce the saved summary to rtol=1e-12; two seeds per neural cell, exact PCA controls, test counts checked",
        "proposal_checks": "All 24 selected case/pilot rows retained; 4/8, 8/8, 8/8 pass counts and four evaluation batches verified",
        "uncertainty": "Beta whiskers show only the two-seed range; proposal points show separate case/pilot estimates, not confidence intervals",
        "versions": {"matplotlib": matplotlib.__version__, "numpy": np.__version__},
    }, indent=2) + "\n")
