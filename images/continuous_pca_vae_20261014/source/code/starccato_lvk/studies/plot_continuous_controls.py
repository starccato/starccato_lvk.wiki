"""Static development-control figure, using saved tables without new experiments."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from faithful_pilot.common import sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    with (root/"likelihood_checks.csv").open() as stream:
        likelihood = list(csv.DictReader(stream))
    with (root/"prior_predictive_draws.csv").open() as stream:
        prior = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    axes[0].scatter(np.arange(1, len(likelihood)+1)-.1, [float(r["diagonal_vs_covariance_max_loglike_error"]) for r in likelihood],
                    color="#8a6b25", marker="x", label="Historical diagonal vs covariance")
    axes[0].scatter(np.arange(1, len(likelihood)+1)+.1, [max(float(r["corrected_direct_error"]), float(r["local_glitch_direct_error"])) for r in likelihood],
                    color="#28608a", marker="o", facecolors="none", label="Corrected signal/glitch vs direct")
    axes[0].axhline(.01, color="#333333", linestyle="--", linewidth=1., label="Frozen 0.01-nat tolerance")
    axes[0].set(yscale="log", xlabel="Detector/case check (saved table row)", ylabel="Maximum log-likelihood discrepancy (nat)",
                title="Window-covariance and timing checks", xticks=[1, 4, 8, 12, 16])
    axes[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0., .35))
    keys = sorted({(r["family"], int(r["dimension"]), int(r["seed"])) for r in prior}, key=lambda r: ({"pca_smee": 0, "pca_gaussian": 1, "vae": 2}[r[0]], r[1]))
    arrays = [[float(r["physical_hrss"])*1e23 for r in prior if (r["family"], int(r["dimension"]), int(r["seed"])) == key] for key in keys]
    names = {"pca_smee": "Bounded PCA", "pca_gaussian": "Gaussian PCA", "vae": "VAE"}
    labels = [f"{names[f]}\nd{d}"+(f" / s{s}" if f == "vae" else "") for f, d, s in keys]
    box = axes[1].boxplot(arrays, tick_labels=labels, showfliers=False, patch_artist=True,
                         medianprops=dict(color="#333333"))
    for patch, key in zip(box["boxes"], keys):
        patch.set_facecolor("#c7dae8" if key[0] == "vae" else "#dedbd3")
        patch.set_edgecolor("#333333")
    axes[1].set(ylabel=r"Native prior $h_{rss}$ ($10^{-23}$ Hz$^{-1/2}$)", title="Induced physical-amplitude priors", ylim=(0, None))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", linewidth=.5)
        ax.set_axisbelow(True)
    fig.suptitle("Development controls; candidate efficiency remains unresolved", fontsize=12)
    destination = root/"figures"; destination.mkdir(exist_ok=True)
    fig.savefig(destination/"development_controls.png", dpi=180)
    fig.savefig(destination/"development_controls.pdf")
    plt.close(fig)
    write_json(destination/"source_manifest.json", dict(inputs={p: sha(root/p) for p in ["likelihood_checks.csv", "prior_predictive_draws.csv"]},
        script_sha256=sha(__file__), scope="Eight dependent development cases and 128 continuous draws/checkpoint. No candidate rankings, efficiency, or astrophysical calibration."))


if __name__ == "__main__":
    main()
