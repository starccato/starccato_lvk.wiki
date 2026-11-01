# Figures for the VAE meeting questions

Version 1, 2 November 2026. These figures replot existing results. No training,
inference, model selection or new scientific study was performed.

## Figure 1: regularisation and reconstruction

- Source: `starccato_jax/docs/studies/regularisation_20261010/README.md` and its
  `results/metrics.csv` and `results/summary.csv`.
- The original screen has 48 neural fits and 17 exact training-only PCA controls.
  The figure displays all three nonlinear families at neural dimensions 4/8 and
  PCA ranks 4/8/12/16. The separate rank-one amplitude control remains in the CSV.
- MSE is measured on deterministic encoder-mean reconstructions, then summarized
  by the median over test waveforms. Neural markers are medians of the two
  seed-specific medians; whiskers show the seed range, not confidence intervals.
- All three panels use logarithmic MSE axes. Time shifts require a wider range
  to retain PCA12/16. Differences between families are not population effects.
- There is one split per family. Toy partitions have 163/41/52 train/validation/test
  waveforms; Richers SFHo/A300 has 19/5/7. The common budget is 3,000 updates.
  The benchmark capacity ramps over 500 updates; default training schedules it
  by epoch. These fits compare objective forms, not all released checkpoints.

## Figure 2: the PCA-encoder importance proposal

- Source: `starccato_lvk/docs/time_marginal_importance.md` and
  `out_time_marginal_followup/validated_comparison.csv`.
- The figure includes all 24 case/pilot rows for three fitted proposals at
  16,384 evaluation draws per batch. The copied CSV retains every other method
  and budget, including failures.
- Four cases are one CCSN at SNR 4/6/8 in shared noise plus independent noise:
  two underlying groups, not four independent signal populations. Two proposal
  pilots each use four evaluation batches. Fixed single-detector PSD and priors;
  amplitude/time are integrated out. Every fitted proposal includes 5% prior support.
- Each left-panel point is the absolute difference from the independently
  checked numerical reference, in natural-log units. Each right-panel point is
  the largest normalized weight across its four batches.
- A pass requires every batch ESS ≥100, ESS/N ≥0.01, maximum weight <0.01,
  repeat lnZ scatter <0.1 nat, absolute reference difference <0.1 nat, passing
  time-refinement and independent reference checks. The figure preserves the
  recorded pass/fail labels. Small evidence error alone is insufficient.
- This is a proposal test, not a direct posterior-distribution comparison,
  proof of complete mode exploration, or population calibration.

## Reproduce and inspect

`source_manifest.json` identifies and hashes the original tables. The copied
tables are sufficient to regenerate both figures; no strain, checkpoints or
posterior arrays are needed for this plotting task. Reproducing the original
scientific runs requires the larger artifacts identified in their study records.

From the workspace's nested `starccato_jax` package:

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache \
MPLCONFIGDIR=/private/tmp/starccato_mpl \
uv run --no-sync python ../WIKI/images/vae_questions_20261102_v1/plot_figures.py
```

The renderer uses Matplotlib 3.11.0 and NumPy 2.5.0. `figure_checks.json` records
the numerical checks; `verification.json` records link and rendering checks.
PNG images are used in the wiki; PDFs preserve vector marks and embedded fonts.

`SHA256SUMS` covers this asset directory except the manifest itself. Verify with
`shasum -a 256 -c SHA256SUMS` from this directory after downloading its contents.
