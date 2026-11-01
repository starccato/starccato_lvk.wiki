# Meeting figures: existing results

These figures replot saved results. No training, inference or new detector-data
analysis was run. The earlier detailed figures remain on the technical-results page.

## Reconstruction and prior draws

The first figure uses `images/regularisation_20261010/metrics.csv` and
`prior_shape.csv`. It shows the saved dimension-four VAE fits for the synthetic
chirp family and Richers SFHo/A300, with both training seeds individually visible.
Reconstruction is held-out median time-domain MSE of encoder-mean predictions.
The chirp test has 52 held-out waveforms and Richers has seven. The same
architecture, split, optimizer and 3,000-update budget were used in the matched
objective screen. PCA4 and PCA16 were fitted exactly to the training rows only.

The middle panel is a different measure: 256 standard-normal prior draws per
fit are compared with 4,096 exact synthetic chirps using the nearest
sign-invariant time-domain mismatch. The 0.01 line is the study's diagnostic
threshold. This does not assess population density, amplitude calibration,
detector posteriors, evidence or classification. One split and two training
seeds are not a measure of population uncertainty.

## WDG pilot

The second figure shows all four saved WDG observations for both PCA/PCA and
VAE/VAE (eight scores from the 24 six-setup pilot scores). The two coherent
injections use the same waveform and source block at SNR 4 and 48; the other
examples are one glitch and one noise observation. These are development cases, not a
population sample or an ROC curve. The four observations are the same between
the two setups.

Markers show log BCR, and whiskers show the saved propagated internal numerical
standard-error estimate `log_BCR_reported_SE_delta_nat`. The error bars do not
establish global convergence, posterior coverage or variability over sources
and noise. The SNR-4 signal ranks below both shown backgrounds in both WDG
setups. The matched time and Fourier results, and all 24 pilot scores, remain
in the original pilot record; these WDG examples are not a cross-domain ranking.
Calibration never acquired its 500 backgrounds at the 2 November snapshot.

`wdg_pilot_scores.csv` contains only the eight plotted rows. The original input
is the saved `deployment_cost/scores.json` referenced in `source_manifest.json`.
The full source includes posterior hashes and quantile metadata; it is not
included here. The [meeting notes](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors)
and the local `starccato_lvk/out_native_roc_20261102_status_r1/README.md` provide
scope and limitations. The manifest records the full input identities and hashes.

## Replot

From the nested `starccato_lvk` checkout with its existing environment:

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache \
MPLCONFIGDIR=/private/tmp/starccato_mpl \
uv run --no-sync python ../WIKI/images/meeting_results_20261102_v2/plot.py
```

Replotting requires the existing local input files listed in the manifest.
Images and vector PDFs are included. `SHA256SUMS` covers every file in this
directory except itself. Source data and original figures are unchanged.
