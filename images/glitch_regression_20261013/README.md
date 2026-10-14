# Glitch-bank regression diagnosis: evidence bundle

- [Short findings](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#glitch-regression) · [Detailed methods and reproduction](source/README.md) · [Checksums](SHA256.json).
- Same 97 training indices and 25 historical real validation blips. Seven finite glitch banks share observations, covariance, physical amplitude, 33 arrivals and the original CCSN numerator. No retraining or reserved data reads.
- Earlier grouped PCA/VAE controls misclassify 2/25 real blips, versus 5/25 or 8/25 for the new banks. A synthesis-only PSD-line mask gives 4/25 for both. This conditional comparison does not establish search performance.

![Physical shapes and spectra](physical_ringing.png)

- First training event, chosen before visual inspection; complete-frame unit-hRSS shapes, sign aligned for display only. The wide physical bank differs sharply from the old narrow core. The line-mask experiment is a partial control, not a clean-template estimate or repaired full extraction.
- [Extraction and energy/timing diagnostics](extraction_diagnosis.json), [frozen synthesis-mask plan](lineclean_plan.json), [mask results](lineclean_diagnostics.json), [display provenance](display_provenance.json).

![Matched real-blip counts](real_blip_comparison.png)

- [All 84 acceptance rows](acceptance.csv), [nearest finite-template coverage](coverage.csv), [prior-free PCA span bounds](span_bounds.csv), [comparison summary](comparison_summary.json), [frozen plan](comparison_plan.json).
- The analytic-pulse failure persists for the grouped finite VAE as well. Continuous latent evidence and coherent network odds were not rerun; the present test should not be described as regression of either earlier method.
- [Independent audit](independent_comparison_audit.json): old input hashes/indices/codes/scaled PCA reconstruction, all acceptance/statistic rows, exact baseline replay and dense-covariance coverage/span checks pass. Original files are preserved.
- Strain, training shape/bank NPZs and full per-case score/statistic tables stay in local `starccato_lvk/out_glitch_regression_20261013/`. Source snapshots are under `source/`; full replay requires the local archives identified by their hashes.

## Exact released models

- **Correction:** the 2/25 grouped VAE above is separate from the released O2/gengli model used in the historical successful campaign. Both cached released artifacts are identified by full H5 hashes in [input provenance](released/released_input_provenance.json).
- [Frozen finite comparison](released/released_score_plan.json), [24 acceptance rows](released/released_acceptance.csv), [coverage](released/released_coverage.csv), [encoded-coordinate prior check](released/released_encoded_prior_diagnostic.csv), [summary](released/released_score_summary.json), [independent audit](released/independent_released_audit.json).
- [52 continuous capacity fits](released/continuous_fits.csv), [fixed multistart plan](released/continuous_fit_plan.json), [readout and limitations](released/continuous_fit_readout.json). Optimized noisy overlaps, unrestricted amplitude and optimizer stopping flags do not establish continuous-prior evidence or global optima. The O2 float32 finite-difference warning is retained.
- [Fixed-output spectra](released/released_spectral_diagnosis.json), [246 scalar rows](released/released_spectral_diagnosis.csv), [full-complex FFT control](released/released_spectral_control.json). These encoded O2 outputs have very little300–800 Hz energy. Historical inference used that same band; continuous shape/amplitude, window/notch and noise treatment still differ. No sampling-rate defect or full-prior coverage result is established.

![Every fixed amplitude-width outcome](released/amplitude_widths.png)

- [Width plan](released/amplitude_width_plan.json), [all 288 acceptance rows](released/amplitude_width_acceptance.csv), [finite profile summary](released/amplitude_width_profile_summary.csv), [score/replay summary](released/amplitude_width_summary.json). Same Gaussian width for signal and glitch; the width1 replay is exact. Widening alone does not rescue the finite O2 bank. This is not restoration of the historical log-amplitude or continuous latent prior.
- [Independent width audit](released/independent_width_audit.json) passes all 72,604 scores, 288 acceptance rows and normalized amplitude quadrature; no continuous-prior or real-noise validity follows from arithmetic agreement.
