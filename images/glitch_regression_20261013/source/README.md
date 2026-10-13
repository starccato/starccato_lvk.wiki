# Why the new glitch-bank pilot differs from the earlier models

13 October 2026. Diagnostic follow-up; all original results and model weights remain preserved.

- **Question:** did the earlier released blip VAE stop working, or did extraction/model/prior/decision changes make the new test different?
- **Finding:** the previous poor headline was one analytic pulse in a finite single-detector bank. It is not a regression test of the released continuous VAE. A matched finite-bank comparison also exposes a real difference in the new physical teacher bank.
- **Development scope:** the same 97 original training indices, 25 historical validation blips and eight saved noise/PSD contexts. No final/evaluation strain or waveform arrays. The 25 examples already selected earlier/new VAE checkpoints; counts are diagnostics, not blind search validation.

## Extraction and physical templates

- Earlier grouped targets are 512-sample/0.125 s, sign-aligned 300–800 Hz cores with PSD-only narrow-line exclusion, a learned mean/PCA8 denoiser, per-row standardization and a normalized VAE decoder.
- New targets are 2048-sample/0.5 s estimates from 30–1024 Hz conditioning, zero-mean/global or local denoising, and inverse whitening with no corresponding line exclusion. Both pipelines use the identical physical-event groups. Training-size loss is not the explanation for this grouped comparison.
- In the new full 4 s physical synthesis, median 93.8%/95.6% of global/local energy lies in PSD-outlier line-mask bins, although those bins contribute only 0.62%/0.76% of whitened energy. Dominant physical frequency has median 998 Hz. These are estimated-bank/PSD diagnostics, not identification of a physical noise source or clean glitch truth.
- Old archived training cores have median 99.98% unwindowed physical energy in 300–800 Hz. New global/local 0.5 s training frames have 14.0%/21.4%. Complete-frame hRSS normalization therefore assigns much of the new shape's amplitude outside the scoring band. The energy fractions are not matched-filter SNR or likelihood fractions.
- Native timing is not a demonstrated regression: all 122 old/new peak differences lie within the existing ±16-sample grid; validation maximum is about 0.98 ms. Ordinary full-grid time/WDG PCA parity already passes at about 4.44e−12.

## Matched finite-bank experiment

- Freeze `comparison_plan.json` before scores: seven glitch banks, same original 32-template CCSN numerator, original observations, native-crop covariance, physical amplitude prior and 33-arrival grid. Each glitch prior contains 97 equal original-event weights.
- Old narrow teacher cores and their PCA8/VAE5 reconstructions use the exact old training-row standardization, one entry per original group, center padding to 2048 and fixed sqrt8 conversion to unit-hRSS teacher units. No arbitrary latent samples or new fits. PCA reconstruction uses the pseudoinverse of its covariance-scaled basis; VAE uses the saved encoder means.
- Two additional counterfactuals retain the current denoisers and change inverse synthesis only: exclude PSD-outlier bins using the historical threshold8, 17-bin median and ±3 native-bin rule over the new wide support. The mask depends only on each training PSD and was frozen before new evidence outcomes. Physical templates are then normalized under the same complete-frame amplitude convention.
- **Completed:** 2,593 cases, 20,744 evidence rows in 8.05 s. The two unchanged new banks and signal numerator reproduce all existing scores exactly. Separate thresholds each accept 12/128 Gaussian calibration-noise draws; achieved confirmation acceptance is reported rather than assumed equal.

| Glitch bank | Real blips accepted as signal /25 | Analytic pulse SNR20 accepted as signal /128 | Confirmation noise /128 |
|---|---:|---:|---:|
| New global original | 5 | 128 | 6 |
| New local original | 8 | 118 | 6 |
| Earlier narrow teacher cores | 3 | 66 | 7 |
| Earlier grouped PCA8 reconstructions | 2 | 73 | 7 |
| Earlier corrected grouped VAE5 reconstructions | 2 | 128 | 7 |
| New global, synthesis line mask | 4 | 128 | 7 |
| New local, synthesis line mask | 4 | 107 | 7 |

- CCSN SNR6 acceptance is 121/128 for the original new banks and 120/128 for the other variants. All signal/glitch/overlap SNRs and eight real-noise diagnostics are retained in `acceptance.csv`.
- **Interpretation:** earlier narrow PCA/VAE controls perform better on these real blips under the common finite prior. Removing line amplification improves some real counts, but does not solve the pulse failure. It is not established as the sole cause.
- **Finite versus continuous:** the old PCA8 span can reach median pulse overlap 0.675, compared with 0.506 for its 97 reconstructed templates. This unbounded prior-free fit is an upper bound on representability; it is not continuous-prior evidence. The corrected grouped VAE also fails the artificial pulse when restricted to its 97 encoded templates. Its **2/25 real-blip count is not a result for the earlier released O2/gengli VAE**.

## Released blip VAEs: completed follow-up

- Both saved release artifacts were verified by full SHA-256: O2/gengli `4f7d590bfe5f23f07785fa6b16b68ed8115a8ad1e8333c87341b7731c27c9879`; O3/PCA8 `b8b70912267e4853eea5dbda974bbdcb70b89474d6b87d651d8ecf872ddb75f5`. Neither was retrained or modified.
- `released_inputs.py` encodes the same 97 standardized narrow training cores with each released encoder mean. The original released decoder generates 512 samples, center-padded to 2048 with the fixed sqrt8 unit conversion. It retains the float32 generator outputs and 97 uniform event weights; no surrogate-dependent renormalization or validation template enters this prior.
- O2's encoded latent norms have median0.492 and maximum0.646; O3 has median1.990 and maximum3.507. Uniform mass on these 97 coordinates does not reproduce the released standard-normal continuous latent prior. Being inside its 99% radial region does not establish that the empirical bank covers its waveform distribution.
- `released_compare.py` completed 2,593 cases and 5,186 additional glitch-evidence rows in 3.04 s. The original signal numerator reproduces exactly. Observation, covariance, Gaussian hRSS amplitude, arrival grid and threshold rule match the first diagnostic above.

| Released generator, restricted to 97 encoded shapes | Real blips accepted as signal /25 | Analytic SNR20 pulse accepted as signal /128 | Confirmation noise /128 |
|---|---:|---:|---:|
| O2/gengli VAE5 | 25 | 128 | 9 |
| O3/PCA8 VAE5 | 1 | 128 | 7 |

- Both thresholds accept 12/128 Gaussian calibration draws. All eight real-noise diagnostics remain visible. These are empirical-bank results under the new common prior, **not a rerun of released continuous-latent evidence**. Reused O3a development examples may overlap the O3 release's training cohort, so 1/25 does not establish held-out population performance.
- `released_fits.py` then completed 52 prior-free shape fits: both decoders, the clean analytic pulse under the first calibration PSD, and all 25 noisy validation observations. Eight frozen starts per case give 416 retained runs; 141.33 s total. Signed amplitude is profiled analytically, arrival uses the same 33 native shifts, and shape optimization has no latent prior or bounds.

| Released generator | Median real-observation overlap, finite 97 shapes | Median best-found overlap, continuous shape fit | Median fitted amplitude / original Gaussian width |
|---|---:|---:|---:|
| O2/gengli VAE5 | 0.556 | 0.649 | 100.77 |
| O3/PCA8 VAE5 | 0.745 | 0.750 | 0.335 |

- The O2 decoder can fit better when its latent coordinates move, but those optimized shapes require amplitudes far beyond the present narrow Gaussian prior. Its finite bank selects different shapes, with median profiled amplitude9.224 times the original width. Do not use the continuous-fit amplitude101 to explain the finite-bank result. The common-width follow-up below shows that amplitude width alone does not rescue that bank.
- Both decoders reach best-found clean pulse overlap about 0.492. O3's highest-overlap solution has latent norm188, but a retained ordinary-norm start also reaches 0.490; do not infer that all useful pulse shapes require extreme latent coordinates.
- **Selected-shape spectra:** the finite O2 outputs place median0.0229% of unwindowed physical energy in300–800 Hz, versus99.9195% for O3; their median peaks are44 Hz and342 Hz. Continuous best-found O2 real-observation shapes have still less in-band energy (median0.000496%). Good normalized overlap of these tiny tails requires large physical amplitude. Fractions describe these fixed outputs under the declared4096 Hz adapter, not the full released waveform distribution, colored-noise SNR or a proven sample-rate defect. `released_spectral_diagnosis.json` retains all246 scalar rows, artifact hashes and the missing O2 training-grid metadata; a separate full-complex FFT check agrees on all194 finite-shape fractions to1.6e−15.
- Numerical direct/cached product controls pass (maximum relative error1.10e−10; profile log-likelihood discrepancy7.42e−8 nat). O2 finite-difference gradients differ by 4.96%/2.13% at the two fixed steps, a retained precision/derivative limitation. Optimizer success does not certify a global optimum, and the optimized amplitude term is not continuous-prior evidence. Real-observation overlaps include detector noise.

## Common amplitude-width sensitivity

- A separate frozen follow-up varies the shared Gaussian hRSS width by factors 1/10/100/1000 for the original signal numerator and six fixed glitch models. Every combination uses the same observations, covariance and arrival/template weights; each threshold is calibrated separately with the original rule.
- **Completed:** 2,593 paired cases, 72,604 evidence rows in 6.09 s. All 18,151 width1 rows reproduce the preceding scalar experiments exactly. These are repeated paired cases, not independent events.

| Glitch bank | Width1: real blips called signal /25 | Width10 | Width100 | Width1000 |
|---|---:|---:|---:|---:|
| Released O2/gengli, finite97 | 25 | 25 | 25 | 25 |
| Released O3/PCA8, finite97 | 1 | 1 | 2 | 6 |
| New global original | 5 | 5 | 8 | 9 |
| New local original | 8 | 9 | 10 | 12 |
| Corrected grouped PCA8, finite97 | 2 | 4 | 6 | 10 |
| Corrected grouped VAE5, finite97 | 2 | 4 | 5 | 10 |

- **Negative result:** broadening the common amplitude prior does not rescue the finite O2 bank, and increases real-blip acceptance for several other banks. Its median best finite-template overlap0.556 is also below the original signal bank0.735 on these noisy observations; best-found continuous O2 shapes improve to0.649. This implicates restricted shape coverage as well as prior differences, without identifying a unique cause or proving continuous-prior ranking.
- These common widths test amplitude support and its Occam penalty. They do not restore the historical positive log-amplitude prior, continuous waveform prior, detector noise scales or network statistic. No width will be selected as a calibrated winner from these exposed examples.
- **Independent width audit passes:** all 72,604 evidence rows replay with a separate dense-covariance construction (maximum error1.45e−6 nat); all 288 acceptance rows and 62,232 statistics agree. Proper normalized Gaussian-amplitude quadrature matches 16 toy points and 700 actual finite-profile points to9.1e−13 nat. These arithmetic checks do not validate the real-noise model or a continuous latent integral.

## Earlier results and model identities

- The historical v0.44 scalar campaign did have stronger results: 122/1731 real blips classified as signal with one detector and 25/1731 with two. Independently replayed from `nuts_morphlnz_v044_analysis_bundle/campaign_event_metrics.csv`, these are three-way equal-evidence argmax counts, not the current Gaussian-calibrated acceptance threshold. The injection population, preprocessing and waveform/noise priors differ.
- Historical result `v044/rn_H1_L1_blipH1/results/e1005_real_glitch.json` identifies released O2/gengli hash `4f7d590…`, package0.4.0 and LVK commit `b8ce52f9e849d84cadb816ea898fee82b5846fbe`. That exact local commit integrates a continuous standard-normal five-dimensional latent prior, `log_amp ~ Normal(0,5)`, amplitude marginalization and per-detector inverse-gamma noise scales with a100/b99. Timing/extrinsics are fixed in this recorded campaign; there is no time-marginal setting. Its BCR uses alpha1 and equal noise/glitch mixture weight0.5 in each detector.
- Historical glitch wrapper multiplies `model.generate(z)` by `1e−21 * exp(log_amp)`, then applies the data window. It does not normalize hRSS. For a native unit-RMS512 decoder the prewindow amplitude scale corresponds to `1e−21*sqrt(512/4096)` hRSS; taper, detector response and selected band modify the observed norm. This is not the present signed Gaussian amplitude prior, even though their central physical scales are similar.
- **Historical band is also300–800 Hz:** e1005 records this in both CLI and sampler. It retains1945/1947 complex H1/L1 bins from a4 s,4096 Hz frame after PSD-only notches; the exact source zeroes out-of-band/notched data and gives those bins infinite PSD. Preparation demeans and uses10 ms Tukey roll-off (alpha0.005 at4 s). The current0.5 s/alpha0.2 native-crop treatment and no-notch scoring differ. A changed likelihood band therefore does not explain the earlier released O2 success.
- Later PCA scalar ablations also show substantial network benefit: signal/blip AUC0.9568 for extended incoherent odds, versus local morphology AUC0.5408/0.5623 in H1/L1. A network result cannot be carried into the present single-detector screen.
- Current alias `get_model('blip')` resolves to the pinned v0.5.0 O3/PCA8 VAE artifact, seed2/hash `b8b709…`. The corrected grouped seed0/hash `8ccd85…` is separate. Local model commit `71c1dd9178a4b0b726e077e71e83e5553188b10f`, authored5September2026, introduced that alias/URL change; its parent used the older default. This is local provenance, not a fresh verification of remote release status. No defaults or model weights were changed by this study.
- Old per-pixel MSE/capacity and new summed reconstruction/KL objectives, target widths and output normalization also differ. Directly comparing their reported loss values or beta labels is not meaningful.

## Next controlled test

- Restore the earlier narrow-band extraction, line handling and shape-normalization controls before further architecture tuning. Retain an explicitly wider-band experiment separately if wider morphology is the goal.
- Compare continuous PCA/VAE priors and coherent/incoherent network hypotheses under the same noise treatment, arrivals, amplitudes and data. Only then attribute a change to WDG denoising or retraining.
- Retain the negative pulse and real-data cases. Line masking, larger PCA ranks or optimized fits alone do not establish calibrated search utility.

## Reproduce and inspect

- Root outputs: `starccato_lvk/out_glitch_regression_20261013/`; old/new study inputs are read-only. Raw/bank/model NPZs and full per-case scores/statistics remain local.
- `extraction_diagnosis.py` replays historical extraction and spectral/timing fractions; `lineclean_counterfactual.py` freezes and creates the synthesis-only training banks. These two isolated scripts live beside their scalar output/provenance records.
- Study `compare.py` freezes the common-prior comparison and loads the already fitted models; `audit_comparison.py` independently verifies old inputs/QR reconstruction, all scalar tables and dense-covariance coverage/span calculations. A serialization-only audit retry is retained.
- `released_inputs.py`, `released_compare.py` and `released_fits.py` implement the two released-artifact follow-ups. Their frozen plans, hashes and scalar results are under the local output's `released/` subdirectory. `continuous_fit_readout.json` is a descriptive readout of the retained fits, not a new optimization or evidence calculation.
- `released_widths.py` freezes and performs the common Gaussian amplitude-width sensitivity. `released/amplitude_width_plan.json`, `amplitude_width_summary.json`, scalar acceptance and profile tables retain all widths and their replay checks.
- `audit_released.py` independently checks exact artifacts, codes, finite scores, dense-covariance synthetic replay and selected prior-free residuals. Width audit results are recorded separately; numerical precision checks do not certify real-noise adequacy.
- `audit_widths.py` independently checks every width score/statistic/acceptance, the exact width1 replay, finite profile summaries and normalized amplitude quadrature.
- `released_plot.py` displays every fixed width for real blips, artificial pulses and CCSN; no width is selected from the outcomes.
- `released_spectral_diagnosis.py` describes the fixed finite and completed continuous output shapes; it does not generate prior draws or new fits. The declared adapter sampling and absent historical H5 time-grid metadata are distinguished explicitly.
- `plot.py` uses the first training event, selected before visual inspection, and all real-blip model counts. Display sign alignment does not change inference. Plotted shapes are point estimates, not clean truth.

From `starccato_lvk/`, using the installed environment:

```bash
export UV_CACHE_DIR=/private/tmp/starccato_uv_cache
export PYTHONPATH=/Users/avi/Documents/projects/wdm/wdm_transform/src
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/starccato_mpl
uv run --no-sync python out_glitch_regression_20261013/extraction_diagnosis.py
uv run --no-sync python out_glitch_regression_20261013/lineclean_counterfactual.py
uv run --no-sync python studies/glitch_regression_20261013/compare.py
uv run --no-sync python studies/glitch_regression_20261013/audit_comparison.py
uv run --no-sync python studies/glitch_regression_20261013/released_inputs.py
uv run --no-sync python studies/glitch_regression_20261013/released_compare.py
uv run --no-sync python studies/glitch_regression_20261013/released_fits.py
uv run --no-sync python studies/glitch_regression_20261013/released_widths.py
uv run --no-sync python studies/glitch_regression_20261013/audit_released.py
uv run --no-sync python studies/glitch_regression_20261013/audit_widths.py
uv run --no-sync python studies/glitch_regression_20261013/plot.py
uv run --no-sync python studies/glitch_regression_20261013/released_plot.py
```

- Preserve the recorded output directory before a replay. Source, plan, input and output hashes identify the completed diagnostic; no new model training is required.
