# Existing-model Gaussian-window inference

12 October 2026 — completed local development pilot.

- **Result:** Gaussian-window and Fourier inference give the same evidence and posterior for matched models, priors and full covariance. Changing coordinates provides no evidence gain.
- **Ran:** twelve noise/signal/blip/overlap cases; existing VAE4/8 at all three seeds, exact training-only PCA4/8/16/32 and grouped O3a glitch PCA8/VAE5. No retraining.
- **Scope:** fixed sky, polarization and timing; two HSIUF development waveforms and shifted detector donors. The Gaussian route transforms band-limited, covariance-whitened data/templates; it does not introduce a nonstationary noise model.
- [Frozen protocol, inputs and reproduction](images/wgd_inference_20261012/README.md); [all scores and validity flags](images/wgd_inference_20261012/scores.csv).

## Numerical agreement and convergence

- **All 188 direct controls pass:** actual template/data products, physical normalization and joint signal/glitch amplitude quadrature.
- Maximum paired likelihood difference **1.42e−12 nat**; evidence difference **4.55e−13 nat**; posterior-weight L1 difference **2.00e−13**. [Controls](images/wgd_inference_20261012/target_controls.json), [posterior metrics](images/wgd_inference_20261012/posterior_metrics.json).
- Frozen float32 VAE execution has a separate eager/compiler difference up to 1.27e−5 nat, below the 0.01 nat requirement. This is distinct from Fourier/Gaussian parity.

| Hypothesis | Targets | Importance gates passed |
|---|---:|---:|
| Coherent signal | 120 | 66 |
| Detector-local glitch | 48 | 2 |
| Known-host signal + glitch | 20 | 0 |
| Total | 188 | 68 |

- **120 targets remain inconclusive at the fixed caps.** Gate passage measures sampling concentration/stability; it does not establish calibrated evidence.
- **Independent references:** eight predetermined targets, 16 base repeats and 6 refinements. Only the two noise targets pass every reference/agreement gate; differences are 0.0044/0.0066 nat. Strong PCA32 signal and local-PCA8 blip references differ by 0.609/3.168 nat and remain unconverged. [Complete reference outcomes](images/wgd_inference_20261012/references/summary.json).

![All source models, both archive episodes; crosses mark failed importance gates](images/wgd_inference_20261012/model_scores.png)

- H1/L1 labels identify archive episodes; signal inference uses both detectors. These conditional scores cannot establish a VAE/PCA detection ranking or superiority to SMEE. All seeds and stronger PCA remain visible.

## What blocks the performance comparison

- **Noise:** ordinary-noise quadratic power is 3.1–10.6× the stationary-Gaussian expectation. The saved PSD/noise model is inadequate for calibrated scores; strain was not rescaled.
- **Amplitude prior:** several injections are 5–18 prior standard deviations from its centre. For the H1 known-shape control, this prior alone predicts only 39–45% mean amplitude recovery. Posterior shrinkage cannot establish representation failure. [Prior/tail check](images/wgd_inference_20261012/amplitude_prior_check.json).
- **Glitch parameterization:** unit-normalizing zero-mean PCA makes latent radius redundant. Cartesian MAP drives radius near zero and yields a poor Laplace proposal; directional sampling is a plausible remedy. [Diagnostic](images/wgd_inference_20261012/radial_prior_diagnostic.json).
- [Source posterior illustration](images/wgd_inference_20261012/posterior_source.png) is descriptive: failed-gate bands are marked; restricted amplitude and frequency support limit recovery. [Domain-parity plot](images/wgd_inference_20261012/domain_parity.png).

## Cached scoring cost

| Same 65,536 draws | Fourier seconds | Gaussian seconds |
|---|---:|---:|
| Reduced PCA8 | 0.0125 | 0.0126 |
| Reduced PCA32 | 0.0219 | 0.0218 |
| Existing VAE4, seed0 | 0.159 | 0.154 |
| Existing VAE8, seed0 | 0.167 | 0.209 |

- Reduced PCA preserves the exact same physically normalized target. No VAE scoring advantage appears here. Warm concurrent CPU batches; excludes geometry setup, compilation and sampler convergence. The full matrix took about 10 min. [Timing/provenance](images/wgd_inference_20261012/target_timing.json).

## Next

- Justify a broader common physical-amplitude/distance prior and validate PSD/noise-scale treatment before a new frozen comparison.
- Remove redundant PCA radius from integration; validate directional proposals and independent evidence references on signal/glitch/overlap cases.
- Then compare sensitivity at matched background acceptance, posterior calibration and total search cost against stronger PCA. A paper claim needs that performance evidence.
- [Scalar/source bundle checksums](images/wgd_inference_20261012/SHA256.json). Raw strain, waveform pools and posterior draws stay local; original partial determinant-warning attempt is preserved.

Related: [Gaussian-window/SMEE rationale](Gaussian_window_SMEE_investigation.md), [Bayesian WDM checks](WDM_Bayesian_modelling.md), [VAE/PCA investigation](VAE_regularisation_investigation.md).

- 13 October follow-up: [direct Gaussian-window training proposal](Direct_Gaussian_training.md); locality/sparsity and compact coefficient generation are the hypotheses to test.
