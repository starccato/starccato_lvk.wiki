# Original-observation finite-bank screen

- **Numerical control passes:** 2,690 cases; 65,310 single-bank evidence rows; 15,360 joint point-arrival reference rows. Fourier/WDG maximum difference 1.27e−11 nat. Gaussian noise mean dd 502.72 for rank 502; injected truth amplitude at most 0.863 sigma_H. Runtime 23.76 s includes both-coordinate checks and setup, and is not a search-throughput benchmark.
- **Real-noise check:** eight calibration crops have dd/rank 0.855–1.111 in 300–800 Hz, within the predeclared conditional chi-square interval. Wider 30–1024 Hz ratios 0.853–1.040. This small diagnostic does not establish stationarity, FAR or population search performance.
- **Negative result:** the known analytic 450 Hz pulse is often accepted as a signal even by the original empirical glitch bank. Original global-bank overlap with this pulse is 0.420–0.452 versus signal bank 0.479–0.503; the local bank reaches 0.444–0.486. This is a model-coverage limitation in this fixed example; compression does not resolve it.
- **Scope:** original raw observations enter the likelihood. Primary glitch compression is fitted to unit-hRSS teacher shapes; no post-reconstruction normalization removes amplitude error. Equal 97/32 empirical index priors, equal 33 discrete arrivals and one fixed proper Gaussian physical-amplitude prior. No continuous VAE-latent evidence or denoising-truth claim.
- **Dependence:** 256 independent Gaussian noise draws over 8 fixed PSDs. Calibration/confirmation use 128 noise draws each in disjoint PSD groups; all morphology/SNR comparisons share the paired draws. One CCSN waveform and one analytic glitch shape are illustrative conditions.
- **Original strain:** 97 reused training and 25 historically exposed validation glitches have observed-peak-conditioned crops. Their scores are conditional diagnostics. All original and selected compressed versions were retained; no numerical contexts failed.
- **Replay:** two serialization-failed attempts are preserved. Final numerical tables match the first attempt within 2.73e−12; acceptance counts/thresholds and joint values match exactly. Hash/identity and replay checks are saved.

The table uses the original 32-template CCSN bank. Each confirmation count has denominator 128; every calibration threshold accepts 12/128 noise draws (9.375%, strict exceedance). Full 3×22-model combinations, all SNRs and descriptive intervals are in [acceptance.csv](acceptance.csv). High analytic-glitch acceptance is a false signal classification in this example, not a detection success.

| Glitch target/version | Noise | CCSN SNR6 | Glitch SNR20 | Overlap components SNR6 |
|---|---:|---:|---:|---:|
| globalPCA8__original | 6 | 121 | 128 | 125 |
| globalPCA8__pca4 | 7 | 121 | 128 | 123 |
| globalPCA8__pca8 | 7 | 122 | 128 | 123 |
| globalPCA8__pca16 | 6 | 121 | 128 | 125 |
| globalPCA8__pca32 | 7 | 121 | 128 | 126 |
| globalPCA8__time_beta1_d8_s0 | 6 | 121 | 128 | 127 |
| globalPCA8__time_beta1_d8_s1 | 6 | 121 | 128 | 127 |
| globalPCA8__meyer_beta1_d8_s0 | 8 | 122 | 128 | 127 |
| globalPCA8__meyer_beta1_d8_s1 | 7 | 122 | 128 | 126 |
| globalPCA8__gaussian_beta1_d8_s0 | 6 | 121 | 126 | 126 |
| globalPCA8__gaussian_beta1_d8_s1 | 6 | 121 | 128 | 125 |
| localWDGPCA8__original | 6 | 121 | 118 | 124 |
| localWDGPCA8__pca4 | 7 | 122 | 128 | 122 |
| localWDGPCA8__pca8 | 7 | 122 | 126 | 122 |
| localWDGPCA8__pca16 | 8 | 122 | 110 | 121 |
| localWDGPCA8__pca32 | 6 | 121 | 117 | 123 |
| localWDGPCA8__time_beta1_d8_s0 | 6 | 121 | 125 | 122 |
| localWDGPCA8__time_beta1_d8_s1 | 6 | 122 | 125 | 124 |
| localWDGPCA8__meyer_beta1_d8_s0 | 6 | 121 | 126 | 122 |
| localWDGPCA8__meyer_beta1_d8_s1 | 6 | 121 | 109 | 120 |
| localWDGPCA8__gaussian_beta1_d8_s0 | 7 | 122 | 121 | 121 |
| localWDGPCA8__gaussian_beta1_d8_s1 | 5 | 121 | 122 | 120 |

- [Protocol](../source/SCORING.md) · [Frozen plan](plan.json) · [Numerical controls](controls.json) · [Summary](summary.json) · [Completion](completion.json)
- [Paired changes](paired_differences.csv) · [Prior predictive/coverage](prior_predictive.csv) · [Noise audit](noise_audit.csv) · Joint reference: full `joint_reference.csv` remains in the local evidence output · [Replay check](replay_check.json)

The finite-bank evidence includes the proper prior normalization and is conditional on its stated observation/noise model. Search performance remains unvalidated.

Reporting navigation adapted for this wiki snapshot; the local README identity remains in the original completion manifest.
