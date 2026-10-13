# WDG glitch bank: PCA/VAE pilot

13 October 2026 — implemented and tested on development data.

- **Aim:** an efficient signal/glitch model comparison method that could become a useful SMEE alternative.
- **Pipeline tested:** raw Gravity Spy strain → signed Gaussian-Wilson (WDG) denoising → physical glitch bank → PCA/VAE compression → likelihood on original strain.
- **Completed:** 97 training/25 historical O3a validation blips, 72 VAE fits, exact PCA4/8/16/32 and stronger denoising controls, plus 2,690 evidence cases. These are development tests; a blind search comparison remains open.
- **Verdict:** PCA is the stronger compressor for these teacher estimates. A [matched follow-up](Glitch_regression_diagnosis.md) finds PSD-line amplification and major differences from earlier continuous/network inference; this pilot does not establish regression of the earlier model.
- **Saved bank:** two training-only signed physical WDG banks and direct coefficient generators for PCA/VAE; event alignment and physical amplitude provenance are retained. [Deployment details](images/wdg_glitch_bank_20261013/README.md#signed-wdg-deployment).

## What worked and what did not

- **Local denoising:** at injected SNR16 in separate real noise, whitened squared error falls from 0.556 (global PCA8) to 0.200/0.244 (local WDG4/8). Local models have about 91/144 effective degrees of freedom; PCA64/96 controls are retained.
- **Negative controls:** local methods are worse at SNR4 and under the primary physical PSD-weighted metric. Unwhitening/cropping can amplify residual noise. The bank contains estimated templates, not clean glitch truth or propagated extraction uncertainty. [Recovery figure and audits](images/wdg_glitch_bank_20261013/README.md#denoising-and-recovery).
- **Compression:** separating teacher amplitude improves the VAEs, but PCA16/32 remains more faithful. Time/Meyer/Gaussian dense VAEs show no clear practical advantage; beta0 and both seeds are retained.

| Shape model | Global-target PSD residual | Local-target PSD residual | Physical deployment |
|---|---:|---:|---:|
| PCA8 | 0.201 | 0.215 | 76.8 kB |
| PCA16 | 0.094 | 0.080 | 145.5 kB |
| PCA32 | 0.010 | 0.051 | 282.8 kB |
| Gaussian VAE8, beta1 | 0.227–0.324 | approximately 0.251 | 553.4 kB |

- Validation medians against estimated unit-hRSS teachers; VAE ranges cover both seeds. These 25 events also select VAE checkpoints, so they are not a fresh holdout. Output amplitude errors remain; reconstruction is separate from detection efficiency.
- Warm cached 4,096-draw scores: approximately 0.09 ms for PCA16, 0.23 ms for PCA32 and 1.18–1.23 ms for VAE8. Cache/operator storage and setup are separate; this is a fixed-PSD cost probe. [All reconstruction/cost results](images/wdg_glitch_bank_20261013/README.md#compression-and-cost).
- **Evidence fidelity is separate:** PCA32 still changes some real-event log Bayes factors by tens of nats. Lower reconstruction error alone does not establish interchangeable evidence or better ranking. [Paired changes](images/wdg_glitch_bank_20261013/evidence_screen/paired_differences.csv).

## Does it distinguish signals and glitches?

- **Numerics pass:** Fourier/WDG log Bayes factors agree within 1.27×10⁻¹¹ nat using the same full supported covariance. Gaussian mean noise power is 502.72 for rank502; eight real-noise crops pass a small conditional power diagnostic.
- **Coverage fails:** at thresholds accepting 12/128 calibration-noise draws, the original global/local banks accept 121/128 CCSN examples at SNR6—but also misclassify 128/128 or 118/128 analytic glitches at SNR20 as signals. Compression does not fix this example.
- **Real diagnostic:** the unchanged thresholds accept 5/25 or 8/25 historical validation blips as signal, and 2/8 or 3/8 real-noise crops. A noise-power check alone does not establish calibrated ranking. [All real diagnostics](images/wdg_glitch_bank_20261013/real_observation_acceptance.csv).
- Single-detector tests: one morphology per class, paired Gaussian draws and four confirmation PSDs. Real blip crops were selected around observed peaks. Coherent network discrimination, search FAR, continuous VAE-latent evidence and within-segment evolving noise remain untested.

![Confirmation counts: high analytic-glitch acceptance is a false signal classification](images/wdg_glitch_bank_20261013/evidence_acceptance.png)

## Next toward a paper

- **First:** restore the earlier band/line-handling/normalization controls and compare equivalent waveform priors. The [regression diagnosis](Glitch_regression_diagnosis.md) shows why the current bank is not a direct continuation of the earlier model.
- **Coverage:** then broaden training glitch classes, test out-of-bank cases, and retain adequate support and extraction uncertainty.
- **Then:** freeze PCA16/32 and VAE challengers, test coherent signal/local glitch/joint hypotheses with evolving noise, and measure held-out sensitivity at a common background rate.
- **SMEE comparison:** choose a published baseline, add long 3D CCSN families/both polarizations and independent background livetime. This pilot establishes an implementation and its limitations, not superiority over SMEE. [Baseline/design notes](Gaussian_window_SMEE_investigation.md).
- **Progress/evidence:** [figures, scalar tables, source snapshots, checksums and reproduction](images/wdg_glitch_bank_20261013/README.md). Physical bank/model archives stay in the local study output.
