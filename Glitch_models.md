# Glitch models

[Home](https://github.com/starccato/starccato_lvk/wiki/Home) · [Lab notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook)

Signal/blip views, WDG glitch extraction and compression, and comparisons with earlier released models.

Each section retains the original dated study and its figures, results, limitations and reproduction links.

- [Why did the new glitch-bank pilot look worse?](#glitch-regression)
- [WDG glitch bank: PCA/VAE pilot](#wdg-glitch-bank)
- [Signals and blips in the Gaussian-window domain](#signal-glitch-views)

---

<a id="glitch-regression"></a>

## Why did the new glitch-bank pilot look worse?

13 October 2026 — matched diagnostic follow-up.

- **Correction:** the near-total failure concerned one artificial 450 Hz pulse in a finite single-detector bank. It was not a regression test of the earlier released continuous VAE.
- **Three distinct models:** historical released O2/gengli VAE5, current O3/PCA8 VAE5, and corrected grouped VAE5. The grouped model's **2/25 result is not the released O2 result**.

<a id="glitch-regression-what-changed"></a>

### What changed

- **Extraction:** grouped controls use short 300–800 Hz cores with line exclusion; new banks use longer 30–1024 Hz targets. Inverse whitening amplifies PSD-line coefficients: 94–96% of full physical synthesis energy lies in line-mask bins.
- **Normalization:** scoring-band physical energy is 99.98% for narrow cores versus 14%/21% for new global/local frames. Complete-frame normalization spends much of the new amplitude outside that band; energy fraction is not SNR fraction.
- **Inference:** this screen uses 97 fixed shapes, one detector and Gaussian hRSS amplitude. Historical released inference used continuous latent shapes, broad log-amplitude, marginalized noise scales and network coherence.
- **Checks:** no old/new peak displacement exceeds the arrival grid; time/WDG PCA and numerical coordinate checks pass.

<a id="glitch-regression-controlled-check-without-retraining"></a>

### Controlled check, without retraining

| Glitch bank | Real blips called signal /25 | Artificial SNR20 pulse called signal /128 |
|---|---:|---:|
| New global / local | 5 / 8 | 128 / 118 |
| Released O2/gengli VAE5, 97 encoded shapes | 25 | 128 |
| Cached O3/PCA8 VAE5, 97 encoded shapes | 1 | 128 |
| Earlier narrow cores | 3 | 66 |
| Earlier grouped PCA8 | 2 | 73 |
| Earlier grouped VAE5 | 2 | 128 |
| New global / local, line mask at synthesis | 4 / 4 | 128 / 107 |

- Same signal numerator, observations, covariance and priors; thresholds each accept 12/128 Gaussian calibration draws. Released decoders use 97 encoded shapes. O3 training exposure may overlap these examples; counts are diagnostics, not blind search validation.
- **Continuous shape fits:** median noisy-blip overlap improves 0.556→0.649 for O2 and 0.745→0.750 for O3. Both reach pulse overlap about 0.492. These are optimized fits, not marginalized evidence or certified optima.
- **O2 bank coverage:** these encoded outputs put only 0.023% of physical energy in the scoring band. Historical inference also scored 300–800 Hz, with a longer window and line notches; its full continuous waveform prior remains untested here.
- **Amplitude alone does not rescue O2:** common Gaussian widths 1/10/100/1000 still give 25/25 real blips called signal. O3 gives 1/1/2/6. This does not restore the historical log-amplitude/continuous-shape prior.
- **Diagnosis:** extraction, amplitude support and shape prior all changed. We have not established a regression of the earlier released continuous model.

![All fixed amplitude-width results](images/glitch_regression_20261013/released/amplitude_widths.png)

<a id="glitch-regression-next"></a>

### Next

- Restore the earlier extraction, line handling and normalization as the control before further training.
- Hold waveform priors, noise treatment and network statistic fixed when introducing WDG denoising. Re-run continuous-model evidence separately; a coordinate change alone should preserve it.
- [Detailed methods, figures, all scalar results and independent audit](images/glitch_regression_20261013/README.md). Original pilot outputs remain preserved.

---

<a id="wdg-glitch-bank"></a>

## WDG glitch bank: PCA/VAE pilot

13 October 2026 — implemented and tested on development data.

- **Aim:** an efficient signal/glitch model comparison method that could become a useful SMEE alternative.
- **Pipeline tested:** raw Gravity Spy strain → signed Gaussian-Wilson (WDG) denoising → physical glitch bank → PCA/VAE compression → likelihood on original strain.
- **Completed:** 97 training/25 historical O3a validation blips, 72 VAE fits, exact PCA4/8/16/32 and stronger denoising controls, plus 2,690 evidence cases. These are development tests; a blind search comparison remains open.
- **Verdict:** PCA is the stronger compressor for these teacher estimates. A [matched follow-up](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#glitch-regression) finds PSD-line amplification and major differences from earlier continuous/network inference; this pilot does not establish regression of the earlier model.
- **Saved bank:** two training-only signed physical WDG banks and direct coefficient generators for PCA/VAE; event alignment and physical amplitude provenance are retained. [Deployment details](images/wdg_glitch_bank_20261013/README.md#signed-wdg-deployment).

<a id="wdg-glitch-bank-what-worked-and-what-did-not"></a>

### What worked and what did not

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

<a id="wdg-glitch-bank-does-it-distinguish-signals-and-glitches"></a>

### Does it distinguish signals and glitches?

- **Numerics pass:** Fourier/WDG log Bayes factors agree within 1.27×10⁻¹¹ nat using the same full supported covariance. Gaussian mean noise power is 502.72 for rank502; eight real-noise crops pass a small conditional power diagnostic.
- **Coverage fails:** at thresholds accepting 12/128 calibration-noise draws, the original global/local banks accept 121/128 CCSN examples at SNR6—but also misclassify 128/128 or 118/128 analytic glitches at SNR20 as signals. Compression does not fix this example.
- **Real diagnostic:** the unchanged thresholds accept 5/25 or 8/25 historical validation blips as signal, and 2/8 or 3/8 real-noise crops. A noise-power check alone does not establish calibrated ranking. [All real diagnostics](images/wdg_glitch_bank_20261013/real_observation_acceptance.csv).
- Single-detector tests: one morphology per class, paired Gaussian draws and four confirmation PSDs. Real blip crops were selected around observed peaks. Coherent network discrimination, search FAR, continuous VAE-latent evidence and within-segment evolving noise remain untested.

![Confirmation counts: high analytic-glitch acceptance is a false signal classification](images/wdg_glitch_bank_20261013/evidence_acceptance.png)

<a id="wdg-glitch-bank-next-toward-a-paper"></a>

### Next toward a paper

- **First:** restore the earlier band/line-handling/normalization controls and compare equivalent waveform priors. The [regression diagnosis](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#glitch-regression) shows why the current bank is not a direct continuation of the earlier model.
- **Coverage:** then broaden training glitch classes, test out-of-bank cases, and retain adequate support and extraction uncertainty.
- **Then:** freeze PCA16/32 and VAE challengers, test coherent signal/local glitch/joint hypotheses with evolving noise, and measure held-out sensitivity at a common background rate.
- **SMEE comparison:** choose a published baseline, add long 3D CCSN families/both polarizations and independent background livetime. This pilot establishes an implementation and its limitations, not superiority over SMEE. [Baseline/design notes](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-smee).
- **Progress/evidence:** [figures, scalar tables, source snapshots, checksums and reproduction](images/wdg_glitch_bank_20261013/README.md). Physical bank/model archives stay in the local study output.

---

<a id="signal-glitch-views"></a>

## Signals and blips in the Gaussian-window domain

13 October 2026 — three previously selected development/calibration pairs.

- **Next direction:** [denoise Gravity Spy strain and build a signed WDG glitch bank](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank); these views currently include detector background.

- **Settings:** same Gaussian tiling as the training study: 0.5 s, 4096 Hz, nt64/nf32 (2,048 independent coefficients), ν=0.5/support 16. Cell spacing 7.8125 ms × 64 Hz.
- **CCSN examples:** compact time-localized structure near bounce, with frequency structure extending into the following oscillations.
- **Raw observed blips:** strong low-frequency background and persistent narrow-frequency features can dominate. These are detector records with noise, not isolated clean glitch waveforms.
- **After reference weighting:** the transient becomes visible as a compact time-frequency patch. The noisy CCSN and blip can look similar; a bright patch alone is not a class label.
- **Signed versus power:** red/blue maps retain coefficient sign. Power makes localization easier to see but discards sign/phase information needed by the current waveform model.
- **Scaling:** complete frames have separate unit display energy and shared colour limits. This compares shape, not loudness or matched measured SNR. Captions give energy retained by the crop.

![One source and one real blip in time, signed WGD and energy](images/wgd_views_20261013/time_signed_energy.png)

![Three sources and three observed blips, full unwhitened WGD](images/wgd_views_20261013/gallery.png)

- **Conditioned comparison below:** same source, source plus real calibration noise, and real blip; common 300–800 Hz band/reference PSD. This differs from the full unwhitened VAE features. Frequency-window tails and the Fourier cutoff affect the displayed structure.
- The injected source's nominal Fourier PSD norm is 20; real-noise SNR calibration remains open. No population separation or search-performance conclusion follows from these illustrations.

![Reference-weighted Gaussian-window views](images/wgd_views_20261013/reference_weighted.png)

- [Full processing and source identities](images/wgd_views_20261013/provenance.json), [replay/commands](images/wgd_views_20261013/README.md), [independent checks](images/wgd_views_20261013/independent_display_audit.json), [checksums](images/wgd_views_20261013/SHA256SUMS).
- [Direct Gaussian training results](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-gaussian-training); [signal/glitch modelling](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm).
