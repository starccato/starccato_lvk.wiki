# Why did the new glitch-bank pilot look worse?

13 October 2026 — matched diagnostic follow-up.

- **Correction:** the near-total failure concerned one artificial 450 Hz pulse in a finite single-detector bank. It was not a regression test of the earlier released continuous VAE.
- **Three distinct models:** historical released O2/gengli VAE5, current O3/PCA8 VAE5, and corrected grouped VAE5. The grouped model's **2/25 result is not the released O2 result**.

## What changed

- **Extraction:** grouped controls use short 300–800 Hz cores with line exclusion; new banks use longer 30–1024 Hz targets. Inverse whitening amplifies PSD-line coefficients: 94–96% of full physical synthesis energy lies in line-mask bins.
- **Normalization:** scoring-band physical energy is 99.98% for narrow cores versus 14%/21% for new global/local frames. Complete-frame normalization spends much of the new amplitude outside that band; energy fraction is not SNR fraction.
- **Inference:** this screen uses 97 fixed shapes, one detector and Gaussian hRSS amplitude. Historical released inference used continuous latent shapes, broad log-amplitude, marginalized noise scales and network coherence.
- **Checks:** no old/new peak displacement exceeds the arrival grid; time/WDG PCA and numerical coordinate checks pass.

## Controlled check, without retraining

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

## Next

- Restore the earlier extraction, line handling and normalization as the control before further training.
- Hold waveform priors, noise treatment and network statistic fixed when introducing WDG denoising. Re-run continuous-model evidence separately; a coordinate change alone should preserve it.
- [Detailed methods, figures, all scalar results and independent audit](images/glitch_regression_20261013/README.md). Original pilot outputs remain preserved.
