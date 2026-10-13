# Time and WDM examples

- **Purpose:** show the same processed vector in time, signed WDM and WDM energy coordinates.
- **Signal:** intrinsic `A467w3.00_HSIUF`, frozen evidence-validation row 133; no added detector noise.
- **Signal in noise:** the same intrinsic waveform added to archived H1 calibration-noise strain. Injected source nominal reference-PSD norm 20 before final display normalization; this is not a validated real-noise SNR estimate.
- **Blip:** archived H1 calibration strain at GPS 1258965492.84619; catalogue SNR 23.19; includes detector noise.
- **Matching:** one calibration PSD, 300–800 Hz, same 4 s analysis processing and equal complete band-weighted norm. Equal norm removes loudness, not the difference in noise content.
- **Displayed crop:** central ±0.25 s contains 97.9% / 23.6% / 23.1% of complete weighted energy (intrinsic / signal in noise / blip in noise).
- **Selection:** the first already-frozen calibration assignment and its paired source. No visual outcome selection.
- **Transform:** WDM nt256/nf64; 15.625 ms / 32 Hz. Signed coordinates reconstruct the processed time signal; energy alone discards sign.
- **Scope:** one example per class, one PSD; no class-separation, prior, covariance or search claim. WDM itself adds no information to a complete invertible representation.
- **Model comparison:** current direct-WDM VAE beats matched latent-rank PCA in some reconstruction summaries, but stronger PCA gives better fidelity at lower storage. Previous time-domain VAEs used a different metric/architecture/objective, so the existing trials do not isolate a wavelet-domain benefit.

![Time and signed WDM views](time_wdm_examples.png)

- `time_wdm_examples.json`: exact source/PSD identities, checks, processing and artifact hashes.
- `time_wdm_examples_local.npz`: local numerical replay arrays; do not publish as wiki assets.
- [Earlier July18 figure](/Users/avi/.codex/visualizations/2026/07/18/019f72ad-ec01-7b72-898f-d1531d144a78/wdm-comparison-preview.png): injection SNR20.6 versus blip catalogue SNR181.5; the old visual is affected by that amplitude difference.
