# Signals and blips in the Gaussian-window domain

13 October 2026 — three previously selected development/calibration pairs.

- **Next direction:** [denoise Gravity Spy strain and build a signed WDG glitch bank](WDG_glitch_bank.md); these views currently include detector background.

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
- [Direct Gaussian training results](Direct_Gaussian_training.md); [signal/glitch modelling](WDM_Bayesian_modelling.md).
