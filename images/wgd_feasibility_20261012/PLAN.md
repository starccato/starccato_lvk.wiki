# Gaussian-window development study

12 October 2026. Updated Gaussian-window source is read from
`/Users/avi/Documents/projects/wdm/wdm_transform/src`; existing production
dependencies and models are not changed.

- First inspect the actual Gaussian Wilson operator, finite support, independent edge coordinates, inverse and derivatives. Compare the same synthetic data/grids with Meyer and a Fourier reference.
- Use full transformed covariance and coordinate normalization for exact controls. Treat independent-cell/channel-PSD likelihoods as approximations to assess separately.
- Quantify localization together with frequency spreading and total transform cost. This synthetic screen cannot establish CCSN/glitch discrimination or VAE superiority.
- Recompute Gaussian support for any later band-selected model; retain supported covariance rank and project data/model means through the same measurement operator.

The next inference study needs a frozen amendment to the existing development
campaign before data scoring:

- Twelve development cases covering noise, real blips, SNR 4/8/16, balanced/weak detector responses and overlapping signal plus glitch. Fixed covariance first, then declared PSD uncertainty.
- Reuse source/episode group splits and matched timing, sky, polarization and physical-amplitude priors. Final evaluation remains reserved.
- Transform existing generators first. Compare Fourier, Meyer and Gaussian likelihoods with the same model/prior; use exact training-only PCA as a numerical reference.
- Then compare bounded SMEE-style PCA, empirical/weighted PCA4/8/16/32, a normalized coefficient-mixture control and VAE seeds under the same metric. Separate compression error from prior calibration and evidence integration error.
- Calibrate each statistic on the same targeted backgrounds to the same candidate-background acceptance, then freeze thresholds. Report achieved class-specific acceptance with uncertainty, heldout sensitivity, classification, waveform coverage and end-to-end cost. Operational false-alarm rates need separately defined independent livetime and search trials.

The existing Richers bounce-only `pca_smee` is a proxy. A published SMEE
comparison needs the chosen time-domain or spectrogram method, its stated
likelihood/prior, and appropriate long 3D source classes and both polarizations.

Sparse coefficient generation/cached basis products are ideas to test from
[Cornish's fast LISA templates](https://arxiv.org/html/2609.28316v1).
Carrier and TDI approximations are not assumed for the short ground-based burst
study. Same observed-data measure and noise normalization apply to every
hypothesis.
