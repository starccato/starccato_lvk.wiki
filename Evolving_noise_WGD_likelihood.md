# Unwhitened WGD models with an evolving noise PSD

13 October 2026 — evolving-noise design, with a completed local-stationary pilot.

- **Project focus clarified:** first extract and bank glitch morphology through [WDG denoising of Gravity Spy strain](WDG_glitch_bank.md). This page describes the residual background likelihood used with that bank.

- **Aim:** learn the physical signal/glitch once; use the current detector noise spectrum when scoring it.
- **Two branches:** clean waveform → signed, unwhitened WGD → PCA/VAE; surrounding detector data → local noise estimate \(S(t,f)\) → WGD noise covariance.
- **Current controls:** [direct training](Direct_Gaussian_training.md) outputs unwhitened waveforms. The [WDG glitch-bank pilot](WDG_glitch_bank.md) now compares direct WDG/time/Meyer compression and original-data evidence over eight fixed PSDs. Native long-grid covariance mapped through the actual crop/taper is essential; Gaussian/Fourier parity passes. Noise evolving within a candidate and PSD uncertainty remain untested.

## Likelihood

For independent real coordinates, let \(r_i=d_i-h_i(\theta)-g_i(\phi)\). If coefficient correlations are negligible:

\[
\log p(d\mid\theta,\phi,S)\simeq-\frac12\sum_i\left[\frac{r_i^2}{v_i(S)}+\log\bigl(2\pi v_i(S)\bigr)\right].
\]

- **Variance:** \(v_i=[W C_t[S] W^T]_{ii}\), with the actual transform normalization, taper and retained data support. It is window-weighted noise power, not automatically the PSD sampled at a pixel centre.
- **Gaussian window:** shorter time localization spreads the frequency response. Validate correlations near steep spectra/lines and rapid noise changes. Use the full supported covariance as the reference; retain correlations when needed. [Cornish covariance conditions](https://arxiv.org/abs/2511.10632).
- **Consistent construction:** Cornish's positive Gram-factor dynamic-spectrum model supplies \(S(t,f)\to C_t\); project it through our Gaussian transform. Its published WDM formulas need adapting to our window. [Dynamic-spectrum model](https://arxiv.org/abs/2607.13168).
- **Support:** public DC/Nyquist storage repeats coordinates; our independent vector retains each unique edge once. Fourier band projection introduces constraints. Count independent supported coordinates. [Existing covariance checks](WDM_Bayesian_modelling.md#bayesian-likelihood-in-wdm).

## PSD estimation and Bayes factors

- **Running/local Welch:** average nearby periodograms to track evolution. A time-average \(\bar S(f)\) can supply the baseline with a smooth correction \(S(t,f)=\bar S(f)R(t,f)\); the baseline alone loses evolution. Averaging time can exceed a WGD cell.
- **Off-source context:** mask transients when estimating smooth noise; model glitches explicitly. An overly flexible PSD can absorb either class.
- **Two timescales:** update a local stationary PSD per short candidate when appropriate; use genuine \(S(t,f)\) when noise evolves within the candidate segment.
- **Evidence:** use the same data support and noise model/priors across noise, coherent signal, local glitch and signal-plus-glitch hypotheses. Include covariance normalization and declared waveform priors; reconstruction does not validate a VAE latent prior. A frozen estimated PSD gives a conditional Bayes factor; marginalize PSD uncertainty to include that uncertainty.

## Next validation

- Freeze existing waveform models and exact training-only PCA4/8/16/32. Establish noise correctness before more training.
- Generate known evolving-noise examples; compare full-covariance Fourier/WGD evidence, then quantify diagonal-WGD error.
- Test estimated local spectra, signal/glitch overlap, posterior coverage and background ranking; include PSD estimation/cache rebuilding in total cost.
- **Paper question:** does compression retain reliable model comparison under changing noise at useful cost? Larger log Bayes factors alone do not establish improvement.
