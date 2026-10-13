# Time, WDM and Bayesian signal–glitch modelling

10 October 2026. Follow-up to the [WDM-VAE experiment](WDM_VAE_investigation.md).

- **12 October follow-up:** [Gaussian-window implementation and SMEE comparison](Gaussian_window_SMEE_investigation.md).
- **13 October clarification:** [unwhitened WGD models with an evolving PSD](Evolving_noise_WGD_likelihood.md) — separate waveform learning from local noise estimation.
- **Question:** can WDM make compressed waveform searches cheaper or more robust to changing detector noise?
- **Distinguish:** waveform representation, training objective, detector likelihood and signal/glitch priors are separate choices.
- **Current limit:** the time-trained and direct WDM-trained VAEs used different losses and architectures. Their results do not isolate the effect of changing domain.

## Same waveform, different coordinates

| Domain | What it exposes | Gaussian-noise treatment |
|---|---|---|
| Time | Pulse shape and oscillations | Usually correlated samples; use the time covariance |
| Fourier | Frequency content and simple delay phases | Diagonal for stationary periodic noise; taper/band selection needs care |
| WDM | Local time–frequency structure | Full transformed covariance; diagonal only when correlations are negligible |

![The same intrinsic signal, noisy injection and real blip in time and signed WDM](images/wdm_bayesian_20261010/time_wdm_examples.png)

- Columns show an intrinsic development CCSN, its injection into calibration noise, and an actual blip with noise. Same reference PSD/band and unit complete display norm; the injection's nominal PSD norm is 20. This is an illustration, not a validated real-noise SNR or class-separation test. [Provenance](images/wdm_bayesian_20261010/time_wdm_examples.json).
- Complete signed WDM coefficients retain the waveform information. Power images lose coefficient sign and cannot replace the signed residual likelihood.
- A domain change with the same information, covariance and prior should preserve parameter posteriors, their modes and Bayes factors. Absolute evidence densities also require the coordinate normalization/Jacobian.
- The [WDM implementation paper](https://arxiv.org/abs/2606.20269) already demonstrates a controlled stationary-noise posterior comparison for a LISA binary; CCSN/glitch compression and real-noise validity remain separate tests.
- **Fair comparison:** cross time-trained/WDM-trained generators with Fourier/WDM likelihoods. Match sources, splits, preprocessing, physical noise metric, model budget, beta/loss units, checkpoints and seeds. Retain exact training-only PCA at matched and stronger ranks; measure total bytes and scoring cost.

## Signal versus glitch

- **Morphology:** both can be short, concentrated bursts. A compact WDM cluster alone is not a signal classifier; one example cannot establish population separation.
- **Signal hypothesis:** one shared source waveform/latent or template identity, projected into all detectors with common sky, polarization and consistent arrival delays.
- **Glitch hypothesis:** detector-local waveform coordinates, amplitudes and arrival times; permit different glitches in different detectors. A learned blip model covers one glitch family, not all detector transients.
- **Current code:** coherent CCSN versus independent local blip/noise hypotheses, with a Fourier likelihood. The direct WDM-VAE screen trained CCSN signals only; no WDM glitch model or classifier was assessed.
- **Signal plus glitch:** include the additive model as well. A genuine signal can overlap an instrumental transient; exclusive signal-versus-glitch models can reject it for the wrong reason. The existing [joint PCA pilot](lab_notebook.md#15-september-2026--coherent-signal-overlapping-a-real-glitch-pca-pilot) tests this issue.
- [BayesWave](https://arxiv.org/html/1410.3835v3#S3) supplies precedent for coherent signal and detector-local glitch models. Its Morlet–Gabor waveform representation is commonly evaluated in Fourier space; adopting wavelets and adopting a WDM likelihood are distinct choices.

## Bayesian likelihood in WDM

For a normalized independent WDM transform \(W\), define \(r_W=W(d-h-g)\) and \(C_W=W C_t W^T\):

\[
\log p(d_W\mid h,g,C_W)=-\tfrac12 r_W^T C_W^{-1}r_W-\tfrac12\log\det C_W-\tfrac{N}{2}\log(2\pi).
\]

- Keep the independent DC/Nyquist coordinates; the public packed array contains repeated edge entries. Counting every packed entry as independent overcounts information.
- **Actual VAE feature caveat:** the 0.5 s, 300–800 Hz projection retains 251 positive Fourier bins, or 502 real noise degrees of freedom. The 576 active WDM features therefore have a rank-deficient, correlated covariance. Use an independent retained basis or the supported covariance/pseudodeterminant; the training feature loss is not this detector likelihood.
- Project decoded waveforms through the declared band operation too. A pseudoinverse alone silently ignores residuals outside the covariance's supported range; a singular Gaussian requires them to be zero.
- **Fixed stationary control:** whiten using the declared full covariance, then transform; complete normalized WDM coordinates have identity covariance. Retain the whitening Jacobian for absolute densities. This changes coordinates, not the noise model.
- **Nonstationary extension:** infer a time–frequency noise model and propagate its covariance. A diagonal approximation requires slow variation across cells in both time and frequency; sharp lines or rapid noise changes can violate it. [WDM covariance study](https://arxiv.org/abs/2511.10632).
- Distinguish changing Gaussian noise variance from an explicit transient waveform. A highly flexible noise model can absorb signals as well as glitches; test that competition with injections.
- Include covariance normalization when inferring PSD/scale parameters. A changing PSD also changes a whitening transform; dropping its determinant terms gives an incorrect target.
- A VAE can supply \(h\) or \(g\), but beta1 and good reconstruction do not establish a calibrated latent prior. Start with declared finite-bank weights; validate continuous-prior evidence separately.
- General arrival-time shifts require the actual delay operator; they are not a roll of the WDM coefficient image.

## Progress and paper gate

- **Colored-noise checks completed:** four synthetic full-rank cases; exact time/Fourier/WDM and fixed-whitening likelihoods/absolute bank evidences agree within 4.6 × 10⁻¹³. Amplitude posterior and native JAX gradient checks pass. [Results](images/wdm_bayesian_20261010/likelihood_probe.json).
- **Diagonal failure retained:** for the N=512 sharp-spectrum case, using exact WDM marginal variances but dropping correlations changes the chirplet-bank log Bayes factor by −15.45 nats and toy chirplet/blip-like log odds by −12.21 nats. These are arbitrary synthetic banks, not measured astrophysical/glitch discrimination.
- **Actual feature rank verified:** 576 cells, rank 502 and 74 constrained directions; maximum off-diagonal correlation 0.989 after white-noise band projection. This dependence is created by the projection, separately from colored-noise correlations. [Rank/covariance check](images/wdm_bayesian_20261010/band_rank_probe.json).
- **Independent audit passes:** all 21 source/input hashes, four covariance cases/eight banks and 48 amplitude quadratures reproduced; report differences below 2.3 × 10⁻¹³. [Audit](images/wdm_bayesian_20261010/independent_audit.json), [compact numerical summary](images/wdm_bayesian_20261010/likelihood_summary.json).
- **Still needed:** likelihood/posterior/evidence parity for the actual tapered, band-selected detector analysis with matching priors, timing and PSD treatment. Synthetic parity does not validate real noise.
- Then compare noise, coherent signal, detector-local glitch and signal-plus-glitch cases at SNR 4/6/8, including weak detector responses. Select on development data before opening final evaluation.
- **Paper outcome:** measured search cost and sensitivity at a shared background threshold, posterior coverage and evidence stability, alongside compression. A domain change alone is not the contribution.
- [Reproduction and source](images/wdm_bayesian_20261010/run_README.md), [bundle checksums](images/wdm_bayesian_20261010/SHA256.json); local code/results: `starccato_lvk/studies/wdm_bayesian_20261010/`, `starccato_lvk/out_wdm_bayesian_20261010/`.
