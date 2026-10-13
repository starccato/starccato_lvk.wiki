# Gaussian-window models and the SMEE comparison

12 October 2026. Follow-up to [Bayesian WDM](WDM_Bayesian_modelling.md).

- **Recommendation:** develop the Gaussian-window likelihood as an experimental option for short transients; keep Fourier and Meyer references.
- **Aim:** compressed VAE/PCA models that preserve calibrated signal/glitch evidence while reducing total search cost, or improve sensitivity with a validated noise model.
- **Do not select by larger raw LnZ:** the same waveform model/prior with a consistent change of coordinates should preserve Bayes factors. Numerical accuracy, background rejection and cost are separate outcomes.

## Updated implementation

- Live source: `wdm/wdm_transform`; Gaussian Wilson window through `TimeSeries(...).to_wdm(nt=..., window="gaussian", nu=0.5, support=16)`.
- This is an orthogonalized modified-Gaussian window, not a Gaussian taper or an ordinary spectrogram. Inverse calls retain the originating settings.
- Tighter time localization trades against wider frequency mixing and more transform work. Choose support/tiling on development controls; Gaussian tail truncation affects reconstruction and orthogonality.
- The package explicitly says its channel-PSD helper is **not** a calibrated Gaussian-window colored-noise covariance model. Full transforms, subbands and band-selected cells need their own covariance/rank checks.
- Recompute any training-only support mask for this window; the old Meyer 576-cell mask is not transferable. Retain signed coefficients, physical noise weights and the supported data subspace.
- **Synthetic probe passed:** updated source tested read-only; source hashes and Git state unchanged. Production dependencies and existing models remain unchanged.

| Same 7.8125 ms × 64 Hz lattice | Meyer | Gaussian, nu=0.5 |
|---|---:|---:|
| Interior atom time RMS | 6.663 ms | 3.153 ms |
| Positive-frequency lobe RMS | 19.049 Hz | 25.832 Hz |

- One matched packet, not a population result or full-real-atom Heisenberg bound. Tighter time spread comes with broader frequency spread.
- Full-covariance normalized likelihood/Bayes-factor parity is within 1.2 × 10⁻¹³; JAX gradients pass. Finite-support Gaussian roundtrip/orthogonality error is about 3.5 × 10⁻¹².
- **Larger evidence can be spurious:** dropping Gaussian-cell correlations in one sharp-spectrum synthetic case raises the bank log Bayes factor by 1.226 nats. Exact covariance removes that apparent gain. Real-noise sensitivity remains untested.
- **Independent audit passed:** source/input identities, edge packing, four covariance/bank cases, amplitude quadrature and delay gradients reproduced. Original-coordinate likelihood differences are below 2.3 × 10⁻¹³. [Audit](images/wgd_feasibility_20261012/independent_audit.json).
- One compact-band check touches 456 independent-packed Gaussian coordinates versus 160 Meyer coordinates; both operators have rank 126. Wider coefficient support adds work, not independent information; this is not a bank-storage benchmark.
- [All probe results](images/wgd_feasibility_20261012/probe.json), [source/runtime provenance](images/wgd_feasibility_20261012/input_manifest.json), [reproduction](images/wgd_feasibility_20261012/README.md).

## Ideas from the linked paper

- [Cornish: fast LISA templates](https://arxiv.org/html/2609.28316v1) focuses on sparse template generation, rather than a new VAE or evidence statistic.
- Borrow **direct coefficient generation**, padded signal support, and cached data–basis/basis–basis products. Pretransform PCA bases first; test a sparse signed-coefficient VAE decoder after that.
- Its Meyer carrier construction uses compact frequency support and handles broadband endpoints separately. Gaussian tails need different padding, and a short CCSN bounce may not satisfy the slow-carrier assumptions.
- Keep exact detector delays as the reference. A coefficient-image roll is not a general time shift. LISA TDI savings do not establish a speedup for our ground-based burst analysis.
- Sparse rendering must preserve one observed-data measure and noise normalization for every hypothesis. With correlated noise, simply omitting inactive cells can change the likelihood.

## Which SMEE baseline?

| Baseline | Representation and likelihood | Comparison needed |
|---|---|---|
| [SMEE 2017](https://arxiv.org/pdf/1709.00955) | Time-series PCA; coherent/incoherent and glitch alternatives | Matched waveform families, detector response, priors and background |
| [SMEE 2019](https://arxiv.org/pdf/1901.08692) | ASD-spectrogram PCA; phase-free noncentral chi-square likelihood | Separate method with its own likelihood and calibrated threshold |
| [SMEE 2024](https://arxiv.org/pdf/2311.18221) | Time-domain PCA/Bilby; long 3D mechanism models | Include neutrino, failed-explosion and magnetorotational classes |

- Time–frequency PCA and coherent signal/glitch evidence already have SMEE precedent. A Gaussian window or a nonlinear model alone does not establish better performance.
- Our `pca_smee` is a **SMEE-style proxy**, with different amplitude/preprocessing choices; it is not an exact published-method reproduction.
- Current Richers studies cover short, plus-only rotating-collapse bounce shapes. General mechanism claims require longer 3D source families and both polarizations; rotation alone is not an explosion-mechanism label.

## Controlled study

1. **Likelihood control:** keep generators, priors and conditioning fixed; compare Fourier, Meyer and Gaussian-window full-covariance likelihoods, amplitude posteriors, gradients and Bayes factors. Validate approximations separately.
2. **Model control:** matched time/frequency metric and source splits; compare bounded SMEE-style PCA, empirical/weighted PCA4/8/16/32, a normalized PCA coefficient mixture and VAE. Match induced physical amplitude as well as scalar nuisance priors; keep all seeds and failures.
3. **Network cases:** noise, coherent signal, local glitch and overlapping signal-plus-glitch; matched arrival windows, sky/polarization/amplitude priors, balanced and weak-detector responses.
4. **Evaluation:** calibrate each statistic to the same candidate-background acceptance on identical development backgrounds, then freeze thresholds and test held-out cases. Report achieved acceptance with uncertainty, detection efficiency, classification, coverage and total cost. An operational FAR needs independent livetime and defined search trials.

- **Stage first:** transform the existing generators into Gaussian coefficients. This isolates likelihood implementation from retraining and keeps stronger PCA available as a reference.
- **Then:** retrain direct Gaussian-coefficient models only if support/covariance tests justify them. VAE value could come from a better normalized waveform prior or cheaper inference; reconstruction alone cannot establish either.
- Keep summed reconstruction loss in common physical noise units; changing feature count or feature scaling must not silently change beta's relative strength.
- The existing sealed final partition remains reserved. A broader SMEE comparison needs a separately documented catalogue/split before evaluation.
- **First inference screen completed:** 12 cases and 188 existing-model targets; exact Gaussian/Fourier parity holds. Prior/noise adequacy and many integrals fail the performance gates. [Results and next controls](Gaussian_window_inference.md).
- **Glitch-bank follow-up completed:** raw O3a WDG denoising and 72 compression fits, then exact finite-bank evidence on original data. Strong PCA is more faithful/compact than tested VAEs; an unseen analytic glitch often wins the signal hypothesis. Broader glitch coverage is required before a useful SMEE-alternative claim. [Pilot results](WDG_glitch_bank.md).
- [Study plan](images/wgd_feasibility_20261012/PLAN.md), [bundle checksums](images/wgd_feasibility_20261012/SHA256.json). Local experiment: `starccato_lvk/studies/wgd_feasibility_20261012/`; results: `starccato_lvk/out_wgd_feasibility_20261012/`.
