# Likelihood and noise

[Home](https://github.com/starccato/starccato_lvk/wiki/Home) · [Lab notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook)

Continuous-prior inference, covariance controls, SMEE comparisons and evolving-noise design.

Each section retains the original dated study and its figures, results, limitations and reproduction links.

- [Continuous PCA VAE candidate study](#continuous-pca-vae)
- [Existing-model Gaussian-window inference](#gaussian-window-inference)
- [Time, WDM and Bayesian signal–glitch modelling](#bayesian-wdm)
- [Gaussian-window models and the SMEE comparison](#gaussian-window-smee)
- [Unwhitened WGD models with an evolving noise PSD](#evolving-noise)

---

<a id="continuous-pca-vae"></a>

## Continuous PCA VAE candidate study

15 October 2026 — L1 timing resolved; bounded continuation stops at H1 blip.

The ordinary-noise observation now validates complete Gaussian PCA32 and VAE4/seed0 odds. All seven retained L1 integrations give conditional timing marginals within **0.007780 TV**, below the unchanged **0.10** gate; the original **0.104018** raw histogram failure remains in history. Independent normalized-target quadrature supports finite histogram sampling variation. Priors, evidence values, bins and numerical thresholds are unchanged. An equivalent faster posterior contraction preserves the full retained PCA control to **5.33e-15**.

The continued pilot completed **36 integrations from 39 attempts**, reaching **8/20 targets** and validating **5/20 terms**, but only **1/5 full observations**. H1 VAE error **0.059662 nat** and best H1 local error **0.198468 nat** exceed **0.05**; the final local refinement timed out at the original cap/reserve boundary. Strong-target conditional timing convergence remains unresolved. L1 blip and both injections were not inferred. **93 focused tests pass**; calibrated classification, posterior coverage and production cost remain unknown.

[Current decision](https://github.com/starccato/starccato_lvk/wiki/Home) · [Canonical report and tables](https://github.com/starccato/starccato_lvk/wiki/Continuous_PCA_VAE_pilot_report) · Verified review bundle (`out_continuous_pca_vae_20261014_pilot_v6_r1_review_r3.zip`, retained locally).

<details>
<summary>Earlier 14 October v5 record, figures and anchors (preserved)</summary>



## Continuous PCA VAE candidate study

14 October 2026 — likelihood checks repaired; full evidence comparison unresolved.

Can a continuous VAE prior recover held-out rotating-collapse signals as
effectively as a SMEE-style PCA prior at **10% mixed-background acceptance**?
The prepared known-sky H1/L1 campaign remains unscored because its full-odds
numerical gate has not passed.

<a id="continuous-pca-vae-what-changed"></a>

### What changed

- Reused the original **1,705 waveforms**, **96 episodes**, **384 cases** and trained checkpoints. No retraining or new domain campaign.
- Added a common full window-covariance metric, waveform mean subtraction and timing-dependent waveform norms for continuous signal and glitch priors.
- Added stable common-background odds, weighted ROC/tie handling, separate calibration thresholds, grouped paired uncertainty and failed-case bounds. Their implementation does not supply missing evidence.
- Preserved the faithful native amplitude prior and original float32 VAE weights. Gaussian PCA draws keep their variable norm and nonzero mean; their analytic coefficient integral remains valid.

<a id="continuous-pca-vae-actual-results"></a>

### Actual results

| Check | Result | Meaning |
|---|---:|---|
| Historical diagonal vs full covariance | Maximum **34.7557 nat** | Earlier diagonal evidence cannot be reused for the corrected target. |
| Corrected metric vs direct covariance | Maximum **0.004391 nat** | Below the frozen **0.01-nat** likelihood tolerance on eight development cases. |
| Evidence references | **20 attempts; 4 integrations completed; 4/48 targets reached** | The complete odds remain unvalidated. |
| Two reference standard errors | **0.079686 / 0.139393 nat** | Exceed the retained **0.05-nat** requirement. |
| Focused tests / charged execution | **57 pass / about 900 s** | Includes failed controls and launches; excludes untimed audit/diagnosis. |

![Likelihood discrepancies and native physical-amplitude prior draws](images/continuous_pca_vae_20261014/development_controls.png)

- **Left:** signal/glitch metric checks against direct covariance; the dashed line is the likelihood tolerance. Checks share underlying development episodes.
- **Right:** 128 continuous prior draws per shortlisted checkpoint. Different waveform norms induce different physical-amplitude distributions under the same external amplitude prior. These are prior diagnostics.

<a id="continuous-pca-vae-what-remains-unresolved"></a>

### What remains unresolved

- **Models:** checkpoint-only shortlist is bounded PCA32, Gaussian PCA32, VAE4/seed0 and VAE12/seed2. Primary evidence selection is pending; no VAE candidate-evidence attempt completed.
- **Numerics:** remaining terms, independent repeats, evidence refinement and posterior-mode checks. Both injection geometries have weak partners; balanced-response validation is missing.
- **Performance:** neither five-percentage-point efficiency comparison can be assessed. Calibration/evaluation scores, population figures and validated cold/warm complete-candidate costs remain unavailable.
- **Scope:** historically examined rotating-collapse/blip archives. Synthetic Gaussian checks do not establish real-noise calibration or blind confirmation. Numerical failures remain abstentions.

[Detailed record and reproducible commands](images/continuous_pca_vae_20261014/source/README.md) ·
[Raw attempt table](images/continuous_pca_vae_20261014/source/raw_evidence_attempts.csv) ·
[Numerical gate](images/continuous_pca_vae_20261014/source/numerical_gate.json) ·
[Snapshot checksums](images/continuous_pca_vae_20261014/SHA256.json).

Related: [previous Gaussian-window inference](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-inference),
[SMEE scope and rationale](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-smee),
[lab notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook).

---


</details>

<a id="gaussian-window-inference"></a>

## Existing-model Gaussian-window inference

12 October 2026 — completed local development pilot.

- **Result:** Gaussian-window and Fourier inference give the same evidence and posterior for matched models, priors and full covariance. Changing coordinates provides no evidence gain.
- **Ran:** twelve noise/signal/blip/overlap cases; existing VAE4/8 at all three seeds, exact training-only PCA4/8/16/32 and grouped O3a glitch PCA8/VAE5. No retraining.
- **Scope:** fixed sky, polarization and timing; two HSIUF development waveforms and shifted detector donors. The Gaussian route transforms band-limited, covariance-whitened data/templates; it does not introduce a nonstationary noise model.
- [Frozen protocol, inputs and reproduction](images/wgd_inference_20261012/README.md); [all scores and validity flags](images/wgd_inference_20261012/scores.csv).

<a id="gaussian-window-inference-numerical-agreement-and-convergence"></a>

### Numerical agreement and convergence

- **All 188 direct controls pass:** actual template/data products, physical normalization and joint signal/glitch amplitude quadrature.
- Maximum paired likelihood difference **1.42e−12 nat**; evidence difference **4.55e−13 nat**; posterior-weight L1 difference **2.00e−13**. [Controls](images/wgd_inference_20261012/target_controls.json), [posterior metrics](images/wgd_inference_20261012/posterior_metrics.json).
- Frozen float32 VAE execution has a separate eager/compiler difference up to 1.27e−5 nat, below the 0.01 nat requirement. This is distinct from Fourier/Gaussian parity.

| Hypothesis | Targets | Importance gates passed |
|---|---:|---:|
| Coherent signal | 120 | 66 |
| Detector-local glitch | 48 | 2 |
| Known-host signal + glitch | 20 | 0 |
| Total | 188 | 68 |

- **120 targets remain inconclusive at the fixed caps.** Gate passage measures sampling concentration/stability; it does not establish calibrated evidence.
- **Independent references:** eight predetermined targets, 16 base repeats and 6 refinements. Only the two noise targets pass every reference/agreement gate; differences are 0.0044/0.0066 nat. Strong PCA32 signal and local-PCA8 blip references differ by 0.609/3.168 nat and remain unconverged. [Complete reference outcomes](images/wgd_inference_20261012/references/summary.json).

![All source models, both archive episodes; crosses mark failed importance gates](images/wgd_inference_20261012/model_scores.png)

- H1/L1 labels identify archive episodes; signal inference uses both detectors. These conditional scores cannot establish a VAE/PCA detection ranking or superiority to SMEE. All seeds and stronger PCA remain visible.

<a id="gaussian-window-inference-what-blocks-the-performance-comparison"></a>

### What blocks the performance comparison

- **Noise:** ordinary-noise quadratic power is 3.1–10.6× the stationary-Gaussian expectation. The saved PSD/noise model is inadequate for calibrated scores; strain was not rescaled.
- **Amplitude prior:** several injections are 5–18 prior standard deviations from its centre. For the H1 known-shape control, this prior alone predicts only 39–45% mean amplitude recovery. Posterior shrinkage cannot establish representation failure. [Prior/tail check](images/wgd_inference_20261012/amplitude_prior_check.json).
- **Glitch parameterization:** unit-normalizing zero-mean PCA makes latent radius redundant. Cartesian MAP drives radius near zero and yields a poor Laplace proposal; directional sampling is a plausible remedy. [Diagnostic](images/wgd_inference_20261012/radial_prior_diagnostic.json).
- [Source posterior illustration](images/wgd_inference_20261012/posterior_source.png) is descriptive: failed-gate bands are marked; restricted amplitude and frequency support limit recovery. [Domain-parity plot](images/wgd_inference_20261012/domain_parity.png).

<a id="gaussian-window-inference-cached-scoring-cost"></a>

### Cached scoring cost

| Same 65,536 draws | Fourier seconds | Gaussian seconds |
|---|---:|---:|
| Reduced PCA8 | 0.0125 | 0.0126 |
| Reduced PCA32 | 0.0219 | 0.0218 |
| Existing VAE4, seed0 | 0.159 | 0.154 |
| Existing VAE8, seed0 | 0.167 | 0.209 |

- Reduced PCA preserves the exact same physically normalized target. No VAE scoring advantage appears here. Warm concurrent CPU batches; excludes geometry setup, compilation and sampler convergence. The full matrix took about 10 min. [Timing/provenance](images/wgd_inference_20261012/target_timing.json).

<a id="gaussian-window-inference-next"></a>

### Next

- Justify a broader common physical-amplitude/distance prior and validate PSD/noise-scale treatment before a new frozen comparison.
- Remove redundant PCA radius from integration; validate directional proposals and independent evidence references on signal/glitch/overlap cases.
- Then compare sensitivity at matched background acceptance, posterior calibration and total search cost against stronger PCA. A paper claim needs that performance evidence.
- [Scalar/source bundle checksums](images/wgd_inference_20261012/SHA256.json). Raw strain, waveform pools and posterior draws stay local; original partial determinant-warning attempt is preserved.

Related: [Gaussian-window/SMEE rationale](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-smee), [Bayesian WDM checks](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm), [VAE/PCA investigation](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation).

- 13 October follow-up: [direct Gaussian-window training proposal](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-gaussian-training); locality/sparsity and compact coefficient generation are the hypotheses to test.

---

<a id="bayesian-wdm"></a>

## Time, WDM and Bayesian signal–glitch modelling

10 October 2026. Follow-up to the [WDM-VAE experiment](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-wdm-vae).

- **12 October follow-up:** [Gaussian-window implementation and SMEE comparison](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-smee).
- **13 October clarification:** [unwhitened WGD models with an evolving PSD](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#evolving-noise) — separate waveform learning from local noise estimation.
- **Question:** can WDM make compressed waveform searches cheaper or more robust to changing detector noise?
- **Distinguish:** waveform representation, training objective, detector likelihood and signal/glitch priors are separate choices.
- **Current limit:** the time-trained and direct WDM-trained VAEs used different losses and architectures. Their results do not isolate the effect of changing domain.

<a id="bayesian-wdm-same-waveform-different-coordinates"></a>

### Same waveform, different coordinates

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

<a id="bayesian-wdm-signal-versus-glitch"></a>

### Signal versus glitch

- **Morphology:** both can be short, concentrated bursts. A compact WDM cluster alone is not a signal classifier; one example cannot establish population separation.
- **Signal hypothesis:** one shared source waveform/latent or template identity, projected into all detectors with common sky, polarization and consistent arrival delays.
- **Glitch hypothesis:** detector-local waveform coordinates, amplitudes and arrival times; permit different glitches in different detectors. A learned blip model covers one glitch family, not all detector transients.
- **Current code:** coherent CCSN versus independent local blip/noise hypotheses, with a Fourier likelihood. The direct WDM-VAE screen trained CCSN signals only; no WDM glitch model or classifier was assessed.
- **Signal plus glitch:** include the additive model as well. A genuine signal can overlap an instrumental transient; exclusive signal-versus-glitch models can reject it for the wrong reason. The existing [joint PCA pilot](https://github.com/starccato/starccato_lvk/wiki/lab_notebook#15-september-2026--coherent-signal-overlapping-a-real-glitch-pca-pilot) tests this issue.
- [BayesWave](https://arxiv.org/html/1410.3835v3#S3) supplies precedent for coherent signal and detector-local glitch models. Its Morlet–Gabor waveform representation is commonly evaluated in Fourier space; adopting wavelets and adopting a WDM likelihood are distinct choices.

<a id="bayesian-wdm-bayesian-likelihood-in-wdm"></a>

### Bayesian likelihood in WDM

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

<a id="bayesian-wdm-progress-and-paper-gate"></a>

### Progress and paper gate

- **Colored-noise checks completed:** four synthetic full-rank cases; exact time/Fourier/WDM and fixed-whitening likelihoods/absolute bank evidences agree within 4.6 × 10⁻¹³. Amplitude posterior and native JAX gradient checks pass. [Results](images/wdm_bayesian_20261010/likelihood_probe.json).
- **Diagonal failure retained:** for the N=512 sharp-spectrum case, using exact WDM marginal variances but dropping correlations changes the chirplet-bank log Bayes factor by −15.45 nats and toy chirplet/blip-like log odds by −12.21 nats. These are arbitrary synthetic banks, not measured astrophysical/glitch discrimination.
- **Actual feature rank verified:** 576 cells, rank 502 and 74 constrained directions; maximum off-diagonal correlation 0.989 after white-noise band projection. This dependence is created by the projection, separately from colored-noise correlations. [Rank/covariance check](images/wdm_bayesian_20261010/band_rank_probe.json).
- **Independent audit passes:** all 21 source/input hashes, four covariance cases/eight banks and 48 amplitude quadratures reproduced; report differences below 2.3 × 10⁻¹³. [Audit](images/wdm_bayesian_20261010/independent_audit.json), [compact numerical summary](images/wdm_bayesian_20261010/likelihood_summary.json).
- **Still needed:** likelihood/posterior/evidence parity for the actual tapered, band-selected detector analysis with matching priors, timing and PSD treatment. Synthetic parity does not validate real noise.
- Then compare noise, coherent signal, detector-local glitch and signal-plus-glitch cases at SNR 4/6/8, including weak detector responses. Select on development data before opening final evaluation.
- **Paper outcome:** measured search cost and sensitivity at a shared background threshold, posterior coverage and evidence stability, alongside compression. A domain change alone is not the contribution.
- [Reproduction and source](images/wdm_bayesian_20261010/run_README.md), [bundle checksums](images/wdm_bayesian_20261010/SHA256.json); local code/results: `starccato_lvk/studies/wdm_bayesian_20261010/`, `starccato_lvk/out_wdm_bayesian_20261010/`.

---

<a id="gaussian-window-smee"></a>

## Gaussian-window models and the SMEE comparison

12 October 2026. Follow-up to [Bayesian WDM](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm).

- **Recommendation:** develop the Gaussian-window likelihood as an experimental option for short transients; keep Fourier and Meyer references.
- **Aim:** compressed VAE/PCA models that preserve calibrated signal/glitch evidence while reducing total search cost, or improve sensitivity with a validated noise model.
- **Do not select by larger raw LnZ:** the same waveform model/prior with a consistent change of coordinates should preserve Bayes factors. Numerical accuracy, background rejection and cost are separate outcomes.

<a id="gaussian-window-smee-updated-implementation"></a>

### Updated implementation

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

<a id="gaussian-window-smee-ideas-from-the-linked-paper"></a>

### Ideas from the linked paper

- [Cornish: fast LISA templates](https://arxiv.org/html/2609.28316v1) focuses on sparse template generation, rather than a new VAE or evidence statistic.
- Borrow **direct coefficient generation**, padded signal support, and cached data–basis/basis–basis products. Pretransform PCA bases first; test a sparse signed-coefficient VAE decoder after that.
- Its Meyer carrier construction uses compact frequency support and handles broadband endpoints separately. Gaussian tails need different padding, and a short CCSN bounce may not satisfy the slow-carrier assumptions.
- Keep exact detector delays as the reference. A coefficient-image roll is not a general time shift. LISA TDI savings do not establish a speedup for our ground-based burst analysis.
- Sparse rendering must preserve one observed-data measure and noise normalization for every hypothesis. With correlated noise, simply omitting inactive cells can change the likelihood.

<a id="gaussian-window-smee-which-smee-baseline"></a>

### Which SMEE baseline?

| Baseline | Representation and likelihood | Comparison needed |
|---|---|---|
| [SMEE 2017](https://arxiv.org/pdf/1709.00955) | Time-series PCA; coherent/incoherent and glitch alternatives | Matched waveform families, detector response, priors and background |
| [SMEE 2019](https://arxiv.org/pdf/1901.08692) | ASD-spectrogram PCA; phase-free noncentral chi-square likelihood | Separate method with its own likelihood and calibrated threshold |
| [SMEE 2024](https://arxiv.org/pdf/2311.18221) | Time-domain PCA/Bilby; long 3D mechanism models | Include neutrino, failed-explosion and magnetorotational classes |

- Time–frequency PCA and coherent signal/glitch evidence already have SMEE precedent. A Gaussian window or a nonlinear model alone does not establish better performance.
- Our `pca_smee` is a **SMEE-style proxy**, with different amplitude/preprocessing choices; it is not an exact published-method reproduction.
- Current Richers studies cover short, plus-only rotating-collapse bounce shapes. General mechanism claims require longer 3D source families and both polarizations; rotation alone is not an explosion-mechanism label.

<a id="gaussian-window-smee-controlled-study"></a>

### Controlled study

1. **Likelihood control:** keep generators, priors and conditioning fixed; compare Fourier, Meyer and Gaussian-window full-covariance likelihoods, amplitude posteriors, gradients and Bayes factors. Validate approximations separately.
2. **Model control:** matched time/frequency metric and source splits; compare bounded SMEE-style PCA, empirical/weighted PCA4/8/16/32, a normalized PCA coefficient mixture and VAE. Match induced physical amplitude as well as scalar nuisance priors; keep all seeds and failures.
3. **Network cases:** noise, coherent signal, local glitch and overlapping signal-plus-glitch; matched arrival windows, sky/polarization/amplitude priors, balanced and weak-detector responses.
4. **Evaluation:** calibrate each statistic to the same candidate-background acceptance on identical development backgrounds, then freeze thresholds and test held-out cases. Report achieved acceptance with uncertainty, detection efficiency, classification, coverage and total cost. An operational FAR needs independent livetime and defined search trials.

- **Stage first:** transform the existing generators into Gaussian coefficients. This isolates likelihood implementation from retraining and keeps stronger PCA available as a reference.
- **Then:** retrain direct Gaussian-coefficient models only if support/covariance tests justify them. VAE value could come from a better normalized waveform prior or cheaper inference; reconstruction alone cannot establish either.
- Keep summed reconstruction loss in common physical noise units; changing feature count or feature scaling must not silently change beta's relative strength.
- The existing sealed final partition remains reserved. A broader SMEE comparison needs a separately documented catalogue/split before evaluation.
- **First inference screen completed:** 12 cases and 188 existing-model targets; exact Gaussian/Fourier parity holds. Prior/noise adequacy and many integrals fail the performance gates. [Results and next controls](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-inference).
- **Glitch-bank follow-up completed:** raw O3a WDG denoising and 72 compression fits, then exact finite-bank evidence on original data. Strong PCA is more faithful/compact than tested VAEs; an unseen analytic glitch often wins the signal hypothesis. Broader glitch coverage is required before a useful SMEE-alternative claim. [Pilot results](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank).
- [Study plan](images/wgd_feasibility_20261012/PLAN.md), [bundle checksums](images/wgd_feasibility_20261012/SHA256.json). Local experiment: `starccato_lvk/studies/wgd_feasibility_20261012/`; results: `starccato_lvk/out_wgd_feasibility_20261012/`.

---

<a id="evolving-noise"></a>

## Unwhitened WGD models with an evolving noise PSD

13 October 2026 — evolving-noise design, with a completed local-stationary pilot.

- **Project focus clarified:** first extract and bank glitch morphology through [WDG denoising of Gravity Spy strain](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank). This page describes the residual background likelihood used with that bank.

- **Aim:** learn the physical signal/glitch once; use the current detector noise spectrum when scoring it.
- **Two branches:** clean waveform → signed, unwhitened WGD → PCA/VAE; surrounding detector data → local noise estimate \(S(t,f)\) → WGD noise covariance.
- **Current controls:** [direct training](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-gaussian-training) outputs unwhitened waveforms. The [WDG glitch-bank pilot](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank) now compares direct WDG/time/Meyer compression and original-data evidence over eight fixed PSDs. Native long-grid covariance mapped through the actual crop/taper is essential; Gaussian/Fourier parity passes. Noise evolving within a candidate and PSD uncertainty remain untested.

<a id="evolving-noise-likelihood"></a>

### Likelihood

For independent real coordinates, let \(r_i=d_i-h_i(\theta)-g_i(\phi)\). If coefficient correlations are negligible:

\[
\log p(d\mid\theta,\phi,S)\simeq-\frac12\sum_i\left[\frac{r_i^2}{v_i(S)}+\log\bigl(2\pi v_i(S)\bigr)\right].
\]

- **Variance:** \(v_i=[W C_t[S] W^T]_{ii}\), with the actual transform normalization, taper and retained data support. It is window-weighted noise power, not automatically the PSD sampled at a pixel centre.
- **Gaussian window:** shorter time localization spreads the frequency response. Validate correlations near steep spectra/lines and rapid noise changes. Use the full supported covariance as the reference; retain correlations when needed. [Cornish covariance conditions](https://arxiv.org/abs/2511.10632).
- **Consistent construction:** Cornish's positive Gram-factor dynamic-spectrum model supplies \(S(t,f)\to C_t\); project it through our Gaussian transform. Its published WDM formulas need adapting to our window. [Dynamic-spectrum model](https://arxiv.org/abs/2607.13168).
- **Support:** public DC/Nyquist storage repeats coordinates; our independent vector retains each unique edge once. Fourier band projection introduces constraints. Count independent supported coordinates. [Existing covariance checks](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm-bayesian-likelihood-in-wdm).

<a id="evolving-noise-psd-estimation-and-bayes-factors"></a>

### PSD estimation and Bayes factors

- **Running/local Welch:** average nearby periodograms to track evolution. A time-average \(\bar S(f)\) can supply the baseline with a smooth correction \(S(t,f)=\bar S(f)R(t,f)\); the baseline alone loses evolution. Averaging time can exceed a WGD cell.
- **Off-source context:** mask transients when estimating smooth noise; model glitches explicitly. An overly flexible PSD can absorb either class.
- **Two timescales:** update a local stationary PSD per short candidate when appropriate; use genuine \(S(t,f)\) when noise evolves within the candidate segment.
- **Evidence:** use the same data support and noise model/priors across noise, coherent signal, local glitch and signal-plus-glitch hypotheses. Include covariance normalization and declared waveform priors; reconstruction does not validate a VAE latent prior. A frozen estimated PSD gives a conditional Bayes factor; marginalize PSD uncertainty to include that uncertainty.

<a id="evolving-noise-next-validation"></a>

### Next validation

- Freeze existing waveform models and exact training-only PCA4/8/16/32. Establish noise correctness before more training.
- Generate known evolving-noise examples; compare full-covariance Fourier/WGD evidence, then quantify diagonal-WGD error.
- Test estimated local spectra, signal/glitch overlap, posterior coverage and background ranking; include PSD estimation/cache rebuilding in total cost.
- **Paper question:** does compression retain reliable model comparison under changing noise at useful cost? Larger log Bayes factors alone do not establish improvement.
