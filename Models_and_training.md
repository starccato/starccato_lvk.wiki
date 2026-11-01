# Models and training

[Home](https://github.com/starccato/starccato_lvk/wiki/Home) · [Lab notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook)

VAE objectives, posterior sanity and matched time/Meyer/Gaussian training controls.

Each section retains the original dated study and its figures, results, limitations and reproduction links.

**For a short explanation:** [VAE regularisation and posteriors — answers for the meeting](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors), updated 2 November 2026, with two figures from the saved experiments. [Home](https://github.com/starccato/starccato_lvk/wiki/Home) remains authoritative for current campaign status.

- [VAE regularisation and posterior sanity](#vae-regularisation)
- [Direct WDM-VAE — 10 October 2026](#direct-wdm-vae)
- [Training directly on Gaussian-window coefficients](#direct-gaussian-training)

---

<a id="vae-regularisation"></a>

## VAE regularisation and posterior sanity

Historical snapshot, 10 October 2026. Review of the [29 September meeting slides](https://github.com/user-attachments/files/32790784/VAE-LnZ.Updates.29.Sept.2026.pdf), saved September/October studies and code at that date, plus a matched objective check. The campaign status below is historical; use [Home](https://github.com/starccato/starccato_lvk/wiki/Home) for current status.

<a id="vae-regularisation-where-we-are"></a>

### Where we are

- **VAE compression works in some cases.** Shared Richers bounce training gave VAE4 mismatch **0.0284**, versus **0.0547** for matched PCA4. This is clean-waveform reconstruction, not a detection result.
- **Stronger PCA remains essential.** In the later PSD-weighted BBH check, factored VAE8 fitting factors were **0.992–0.993**, versus **0.9967–0.9970** for PCA16 and **0.999992–0.999993** for PCA32. Prototype shape fitting also favoured PCA on cost.
- **A useful decoder is not yet a useful waveform prior.** Chirp prior calibration greatly improved VAE generation; calibrated PCA32 was still more faithful and numerically more stable. Some VAE off-family evidence integrals remained unresolved.
- **VAE evidence can work:** the small joint-catalogue pilot completed 288/288 estimates after refinements. It did not establish better signal/glitch discrimination; glitch evidence exceeded signal evidence for 4/6 genuine SNR-8 injections.
- **The faithful held-out ranking campaign remains unscored.** The full-window covariance correction has development checks, but common PCA/VAE likelihood validation and broader evidence references are still needed.

<a id="vae-regularisation-is-regularisation-the-problem"></a>

### Is regularisation the problem?

- **Current default:** `use_capacity=True`; loss is `MSE + 5 × max(KL − C, 0)`, with the total-latent KL budget rising to **12 nats**. Below the budget, this term gives no KL gradient.
- **Changing only `beta` does nothing in that mode.** A direct loss/gradient check confirms this. For a real β comparison, set `use_capacity=False` and disable the free-bit floor.
- **β=0:** removes the KL penalty, leaving stochastic latent sampling and training dropout. It can improve reconstruction, but does not constrain encodings towards the standard-normal prior.
- **β=1:** penalises KL from the start. Here reconstruction is a *mean per feature*, while KL is *summed over latent coordinates*. Its relative strength therefore needs checking; the literal setting is not automatically a likelihood-calibrated choice. The [original VAE objective](https://arxiv.org/html/1312.6114v11#S2.SS2) uses a declared reconstruction likelihood.
- **Complete reconstruction:** useful as a deterministic AE control. Accurate reconstruction alone supplies neither a calibrated waveform probability distribution nor a validated detector evidence calculation.

<a id="vae-regularisation-new-matched-β-check"></a>

#### New matched β check

- **Completed:** 48 neural fits; four families, dimensions 4/8, two paired training seeds and 3,000 updates. Same saved splits, architecture, batches, random draws, optimizer and validation-MSE checkpoint rule. Exact PCA uses training rows only, including stronger ranks 12/16.
- **Held-out median time-domain MSE**, then median across two seeds; lower is better:

| Family | Dimension | PCA | Capacity VAE | β=0 VAE | β=1 VAE |
|---|---:|---:|---:|---:|---:|
| Shift | 4 | 0.0554 | 0.0102 | 0.0111 | 0.6001 |
| Chirp | 4 | 0.7513 | 0.0588 | 0.0517 | 1.9630 |
| Chirp | 8 | 0.4132 | 0.0199 | 0.0117 | 1.9421 |
| Richers SFHo/A300 | 4 | 0.1415 | 0.1082 | 0.1107 | 0.5391 |
| Richers SFHo/A300 | 8 | 0.0946 | 0.1133 | 0.1120 | 0.5402 |

- **Literal β=1 loses useful encoding information here.** Richers train KL falls to roughly `3–4 × 10⁻⁵` nats; encoder means barely vary and stochastic reconstruction is also poor. This is evidence of information loss under this loss scale/budget, not proof that every β=1 VAE fails.
- **β=0 is not a general improvement.** It helps chirps but barely changes this Richers slice, while train KL rises to roughly **42–64 nats**. PCA16 reaches **0.0608** MSE on the same slice.
- **Prior generation is still a problem:** for the d=4 chirp, both capacity and β=0 produce over **99%** of Gaussian-prior draws farther than mismatch 0.01 from the exact family. Shape proximity alone also does not check population coverage or density.
- **Limits:** one split per family; only seven Richers test waveforms; two seeds are not population uncertainty. These are reconstruction/prior-shape checks, not event posterior, multimode or evidence tests.
- **Later WDM control:** with summed, globally scaled feature error, beta1 improves aggregate median/tail fidelity over beta0 in all six pairs. VAE8 beats PCA8; PCA16/32 remain stronger. This changes the loss scale, architecture and representation, so it does not isolate a WDM benefit. [Direct WDM-VAE results](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-wdm-vae).

![Paired reconstruction and KL checks](images/regularisation_20261010/results.png)

- [Per-seed results](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/per_seed.csv), [summary](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/summary.csv), [prior draws](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/prior_shape.csv). Encoder-mean and 16-draw stochastic reconstruction metrics are reported separately.

<a id="vae-regularisation-should-there-be-multiple-modes"></a>

### Should there be multiple modes?

- **There is no general unimodality guarantee.** The encoder supplies one diagonal Gaussian `q(z | clean waveform)`; event inference targets `p(z, timing, amplitude, polarization | detector data)`.
- **PCA is Gaussian only conditional on fixed nuisance parameters**, with a linear waveform map, Gaussian coefficient prior and Gaussian noise. Unknown timing/polarization can introduce several solutions even for PCA.
- **The slide MAP basins include different waveforms.** Several best-time-shift overlaps are only 0.20–0.65; some basins are nearly duplicates. These optimizer solutions do not establish posterior mode masses. KL tuning cannot be assumed to remove them correctly.
- **Known nuisance issues matter:** amplitude-sign/polarization redundancy, periodic angular boundaries, very narrow arrival-time posterior peaks and finite-window noise covariance. The development study removed the redundant sign branch while preserving the waveform prior; dropping unknown polarization outright would change the model.
- **Check probability mass, not just chain agreement.** Good within-mode R-hat/ESS cannot show that other modes were explored; an evidence estimator cannot recover modes missing from its posterior input.

<a id="vae-regularisation-pca-posterior--vae-encoder-what-does-it-check"></a>

### PCA posterior → VAE encoder: what does it check?

- **Useful diagnostic:** draw PCA posterior waveforms, standardize them with the VAE training convention, encode them, decode them again and compare the waveform change with direct VAE posterior draws.
- **Not a posterior identity:** PCA and VAE induce different waveform priors; encoding is generally neither invertible nor an exact detector-posterior calculation. Compare detector-projected waveforms, likelihoods and nuisance distributions, rather than expecting coefficient coordinates to match.
- **Already tried as an importance proposal.** The implementation fits an explicit normalized VAE-coordinate Gaussian with 5% defensive prior support, then weights by `likelihood × VAE prior / proposal`. It does not treat the encoder pushforward as a known density.
- **Bounded result:** the PCA-encoder proposal passed **4/8** case/pilot checks; simple prior-pilot Gaussian and Student-t proposals passed **8/8**. Integrating arrival time increased SNR-8 pilot ESS from **3.2 to 331–349**. This was one signal at SNR 4/6/8 plus noise, not a network validation.
- **A separate learned-posterior CVAE also needs work:** both tested versions failed all four reference comparisons. That study kept the PCA waveform prior fixed, so it tested approximate inference rather than VAE waveform superiority.

<a id="vae-regularisation-simpler-network-tanh-or-a-linear-last-layer"></a>

### Simpler network, tanh, or a linear last layer?

- **The final dense decoder layer is already linear.** Hidden layers use LeakyReLU, LayerNorm and dropout; the normal decoder then applies zero-mean/unit-RMS normalization. The overall waveform map is nonlinear even with a linear final layer.
- **Tanh and smaller networks have been tested.** The September small-data study tried compact tanh AEs and β-VAEs; reducing width did not generally solve the four-coordinate reconstruction problem. These were reconstruction tests, not matched detector-mode tests.
- **Tanh may improve gradient smoothness; it does not enforce an injective decoder or unimodal posterior.** Keep it as a controlled ablation if posterior geometry identifies a specific benefit.
- **A genuinely linear control must remove LayerNorm and output normalization too.** September LinearAE/LinearVAE training underperformed exact PCA at 3,000 updates. A PCA-initialized linear map reconstructed the rank-one control to numerical precision: the poor trained result was an optimization limitation.

<a id="vae-regularisation-rotation-orientations-and-low-snr"></a>

### Rotation, orientations and low SNR

- **“Remove rotation” remains ambiguous:** progenitor angular velocity changes source physics; polarization is an observer nuisance; a consistent latent-coordinate rotation is a reparameterization. Fix one at a time for diagnosis and retain the declared prior in the final comparison.
- **Sky copies are not new source morphologies.** Sky changes detector response and delays. Genuine 3D source viewing directions can change waveform structure; axisymmetric plus-only waveforms cannot supply that diversity.
- **Low SNR is worth targeting**, with the same signals/noise at SNR 4/6/8 and separate balanced/weak-partner cases. A better reconstructor cannot recover network information absent near a detector response null.
- **PCA initialization is a candidate, not a demonstrated cure.** The existing encoder-based proposal did not outperform the simpler time-integrated proposal. Retain multiple independent starts so initialization cannot conceal alternative modes.

<a id="vae-regularisation-next-decisive-checks"></a>

### Next decisive checks

1. **Posterior control:** exact linear-Gaussian PCA with fixed nuisances; then release arrival time and polarization separately. Compare direct VAE draws and encoded PCA waveform draws at each stage.
2. **Prior and geometry:** use the β ablations to check stochastic reconstruction, unconditional prior draws, decoded MAP basins and repeated mode masses. Select on development data; retain reconstruction failures and difficult slowly rotating waveforms.
3. **Matched low-SNR inference:** VAE5/8 versus exact training-only PCA at matched and stronger ranks, identical data/PSD/amplitude/time/response priors. Report waveform contraction/coverage, residuals, independent evidence agreement, weight/ESS diagnostics and total cost.
4. **Ranking only after those checks:** compare coherent signal, detector-local transients and signal-plus-glitch where appropriate, with separate background calibration and evaluation. Expand if a repeatable practical gain survives the strongest PCA control.

<a id="vae-regularisation-evidence-and-reproduction"></a>

### Evidence and reproduction

- [Earlier studies and figures](https://github.com/starccato/starccato_lvk/wiki/lab_notebook): nonlinear compression, joint-catalogue evidence, time-marginal proposals and the learned-posterior pilot.
- [Source/result index and independent checks](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/evidence_index.md): local paths, checksums, methods and reproduction. These development studies should not be mistaken for a released evaluation campaign.
- The new objective screen changes experimental files only. Existing model weights, production inference and the manuscript are unchanged.

---

<a id="direct-wdm-vae"></a>

## Direct WDM-VAE — 10 October 2026

- **Status:** all 12 direct WDM-VAE fits and exact PCA controls completed; independent replay passes.
- **Missing comparison:** the previous WDM page evaluated existing time-trained VAEs. This experiment trains directly on signed WDM coefficients.
- **Data:** 1,065 training, 177 checkpoint-validation and 194 development-heldout waveforms; sealed final data reserved.
- The 194 sources have historical development exposure; this is not blind confirmation. Heldout VAE reconstructions use encoder means, while static-bank storage includes the training-template coordinates.
- **Model:** small tanh VAE, latent dimension 4/8, linear final layer; three seeds per dimension.
- **Regularisation:** paired fixed beta0/beta1, stochastic training; explicit summed reconstruction loss and total latent KL. No capacity schedule silently overriding beta.
- **Representation:** normalized WDM coefficients weighted by one reference PSD, 300–800 Hz; training-only 576-coordinate support, with mask-only error reported separately.
- **Controls:** exact training-only same-support PCA4/8/16/32 and stronger full weighted PCA4/8/16/32.
- **Checkpoints:** selected using the separate 177-waveform validation set, before scoring the 194 development-heldout waveforms.
- **Training:** 8,000 updates per fit, 44 seconds overall; checkpoints were frozen before reading heldout waveforms. This is a fixed-budget screen, not proof of convergence.

<a id="direct-wdm-vae-heldout-reconstruction"></a>

### Heldout reconstruction

![Reconstruction error and complete bank storage](images/wdm_vae_20261010/comparison.png)

- Mismatch is one minus the absolute, PSD-weighted overlap, with amplitude/sign optimized; lower is better. Amplitude-sensitive residuals are retained in the tables.

| Model | Median mismatch | 90th percentile | Stored bank payload |
|---|---:|---:|---:|
| WDM VAE4, beta1 | 0.0313–0.0335 | 0.2166–0.2571 | 183,448 B |
| WDM VAE8, beta1 | 0.0217–0.0220 | 0.1429–0.1578 | 201,000 B |
| Full weighted PCA4 | 0.0696 | 0.2882 | 25,180 B |
| Full weighted PCA8 | 0.0364 | 0.1908 | 48,732 B |
| Full weighted PCA16 | 0.0115 | 0.0894 | 95,836 B |
| Full weighted PCA32 | 0.000540 | 0.00700 | 190,044 B |

- VAE ranges span three training seeds; they are not confidence intervals. Same-support PCA agrees with full weighted PCA within float32 rounding.
- **Matched dimension:** WDM VAE4/8 improves median fidelity over PCA4/8; beta1 VAE8 also has smaller 90th-percentile mismatch than PCA8.
- **Total cost:** PCA16 is more faithful and smaller than both VAE models. PCA32 has much smaller error than either VAE and is smaller than VAE8. No advantage over stronger PCA at matched storage is established.
- **Regularisation:** beta1 improves aggregate median and 90th-percentile fidelity over beta0 in every dimension/seed pair. Beta0 VAE8 median is 0.0226–0.0259, with 90th percentile 0.1856–0.2025. [All paired results](images/wdm_vae_20261010/beta_effect.png).
- This summed, globally scaled reconstruction loss differs from the earlier mean-MSE beta1 screen. It does not isolate a benefit caused by changing to WDM.
- **Mask floor:** numerical zero; the result is not limited by dropped active coefficients.
- Payload includes decoder, stored latents, feature mean/scale/mask and a 4,100 B reference gain for the WDM model. PCA uses a compact source basis; its downstream analysis gain is common metadata. Encoder bytes and archive overhead are recorded separately.
- Small mean errors do not remove the remaining VAE tails. Reconstruction/latent statistics do not validate a Gaussian latent prior, posteriors or search performance.
- Detector inference needs the retained covariance: these 576 band-limited WDM features have only 502 independent noise dimensions. [Bayesian WDM follow-up](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm).
- **Independent audit:** all 90 hashes, 12 checkpoint selections and six paired initializations/random streams pass. Independent NumPy replay of all 31,592 case metrics differs by less than 1.1 × 10⁻⁶. [Audit](images/wdm_vae_20261010/independent_audit.json).

<a id="direct-wdm-vae-inspect-and-next-step"></a>

### Inspect and next step

- **Next gate:** validate matched finite-bank scores and delay handling against Fourier references, then compare sensitivity at a shared background threshold. Retain PCA8/16/32; a search benefit needs to survive the stronger controls.
- **Training check:** beta1 VAE8 checkpoints occur at updates 7,700/7,800/7,700 out of 8,000. The [learning curves](images/wdm_vae_20261010/training_diagnostics.png) do not establish convergence.
- [All model/role results](images/wdm_vae_20261010/fidelity_summary.csv), [latent/checkpoint diagnostics](images/wdm_vae_20261010/model_diagnostics.csv), [protocol](images/wdm_vae_20261010/PROTOCOL.md), [reproduction and provenance](images/wdm_vae_20261010/run_README.md), [checksums](images/wdm_vae_20261010/SHA256.json).
- Local protocol/code: `starccato_lvk/studies/wdm_vae_20261010/`; results: `starccato_lvk/out_wdm_vae_20261010/`.
- Related: [WDM preflight](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression#wdm-template-bank), [regularisation investigation](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation).
- Follow-up: [time/WDM comparison and Bayesian signal–glitch modelling](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm).

---

<a id="direct-gaussian-training"></a>

## Training directly on Gaussian-window coefficients

13 October 2026 — completed and independently audited; local wiki update.

- [What the signals and blips look like in WGD](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#signal-glitch-views): full coefficients and reference-weighted views.
- [Changing detector noise](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#evolving-noise): keep the unwhitened models; update the likelihood's noise covariance without retraining.

- **Completed:** 60 time/Meyer/Gaussian/local/compact VAEs; dimensions 4/8, beta=0/1, three seeds. Exact training-only PCA4/8/16/32 under hybrid, physical-energy and pure-band losses.
- **Data:** 1,065 training, 177 checkpoint-validation and 194 development CCSN waveforms. All fits froze before assessment; final waveforms/strain remain sealed. Development sources have historical exposure.
- **Matched:** signed coefficients, physical support, loss scale and 8,000 updates. Hybrid loss combines 300–800 Hz PSD weighting with complete-waveform error. [Architecture and frozen protocol](images/wgd_training_20261013/source/PROTOCOL.md).

- **Dense:** similar PSD overlap across domains; better than hybrid PCA8, while PCA16/32 are more accurate. Gaussian/Meyer have lower complete-waveform error than time here.
- **Local:** less faithful and slower; even PCA4 has lower mismatch. Two local runs selected the final update; convergence remains uncertain. [Learning curves](images/wgd_training_20261013/learning.png).
- **Beta:** beta=1 lowers median hybrid residual in 21/30 pairs, with seed/metric exceptions. [All VAE groups](images/wgd_training_20261013/all_vae_groups.md).

| Model | Median PSD mismatch | Bank kB | Cached ms / 65,536 |
| --- | --- | --- | --- |
| Time VAE8 | 0.02527 | 171.8 | 10 |
| Meyer VAE8 | 0.02675 | 171.8 | 9.93 |
| Gaussian VAE8 | 0.02646 | 171.8 | 9.38 |
| Local Gaussian VAE8 | 0.13353 | 74.3 | 1,535 |
| Compact time VAE8 | 0.02722 | 171.8 | 9.27 |
| PCA4 | 0.06938 | 45.1 | 0.237 |
| PCA8 | 0.03649 | 68.6 | 0.345 |
| PCA16 | 0.01197 | 115.7 | 1.16 |
| PCA32 | 0.00123 | 209.9 | 1.91 |

- **Table:** VAE beta=1 / latent8, median across seed medians; hybrid PCA. Mismatch=1−absolute PSD-weighted overlap. [Seed ranges/full residuals](images/wgd_training_20261013/tables.md), [all PCA controls/tails](images/wgd_training_20261013/pca_controls.md).
- **Storage:** saved decoder/basis + 1,065 float32 coordinates + metadata. Raw float32 waveform payload: 1.73 MB. Dense outputs fold into 405 coordinates. [Encoder/training/cache counts](images/wgd_training_20261013/deployments.json).
- **Caches excluded from table:** dense quadratic 16.6 kB; PCA16 quadratic 1.09 kB; local projection 3.32 MB + quadratic 0.66 MB. Hollow points add the projection. Local reference timings span 1.39–3.17 s across seeds.
- **Timing:** CPU/JAX, three warm repeats, fixed arrival/PSD/amplitude. Dense/PCA cache hidden quadratics; local caches source quadratics. [Setup, compile, direct paths and all four PSD/delay controls](images/wgd_training_20261013/costs.csv).

![Development reconstruction, all seeds and beta values](images/wgd_training_20261013/reconstruction.png)

![Storage and conditional scoring versus fidelity](images/wgd_training_20261013/cost_fidelity.png)

- **Inverse control:** Gaussian synthesis removes 3.32 MB projection storage but is 2.4–3.7× slower (separate 4,096-draw test). Retained as a memory/speed tradeoff.
- **Audit passed:** checkpoints, PCA optima, metrics, bytes and scores replay; maximum deployment score change 1.15×10⁻⁵ nat. [Audit](images/wgd_training_20261013/audit.json), [source/commands](images/wgd_training_20261013/source/README.md), [checksums](images/wgd_training_20261013/SHA256SUMS).
- **Paper:** audited development compression benchmark; stronger PCA stays the reference. Search gains need valid priors/noise and matched-background signal/glitch tests. [Inference gates](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-inference).
