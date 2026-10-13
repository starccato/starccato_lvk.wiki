# VAE regularisation and posterior sanity

10 October 2026. Review of the [29 September meeting slides](https://github.com/user-attachments/files/32790784/VAE-LnZ.Updates.29.Sept.2026.pdf), saved September/October studies and current code, plus a new matched objective check.

## Where we are

- **VAE compression works in some cases.** Shared Richers bounce training gave VAE4 mismatch **0.0284**, versus **0.0547** for matched PCA4. This is clean-waveform reconstruction, not a detection result.
- **Stronger PCA remains essential.** In the later PSD-weighted BBH check, factored VAE8 fitting factors were **0.992–0.993**, versus **0.9967–0.9970** for PCA16 and **0.999992–0.999993** for PCA32. Prototype shape fitting also favoured PCA on cost.
- **A useful decoder is not yet a useful waveform prior.** Chirp prior calibration greatly improved VAE generation; calibrated PCA32 was still more faithful and numerically more stable. Some VAE off-family evidence integrals remained unresolved.
- **VAE evidence can work:** the small joint-catalogue pilot completed 288/288 estimates after refinements. It did not establish better signal/glitch discrimination; glitch evidence exceeded signal evidence for 4/6 genuine SNR-8 injections.
- **The faithful held-out ranking campaign remains unscored.** The full-window covariance correction has development checks, but common PCA/VAE likelihood validation and broader evidence references are still needed.

## Is regularisation the problem?

- **Current default:** `use_capacity=True`; loss is `MSE + 5 × max(KL − C, 0)`, with the total-latent KL budget rising to **12 nats**. Below the budget, this term gives no KL gradient.
- **Changing only `beta` does nothing in that mode.** A direct loss/gradient check confirms this. For a real β comparison, set `use_capacity=False` and disable the free-bit floor.
- **β=0:** removes the KL penalty, leaving stochastic latent sampling and training dropout. It can improve reconstruction, but does not constrain encodings towards the standard-normal prior.
- **β=1:** penalises KL from the start. Here reconstruction is a *mean per feature*, while KL is *summed over latent coordinates*. Its relative strength therefore needs checking; the literal setting is not automatically a likelihood-calibrated choice. The [original VAE objective](https://arxiv.org/html/1312.6114v11#S2.SS2) uses a declared reconstruction likelihood.
- **Complete reconstruction:** useful as a deterministic AE control. Accurate reconstruction alone supplies neither a calibrated waveform probability distribution nor a validated detector evidence calculation.

### New matched β check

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
- **Later WDM control:** with summed, globally scaled feature error, beta1 improves aggregate median/tail fidelity over beta0 in all six pairs. VAE8 beats PCA8; PCA16/32 remain stronger. This changes the loss scale, architecture and representation, so it does not isolate a WDM benefit. [Direct WDM-VAE results](WDM_VAE_investigation.md).

![Paired reconstruction and KL checks](images/regularisation_20261010/results.png)

- [Per-seed results](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/per_seed.csv), [summary](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/summary.csv), [prior draws](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/prior_shape.csv). Encoder-mean and 16-draw stochastic reconstruction metrics are reported separately.

## Should there be multiple modes?

- **There is no general unimodality guarantee.** The encoder supplies one diagonal Gaussian `q(z | clean waveform)`; event inference targets `p(z, timing, amplitude, polarization | detector data)`.
- **PCA is Gaussian only conditional on fixed nuisance parameters**, with a linear waveform map, Gaussian coefficient prior and Gaussian noise. Unknown timing/polarization can introduce several solutions even for PCA.
- **The slide MAP basins include different waveforms.** Several best-time-shift overlaps are only 0.20–0.65; some basins are nearly duplicates. These optimizer solutions do not establish posterior mode masses. KL tuning cannot be assumed to remove them correctly.
- **Known nuisance issues matter:** amplitude-sign/polarization redundancy, periodic angular boundaries, very narrow arrival-time posterior peaks and finite-window noise covariance. The development study removed the redundant sign branch while preserving the waveform prior; dropping unknown polarization outright would change the model.
- **Check probability mass, not just chain agreement.** Good within-mode R-hat/ESS cannot show that other modes were explored; an evidence estimator cannot recover modes missing from its posterior input.

## PCA posterior → VAE encoder: what does it check?

- **Useful diagnostic:** draw PCA posterior waveforms, standardize them with the VAE training convention, encode them, decode them again and compare the waveform change with direct VAE posterior draws.
- **Not a posterior identity:** PCA and VAE induce different waveform priors; encoding is generally neither invertible nor an exact detector-posterior calculation. Compare detector-projected waveforms, likelihoods and nuisance distributions, rather than expecting coefficient coordinates to match.
- **Already tried as an importance proposal.** The implementation fits an explicit normalized VAE-coordinate Gaussian with 5% defensive prior support, then weights by `likelihood × VAE prior / proposal`. It does not treat the encoder pushforward as a known density.
- **Bounded result:** the PCA-encoder proposal passed **4/8** case/pilot checks; simple prior-pilot Gaussian and Student-t proposals passed **8/8**. Integrating arrival time increased SNR-8 pilot ESS from **3.2 to 331–349**. This was one signal at SNR 4/6/8 plus noise, not a network validation.
- **A separate learned-posterior CVAE also needs work:** both tested versions failed all four reference comparisons. That study kept the PCA waveform prior fixed, so it tested approximate inference rather than VAE waveform superiority.

## Simpler network, tanh, or a linear last layer?

- **The final dense decoder layer is already linear.** Hidden layers use LeakyReLU, LayerNorm and dropout; the normal decoder then applies zero-mean/unit-RMS normalization. The overall waveform map is nonlinear even with a linear final layer.
- **Tanh and smaller networks have been tested.** The September small-data study tried compact tanh AEs and β-VAEs; reducing width did not generally solve the four-coordinate reconstruction problem. These were reconstruction tests, not matched detector-mode tests.
- **Tanh may improve gradient smoothness; it does not enforce an injective decoder or unimodal posterior.** Keep it as a controlled ablation if posterior geometry identifies a specific benefit.
- **A genuinely linear control must remove LayerNorm and output normalization too.** September LinearAE/LinearVAE training underperformed exact PCA at 3,000 updates. A PCA-initialized linear map reconstructed the rank-one control to numerical precision: the poor trained result was an optimization limitation.

## Rotation, orientations and low SNR

- **“Remove rotation” remains ambiguous:** progenitor angular velocity changes source physics; polarization is an observer nuisance; a consistent latent-coordinate rotation is a reparameterization. Fix one at a time for diagnosis and retain the declared prior in the final comparison.
- **Sky copies are not new source morphologies.** Sky changes detector response and delays. Genuine 3D source viewing directions can change waveform structure; axisymmetric plus-only waveforms cannot supply that diversity.
- **Low SNR is worth targeting**, with the same signals/noise at SNR 4/6/8 and separate balanced/weak-partner cases. A better reconstructor cannot recover network information absent near a detector response null.
- **PCA initialization is a candidate, not a demonstrated cure.** The existing encoder-based proposal did not outperform the simpler time-integrated proposal. Retain multiple independent starts so initialization cannot conceal alternative modes.

## Next decisive checks

1. **Posterior control:** exact linear-Gaussian PCA with fixed nuisances; then release arrival time and polarization separately. Compare direct VAE draws and encoded PCA waveform draws at each stage.
2. **Prior and geometry:** use the β ablations to check stochastic reconstruction, unconditional prior draws, decoded MAP basins and repeated mode masses. Select on development data; retain reconstruction failures and difficult slowly rotating waveforms.
3. **Matched low-SNR inference:** VAE5/8 versus exact training-only PCA at matched and stronger ranks, identical data/PSD/amplitude/time/response priors. Report waveform contraction/coverage, residuals, independent evidence agreement, weight/ESS diagnostics and total cost.
4. **Ranking only after those checks:** compare coherent signal, detector-local transients and signal-plus-glitch where appropriate, with separate background calibration and evaluation. Expand if a repeatable practical gain survives the strongest PCA control.

## Evidence and reproduction

- [Earlier studies and figures](lab_notebook.md): nonlinear compression, joint-catalogue evidence, time-marginal proposals and the learned-posterior pilot.
- [Source/result index and independent checks](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/regularisation_20261010/evidence_index.md): local paths, checksums, methods and reproduction. These development studies should not be mistaken for a released evaluation campaign.
- The new objective screen changes experimental files only. Existing model weights, production inference and the manuscript are unchanged.
