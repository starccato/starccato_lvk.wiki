# VAE LnZ Ranking statistic

| Github | [https://github.com/starccato/starccato\_jax](https://github.com/starccato/starccato_jax) |
| :---- | :---- |
| **Paper PDF build**  | [https://starccato.github.io/lnz\_draft/ms.pdf](https://starccato.github.io/lnz_draft/ms.pdf) |
| **Overleaf** | [https://www.overleaf.com/3331231783vdycsqmgvqyf\#79bd0c](https://www.overleaf.com/3331231783vdycsqmgvqyf#79bd0c) |
| **Notes ** | [https://github.com/starccato/starccato_lvk/wiki/lab_notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook) |

 ​​[https://colab.research.google.com/drive/1EvaOD2VjHdi6x1J2QflEj0rsjVztPtpL](https://colab.research.google.com/drive/1EvaOD2VjHdi6x1J2QflEj0rsjVztPtpL)

## 

## 15 September 2026 — coherent signal overlapping a real glitch: PCA pilot

**Result: joint recovery works in these selected cases, but the gain over using only the clean detector is modest.** This is a feasibility result for a possible paper direction, not a demonstrated sensitivity gain or general glitch robustness.

**Question:** can we recover a coherent CCSN signal when a blip overlaps it in one detector? The previous ranking study treated signal and glitch as separate cases. Here the contaminated detector contains `response × signal + glitch + noise`; the other contains `response × signal + noise`.

### Test setup

- **Two real O3b blips:** `H1_403` and `L1_406`, the first available group for each host in the existing frozen confirmation order, without fit-based selection. Two validation waveform rows from the rotating-CCSN catalogue; no retraining or new waveform-family holdout.
- **Six mixed cases:** network SNR 8 and 16 at zero nominal offset, and SNR 16 at +20 ms, for each blip. The offset is relative to the catalogue trigger, not a guarantee of exact peak alignment.
- **Six controls:** signal-only, glitch-only and off-trigger noise for each group. These are **12 cases from two episodes**, not 12 independent events.
- **Frozen PCA8 signal and PCA8 blip models.** Integrate all 16 Gaussian coefficients jointly, retaining the signal–glitch cross terms and posterior correlations. Nested sampling handles four parameters: separate signal/glitch amplitudes and arrival times.
- **Known sky, polarization and glitch host; fixed measured off-source PSD.** Band 300–800 Hz. Signal time prior ±30 ms around the predicted host arrival; glitch time prior ±10 ms. Both log amplitudes have a uniform `[-8, 4]` prior multiplying the existing `1e-21` strain scale. These are pilot assumptions, not the full production model.

Compare joint inference with ignoring the glitch and with using only the clean detector. The clean-detector fit uses the same source prior and predicts the signal in both detectors. All recovery errors use the same PSD-weighted network norm and known injected signal; the real glitch waveform itself is unknown.

### Recovery results

Relative error is `||posterior-mean signal − injected truth|| / ||truth||`; lower is better. Values below come from the initial runs, using 192 posterior waveform draws.

| Glitch host | Network SNR | Offset (ms) | Clean-detector SNR | Joint error | Ignore glitch | Clean only |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | 8 | 0 | 6.99 | 0.192 | 1.362 | 0.250 |
| H1 | 16 | 0 | 13.97 | 0.127 | 0.705 | 0.127 |
| H1 | 16 | 20 | 13.97 | 0.158 | 0.150 | 0.160 |
| L1 | 8 | 0 | 4.94 | 0.339 | 3.005 | 0.352 |
| L1 | 16 | 0 | 9.88 | 0.264 | 1.315 | 0.283 |
| L1 | 16 | 20 | 9.88 | 0.252 | 1.708 | 0.284 |

Joint waveform overlaps are **0.954–0.992**. Joint inference largely removes the severe bias from ignoring the glitch. The offset H1 case is an exception: ignoring the glitch already reconstructs the signal about as well. Gains over the clean detector are small; H1 at SNR 16 and zero offset is effectively tied. Independent repeats support the broad finding, but some small differences are comparable to posterior sampling variation. For example, the H1 SNR-8 joint/clean errors change from `0.192 / 0.250` to `0.187 / 0.214` in the repeat.

![PCA joint recovery compared with ignoring the glitch and using only the clean detector](images/progress_20260915_joint_pca_recovery.png)

![Joint PCA signal and glitch reconstruction for H1_403 with an SNR-16 injection](images/progress_20260915_joint_pca_reconstruction.png)

*Reconstruction example selected as the first host, SNR 16, zero nominal offset. Blue bands are 90% pointwise signal credible bands conditional on the assumed model; they are not a coverage validation. The dotted glitch curve is an inferred component, not known glitch truth.*

### The hypothesis set matters

Give equal prior mass to noise (`N`), signal (`S`), glitch (`G`) and signal plus glitch (`SG`). The illustrative signal-present odds are:

```text
(Z_S + Z_SG) / (Z_N + Z_G)
```

For the six overlapping injections, the exclusive comparison `Z_S / (Z_N + Z_G)` gives log ratios **−251 to −173**. Allowing `SG` gives signal-present log odds **+9.8 to +118.3**. The exclusive comparison omits the process that generated these data. This simplified comparison is **not a rerun of the production BCR**, whose alternative also includes independent CCSN-shaped transients.

Glitch-only and noise-only controls have weak negative signal-present log odds (**−0.48 to −0.75**). They do not favor adding a signal, but this tiny background sample does not calibrate a detection threshold or false-alarm rate.

### Numerical checks, cost and next step

- **48/48 initial fits passed:** 250 live points, remaining-evidence target `dlogZ = 0.1`, plus direct Fourier likelihood audits. Maximum initial likelihood discrepancy: **1.51e-5 nat**.
- **18/18 independent references passed:** 500 live points, repeating every joint fit and all six mixed-case clean-detector fits. Evidence agreement tolerance was `max(0.5 nat, 3 × combined logZ error)`. This checks numerical repeatability; `dlogZ` does not guarantee mode discovery or bound total evidence error.
- **Three independent tests passed:** joint Gaussian integral/conditional covariance, Fourier correlation normalization/time-shift sign, and retained uncertainty for inseparable signal/glitch components.
- **Median initial joint evidence fit: 5.01 s.** Includes the likelihood audit, but excludes imports, data preparation, correlation tables, waveform reconstruction and reference runs. No matched BayesWave timing or end-to-end speedup claim.

**Paper implication:** simultaneous recovery is worth pursuing, but the strongest claim would require useful information from the contaminated detector when the signal is weak in the clean detector. That is the next targeted test. Broader claims also require more independent episodes and waveform families, uncertain polarization/sky, PSD and prior sensitivity checks, and a matched comparator. Joint signal–glitch inference already exists in BayesWave and in the learned-glitch work discussed below; this pilot does not establish novelty by itself.

**Reproducibility:** local `starccato_lvk` files: `studies/joint_pca_glitch_pilot.py`, `studies/joint_pca_glitch_assess.py`, `tests/test_joint_pca_glitch_pilot.py` and `docs/joint_pca_glitch_pilot.md`. Saved inputs/provenance, posterior samples, evidence checks, figures and the full `assessment.md` are under `out_joint_pca_glitch_pilot/`. Production settings and manuscript were not changed.

## 15 September 2026 — conditional VAE posterior pilot (option B)

**Result: very fast posterior draws, but neither trained model is accurate enough yet.** Both fail all four prespecified comparisons against independently repeated PCA-reference runs. This is a failed first accuracy gate, not a demonstrated inference speedup.

**What did we try?** Train a conditional VAE (CVAE) to map noisy H1/L1 data directly to posterior samples. This is a new inference network, distinct from our existing VAE that generates waveforms inside a sampler. Both the simulator and reference use the **same frozen PCA8 waveform prior**: we are testing approximate inference, not whether a VAE represents waveforms better than PCA.

- Known sky, fixed measured off-source PSDs, simulated Gaussian noise; 300–800 Hz analysis band.
- Infer eight waveform coefficients, amplitude, arrival time and polarization. Arrival offset is restricted to ±10 ms; the pilot log-amplitude prior has width 0.5, narrower than the production prior.
- Train on independent simulations; assess pooled coverage on 256 fresh simulations per model and detailed reference agreement on the first four, selected before inspecting results.

| Inference model | Training time | Warm time for 2,048 joint posterior draws | Reference accuracy checks passed |
| :--- | ---: | ---: | ---: |
| Full CVAE: learns all 11 parameters | 49.5 s | 3.8 ms | 0 / 4 |
| Factorized: CVAE learns 3 nuisance parameters, then analytic coefficient draws | 201.9 s | 13.7 ms | 0 / 4 |

Timings start from prepared 344-component data summaries and exclude acquisition, Fourier projection, compilation and training. The runs used different seeds and training budgets, so differences cannot be attributed to factorization alone.

### How does the PCA reference get a posterior?

PCA provides a **linear waveform model**, not a posterior by itself: `h = mean + Bz`, with eight coefficients having prior `z ~ Normal(0, I)`. The likelihood and priors turn this into Bayesian inference.

At fixed amplitude, arrival time and polarization (collectively `lambda`), the whitened detector data satisfy:

```text
y = m0(lambda) + M(lambda) z + noise,       noise ~ Normal(0, I)
```

Here `m0` is the projected mean waveform and `M` contains the projected PCA basis waveforms, including detector response, amplitude and time shift. Because this is linear in `z`, with Gaussian noise and a Gaussian prior, its conditional posterior is available analytically:

```text
K = I + M^T M
m = K^(-1) M^T (y - m0)
z | lambda, y ~ Normal(m, K^(-1))
```

The implementation uses an 8×8 Cholesky solve rather than explicitly inverting `K`. The full procedure is:

1. **Integrate out `z` analytically** to evaluate the likelihood for each proposed `lambda`.
2. **Run nested sampling** on the three remaining parameters to obtain their weighted posterior samples. This pilot fixes noise scales; the production coherent calculation described below samples five remaining parameters.
3. Resample those weights, then **draw `z` from its data-conditioned Gaussian for each nuisance draw**. These are not prior draws or a single best-fit coefficient vector.
4. Generate a waveform from each joint draw to obtain posterior reconstructions and credible bands.

The resulting joint posterior can be multimodal: it mixes different conditional Gaussians over possible arrival times and polarizations. Only the coefficient calculation is exact; the numerical nuisance posterior still needs convergence and repeat checks. The fourth factorized reference initially failed its repeat check at 500 live points. Two new 1,000-live-point runs agreed and confirmed the CVAE failure.

### Why is the VAE doing badly here?

**Observed:** the networks do not reproduce the event-specific timing and polarization distributions. In the factorized SNR-25 example, the 90% arrival-time interval is **4.34 times wider** than the reference. Drawing the coefficients exactly cannot repair incorrect probabilities assigned to arrival times or polarization modes.

![Full conditional VAE versus PCA reference: arrival time and polarization for all four prespecified cases](images/progress_20260915_conditional_posterior.png)

*Full CVAE pilot: blue is the PCA reference, orange the learned posterior, dotted lines the injected values. The overly broad or misplaced probability is visible even where the true value falls inside a wide interval.*

**Why did coverage look reasonable?** Across the 256 test simulations, nominal 90% marginal intervals covered approximately 86–93% of injected values. This pools different events: even returning the prior can achieve nominal coverage when injections come from that prior. It does not show that the network extracted the information in an individual event. We therefore also checked distribution shapes, interval widths, mean shifts and waveform recovery against the reference.

**Possible causes, not established explanations:** the small network and its data representation may struggle with narrow peaks and multiple modes. In the SNR-25 case, the decoder's timing standard deviation approaches its imposed 0.015 minimum in transformed coordinates; that floor limits timing resolution. Revisiting this floor, using more time-resolved features and testing a more expressive conditional distribution are concrete next experiments. None is a demonstrated fix, and the timing floor alone does not explain the polarization failures.

Independent checks of the Gaussian integral, conditional coefficient covariance, noise projection and detector response passed. This supports diagnosing the learned approximation, but does not prove that all VAEs fail. Training on waveform overlap alone would not establish correct posterior uncertainty or mode probabilities either.

**Decision:** resolve this known-sky accuracy failure before adding sky-position conditioning. These runs do not establish real-noise performance, unseen-waveform-family generalization, evidence estimation or a publishable speed advantage.

**Reproducibility:** local `starccato_lvk` files: `studies/conditional_posterior_pilot.py` and `docs/conditional_posterior_pilot.md`. Saved weights, simulations, reference samples and reports are in `out_conditional_posterior_pilot/` and `out_conditional_posterior_factorized_run1/`; the latter's `reference_refinement/summary.json` records the successful reference repeat and persistent neural failure.

## 15 September 2026 — related work: PCA evidence, GW VAEs and blip models

**PCA + lnZ already has a CCSN precedent: SMEE**

[Powell, Szczepanczyk & Heng — *Inferring the core-collapse supernova explosion mechanism with three-dimensional gravitational-wave simulations* (2017)](https://arxiv.org/pdf/1709.00955)

- **PCA waveform models:** linear combinations of principal components from CCSN simulation catalogues (Sec. III B).
- **Evidence via nested sampling:** compute signal/noise Bayes factors and compare explosion mechanisms (Sec. III C). Also test coherent versus incoherent hypotheses and glitch models for transient rejection (Sec. III D).
- **Relevance to us:** PCA-based CCSN evidence and Bayesian glitch rejection are established ideas. This paper is a precedent for PCA + NS; it does not establish our particular Gaussian-coefficient analytic marginalization.

**VAEs have also been used for GW inference**

[Gabbard et al. — *Bayesian parameter estimation using conditional variational autoencoders for gravitational-wave astronomy* (arXiv:1909.06296; first posted 2019)](https://arxiv.org/pdf/1909.06296)

- **Conditional VAE:** noisy binary-black-hole data → approximate posterior samples for physical source parameters. Train once over a chosen prior, then reuse for fast inference.
- **Different role from our VAE:** their decoder produces parameter distributions conditioned on data; ours generates waveform shapes used inside a likelihood.
- **Posterior estimation, not a direct lnZ result:** the paper explicitly sets aside the evidence normalization for parameter estimation (Eq. 1 discussion). Its VAE training objective does not supply our signal/glitch Bayes factors.

**Constructing a blip-glitch model from real data**

[Malz & Veitch — *Joint inference for gravitational wave signals and glitches using a data-informed glitch model* (arXiv:2505.00657v2)](https://arxiv.org/html/2505.00657v2)

- **Training data:** 1,785 O1 Gravity Spy blips; bandpass 20–400 Hz, whiten, cut to 1/8 s and apply a Hann window (Sec. III.1–2).
- **Waveform basis:** SVD compression retaining 97% of the total training power; 12 basis coefficients for their chosen setup.
- **Learned prior:** train a normalising flow on the joint coefficient distribution. Generate a glitch via `Gaussian draw → inverse flow → coefficients → linear combination of SVD basis waveforms` (Sec. III.3; Fig. 2).
- **Inference:** unwhiten with the analysis-data ASD; add amplitude and time-shift parameters. Bilby + Nessai nested sampling jointly fits signal and glitch and computes model evidences (Sec. III.4).
- **Connection to us:** a concrete precedent for learning a glitch prior over a compact linear basis. Their flow prior allows non-Gaussian coefficient distributions; our current Gaussian PCA prior enables the analytic coefficient integral described below. That analytic shortcut does not directly carry over to their flow prior.

**Implication for our paper:** cite all three precedents. Focus the contribution on the tested CCSN/glitch hypotheses, ranking trade-offs, numerical reliability and computational cost—not simply “PCA + evidence”, “VAE for GWs” or a learned glitch model.

## 14 September 2026 — main progress

- **Do we need a VAE? Probably not for this paper.** No established network-ranking advantage over PCA in the 98-group comparison. Maybe we keep it as a secondary comparison.
- **VAE is slower:** median matched-case cost **3.17× PCA**; median analysis times **11.41 vs 3.47 min**. Includes repeats/audits. excludes acquisition, initialization and queues.
- **NUTS + MorphZ unreliable in the affected runs:** multimodal posteriors, chains stuck in different modes. good ``within mode'' convergence does not give correct mode weights. MorphZ cannot fix missing posterior coverage. Sadness.
- **NS is usable:** PCA completed **285 cases / 95 groups**.
- **Use PCA8:** Gaussian coefficients integrated analytically. NS handles remaining parameters. Simpler, cheaper, adequate for current ranking study—not proof of universally better waveform modelling.

**How is PCA lnZ calculated? (15 September)**

- **Partly analytic; we still use nested sampling.** PCA waveform: `h = mean + Bz`, with eight Gaussian coefficients `z ~ Normal(0, I)`.
- **Analytic part:** at fixed amplitude, arrival time, polarization and detector noise scales, the likelihood is Gaussian in `z`. Integrate all eight coefficients exactly using an 8×8 matrix solve and log-determinant. No sampling of `z` needed.
- **Numerical part:** NS integrates the resulting likelihood over the remaining parameters. For coherent H1/L1: **five parameters**—log amplitude, arrival time, polarization, and two log noise scales. For each detector-local transient: **three**—log amplitude, arrival time, and one log noise scale. Sky position is fixed.
- **Why faster:** remove eight waveform dimensions from NS and avoid repeated neural-network decoding. The remaining posterior can still be difficult; keep the numerical checks.
- **Assumption:** linear waveform model + Gaussian coefficient prior. Per-waveform renormalization would break this linearity. The saved evidence terms are relative to the noise evidence, `ln(Z_model / Z_noise)`.

Code: [analytic Gaussian integral](https://github.com/starccato/starccato_lvk/blob/e562e2ac3a15acd31083c45f5773c8c4d5327ea2/studies/evidence_comparison_models.py#L183), [remaining parameters and likelihood](https://github.com/starccato/starccato_lvk/blob/e562e2ac3a15acd31083c45f5773c8c4d5327ea2/studies/evidence_comparison_models.py#L197), [nested-sampling runner](https://github.com/starccato/starccato_lvk/blob/e562e2ac3a15acd31083c45f5773c8c4d5327ea2/studies/evidence_comparison.py#L30).

**Other things figured out / done**

- **Fixed blip training leakage:** split by physical event before denoising/sign augmentation. retrained three VAE candidates. Still no clear blip-VAE advantage.
- **Fixed taper leakage:** 10 ms → 0.4 s taper. substantial improvement in affected backgrounds/injection scores.
- **Better alternative hypothesis:** include independent CCSN-shaped transients, so a CCSN-like glitch need not favour the coherent signal model.
- **Confirmation trade-off:** lnBCR improves signal/blip AUC **0.305 → 0.957** versus recovered SNR, but worsens signal/background AUC **0.948 → 0.869**. Different blip/injection loudness distributions.
- **Keep full waveforms:** early-only / split-tail models gave no consistent improvement. tail representation and timing remain imperfect.
- **Scope:** selected blips, restricted CCSN catalogue, known sky, synthetic detector pairing. No calibrated search false-alarm rate or unseen-family validation yet.

**Plots**

![PCA vs VAE: development ROC](images/progress_20260914_pca_vae_roc.png)

![Multimodality: chains in the same vs different basins](images/image52.png)

![Confirmation: lnBCR vs recovered SNR](images/progress_20260914_confirmation_roc.png)

![PCA posterior reconstructions](images/progress_20260914_reconstruction.png)

*The posterior reconstructions are illustrative, not a coverage test.*


BTW here is some plots from the richers catalog of "signals" that look like glitches:

<img width="1620" height="1440" alt="image" src="https://github.com/user-attachments/assets/b209beae-1eaa-4bf6-9efa-5cbf89398671" />

Comparing all 1,129 waveforms used against the H1 reconstruction:

Training archive row | Normalized overlap
-- | --
800 | 0.9930
642 | 0.9928
1670 | 0.9907



## 7th Sept

The posteriors are NOT normally distributed as I previously thought.   
As the SNR decreases, the posteriors become multimodal. I guess this makes sense.

In 50 injections with SNR \~10, running a simple optimiser with 100 different random seeds/init points, we find \~15-20 different optima. Yikes.

The issue is \-- we kindof need to demonstrate our method ON the low-SNR cases (high SNR is easy and can be done with plenty of methods \-- dont need bayesian inference for high SNR events). 

NUTS \+ HMC suck at multimodal. This leads to bad MorphZ estimates (morphZ is given a bad posterior)  
To me, this means switching to NS.... Non ideal as in the current configuration this takes 30min. 

I think there are some ways we can improve this... In transit atm more next week. 

Some plots:

Running two chains of the sampler using different "optima" as the starting point:

![][image1]

We could run both chains from the same optima, and we will be stuck in one mode:   
![][image2]

## 4th Feb

- Why Capacity VAE? – supposedly because of disentanglement, get intuition  
    
- Real LVK noise – we missclassify signal → glitch 81 times, Why? Real non-stationarity? Get a metric to check.  
- 

## 

## 5th Dec

Anyways, here are the results:

**Flat-PSD (simulated noise)​**  
​![][image3]

Real LVK noise:​  
![][image4]

Some posterior predictions:

Prior:   
​![][image5]

Posterior: ​

​​![][image6]

​

​  
Failed case example: 

Note that the signal injection is **below the PSD**.   
Yet the 'excess power' SNR is still \~50  
![][image7]  
**This might be due to some \_actual\_ nonstationarity**

## 

## 

## 4th Dec

* LnZ vs SNR was failing sometimes for real LVK noise and gaussian stationary noise…   
* Decided to go back to the VAE training…  
* Found that the decoder was garbage, lots of latents were dead.  
* Fixed the decoder (yay nice catch matt\!). But now we need to explore the latent vector size to be used.

We originally observed that ln Z versus SNR occasionally failed to behave correctly when applying the VAE likelihood on both real LVK noise and idealised stationary Gaussian noise.  
 This pointed to the possibility that the learned latent likelihood geometry was not well conditioned, rather than a problem with the samplers themselves.

1\. Decoder diagnosis and fix  
Inspection of the original VAE showed that:

* The decoder was over-parameterised and poorly regularised.  
* Multiple latent dimensions were effectively unused (“dead”) or strongly correlated.  
* The posterior geometry contained narrow correlated degeneracies that are difficult for MCMC and nested sampling to explore robustly.

We addressed this by:

* Adding LayerNorm and dropout to the decoder.  
* Reducing excessive depth.  
* Rebalancing the β-VAE regularisation.

After these architectural fixes, all latent dimensions became active. but this raised a new question: How many latents should we actually keep for inference?  
Using too many dimensions risks reintroducing geometry problems (correlations), while too few might suppress reconstruction fidelity or class separability.

2\. Quantitative exploration of latent dimension  
We performed a systematic scan over latent dimensionality using three independent diagnostic panels.

Figure 1: Disentanglement / geometry diagnostics  
![][image8]

Metrics:

* Total Correlation (TC): multivariate dependence of the latent space (lower \= more factorised).  
* Max off-diagonal correlation: worst covariance coupling between any latent pair.

Findings:

* For small z ≲ 4–6:  
  * TC ≈ 0–1 (near-factorised latent distributions).  
  * Max |corr| ≲ 0.2–0.3 (weak inter-dimension coupling).

* For z ≳ 8–16:  
  * TC increases rapidly (orders of magnitude).  
  * Max correlation reaches ≳0.6–0.8.

Interpretation:

* Latent spaces are well-behaved and sampler-friendly at small dimensionality.  
* Larger latent dimensions do not provide new independent descriptive power — instead they introduce strong correlations and poor geometry.

Figure 2: Cross-model separability

![][image9]  
Metrics:

* Linear discriminant ROC-AUC: how well CCSNe vs Blip populations can be separated in latent space.  
* Gaussian Jensen–Shannon divergence (JSD): global distributional separation under Gaussian approximation.

Findings:

* At z ≈ 2–3: Moderate separability (AUC ≈ 0.7–0.85).  
* At z ≈ 4–5: Strong separability emerges (AUC ≳ 0.9), JSD increases noticeably.  
* At z ≥ 6: Separation becomes essentially perfect (AUC ≈ 0.98–1.0), JSD continues to grow.

Interpretation:

* Low-dimensional latent spaces already contain sufficient information to discriminate populations.  
* Increasing z mainly amplifies redundancy rather than fundamentally improving discrimination.

Figure 3: Reconstruction and KL behaviour  
![][image10]

Metrics:

* Train/validation reconstruction loss.  
* Total KL divergence at the final epoch.

Findings:

* Reconstruction loss decreases rapidly up to z ≈ 4–5 and then saturates.  
  * Beyond this point, gains are marginal.  
* Total KL divergence plateaus near \~4 nats for all z.  
  * This shows that the VAE models a fixed total information content;  
     increasing the number of latents merely spreads that same information across more correlated dimensions.  
* No evidence of new information capacity at large z, only more complex geometry.

3\. Combined conclusions  
Taken together, all diagnostics converge to the same picture:

1. Effective intrinsic dimensionality of the waveform morphology is low, ≈ 4–6 latent dimensions.  
2. Reconstruction fidelity saturates at small z; larger dimensions give negligible improvement.  
3. Discriminative power is already near optimal at z ≈ 4–5.  
4. Latent geometry degrades rapidly at large z due to escalating total correlation and pairwise coupling, harming PE and nested sampling performance — the likely cause of the inconsistent ln Z vs SNR observed originally.

Plan  
**Use VAEs with latent dimension z ≈ 4–6.**

Training with Z=5:

* KL: train/val KL climb smoothly and then sit just under C (\~3.6–3.8). That’s exactly what we want from capacity-style training: the model uses most of the allowed information but doesn’t blow past it.  
* Recon loss: monotonic decrease, train and val are nearly on top of each other the whole way. No obvious overfitting, if anything we could probably stop a bit earlier than 1200–1300 epochs.  
- So the optimisation looks stable and well-behaved  
* 5/5 active dims (KL ≥ 0.1), 80% KL in 4 dims, 90% in all 5\.  
* mean |corr| \= 0.039, max |corr| \= 0.106  
* Total correlation TC \= 0.016

Good cause:

* TC \~ 0 and max corr \~ 0.1 means the latent is almost perfectly factorised.  
* All dims contribute, but none are strongly entangled.

![][image11]![][image12]![][image13]![][image14]![][image15]![][image16]

## Nov 28th

Some things to do:

- ~~Make the encoder and decoder symmetric.  Double check the number of neurons in the first layer of the encoder.~~    
  - ~~Try 3 layers in each.  256 \-\> 128 \-\> 64 for encoder.  Then 64 \-\> 128 \-\> 256 for decoder.  Use LeakyReLU as nonlinear activation in all but the final layer of each neural net.~~   
  - Test 16 and 32 dimensions in the bottleneck for both VAEs.    
- Plot of NS vs NUTS+MorphZ showing they are comparable. Some timings on the speed too?  
- Plot of glitch encoded in SN VAE. Is it an outlier?  Likewise for signal in glitch VAE.    
- Side by side plot of SN vs glitch to show similarity.  
- SNR \[10, 100\] should be a good range for SN.  log BF vs SNR plot.  
- Double check validation loss is going down parallel to training loss.


## Nov 12th 

***– from email thread oct 10 —***  
Right now, in the presence of a real glitch in LVK data  
\> log BF(CCSNe vs (Blip, Noise)) is favouring the CCSNe model (sadness).  
**This is incorrect – our model seems to think the glitch is a signal**

For this real glitch:  
![][image17]

CCSNE log\_evidence: \-12,203.5733  
BLIP log\_evidence: \-13,804.6025  
Noise log\_evidence: \-17,019.2089  
log\_BF(CCSNE vs Noise): 4,815.6356  
log\_BF(BLIP vs Noise): 3,214.6064  
log\_BF(CCSNE vs BLIP): 1,601.0292  
**log\_BF(CCSNE vs (BLIP, Noise)): 1601.7223 \<-- BAD, we want this to be low**  
CCSNE-Matched Filter SNR: 113.104

## 

## 

## Sept 5th

Things finally working with real LVK noise

CCSNE log\_evidence: \-90.6129  
BLIP log\_evidence: \-390.0266  
Noise log\_evidence: \-472.3214  
Log Bayes Factor (CCSNE / (Noise \+ BLIP)): 771.7352

![][image18]  
![][image19]

![][image20]

## July 22

Glitch DB: [https://zenodo.org/records/5649212\#.YrHBzC0lNQL](https://zenodo.org/records/5649212#.YrHBzC0lNQL)

## May

- Mehdi had cool idea about training a ‘noise’ VAE  
  - Source-agnostic gravitational-wave detection with recurrent autoencoders  
  - [https://iopscience.iop.org/article/10.1088/2632-2153/ac5435/ampdf](https://iopscience.iop.org/article/10.1088/2632-2153/ac5435/ampdf)  
  - Potential followup for a low-latency search  
- Question about PSD

|  | Data: glitch | Data: Signal |
| :---- | :---- | :---- |
| Model: Glitch | ![][image21] | ![][image22] |
| Model: CCSNe | ![][image23] | ![][image24] |

## ![][image25]

## 

## April

Nested sampling: 

- More success with from numpyro.contrib.nested\_sampling import NestedSampler 

![][image26]

Length mismatch between the Lopez et al glitches  \+ Richers signals:   
![][image27]

Padding, alginging, truncating to len of 512 :   
![][image28]

Im thinking about padding the CCSNe signal training set to match the length of the glitches.   
Im also tempted to window the CCSNe and Glitches between \[-0.05,0.05\], and apply a tukey window. 

Then I'll retrain both the CCSNe \+ Glitch VAE, making the VAEs easier to compare. 

![][image29]

Glitch modelling:  
`Simulating transient noise bursts in LIGO with generative adversarial networks`  
[`https://arxiv.org/pdf/2203.06494`](https://arxiv.org/pdf/2203.06494)

`Simulating Transient Noise Bursts in LIGO with gengli`  
https://arxiv.org/pdf/2205.09204

|  |  |
| :---- | :---- |
| [https://arxiv.org/html/2311.09159v2](https://arxiv.org/html/2311.09159v2) Assessing and Mitigating the Impact of Glitches on Gravitational-Wave Parameter Estimation: a Model Agnostic Approach (Ghonge et al ‘24, inlc Meg, Neil, Tyson)  | ![][image30] |
| “DeepExtractor”, Dooney ‘25 ([https://arxiv.org/html/2501.18423v1](https://arxiv.org/html/2501.18423v1)) → | ![][image31] |
| [https://par.nsf.gov/servlets/purl/10337270](https://par.nsf.gov/servlets/purl/10337270) **Transient glitch mitigation in Advanced LIGO data (JD et al 2021**  |  |
|  |  |

Some other relevant literature: 

- [https://journals.aps.org/prd/abstract/10.1103/PhysRevD.106.042006](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.106.042006) (Accurate modeling and mitigation of overlapping signals and glitches in gravitational-wave data)  
- Modeling compact binary signals and instrumental glitches in gravitational wave data  
  - [https://arxiv.org/pdf/2101.01200](https://arxiv.org/pdf/2101.01200)  
- [https://dcc.ligo.org/public/0176/T2100202/001/LIGO\_SURF\_Final\_Report.pdf](https://dcc.ligo.org/public/0176/T2100202/001/LIGO_SURF_Final_Report.pdf)  
- [https://pure.port.ac.uk/ws/portalfiles/portal/82578100/Quasiphysical\_model\_for\_removing\_short\_glitches.pdf](https://pure.port.ac.uk/ws/portalfiles/portal/82578100/Quasiphysical_model_for_removing_short_glitches.pdf)  
- [https://journals.aps.org/prd/abstract/10.1103/PhysRevD.107.024030](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.107.024030)  
- [https://indico.cern.ch/event/658267/papers/2868647/files/8356-Machine\_Learning\_for\_transient\_noise\_event\_classification\_in\_LIGO\_and\_Virgo.pdf](https://indico.cern.ch/event/658267/papers/2868647/files/8356-Machine_Learning_for_transient_noise_event_classification_in_LIGO_and_Virgo.pdf)  
- [https://arxiv.org/pdf/1803.11346](https://arxiv.org/pdf/1803.11346)  
- https://academic.oup.com/mnras/article/520/2/2983/7028786?login=true

Typical parameters for blip glitches include:

* Central frequency (`f0`) between 20-1000 Hz  
- Quality factor `Q` around 9  
- Duration of \~10 ms (0.01s) embedded in a 0.1s window

Avi’s JSD computations not matching the ‘24 GAN paper:

| From GAN paper | Avi’s attempt at recreating (full Richers data) |
| :---- | :---- |
| ![][image32] Comparing GAN vs Tarin’s VAE | ![][image33] |

## 

| Gradients |
| :---- |
| ![][image34] |

## Nested sampling; 

- [https://jaxns.readthedocs.io/en/latest/](https://jaxns.readthedocs.io/en/latest/)  
- 

## 

## 18 March

- Characteristic strain (see GWPlotter)   
- Our ML model is covering the bounce well – not the stochastic part   
  - Maybe thats ok  
  -  How do we quantify?   
  - Bin signal in time – compute fraction of signal in model  
  - Majority of SNR/energy is in the bounce   
  - Duration of the bounce independent   
  - Define the duration of the bounce in the different waveforms   
  - [p.maturana.russel@aut.ac.nz](mailto:p.maturana.russel@aut.ac.nz) suggests “Coverage at the bounce?  
  - 2D simulations should be fine at the bounce.  
- EM makes GW search bust?  
  - MA: galactic supernova – not detected at 5 sigma   
  - Come with a method where we can confidently detect a supernova (not a glitch)  
  - Improving measurement of significance   
- Some collapse – no EM (yes neutrino)  
  - Potentially invisible supernova   
  - If in galactic plane –   
- Maybe we can still sell an independent GW-supernovae search / followup search.   
    
- **Galactic supernova not detectable at 5 sigma… Can we improve this?**


  
Discussion items:

- Project goals  
- Our surrogate model isnt 99% accurate – but is that ok for model comparisons?  
- Suggestions on how we can demonstrate the ranking stat![][image35]  
- 

| SIGNAL ![][image36] | GLITCH ![][image37] |
| :---- | :---- |

## 

## 

## 14 March, 2025

**Discussion items:**

- VAE vs PCA  
- Mehdi’s analytical LnZ   
- Patricio’s LnZ test   
- Nelson \+ Marie-Anne interested in chatting 

– GRADIENT PLOTS For diagnostics 

Avi to code up NZ lnZ 

**VAE vs PCA**

**![][image38]**![][image39]

## 

## 

## 7 March, 2025

Patricio: 

- what happens if the we 256 latent vectors? 

Medhi: 

- Bayes Facors distributiuoins for latent vectors? 

Matt: 

- If reconstruction is not great sometimes PE is still gives a better reconstruction   
- Examples of poor coverage  
- Use the mean of the encoded z   
- Vanishing gradients?  

### **Updates:**

Posterior predictive coverage:

| Using validation dataset | Using generated data  (we have true signal, true z)  | Using generated data (we have true signal, true z)  |
| :---- | :---- | :---- |
| ![][image40] | ![][image41] | ![][image42] |

[Coverage](https://github.com/starccato/starccato_jax/blob/fe4bd4130ca46c53c5087927a8cad7d33a01f01b/src/starccato_jax/credible_intervals.py#L80): mean(lower\_qtl \<= true\_signal) & (true\_signal \<= upper\_qtl)       
\[lower\_qtl → 0.05, upper\_qtl → 0.95\]  
     
[PP-plot:](https://github.com/starccato/starccato_sampler/blob/main/src/starccato_sampler/pp_test.py) 

- Compute fraction of posterior samples\<  true value.   
  - → empirical cumulative distribution function (ECDF)-based measure of how well the posterior distribution recovers the true injected parameters.  
- If the inference is well-calibrated, these values should be **uniformly distributed** between 0 and 1\.  
- If the posterior is biased, the credible levels will systematically deviate from uniformity.

A perfectly calibrated posterior should have **credible levels distributed uniformly in \[0,1\]**. To check this, we:

1. **Generate an expected uniform cumulative distribution** (diagonal line in the P-P plot).  
2. **Plot empirical credible levels**: For each dataset, compute how many samples fall below different credible interval thresholds.  
3. **Perform a Kolmogorov-Smirnov (K-S) test**:  
   * This checks whether the empirical distribution deviates significantly from a uniform distribution.  
   * A large p-value suggests the posterior is well-calibrated, while a small p-value indicates systematic bias.

**Fancier ML model**  
…seems unnecessary? [https://github.com/starccato/starccato\_jax/pull/1](https://github.com/starccato/starccato_jax/pull/1)

**Even with low noise, latent vectors not centered at true?**   
**![][image43]**

### **Questions:**

1. **How can we determine latent vector size?** 

Currently, I plot the loss (both reconstruction loss and KL divergence) against different latent sizes → help identify the point where increasing latent dimensions no longer significantly improves performance.

Additionally, we could:

* Compare the “Silhouette score” for different latent dimensions to assess cluster quality  
* Use the adaptive compression method to dynamically adjust latent size during training ?  
* Can we visualize the latent space using t-SNE or UMAP for different latent sizes?

FONDUE paper (2023) [https://openreview.net/pdf?id=x9S5kdaQkkY](https://openreview.net/pdf?id=x9S5kdaQkkY)  
*“FONDUE: an algorithm which quickly finds the number of latent dimensions after which the mean and sampled representations start to diverge (i.e., when passive variables are introduced), providing a principled method for selecting the number of latent dimensions for VAEs and autoencoders.”*

2. **Is my VAE latent space disentangled?** 

A disentangled latent space is one where each dimension corresponds to a single semantic factor of variation and different dimensions represent non-overlapping concepts. VAEs can be trained and designed specifically to produce latent spaces with disentangled representations.  
[https://arxiv.org/pdf/1804.03599](https://arxiv.org/pdf/1804.03599), https://github.com/YannDubs/disentangling-vae

Plot correlation: [https://openaccess.thecvf.com/content\_CVPR\_2019/papers/Zheng\_Disentangling\_Latent\_Space\_for\_VAE\_by\_Label\_RelevantIrrelevant\_Dimensions\_CVPR\_2019\_paper.pdf](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zheng_Disentangling_Latent_Space_for_VAE_by_Label_RelevantIrrelevant_Dimensions_CVPR_2019_paper.pdf)

Many metrics: [https://arxiv.org/pdf/2012.09276](https://arxiv.org/pdf/2012.09276)  
![][image44]  
![][image45]![][image46]

3. **How do we check the VAE model accuracy?**  
* Visual check \+ JSD like used in GAN paper  
* [Fréchet Inception Distance (FID)](https://en.wikipedia.org/wiki/Fr%C3%A9chet_inception_distance) between generated and real waveforms?  
* Overlap between generated and real waveforms?   
* This paper talks about “MMD” and “RJSD” as better metrics to compare?   
  * [https://arxiv.org/pdf/2305.16446](https://arxiv.org/pdf/2305.16446)

4. **Posterior/Evidence Estimation Accuracy**

To demonstrate the accuracy of the MCMC-based posterior estimation:

* Plot posterior predictive checks: overlay reconstructed signals on the original data  
* Calculate the coverage probability of the 95% credible intervals for a set of test signals  
* Show trace plots and autocorrelation plots to demonstrate MCMC convergence


And for evidence: 

* For some simulations, show that SS evidence, NS evidence, Etc match up

Max’s paper (BCR)  
[https://arxiv.org/pdf/1803.09783](https://arxiv.org/pdf/1803.09783)

—-   
Train glitch model:

* https://arxiv.org/pdf/1803.11346

### **Other:**

- Mehdi had an idea about model averaging.. 

## 

## 

## 21 Feb, 2025

![][image47]![][image48]  
![][image49]

1. **Evidence Calculations**  
   * Stepping stone \+ Gaussian approx: fast  
     1. Can we do smth like:   
     2. Z \= L(d|MAP) prior(MAP)/  p(MAP|data)  
     3. [https://github.com/starccato/starccato\_sampler/blob/main/src/starccato\_sampler/evidence/gaussian\_approximation\_evidence.py](https://github.com/starccato/starccato_sampler/blob/main/src/starccato_sampler/evidence/gaussian_approximation_evidence.py)  
        1. Patricio – Avg posterior sample  
           1. Za \= avg(   
           2. Harmonic mean \+ normalizing flow: slow  
           3. TODO [p.maturana.russel@aut.ac.nz](mailto:p.maturana.russel@aut.ac.nz)  
2. **LVK Response Function \+ Bilby**  
   * Analysis now takes \~5 minutes  
   * Speed optimizations?  
3. **Next Steps & Action Items**  
- Coverage for reconstrutions \+ posterior predictive   
- VAE-BF better than SNR   
- Timing wise similar   
- Evid(signal) vs \[Evid(glitch) or Evid\[noise\]\]  
- VAE – Sine-gaussian glitch model   
- **Why is it running so slow in bilby?**  
- Can we do this *without* the response function, a 1-detector case…

4\. VAE std \== 1 for z

Section1 : 

How do we demonstrate that the fit is good enough? 

- JSD comparison with validation  
- Continuity aspect – how can we quantify? 

Compute coverage at different SNRs and L2 error 

**QS – are BF/LnZ incorrect if coverage is incorrect?** 

MATT:   
Fittingn the VAE – estimating mean and var of latent distributions 

- Often STD \== 1 …. Why dont all posterior distributions of Z have STD \=1? 

Patricio:

- Expensive model → 80% for VAE-surrogate   
- VAE-surrogate → simulate model

Inputs: Physics Parameters → Expensive model → Outputs: real signals \[TRAINING\]  
Inputs: LATENT VECTOR Parameters → VAE-Surrgoate → Outputs: surrogate Signals 

Latent vector \!= Physics parameters 

Matt asks:  
	– what happens when we feed in noise to datastream? 

- **Use VAE akin to a classifier**  
- 

## ![][image50]

https://medium.com/geekculture/variational-autoencoder-vae-9b8ce5475f68

## 

## 7th Feb, 2025

Discussion points:

- [https://starccato.github.io/starccato\_jax/](https://starccato.github.io/starccato_jax/)  
- How do we want to pitch this work? 

![][image51]  
![][image52]

## 

What plots do we want? 

- JSD of GAN vs Truth and VAE vs Truth \- Done  
- Signal reconstruction using PPD  
- Loss vs number of latent dimensions  
- PE for 8 (??) latent dimensions   
- Histograms of evidences (https://arxiv.org/abs/1803.09783)

Evidence calculation?  
![][image53]

## Oct 25, 2024

**Discussion points**

* Matched filter SNRs:   
  * [https://github.com/nz-gravity/burst\_search\_pipeline/blob/main/docs/examples/supernova.png](https://github.com/nz-gravity/burst_search_pipeline/blob/main/docs/examples/supernova.png)  
* Contacted Mly – amin given some scripts   
  *   
* Search papers are quite involved …   
  * we’ll need to do *alot* for it to be published i think?   
* [\- Powell et al '24, Determining the core-collapse supernova explosion mechanism with current and future gravitational-wave observatories](https://arxiv.org/pdf/2311.18221)  
* [\- Faisal et al '24, Search for core collapse supernovae signals in LIGO’s third observation run using a network of gravitational wave detectors integrated with a multiclass convolutional neural network](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.110.064055)  
* [\- Mishra et al '24, Gravitational Waves Detected by a Burst Search in LIGO/Virgo’s Third Observing Run](https://arxiv.org/html/2410.15191v1)  
* \- [Sasaoka et al '23 Visualizing convolutional neural network for classifying gravitational waves from core-collapse supernovae,](https://arxiv.org/pdf/2310.09551)  
* [\- Iess et al '23, LSTM and CNN application for core-collapse supernova search in gravitational wave real data](https://arxiv.org/pdf/2301.09387)  
* [\- Boudart '22, A convolutional neural network to distinguish glitches from minute-long gravitational wave transients](https://arxiv.org/pdf/2210.04588)  
* [\- Iess et al '20, Core-Collapse supernova gravitational-wave search and deep learning classification](https://iopscience.iop.org/article/10.1088/2632-2153/ab7d31/pdf)


    
- How do we proceed?   
  - Search pipeline:  
    - Simulate data, Find triggers, COmpute matched-filter SNR, rank?  
  - Tarinn to give avi VAE code – not working   
    

[Training Generative Adversarial Networks with Limited Data](https://arxiv.org/pdf/2006.06676)

## 

## 

## Oct 11, 2024

**Discussion points**

* Pipeline:  
  * Use CNN on both channels to find ‘triggers’  
  * On co-incident triggers, model comparison statistic using starcatto VS sine-gaussian?  
  * Rank triggers?   
      
* NSF Challenge:  
  * Has other ‘things’ in the datastream.. Not just bursts  
  * Maybe not ideal place to test our pipeline :(   
      
* CNN work – is it better then MLy?  
  * ​​https://arxiv.org/html/2009.14611v4

**Action items**

- [ ] Tarin and Matt to discuss about VAE for generating CCSN signals  
- [ ] Avi – to compute SNR using 100 randomly sampled Starcatto signal, compare against sine gaussian   
- [ ] Patricio \+ Mehdi – talk about CNN code – available in python?

[image1]: images/image1.png
[image2]: images/image2.png
[image3]: images/image3.png
[image4]: images/image4.png
[image5]: images/image5.png
[image6]: images/image6.png
[image7]: images/image7.png
[image8]: images/image8.png
[image9]: images/image9.png
[image10]: images/image10.png
[image11]: images/image11.png
[image12]: images/image12.png
[image13]: images/image13.png
[image14]: images/image14.png
[image15]: images/image15.png
[image16]: images/image16.png
[image17]: images/image17.png
[image18]: images/image18.png
[image19]: images/image19.png
[image20]: images/image20.png
[image21]: images/image21.png
[image22]: images/image22.png
[image23]: images/image23.png
[image24]: images/image24.png
[image25]: images/image25.png
[image26]: images/image26.png
[image27]: images/image27.png
[image28]: images/image28.png
[image29]: images/image29.png
[image30]: images/image30.png
[image31]: images/image31.png
[image32]: images/image32.png
[image33]: images/image33.png
[image34]: images/image34.png
[image35]: images/image35.png
[image36]: images/image36.png
[image37]: images/image37.png
[image38]: images/image38.png
[image39]: images/image39.png
[image40]: images/image40.png
[image41]: images/image41.png
[image42]: images/image42.png
[image43]: images/image43.png
[image44]: images/image44.png
[image45]: images/image45.png
[image46]: images/image46.png
[image47]: images/image47.png
[image48]: images/image48.png
[image49]: images/image49.png
[image50]: images/image50.png
[image51]: images/image51.png
[image52]: images/image52.png
[image53]: images/image53.png
