# VAE LnZ Ranking statistic

| Github | [https://github.com/starccato/starccato\_jax](https://github.com/starccato/starccato_jax) |
| :---- | :---- |
| **Paper PDF build**  | [https://starccato.github.io/lnz\_draft/ms.pdf](https://starccato.github.io/lnz_draft/ms.pdf) |
| **Overleaf** | [https://www.overleaf.com/3331231783vdycsqmgvqyf\#79bd0c](https://www.overleaf.com/3331231783vdycsqmgvqyf#79bd0c) |
| **Google doc** | [https://docs.google.com/document/d/1ysCuhDSV25rfuHzp1RGTlIvI6Hq3jkS4TWU6k2mqsVg/edit?usp=sharing](https://docs.google.com/document/d/1ysCuhDSV25rfuHzp1RGTlIvI6Hq3jkS4TWU6k2mqsVg/edit?usp=sharing) |

 ​​[https://colab.research.google.com/drive/1EvaOD2VjHdi6x1J2QflEj0rsjVztPtpL](https://colab.research.google.com/drive/1EvaOD2VjHdi6x1J2QflEj0rsjVztPtpL)

## 

## 14 September 2026 — progress and where this leaves the VAE

**We probably do not need a VAE for the current evidence-ranking paper. Use PCA8 as the working baseline, with nested sampling for the remaining numerical integrals.** The VAE is still an interesting compact waveform representation, but we have not demonstrated a network-ranking benefit that justifies its extra cost. The useful result is becoming clearer: the choice of coherent and incoherent hypotheses matters more than whether the surrogate is a neural network.

### VAE versus PCA: what we actually measured

The development comparison completed **98 available event groups, with 294 cases per model**: a real blip, an off-trigger background, and a CCSN injection for each group. Two of the original 100 groups were unavailable. Both model choices passed the configured repeat, termination and projection checks on the available cases.

| Development result | PCA8 | VAE5 |
| :---- | ----: | ----: |
| Network signal-versus-blip AUC | 0.9645 | 0.9544 |
| Network signal-versus-background AUC | 0.8976 | 0.8786 |
| Median recorded analysis time per case | 3.47 min | 11.41 min |

The paired uncertainty intervals on the VAE-minus-PCA AUC differences include zero for both network comparisons. **There is no established VAE network-ranking advantage here.** This comparison changes the CCSN surrogate while retaining a PCA blip model; it does not test every possible VAE/glitch combination. An exploratory H1-only morphology comparison did favour the VAE, so “PCA wins everywhere” would also overstate the result.

The median matched-case VAE/PCA cost ratio is **3.17**. These costs include both sampler seeds, required refinements and projection audits, but exclude acquisition, process/model initialization and queueing. Common blip terms are charged to each standalone method even though they were reused in the comparison. This is the cost of the checked analysis, not online latency.

PCA helps because Gaussian waveform coefficients can be integrated analytically, conditional on amplitude, time, polarization and noise scales. NS handles the remaining variables. The nonlinear VAE requires numerical latent exploration and decoder evaluations. PCA and VAE define different waveform priors: we compare their ranking, reconstruction and cost, rather than expecting equal evidences.

![PCA and VAE network ROC curves on the 98-group development sample](images/progress_20260914_pca_vae_roc.png)

*Development cohort; shading shows pointwise 95% group-bootstrap intervals. These are empirical classification curves, not search false-alarm rates.*

### NUTS + MorphZ: the posterior samples were the problem

The September 7 multistart and chain diagnostics overturned the earlier assumption that the relevant posteriors were approximately Gaussian. Chains initialized in different basins can remain separated; chains initialized together can look well mixed while exploring only one basin. A good-looking R-hat within that basin does not establish the relative probability masses of the other modes.

**Treat the affected NUTS + MorphZ evidence estimates as unreliable.** MorphZ cannot repair posterior samples that miss modes or represent their masses incorrectly. Multimodality does not make either method mathematically invalid in every application; it invalidates our use of these inadequately explored samples as evidence for the full posterior. Simply pooling chains from different optima does not supply the missing mode weights.

![Archived chain diagnostic: same-basin initialization looks converged while split-basin initialization exposes disagreement](images/image52.png)

*Existing notebook image: same-basin chains give R-hat about 1.01, whereas split-basin chains give about 4.46. This illustrates why a local convergence diagnostic cannot certify global exploration.*

### Nested sampling is usable, with the numerical checks

We have now completed a separate **PCA confirmation cohort: 95/100 usable groups, 285 cases, and 1,425 final evidence-term pairs**. All final pairs passed the configured checks; one required the prescribed refinement. Five unavailable groups remain recorded. The higher-effort reference gate passed all 60 term comparisons, with a maximum mean-log-evidence difference of 0.4328 nat.

This supports using the tested NS workflow for the present study. It does not mean every NS run is automatically correct: earlier VAE runs disagreed between seeds despite reaching the requested dlogZ stop. Analytic controls also exposed problems with a poorly adapting slice configuration on strongly unequal parameter scales. Keep repeat seeds, higher-effort reference checks, direct likelihood/projection audits, and failed attempts in the record. The new PCA confirmation does not retrospectively validate old VAE integrals.

### What else we figured out and fixed

- **Blip training leakage:** the historical row split put opposite-sign copies of the same physical event in training and validation; the denoiser also saw validation events. We repaired the split before learned preprocessing and sign augmentation, then trained three VAE candidates. On the corrected split, PCA5/PCA8 validation MSEs were 0.02325/0.01178 versus 0.02635 for the selected VAE5. Fits to the existing 84-event O3b development sample likewise showed no clear blip-VAE advantage. These are reconstruction diagnostics, not classification rates.
- **FFT taper:** the 10 ms taper caused serious boundary spectral leakage. A 0.4 s taper removed the large excess band power in the checked backgrounds and substantially changed several injection scores. Successful sampler diagnostics alone would not have caught this input problem. The confirmation uses the longer taper.
- **The alternative hypothesis matters:** a loud single-detector blip can resemble a CCSN while an allowed antenna orientation suppresses the coherent model in the other detector. Adding independent CCSN-shaped transients to the incoherent alternative addresses this weakness. The confirmation also finds similar blip AUC after removing the dedicated blip component (0.954 versus 0.957), so that component has not yet shown a necessary extra network benefit.
- **Do not simply discard the CCSN tail:** early-only and split early/late PCA variants did not consistently improve ranking. Some signals have substantial late power, and both PCA and VAE can have poor in-band fits or timing ambiguity on difficult examples. A strong ranking score is not proof of faithful waveform or bounce-time recovery.

### Confirmation result and paper direction

On the new 95-group confirmation sample, network lnBCR improves signal-versus-blip AUC from **0.305 for recovered coherent SNR to 0.957**, while signal-versus-background AUC decreases from **0.948 to 0.869**. There is a real trade-off: better rejection of the selected loud blips, weaker discrimination against ordinary background. Blips and injections have different loudness distributions, so this is not an equal-SNR morphology experiment.

![Confirmation network ROC comparing recovered coherent SNR and lnBCR](images/progress_20260914_confirmation_roc.png)

The confirmation's median recorded evidence cost is **188.8 s/case**, including five terms, two repeats, refinement and recorded projection audits; acquisition, imports, queues and the extra reference campaign are excluded. This is a separate cohort/accounting result from the PCA/VAE timing table above.

![PCA posterior reconstructions for an H1 blip and an SNR-16 CCSN injection in H1 and L1](images/progress_20260914_reconstruction.png)

*Group H1_1173, selected as the first available SNR-16 group in frozen order before inspecting reconstructions. Both coherent CCSN and independent blip fits are shown. The main burst is better represented than some later injection structure; these conditional bands are illustrative, not a coverage validation.*

**Working decision: keep PCA8 and finish the focused evidence-ratio paper.** The confirmation, numerical audit, figures and an initial eight-page manuscript are completed. Retain the VAE as a secondary representation/cost comparison; further architecture searches are not needed to finish this study. Scope the claims to known sky, unknown polarization, the restricted CCSN catalogue and selected blips. Synthetic detector pairing, previously examined waveform families and finite background counts preclude a blind family-generalization or calibrated search-FAR claim.

Source records in the workspace: `starccato_lvk/out_roc_100/cluster_results/{roc_summary.json,followup_report.md}`, `starccato_lvk/docs/{integration_diagnosis,grouped_blip_and_frozen_coherence,automatic_taper_tail_rounds,paper_validation_plan}.md`, and `starccato_lvk/out_burst_confirmation/assessment.md`. The three new figures are copied from the corresponding development/confirmation output directories; `images/image52.png` is the inspected historical chain diagnostic. Older entries below remain a chronological record of our earlier understanding.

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
