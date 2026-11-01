# Starccato meeting — 2 November 2026

[Technical results and figures](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results) · [Project home](https://github.com/starccato/starccato_lvk/wiki/Home)

<a id="where-are-we"></a>

We want a SMEE-style Bayesian comparison of PCA and VAE waveform models for CCSN signals and glitches. The goal is BCR ROC curves using real LVK noise, real glitches and coherent injections. I'd also like to understand what changes between Fourier and Gaussian-window Wilson (WDG) models and likelihoods, with time-domain results as another reference.

A VAE does not have to beat PCA for this to be useful. If a simpler Fourier PCA model is sufficient, that is a worthwhile result. A limited BayesWave comparison on a shared subset could be a broader cross-check, accounting for its different hypotheses and matching false-alarm rates. This is not yet a completed validation.

## 1. VAE training and the signal prior

We tried β=0, β=1 and our capacity-based training. Capacity training gradually gives the encoder more room to represent a waveform, while penalising it for exceeding a budget relative to the latent prior. It was a reasonable balance, but we haven't shown it is best for inference.

Removing the KL penalty helped reconstruct synthetic chirps but barely changed a small Richers test. With our mean-MSE scaling, β=1 reconstructed poorly; a later wavelet test with a different loss and architecture favoured β=1. I don't think either settles the best β. Smaller tanh networks did not consistently help, and linear autoencoder training was limited by optimisation. The decoder's final dense layer is already linear.

The bigger issue is what we sample from the prior. In a dimension-four chirp test, over **99%** of Gaussian-prior draws from both capacity and β=0 models were more than 0.01 mismatch from the known family. This checks shape, not population density. Evidence averages the likelihood over the prior, so the probability assigned to realistic and unrealistic waveforms matters even when the best fit looks good.

Should we keep the architecture fixed for the main comparison and inspect its prior-generated waveforms before changing regularisation? I would check prior validity and evidence reliability separately from reconstruction.

## 2. Multimodal posteriors

Two latent locations might decode to nearly the same waveform, or genuinely different shapes might fit noisy data. Timing and polarization can add solutions even for PCA. In one blip example, competing solutions decoded to different shapes, with mismatch about **0.18–0.23**, so they weren't just duplicate latent coordinates.

A separate issue is whether the sampler visits all important regions. Chains can mix within one mode while missing another, making evidence misleading. We don't yet know how much this affects the current comparisons.

I'd like to start with exact PCA and fixed nuisance parameters, then release timing and polarization separately and compare with the VAE on the same data and noise assumptions. Inspect the waveforms and check whether independent runs recover the same important modes. Can a small check diagnose this without a large sampler project?

## 3. What does the VAE add over PCA?

The VAE helps reconstruction in some fixed-dimension comparisons. For the Richers bounce window, VAE4 median mismatch was **0.0284** versus **0.0547** for PCA4. Stronger PCA can catch up: in a separate wavelet study VAE8 was about **0.022**, PCA16 **0.0115** and PCA32 **0.00054**. These are reconstruction results; the studies use different data and metrics.

Encoding PCA posterior waveforms gives a transformed PCA posterior, not automatically the VAE posterior: priors and decoders differ. We tried using encoded samples as a VAE importance proposal; it passed **4/8** checks on a small conditional test, while simpler proposals passed **8/8**. That does not tell us whether the waveform posteriors agree.

What would make a difference useful—waveform recovery, prior draws, calibrated detection or cost? We should show matched and stronger PCA results alongside the VAE, including cases where PCA is enough.

## 4. Completing the real-data comparison

The four-observation pilot completed **72 qualified evidence terms and 24 complete BCR results** across the PCA/PCA and VAE/VAE domain setups. It is not an ROC result. In WDG, the SNR-4 injection ranked below both shown backgrounds; keep that negative example, without drawing a population conclusion from four observations.

The acquisition launcher failed before any of the **500 calibration backgrounds** were acquired. The proposed repair is acquisition-only, followed by checking four original backgrounds and resuming the frozen calibration protocol. Is finishing that comparison our priority?

For the domain question, I'd first check that transforming the same physical prior, data and full covariance gives consistent inference. Separately trained priors, noise approximations and retained information define distinct setups. After calibration, report ROC curves, recovery and costs, retaining failures and uncertainties.

## What should we decide?

1. Keep the current VAE architectures fixed for the main comparison, while checking the waveform prior?
2. Run one focused posterior-mode investigation using PCA as the control?
3. Prioritise recovery of the frozen real-data ROC workflow, then consider a limited BayesWave cross-check?
4. Agree what would count as a meaningful VAE advantage—and what we would conclude if PCA performs as well?

## Supporting results

The [technical-results page](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results) retains the experiments, figures, numbers and original references. The following links also preserve the previous section anchors:

<a id="previous-experiments-and-supporting-results"></a>
- <a id="1-what-does-changing-β-do"></a>[β and the capacity objective](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results#1-what-does-changing-β-do)
- <a id="2-why-not-optimize-only-for-complete-reconstruction"></a>[Reconstruction and prior draws](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results#2-why-not-optimize-only-for-complete-reconstruction)
- <a id="3-why-do-we-get-multiple-posterior-modes"></a>[Posterior modes](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results#3-why-do-we-get-multiple-posterior-modes)
- <a id="4-would-tanh-or-a-simpler-linear-network-help"></a>[Tanh and linear networks](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results#4-would-tanh-or-a-simpler-linear-network-help)
- <a id="5-should-pca-posterior--vae-encoder-match-direct-vae-sampling"></a>[PCA posterior to VAE encoder](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results#5-should-pca-posterior--vae-encoder-match-direct-vae-sampling)
- <a id="6-where-is-vae-better-and-would-orientations-help"></a>[PCA, VAE and orientations](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results#6-where-is-vae-better-and-would-orientations-help)
- <a id="the-focused-next-check"></a>[Earlier proposed posterior check](https://github.com/starccato/starccato_lvk/wiki/VAE_regularisation_and_posteriors_technical_results#the-focused-next-check)

<a id="a-few-questions-from-last-time"></a><a id="what-id-like-to-discuss-today"></a><a id="what-should-we-agree-on"></a>
<a id="1-does-changing-vae-regularisation-help"></a><a id="2-would-a-simpler-vae-help"></a><a id="3-why-are-we-seeing-multiple-posterior-modes"></a>
<a id="1-is-the-vae-giving-us-anything-over-pca"></a><a id="2-what-should-we-do-about-multimodal-posteriors"></a><a id="3-how-do-we-finish-the-roc-comparison"></a>
