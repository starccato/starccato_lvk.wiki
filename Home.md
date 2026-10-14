# Starccato research notes

**Updated:** 15 October 2026, Pacific/Auckland.

**Paper question:** At the same background acceptance, can a continuous VAE waveform prior identify held-out rotating-collapse signals as effectively as SMEE-style PCA?

**What is established:** The ordinary-noise observation passes all four evidence terms and independent full-odds checks for Gaussian PCA32 and frozen VAE4/seed0. Conditional integration resolves the L1 timing marginal: maximum pair TV is **0.007780**, with the original **0.10** gate retained. Raw histogram TV **0.104018** and every original result remain recorded. Statistical priors and evidence estimates are unchanged. All 36 completed posterior products pass the original deterministic metric-refinement check; **93 focused tests pass**.

**What is not established:** The bounded continuation completed **36 integrations from 39 attempts**, across **8/20 targets** on two observations. Only **5/20 terms** and **1/5 full observations** validate. H1 blip precision remains insufficient; its final local attempt timed out under the remaining budget. Conditional timing convergence also remains unresolved there. L1 blip and the balanced/weak injections were not inferred. Classification performance, calibrated thresholds, global posterior coverage and campaign/deployment cost remain open.

**Current decision:** Stop subsequent cases at the original cap/reserve boundary. Preserve all results, failed attempts, sources and earlier review exports. Keep the continuous-prior question and shortlisted models; the wider campaign, calibration and evaluation remain gated.

**Next action:** Define a further bounded numerical effort for H1 precision, the missing higher independent reference and conditional timing convergence with this statistical target retained. Completion requires every H1 term and independent full-score check before advancing to L1 blip.

**Latest evidence:** [Canonical report](https://github.com/starccato/starccato_lvk/wiki/Continuous_PCA_VAE_pilot_report) · Compact verified review (`out_continuous_pca_vae_20261014_pilot_v6_r1_review_r3.zip`, retained locally) · [Dated notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook). Numerical agreement of 0.1 nat corresponds to about 10.5% in Bayes factor; it is an accuracy standard, with scientific importance depending on the comparison margin. The report is published on this wiki; the full verified review remains local.

## [Models and training](https://github.com/starccato/starccato_lvk/wiki/Models_and_training)

- [VAE regularisation](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation) — objective and prior checks.
- [Direct WDM-VAE](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-wdm-vae) — reconstruction and stronger PCA controls.
- [Gaussian-window training](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-gaussian-training) — domain comparisons and costs.

## [Banks and compression](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression)

- [Compressed search bank](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression#compressed-search-bank) — matched finite-bank controls.
- [WDM template bank](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression#wdm-template-bank) — storage/fidelity checks.

## [Likelihood and noise](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise)

- [Continuous PCA–VAE pilot](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#continuous-pca-vae) — current numerical result.
- [Gaussian-window inference](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-inference) — matched-domain results and limits.
- [Bayesian signal–glitch modelling](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm) — covariance and attribution.
- [SMEE comparison](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#gaussian-window-smee) — scope and published baseline.
- [Evolving noise](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#evolving-noise) — proposed likelihood design.

## [Glitch models](https://github.com/starccato/starccato_lvk/wiki/Glitch_models)

- [Glitch regression](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#glitch-regression) — exact baseline diagnosis.
- [WDG denoising/bank](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank) — O3a pilot and limitations.
- [Signal/glitch views](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#signal-glitch-views) — signed and power-map controls.
