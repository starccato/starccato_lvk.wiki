# Starccato research notes

Working notes on waveform models, evidence calculations and CCSN ranking.
The aim is to keep a record of what we tried, including the things that didn't
work and the questions left open.

- **[Start here: lab notebook](lab_notebook.md)** — latest update 14 October 2026; consolidated project summary and dated results.

## [Models and training](Models_and_training.md)

- [VAE regularisation and posterior sanity](Models_and_training.md#vae-regularisation) — 10 October 2026; findings and next checks.
- [Direct WDM-VAE](Models_and_training.md#direct-wdm-vae) — 12 fits audited; VAE8 beats PCA8 in reconstruction, while stronger PCA is more faithful and compact.
- [Direct Gaussian-window training](Models_and_training.md#direct-gaussian-training) — 60 fits audited; Gaussian dense is similar to time/Meyer, the tested local decoder is worse, and stronger PCA wins fidelity/cost.

## [Banks and compression](Banks_and_compression.md)

- [VAE as a compressed search bank](Banks_and_compression.md#compressed-search-bank) — matched bank control and progress.
- [WDM template bank](Banks_and_compression.md#wdm-template-bank) — JAX checks passed; first sparse-bank storage/fidelity comparison completed.

## [Likelihood and noise](Likelihood_and_noise.md)

- [Continuous PCA–VAE candidate study](Likelihood_and_noise.md#continuous-pca-vae) — covariance/timing checks repaired; full-odds evidence gate unresolved and evaluation unscored.
- [Existing-model Gaussian-window inference](Likelihood_and_noise.md#gaussian-window-inference) — 188 targets completed; matched domains agree, with noise/prior/convergence limits and stronger PCA cost controls.
- [Time/WDM and Bayesian signal–glitch modelling](Likelihood_and_noise.md#bayesian-wdm) — signal/blip views, audited colored-noise parity and the band-covariance catch.
- [Gaussian window and SMEE comparison](Likelihood_and_noise.md#gaussian-window-smee) — updated package, sparse-template ideas and a controlled evidence/search study.
- [Evolving noise with WGD models](Likelihood_and_noise.md#evolving-noise) — unwhitened waveform learning plus local PSD estimation; likelihood design and next validation.

## [Glitch models](Glitch_models.md)

- [Why the glitch-bank result looked worse](Glitch_models.md#glitch-regression) — exact released O2/O3 checks, continuous fit diagnostics and amplitude controls; the new finite-bank test differs from earlier inference.
- [WDG glitch denoising and bank](Glitch_models.md#wdg-glitch-bank) — O3a pilot completed; PCA leads compression, with extraction and prior differences diagnosed in the follow-up.
- [WGD signal and glitch views](Glitch_models.md#signal-glitch-views) — full signed/power maps and a reference-weighted noisy comparison.

---

For each new experiment: the question, what changed, a plot with a short
explanation, what I think it means, and links to the code/data needed to rerun it.
