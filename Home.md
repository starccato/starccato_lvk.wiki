# Starccato research notes

Working notes on waveform models, evidence calculations and CCSN ranking.
The aim is to keep a record of what we tried, including the things that didn't
work and the questions left open.

- **[Start here: consolidated project summary](lab_notebook.md)** — 13 October 2026; findings, unresolved questions and decisions for re-evaluation.
- [VAE as a compressed search bank](Compressed_bank_investigation.md) — matched bank control and progress.
- [WDM template bank](WDM_template_bank_investigation.md) — JAX checks passed; first sparse-bank storage/fidelity comparison completed.
- [Direct WDM-VAE](WDM_VAE_investigation.md) — 12 fits audited; VAE8 beats PCA8 in reconstruction, while stronger PCA is more faithful and compact.
- [Time/WDM and Bayesian signal–glitch modelling](WDM_Bayesian_modelling.md) — signal/blip views, audited colored-noise parity and the band-covariance catch.
- [Gaussian window and SMEE comparison](Gaussian_window_SMEE_investigation.md) — updated package, sparse-template ideas and a controlled evidence/search study.
- [Existing-model Gaussian-window inference](Gaussian_window_inference.md) — 188 targets completed; matched domains agree, with noise/prior/convergence limits and stronger PCA cost controls.
- [Direct Gaussian-window training](Direct_Gaussian_training.md) — 60 fits audited; Gaussian dense is similar to time/Meyer, the tested local decoder is worse, and stronger PCA wins fidelity/cost.
- [WGD signal and glitch views](WGD_signal_glitch_views.md) — full signed/power maps and a reference-weighted noisy comparison.
- [WDG glitch denoising and bank](WDG_glitch_bank.md) — O3a pilot completed; PCA leads compression, with extraction and prior differences diagnosed in the follow-up.
- [Why the glitch-bank result looked worse](Glitch_regression_diagnosis.md) — exact released O2/O3 checks, continuous fit diagnostics and amplitude controls; the new finite-bank test differs from earlier inference.
- [Evolving noise with WGD models](Evolving_noise_WGD_likelihood.md) — unwhitened waveform learning plus local PSD estimation; likelihood design and next validation.
- [VAE regularisation and posterior sanity](VAE_regularisation_investigation.md) — 10 October 2026; findings and next checks.
- [Lab notebook](lab_notebook.md) — dated experiments and results.

For each new experiment: the question, what changed, a plot with a short
explanation, what I think it means, and links to the code/data needed to rerun it.
