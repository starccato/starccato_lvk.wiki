# Direct WDM-VAE — 10 October 2026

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

## Heldout reconstruction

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
- Detector inference needs the retained covariance: these 576 band-limited WDM features have only 502 independent noise dimensions. [Bayesian WDM follow-up](WDM_Bayesian_modelling.md).
- **Independent audit:** all 90 hashes, 12 checkpoint selections and six paired initializations/random streams pass. Independent NumPy replay of all 31,592 case metrics differs by less than 1.1 × 10⁻⁶. [Audit](images/wdm_vae_20261010/independent_audit.json).

## Inspect and next step

- **Next gate:** validate matched finite-bank scores and delay handling against Fourier references, then compare sensitivity at a shared background threshold. Retain PCA8/16/32; a search benefit needs to survive the stronger controls.
- **Training check:** beta1 VAE8 checkpoints occur at updates 7,700/7,800/7,700 out of 8,000. The [learning curves](images/wdm_vae_20261010/training_diagnostics.png) do not establish convergence.
- [All model/role results](images/wdm_vae_20261010/fidelity_summary.csv), [latent/checkpoint diagnostics](images/wdm_vae_20261010/model_diagnostics.csv), [protocol](images/wdm_vae_20261010/PROTOCOL.md), [reproduction and provenance](images/wdm_vae_20261010/run_README.md), [checksums](images/wdm_vae_20261010/SHA256.json).
- Local protocol/code: `starccato_lvk/studies/wdm_vae_20261010/`; results: `starccato_lvk/out_wdm_vae_20261010/`.
- Related: [WDM preflight](WDM_template_bank_investigation.md), [regularisation investigation](VAE_regularisation_investigation.md).
- Follow-up: [time/WDM comparison and Bayesian signal–glitch modelling](WDM_Bayesian_modelling.md).
