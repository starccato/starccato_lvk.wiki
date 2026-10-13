# Training directly on Gaussian-window coefficients

13 October 2026 — completed and independently audited; local wiki update.

- [What the signals and blips look like in WGD](WGD_signal_glitch_views.md): full coefficients and reference-weighted views.
- [Changing detector noise](Evolving_noise_WGD_likelihood.md): keep the unwhitened models; update the likelihood's noise covariance without retraining.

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
- **Paper:** audited development compression benchmark; stronger PCA stays the reference. Search gains need valid priors/noise and matched-background signal/glitch tests. [Inference gates](Gaussian_window_inference.md).
