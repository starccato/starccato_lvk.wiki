# Existing-model Gaussian-window/Fourier inference

- Development pilot, 12 October2026. See [frozen protocol](PROTOCOL.md), [inputs](INPUTS.md) and local `out_wgd_inference_20261012/summary.json`.
- Twelve archived noise/signal/blip/overlap cases; 188 continuous targets paired across Fourier/Gaussian coordinates. Signal VAE4/8 all seeds, exact training-only PCA4/8/16/32, grouped O3a PCA8/VAE5 glitch models. No training, downloads, production edits or reserved-data access.
- Full measurement covariance and supported-range inverse preserve the original data measure. Fixed sky/polarization/timing. Matched normalized physical amplitudes; additive signal/glitch amplitudes integrated jointly.
- Importance-sampling gates and independent nested references are distinct from coordinate parity. Archived noise power exceeds the fixed Gaussian PSD expectation; this experiment cannot establish calibrated search performance.
- Local raw arrays/posteriors stay in the output directory. Wiki copies contain scalar results, figures, protocol, source and checksums.

Run from the existing `starccato_lvk` environment:

```bash
export UV_CACHE_DIR=/private/tmp/starccato_uv_cache
export MPLCONFIGDIR=/private/tmp/starccato_mpl
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/Users/avi/Documents/projects/wdm/wdm_transform/src
uv run --no-sync python studies/wgd_inference_20261012/run.py prepare
uv run --no-sync python studies/wgd_inference_20261012/run.py controls
uv run --no-sync python studies/wgd_inference_20261012/run.py infer
uv run --no-sync python studies/wgd_inference_20261012/summarize.py
```

- `prepare` verifies targeted development input hashes and freezes all cases before scoring. Do not recreate prepared inputs while another phase runs.
- `infer` validates the completed target fingerprint and source/protocol identities before reuse. Preserve incompatible attempts in a separate directory; do not overwrite scores or reselect cases.
- The first partial attempt used a runtime `slogdet` that issued warnings despite a known positive Laplace spectrum. Its outputs/hashes remain under `attempt_v1/`; the final matrix uses the exact clipped-eigenvalue determinant and explicit finite/SPD checks. No waveform, strain, PSD, case, prior or proposal budget changed.
- Native-linear PCA coefficient controls are a separate fixed-amplitude analytic target. Main per-waveform physical normalization makes PCA nonlinear; main evidence is sampled.
- Signed amplitude priors can yield latent degeneracy. Physical waveform comparisons are the appropriate posterior diagnostic; latent mode count alone does not establish a failure.

## Outcomes

- All188 target/domain direct-product and joint-amplitude controls pass. Paired log-likelihood error≤1.43e−12nat; evidence error≤4.55e−13nat; posterior weight L1≤2.00e−13.
- 68 importance gates pass;120 targets remain inconclusive at the prescribed caps. All20 signal-plus-glitch targets are inconclusive. Only2/8 representative independent nested references pass every gate; the others retain their cap/precision failures.
- Archived ordinary-noise quadratic power is3.1–10.6× the stationary-Gaussian expectation. Matched coordinates do not validate this PSD/noise model.
- The frozen proper common amplitude prior is too restrictive for several injections: H1SNR4/8/16 use amplitudes5.0/10.0/17.8sigma; L1 uses.86/1.71/8.17sigma. This is a prior stress test, not calibrated waveform-recovery or model-ranking evidence. See `amplitude_prior_check.json` for physical amplitudes and tail masses.
- Cached scoring has no demonstrated VAE advantage: exact same-target reduced PCA8/PCA32 take≈.013/.022s per65536draws versus≈.15–.21s for VAE4/8 in this bounded concurrent CPU test. Setup, compilation and sampler convergence are separate costs.
- Next freeze a physically justified broader common amplitude/distance prior, validate real-noise covariance/PSD-scale treatment, and meet same-target evidence/posterior gates before a shared-background sensitivity or SMEE study.
