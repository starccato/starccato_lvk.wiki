# Bayesian WDM correctness and illustrative examples

- `likelihood_probe.py`: frozen synthetic full-rank stationary colored Gaussian cases. Compare time/Fourier/full-covariance WDM and fixed-covariance-whitened WDM likelihoods, analytic bank evidence, amplitude posteriors and gradients. Independent-cell WDM variants are approximations.
- `band_rank_probe.py`: actual training-only 576-feature support after the 300–800 Hz Fourier projection. Check its supported rank using orthonormal cosine/sine coordinates; no source waveform values are needed.
- `plot_time_wdm_examples.py`: the first previously frozen calibration assignment; intrinsic development CCSN, the same source in calibration noise, and actual blip strain. Same PSD/band, equal complete display norm. This is an illustration, not classification or a validated real-noise likelihood.
- Outputs: `out_wdm_bayesian_20261010/`; input/code hashes, numerical checks and provenance accompany the summaries. Waveform/replay arrays remain local.
- No production, model-weight or manuscript changes. No sealed final evaluation, downloads or cluster access. The current time/WDM VAE comparisons do not isolate a domain benefit because their training setups differ.

Run from the LVK checkout using the existing WDM environment:

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache OPENBLAS_NUM_THREADS=1 uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bayesian_20261010/likelihood_probe.py
UV_CACHE_DIR=/private/tmp/starccato_uv_cache OPENBLAS_NUM_THREADS=1 uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bayesian_20261010/band_rank_probe.py
UV_CACHE_DIR=/private/tmp/starccato_uv_cache MPLCONFIGDIR=/private/tmp/wdm_mpl uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bayesian_20261010/plot_time_wdm_examples.py
```

- Full-coordinate parity uses normalized independent signed WDM coordinates, including DC/Nyquist. No taper or band projection is hidden in that synthetic test.
- A detector likelihood on band-limited features must retain the supported covariance/rank and normalization. The VAE feature reconstruction objective is separate.
- Treat dense covariance timing as a correctness implementation cost, not a WDM search speed result. Preserve diagonal-approximation failures and every declared synthetic case.
