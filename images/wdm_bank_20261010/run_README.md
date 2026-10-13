# WDM bank preflight

- Uses the existing `wdm_transform` 0.5.0 JAX/NumPy implementation; no package installation or production changes.
- `parity_probe.py`: independent-coordinate normalization, inverse/Fourier/finite-bank evidence parity and native JAX gradient/adjoint checks on white-Gaussian controls.
- `sparsity_probe.py`: physical signed coefficients, sparse location accounting, training-only support rules, exact reference-PSD-weighted PCA and all six existing time-trained VAEs.
- Inputs: 1,065 training and 194 development-heldout Richers waveforms, plus one archived calibration PSD. Sealed evaluation data remain unopened.
- Read [PROTOCOL.md](PROTOCOL.md) before interpreting the results. The 0.5 s padded signal frame, single reference PSD and source-only comparison do not validate a real-noise search or its throughput.
- Outputs: `out_wdm_bank_20261010/` in the LVK checkout. The local deployment directory contains actual sparse K32/64/128 and PCA arrays; those arrays are not included in wiki assets.
- Reconstruction metrics reapply the same 300–800 Hz PSD weighting **after** sparse inversion. Total out-of-band power includes true source power; out-of-band residual measures its change.
- This study does not train a WDM VAE. The existing VAE baseline was trained with a different loss; the comparison cannot isolate architecture from training metric.

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bank_20261010/parity_probe.py
UV_CACHE_DIR=/private/tmp/starccato_uv_cache OPENBLAS_NUM_THREADS=1 uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bank_20261010/sparsity_probe.py
UV_CACHE_DIR=/private/tmp/starccato_uv_cache MPLCONFIGDIR=/private/tmp/wdm_mpl uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bank_20261010/summarize.py
```
