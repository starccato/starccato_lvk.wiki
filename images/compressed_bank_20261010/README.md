# Finite compressed-bank experiment

- **Purpose:** isolate waveform compression from latent-prior changes in a targeted CCSN ranking calculation.
- **Protocol:** [PROTOCOL.md](PROTOCOL.md). Keep the original-window failure and the subsequent conditioning amendment visible.
- **Methods:** same 1,065 training-template indices and equal weights; original, exact training-only PCA4/8/16/32, frozen VAE4/8 at three seeds each.
- **Results:** `../../out_compressed_bank_20261010/`; the summary includes storage, weighted reconstruction tails, paired evidence changes and separately calibrated diagnostic ranking counts.
- **Caution:** numerical integration accuracy does not establish real-noise likelihood adequacy. Excess noise band power persists in some filtered rectangular segments; physical window covariance and PSD uncertainty need validation before search-performance claims.
- **No production changes:** this study is independent of production inference and the reserved faithful final evaluation.

From the `starccato_lvk` repository:

```sh
UV_CACHE_DIR=/private/tmp/starccato_uv_cache VECLIB_MAXIMUM_THREADS=1 uv run --no-sync python studies/compressed_bank_20261010/run.py
UV_CACHE_DIR=/private/tmp/starccato_uv_cache uv run --no-sync pytest studies/compressed_bank_20261010/test_bank_math.py -q
UV_CACHE_DIR=/private/tmp/starccato_uv_cache uv run --no-sync python studies/compressed_bank_20261010/summarize.py
```

- Use the existing locked environment; no dependency changes are required.
- `plan.json` freezes source identities, sky choices and waveform assignments before scoring. Re-running verifies its protocol and input hashes.
- `completion.json` records implementation/input/result hashes and versions. `audits.json` retains each case's grid history and direct-Fourier checks.
- `deployment/` contains float32 original/PCA/VAE payloads. Full waveform/model arrays stay local.
- `failed_raw_rectangle/` preserves the first one-episode failed smoke. Exact raw model metadata was recovered; the original byte snapshots of its bank/reconstruction NPZs were not retained. The shared frozen source/model inputs remain available to reproduce their arrays.
- The wiki note is `WIKI/Banks_and_compression.md#compressed-search-bank` in the outer workspace.
