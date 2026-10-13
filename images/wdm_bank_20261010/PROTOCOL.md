# WDM bank representation preflight — 10 October 2026

- Reuse installed `wdm_transform` 0.5.0 NumPy/JAX; no production dependency changes.
- White-Gaussian parity control: full independent coefficient set, including unique normalized edge coordinates; test inverse, Fourier products, finite-bank signed-amplitude evidence and JAX gradients.
- Representation study only: 1,065 original training waveforms and 194 existing development-heldout waveforms. Sealed final data remain unopened.
- Preserve existing source split and common tapered physical amplitude normalization. Embed the 407-sample templates in a periodic 0.5 s / 2,048-sample signal frame at 4,096 Hz, preserving fractional source-grid offset. This frame is not the previous 4 s real-data likelihood.
- Two fixed tilings: 7.8125 ms × 64 Hz and 15.625 ms × 32 Hz, default window a=1/3,d=1.
- Store signed **unwhitened** independent WDM coefficients. Shared support learned solely from equally normalized training energy at five shifts (-40,-20,0,20,40 ms); masks selected once before heldout scoring. Per-template top-K uses the same fixed K rule, with positions counted for every template.
- Fixed K values: 8,16,24,32,48,64,96,128,192,256,384,512,1024,2048. Report the complete curves; do not select a winner using heldout results.
- Compare exact training-only noise-weighted PCA4/8/16/32 and existing VAE4/8 at all three seeds. Existing VAEs are baseline reconstructions, not newly trained WDM VAEs. Weighted PCA source bases are recovered from the exact SVD of the weighted training matrix.
- One reference PSD: noise H1 from the first frozen calibration assignment H1_1258965492. Interpolate its saved 4 s frequency grid to the 0.5 s grid; retain 300–800 Hz inclusive. No notches/high-pass or real strain in this representation study. All arms use exactly the same frequency weights.
- Inverse sparse coefficients and reapply the same Fourier weighting before measuring residual norm and sign-optimized fixed-time mismatch. Also report full time-domain residual, reconstructed out-of-band power and out-of-band **residual** relative to truth. Retained WDM energy alone is not a physical-band likelihood metric.
- Independent replay clarified the zero-band convention: when prediction band norm / truth band norm is <=1e-24, set mismatch to 1 and flag it explicitly; do not normalize FFT roundoff. Mask rules/K choices remain unchanged.
- Fixed-time fidelity uses 194 heldout sources; shared-mask shift coverage is a separate diagnostic over five fixed shifts (-40,-13.173,0,3.173,40 ms). This does not prove an efficient coefficient-domain fractional-delay algorithm.
- Payload: float32 values and uint16 coefficient locations (shared once for a common mask, separately per bank template otherwise). Round coefficients/PCA mean/basis to float32 before fidelity scoring; materialize local sparse K32/64/128 and PCA deployment arrays to verify byte counts. PCA includes source mean/basis and bank coordinates; VAE includes decoder and coordinates. Shared configuration, template labels and likelihood PSD cancel in the payload comparison; report actual archive overhead separately and claim no FFT cache or measured search speed.
- Freeze input/code/package hashes in results. No real-noise scores, detection claims, VAE retraining or manuscript edits.

Run from the LVK checkout with the existing WDM environment:

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bank_20261010/parity_probe.py
UV_CACHE_DIR=/private/tmp/starccato_uv_cache OPENBLAS_NUM_THREADS=1 uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bank_20261010/sparsity_probe.py
```
