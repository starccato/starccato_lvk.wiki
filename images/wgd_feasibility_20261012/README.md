# Gaussian-window feasibility

- `run.py`: small matched Meyer/Gaussian synthetic controls using the updated source read-only. Full covariance and coordinate Jacobians compare the same physical likelihood, normalized six-template bank and signed Gaussian amplitude prior with Fourier references.
- One localization grid: N2048, nt64, nf32, fs4096. Report the real interior atom's time RMS and its positive-frequency lobe RMS separately; their product is descriptive rather than a full-real-atom Heisenberg bound.
- One N512 grid with two fixed stationary-periodic spectra tests reconstruction, independent edges, likelihood/Bayes-factor and native JAX gradient parity. Diagonal noise approximations are retained as separate targets.
- Compact band sanity checks do not certify the actual detector conditioning, covariance or inference path. No real detector data, model training or sealed evaluation was used.
- `PLAN.md` documents the next bounded development comparison and the SMEE scope. Existing production dependencies, model weights and the updated package checkout are not modified.

Run from the LVK checkout with the existing WDM runtime and updated source:

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Users/avi/Documents/projects/wdm/wdm_transform/src OPENBLAS_NUM_THREADS=1 uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wgd_feasibility_20261012/run.py
```

- Outputs: `out_wgd_feasibility_20261012/probe.json`, `input_manifest.json`, synthetic input/replay arrays and numerical repair provenance. The metadata identifies the imported package source by checkout/file hashes; installed distribution version metadata belongs to the existing runtime.
- All declared cases and approximation errors are retained. The initial localization label is archived; final wording correctly distinguishes positive-lobe localization from a Heisenberg bound.
- Wiki assets contain source, scalar results and provenance; NPZ arrays remain local. Dense setup or transform timing is not end-to-end search throughput.
