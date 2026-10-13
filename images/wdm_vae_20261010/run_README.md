# Direct signed-WDM VAE

- Fresh WDM-coefficient training, rather than transforming existing time-trained VAE predictions.
- Frozen training/checkpoint/development source splits; fixed single reference PSD and 300–800 Hz metric. See [PROTOCOL.md](PROTOCOL.md) for the architecture, objective units and limitations.
- Native functional JAX/optax network, tanh hidden layers and linear output; beta0/beta1 × latent4/8 × three seeds, 8,000 updates each.
- Same-support exact PCA and stronger full weighted PCA are mandatory controls. The mask-only control separates compression error from coefficient truncation.
- `models_frozen.json` binds every selected fit/parameter hash before reading development-heldout waveform values. The final evaluation remains reserved.
- Local outputs: `out_wdm_vae_20261010/`; deployment coefficients, model weights and predictions stay local. Wiki assets contain plots, scalar tables, protocol, source and audit metadata.
- Static-bank deployment needs decoder weights and stored coordinates. Latent regularisation alone does not establish a calibrated continuous prior or detector evidence.

Run from the LVK checkout using the existing WDM environment:

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache OPENBLAS_NUM_THREADS=1 uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_vae_20261010/run.py
UV_CACHE_DIR=/private/tmp/starccato_uv_cache MPLCONFIGDIR=/private/tmp/wdm_mpl uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_vae_20261010/summarize.py
```

- Completed fits can be reused only when the frozen protocol, code and feature hashes match. `--stage prepare`, `--stage train` and `--stage assess` run individual stages.
- Report every seed/objective. This is a fixed-budget compression screen, not an exhaustive architecture or convergence result.
