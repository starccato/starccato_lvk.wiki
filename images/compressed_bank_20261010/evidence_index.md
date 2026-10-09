# Evidence index — compressed bank development pilot

- **Conclusion:** VAE compression is measured; search performance remains unvalidated. All failed cases and strong PCA comparisons are retained.
- **Local study:** `starccato_lvk/studies/compressed_bank_20261010/`.
- **Local outputs:** `starccato_lvk/out_compressed_bank_20261010/`.
- **Main run:** 96 cases, 11 complete 1065-template banks, 1056 scores; only 90 cases pass all-bank quadrature. Real-noise adequacy failed independently.
- **Independent checks:** analytic amplitude quadrature, normalized priors, PCA replay, direct Fourier/filter checks, all input/result hashes, source-block nonoverlap.
- **Native covariance probe:** one exposed development episode, fixed truth time/polarization, Gaussian reference simulation; not a search or posterior validation.
- **Files:** protocol/source scripts, compression figure, full diagnostic figure, summary CSV/JSON, integrity audit, covariance probe. Full weights, waveform arrays and detector strain are excluded.
- **Inputs required to rerun:** existing frozen training and development-validation waveforms, frozen VAE checkpoints, original-calibration O3 archives, and local faithful-pilot helper modules. The copied scripts do not download missing inputs.
- **Raw first-smoke archive:** retained locally under `failed_raw_rectangle/`. Its exact model metadata was recovered, but original byte snapshots of two generated NPZs were not retained; frozen inputs remain available.
- **Checksums:** `asset_sha256.json` lists SHA-256 of every evidence file except itself.
- **Scope:** static bank storage excludes encoder and shared metadata/caches; priors are discrete empirical template weights, not Gaussian VAE latent priors. No production or sealed final-evaluation changes.
