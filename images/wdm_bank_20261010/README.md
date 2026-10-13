# WDM representation preflight

- **Status:** white-Gaussian parity passed = True; source representation checks passed = True.
- **Scope:** representation only. Search performance, colored-noise likelihood validity and operational speed remain untested.
- **Data:** 1,065 training sources; 194 matched heldout sources. One H1 calibration PSD from `H1_1258965492` weights 300–800 Hz; no strain is used.
- **Storage:** signed unwhitened float32 coefficients plus uint16 locations. Shared support stores its indices once; individual support stores indices per template.
- **Reference:** original 407-sample bank = 1693.2 KiB; dense 2,048-coordinate WDM = 5.03× that payload, due to the padded frame.
- **Controls:** exact training-only weighted PCA4/8/16/32; existing VAE4/8 at seeds 0/1/2. No model was retrained on WDM coordinates.
- **Comparison limit:** PCA was fitted to this PSD; existing VAEs were not. Shared WDM masks use physical training energy, not PSD-optimized support. Results concern these tested representations.
- **Metrics:** fixed-time sign-optimized overlap mismatch; signed residual fractions also retain amplitude loss. Outside-band residual measures reconstruction error; total outside-band power includes the source's original content.
- **Degenerate band:** effectively zero reconstructed reference-band norm gives an undefined overlap; these cases are flagged and assigned mismatch 1 by the runner.
- **Shift guards:** the same 194 sources at five shifts; worst-shift quantile envelopes are descriptive. They do not validate fast delay operations or a sparse likelihood.

![Full representation comparison](comparison.png)

All retained-K curves are shown. The source controls remain separate for every VAE seed:

| Source control | Payload [KiB] | PSD mismatch median / p90 | PSD residual median / p90 |
|---|---:|---:|---:|
| weighted_pca4 | 24.6 | 0.06964 / 0.2882 | 0.1356 / 0.4957 |
| weighted_pca8 | 47.6 | 0.03642 / 0.1908 | 0.07153 / 0.3453 |
| weighted_pca16 | 93.6 | 0.01151 / 0.0894 | 0.0229 / 0.1708 |
| weighted_pca32 | 185.6 | 0.0005395 / 0.007003 | 0.001079 / 0.01396 |
| existing_vae4_s0 | 255.5 | 0.06178 / 0.6073 | 0.134 / 1.008 |
| existing_vae4_s1 | 255.5 | 0.06184 / 0.6609 | 0.1433 / 0.97 |
| existing_vae4_s2 | 255.5 | 0.06325 / 0.5939 | 0.1371 / 0.9823 |
| existing_vae8_s0 | 273.1 | 0.05602 / 0.4911 | 0.1213 / 0.8508 |
| existing_vae8_s1 | 273.1 | 0.05344 / 0.5798 | 0.1224 / 0.9668 |
| existing_vae8_s2 | 273.1 | 0.0534 / 0.5704 | 0.1177 / 0.8974 |

Illustrative shared-mask K256 shift diagnostic; all five shifts reuse the same 194 sources:

| Tiling | Shift [ms] | PSD residual median / p90 / max |
|---|---:|---:|
| nt64_nf32 | -40 | 0.0166 / 0.02215 / 0.04601 |
| nt64_nf32 | -13.173 | 0.0005492 / 0.000655 / 0.0008069 |
| nt64_nf32 | 0 | 0.000358 / 0.0006136 / 0.001102 |
| nt64_nf32 | 3.173 | 0.0004433 / 0.0008248 / 0.001435 |
| nt64_nf32 | 40 | 0.02265 / 0.1892 / 0.4511 |
| nt32_nf64 | -40 | 0.05904 / 0.07669 / 0.1691 |
| nt32_nf64 | -13.173 | 0.01004 / 0.01283 / 0.01427 |
| nt32_nf64 | 0 | 0.006549 / 0.008069 / 0.01494 |
| nt32_nf64 | 3.173 | 0.005918 / 0.007627 / 0.01903 |
| nt32_nf64 | 40 | 0.05619 / 0.1676 / 0.4368 |

- `fidelity_summary.csv`: every support size, tiling and source control; full-space/PSD residuals, mismatch tails and outside-band fractions.
- Local `deployment/` arrays retain representative sparse K32/64/128 and PCA banks; archive size/hash and numerical payload are verified separately.
- `guard_summary.csv`: all five shift-specific quantiles. `guard_envelope.csv`: worst-shift medians/p90s; these are not pooled quantiles.
- `summary.json`: input/code hashes, numerical gates, metric definitions and scope qualifications.
- [Protocol](../studies/wdm_bank_20261010/PROTOCOL.md); `sparsity_probe.json`, `parity_probe.json` and `fidelity.csv` retain the underlying evidence.

Reproduce from the LVK checkout with the existing WDM environment:

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache uv run --no-sync --project /Users/avi/Documents/projects/wdm_psd/wdm_psd python studies/wdm_bank_20261010/summarize.py
```
