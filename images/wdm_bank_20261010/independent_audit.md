# WDM representation audit — 10 October 2026

- **Verdict:** representation/storage checks pass after explicitly marking predictions with zero analysis-band power. This is not a real-noise or search audit.
- Checked all 1,065 train and 194 evidence-validation identities, source rows and EOS groups against the frozen split manifest: train has 11 EOS groups; heldout HSIUF/SFHx groups are absent from training.
- Independently recomputed both training masks using the NumPy transform; every support index matches. Checked materialized float32 coefficient values and uint16 locations against the source bank.
- All nine recorded source/code hashes, fidelity/mask hashes and 16 materialized deployment artifact hashes match.
- Direct compact DFT at all 251 retained frequencies for heldout IDs 0,1,32,70,100,193 agrees with the embedding FFT within `7.52e-14` relative. The fractional source-grid offset is 237.781554 microseconds.
- Weighted PCA source-basis recovery is algebraically correct; float64 source replay errors are about `1.3e-14`. Quantized PCA32 weighted-Gram error is `3.57e-8`; independent heldout Fourier replay mismatch/residual errors are `2.24e-12`/`2.81e-15`.
- 69 method/tiling groups each contain exactly 194 rows: 13,386 rows total, with no missing or duplicate identities.
- Independent selected sparse/PCA metric replays agree within `2.3e-15`, apart from the original zero-band normalization issue, which was corrected.
- **Correction:** low-K shared masks sometimes retain mathematically zero 300–800 Hz signal. Normalizing FFT roundoff produced arbitrary overlaps. Final results flag 1,428 such rows, all assigned mismatch 1 using prediction/truth band-norm ratio <=1e-24. The masks/K rules did not change.
- Even-N Nyquist interpolation changes at most `9.19e-8` of full source energy; the Nyquist frequency is outside the analysis band. No exact full-shape norm invariance under fractional delays is claimed.
- Masks/top-K optimize unwhitened physical energy, not the reference PSD likelihood metric. Weighted PCA is reference-metric fitted; existing VAEs used a different training loss. Preserve these distinctions.
- Higher K can improve tails at larger storage: per-template K192 uses 1,226,880 B, with median/max mismatch `0.00065166`/`0.001747`. PCA32 uses 190,044 B with median/max `0.00053955`/`0.03317`.
- Shared K256 uses 1,091,072 B and has central median mismatch `0.00017890`; its median PSD residual grows from `0.000358` at zero shift to `0.022648` at +40 ms. Central fidelity does not establish timing coverage.
- Final audited `sparsity_probe.json` SHA256: `aae1066534a8125b3f3c7105141781a3a6cbaa343242d6b412301371ddf64587`.
- No production files or sealed final data were read or modified by these representation checks.
