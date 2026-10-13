# WDM template bank — 10 October 2026

- **Status:** existing `wdm_transform` 0.5.0 JAX implementation reused; numerical parity and first sparsity comparison completed.
- **Question:** does a sparse signed-coefficient bank save storage or scoring cost, and can learned compression improve it?
- **Scope:** source-only development preflight. No real-noise search scores, throughput measurement or new WDM-VAE training.
- **Follow-up:** [direct WDM-VAE training](WDM_VAE_investigation.md) is a separate experiment; this page retains the completed preflight.

## JAX checks passed

- NumPy/JAX forward transforms agree within `2.8e-16` relative; inverse errors are below `1.1e-13`.
- White-Gaussian finite-bank log Bayes factors agree with Fourier within `1.3e-14`; the fractional-shift check agrees within `2.0e-14`.
- Native JAX gradients and the arbitrary-cotangent adjoint check pass; no custom gradient is needed for this control.
- Keep independent edge coordinates: packed DC/Nyquist entries repeat. Dropping them is not a complete-space parity test.
- These checks validate normalization/differentiability under white noise, not colored-noise adequacy.

## First storage/fidelity comparison

- **Data:** same 1,065 training and 194 EOS-disjoint development-heldout waveforms; sealed final data untouched.
- **Setup:** tapered physical waveforms in a 0.5 s signal frame; two WDM tilings; one archived calibration PSD, 300–800 Hz.
- **Storage:** float32 values plus coefficient locations; round sparse values/PCA basis and coordinates to float32 before scoring. Sparse K32/64/128 and PCA artifacts were materialized locally to verify payload counts.

| Representation | Bank payload | Median mismatch | 90th percentile |
|---|---:|---:|---:|
| Exact weighted PCA32 | 190,044 B | 0.00054 | 0.00700 |
| Per-template WDM K32 | 204,480 B | 0.07080 | 0.13904 |
| Per-template WDM K64 | 408,960 B | 0.01636 | 0.03179 |

- WDM rows use the 7.8125 ms × 64 Hz tiling. All fixed K values, both tilings, shared masks, PCA4/8/16/32 and six existing VAE seeds are retained.
- **Finding:** at comparable byte budgets, these sparse WDM rules are less faithful than weighted PCA32. This does not measure search speed or exclude better support rules.
- Higher K can improve tails at higher cost: per-template K192 uses 1.23 MB and has maximum mismatch 0.00175, versus PCA32's 0.0332. Shared K256 achieves smaller central mismatch but loses coverage near the timing guard; all curves/shift checks are retained.
- Masks/top-K favor full physical energy; shared masks use training-only energy over five guarded shifts. This is not PSD/band-optimized sparsity. Weighted PCA is fitted to this single reference metric.
- Existing VAEs were trained in time with a different loss. They are baselines, not WDM-trained VAEs; this comparison does not isolate architecture from training metric.
- Invert sparse coefficients, then apply the same Fourier weights. Out-of-band residual and full waveform error are reported separately from band mismatch.
- Zero-band predictions are explicitly flagged and assigned mismatch 1; do not interpret overlaps obtained by normalizing FFT roundoff.

![WDM storage and fidelity comparison](images/wdm_bank_20261010/comparison.png)

## Next for the paper

- Test band/PSD-aware sparsity against the same weighted PCA; declare its dependence on the chosen metric.
- Benchmark actual scoring/delay cost against PCA sufficient-statistic scoring, and validate covariance/PSD treatment before real-noise rankings.
- A general arrival-time shift is not a coefficient-image roll. The five-shift mask diagnostic does not establish an efficient delay operator.
- A future WDM VAE should generate signed coefficients with normalized transform/loss units and compete at matched total bytes.
- Complete coefficients with correct covariance preserve the likelihood. WDM templates already have precedent; the paper contribution would be demonstrated compression and search-statistic fidelity.

## Inspect and reproduce

- Local code: `starccato_lvk/studies/wdm_bank_20261010/`; results: `starccato_lvk/out_wdm_bank_20261010/`.
- [Protocol](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/wdm_bank_20261010/PROTOCOL.md), [white-noise checks](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/wdm_bank_20261010/parity_probe.json), [summary](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/wdm_bank_20261010/summary.json). Wiki assets exclude waveform/coefficient arrays.
- Sources: [differentiable WDM implementation](https://arxiv.org/abs/2606.20269), [noise covariance](https://arxiv.org/abs/2511.10632), [sparse LISA templates](https://arxiv.org/abs/2609.28316); LISA gains are not a measured CCSN speedup.
- Related: [compressed-bank pilot](Compressed_bank_investigation.md), [lab notebook](lab_notebook.md).
