# Banks and compression

[Home](https://github.com/starccato/starccato_lvk/wiki/Home) · [Lab notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook)

Finite-bank compression, storage, waveform fidelity and scoring checks.

Each section retains the original dated study and its figures, results, limitations and reproduction links.

- [VAE as a compressed search bank — 10 October 2026](#compressed-search-bank)
- [WDM template bank — 10 October 2026](#wdm-template-bank)

---

<a id="compressed-search-bank"></a>

## VAE as a compressed search bank — 10 October 2026

- **Question:** can a VAE compress a fixed CCSN template bank while preserving candidate ranking?
- **Control:** keep the same template identities, weights, source split and nuisance priors; change only the reconstructed waveforms.
- **Status:** 96-case development comparison completed. Compression is measured; search performance is **not validated** because real-noise conditioning and six numerical cases failed.
- **Scope:** targeted candidates with supplied time/sky, historical O3b data and synthetic coherent injections. This does not measure a full-search false-alarm rate.

<a id="compressed-search-bank-what-is-being-compared"></a>

### What is being compared

- **Bank:** 1,065 training Richers waveforms, each with weight `1/1065`.
- **Methods:** original waveforms; exact training-only PCA4/8/16/32; VAE4/8 at all three existing training seeds.
- **Injections:** original development-heldout waveforms from EOS groups absent from training; no reconstruction is used as injection truth.
- **Cases:** 16 source-disjoint archived episodes; 8 calibration and 8 evaluation, each with noise, real blip and network-SNR4/6/8/12 injections.
- **Network:** H1/L1 time-slid real-noise pairs; known sky, inferred arrival time and polarization. The source family has zero cross polarization.
- **Score:** log Bayes factor of the finite signal bank versus Gaussian noise. Exact template-index sum, analytic signed-amplitude integral, normalized time/polarization quadrature.
- **Fair amplitude:** normalize every shape after the same localized taper; apply the same physical amplitude prior. Catalogue amplitude variation is discarded in this shape control.
- **Reserved:** the frozen final waveform and noise evaluation remain unopened.

<a id="compressed-search-bank-the-first-smoke-caught-a-conditioning-failure"></a>

### The first smoke caught a conditioning failure

- A raw rectangular 4 s L1 noise segment had band power **1,133 times** its Gaussian expectation; its signal/noise scores were **211–337 nats** across banks.
- Independent Fourier calculations confirmed the products. Low-frequency endpoint leakage drove the excess: the removed low-frequency component reproduced the large matched-filter peak.
- A tapered check returned the band power close to expectation. The failed raw-window scores are preserved locally and excluded from the corrected comparison.
- **Repair for this bounded pilot:** high-pass the complete acquired strain at 50 Hz before extracting the segment; include the zero-phase filter response in templates and PSDs. All methods receive identical conditioning.
- **Remaining limitation:** the rectangular, fixed-PSD periodic Gaussian model is an approximate ranking target for real data. Tapered full covariance and PSD uncertainty still need a publication-grade follow-up.
- The high-pass repair did **not** solve the full cohort: 7/32 labelled-noise detector segments still had band power >10 times expectation; the worst reached **59,310 times**. No episode was excluded.
- Independent tapered checks on three bad segments returned power close to expectation. Full-covariance checks retaining every eighth native frequency bin gave whitened power/expected power **1.08–1.25**, with solve residuals below `1.7e-15` and no covariance jitter. These are likelihood checks, not a scored search.
- **Native-band follow-up:** a tapered full-covariance probe on one pair completed in 3.5 seconds. Independent Gaussian controls gave norm/expected-norm **1.0025/0.9990**, but actual H1/L1 noise gave **2.26/1.49**. Thinning hid some mismatch; full covariance alone does not validate the saved-PSD model. See the [fixed-nuisance probe](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/covariance_fixed_probe.json).

<a id="compressed-search-bank-storage-already-measured"></a>

### Storage already measured

| Bank | Float32 decoder/basis + bank coordinates | Reduction from original |
|---|---:|---:|
| Original | 1,733,820 bytes | 1× |
| PCA4 | 25,180 bytes | 68.9× |
| PCA8 | 48,732 bytes | 35.6× |
| PCA16 | 95,836 bytes | 18.1× |
| PCA32 | 190,044 bytes | 9.1× |
| VAE4 | 261,612 bytes | 6.6× |
| VAE8 | 279,676 bytes | 6.2× |

- Static VAE deployment needs the decoder and stored latents; it does not need the encoder. Shared template labels/weights cancel in this comparison.
- The VAE compresses the original bank, but **PCA32 is smaller at this bank size**. VAE4/8 first beat PCA32 storage at 1,705/1,999 templates for these architectures.
- Caching decoded waveforms or FFTs consumes additional memory. Low latent dimension does not imply a faster search.

<a id="compressed-search-bank-heldout-waveform-fidelity"></a>

### Heldout waveform fidelity

| Reconstruction | Median PSD mismatch | 90th percentile |
|---|---:|---:|
| PCA4 | 0.1079 | 0.8267 |
| PCA8 | 0.0902 | 0.6776 |
| PCA16 | 0.0546 | 0.3487 |
| PCA32 | 0.0193 | 0.1412 |
| VAE4, three seeds | 0.0617–0.0632 | 0.6025–0.6615 |
| VAE8, three seeds | 0.0528–0.0562 | 0.4979–0.5874 |

- Actual H1/L1 PSD and injected antenna factors; sign optimized at fixed time. The same 194 development-heldout waveforms are reused across 16 PSD pairs, so these quantiles are descriptive.
- VAE4 improves the typical mismatch over PCA4. **PCA32 is more faithful, has smaller tails and uses fewer total bytes** than either tested VAE.
- Whole-bank warm decoding: about **0.37–0.41 ms for VAE**, **0.09–0.10 ms for PCA** on this local machine. These timings exclude setup/FFT/scoring and do not measure full-search throughput.

![Compression and heldout fidelity](images/compressed_bank_20261010/compression.png)

<a id="compressed-search-bank-ranking-and-numerical-checks"></a>

### Ranking and numerical checks

- **96 cases × 11 banks = 1,056 scores**, completed in about 7.1 minutes locally.
- **90/96 cases** passed the 0.01-nat grid-refinement tolerance for every bank. All six failures belong to the severely contaminated `L1_1260889000` episode; they are retained.
- Separately calibrated thresholds gave an apparent 1/8 detections at every SNR for every bank. **Every apparent detection came from that invalid episode. These counts cannot establish recovery or equivalence.**
- Independent amplitude/weight tests, training-only PCA replay, physical Fourier products, filter propagation and normalized polarization checks passed. The two declared weak-partner checks also passed offset-grid repeats.
- Source/archive/code/result hashes and paired denominators were independently verified; all three VAE seeds are retained. The sealed final evaluation remains reserved.
- [Full diagnostic plot](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/summary.png), [machine-readable summary](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/summary.json).

<a id="compressed-search-bank-what-would-support-the-paper"></a>

### What would support the paper

- Show preserved original-bank ranking at useful total storage/cost, against stronger PCA as well as matched dimensions.
- Use enough independent calibration/evaluation backgrounds to resolve the operating point; 8 evaluation episodes are only a feasibility check.
- **Next experiment:** validate tapered full covariance **and PSD/noise-scale treatment** on stationary noise controls, then rerun this fixed bank control. After that, add a coherent-versus-detector-local glitch denominator.
- Keep continuous VAE-prior evidence and posterior sanity as separate extensions. This finite-bank control does not validate a Gaussian latent prior.
- **Representation follow-up:** [WDM template-bank preflight](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression#wdm-template-bank); JAX parity checks pass, while sparse WDM does not beat weighted PCA32 in the first single-PSD storage/fidelity comparison. Search cost remains unmeasured.

<a id="compressed-search-bank-reproduce-and-inspect"></a>

### Reproduce and inspect

- Local protocol/code: `starccato_lvk/studies/compressed_bank_20261010/`.
- Local results and failed-smoke archive: `starccato_lvk/out_compressed_bank_20261010/`.
- [Evidence index](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/evidence_index.md), [Protocol](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/PROTOCOL.md), [verification](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/study_verification.json), [independent audit](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/independent_audit.json), [fidelity CSV](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/fidelity_summary.csv), [storage CSV](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/storage_summary.csv).
- Run from `starccato_lvk`: `uv run --no-sync python studies/compressed_bank_20261010/run.py`, then `uv run --no-sync python studies/compressed_bank_20261010/summarize.py`.
- Production models/inference and the manuscript are unchanged; no cluster execution.
- Related: [regularisation and posterior investigation](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#vae-regularisation), [lab notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook).

---

<a id="wdm-template-bank"></a>

## WDM template bank — 10 October 2026

- **Status:** existing `wdm_transform` 0.5.0 JAX implementation reused; numerical parity and first sparsity comparison completed.
- **Question:** does a sparse signed-coefficient bank save storage or scoring cost, and can learned compression improve it?
- **Scope:** source-only development preflight. No real-noise search scores, throughput measurement or new WDM-VAE training.
- **Follow-up:** [direct WDM-VAE training](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-wdm-vae) is a separate experiment; this page retains the completed preflight.

<a id="wdm-template-bank-jax-checks-passed"></a>

### JAX checks passed

- NumPy/JAX forward transforms agree within `2.8e-16` relative; inverse errors are below `1.1e-13`.
- White-Gaussian finite-bank log Bayes factors agree with Fourier within `1.3e-14`; the fractional-shift check agrees within `2.0e-14`.
- Native JAX gradients and the arbitrary-cotangent adjoint check pass; no custom gradient is needed for this control.
- Keep independent edge coordinates: packed DC/Nyquist entries repeat. Dropping them is not a complete-space parity test.
- These checks validate normalization/differentiability under white noise, not colored-noise adequacy.

<a id="wdm-template-bank-first-storagefidelity-comparison"></a>

### First storage/fidelity comparison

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

<a id="wdm-template-bank-next-for-the-paper"></a>

### Next for the paper

- Test band/PSD-aware sparsity against the same weighted PCA; declare its dependence on the chosen metric.
- Benchmark actual scoring/delay cost against PCA sufficient-statistic scoring, and validate covariance/PSD treatment before real-noise rankings.
- A general arrival-time shift is not a coefficient-image roll. The five-shift mask diagnostic does not establish an efficient delay operator.
- A future WDM VAE should generate signed coefficients with normalized transform/loss units and compete at matched total bytes.
- Complete coefficients with correct covariance preserve the likelihood. WDM templates already have precedent; the paper contribution would be demonstrated compression and search-statistic fidelity.

<a id="wdm-template-bank-inspect-and-reproduce"></a>

### Inspect and reproduce

- Local code: `starccato_lvk/studies/wdm_bank_20261010/`; results: `starccato_lvk/out_wdm_bank_20261010/`.
- [Protocol](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/wdm_bank_20261010/PROTOCOL.md), [white-noise checks](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/wdm_bank_20261010/parity_probe.json), [summary](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/wdm_bank_20261010/summary.json). Wiki assets exclude waveform/coefficient arrays.
- Sources: [differentiable WDM implementation](https://arxiv.org/abs/2606.20269), [noise covariance](https://arxiv.org/abs/2511.10632), [sparse LISA templates](https://arxiv.org/abs/2609.28316); LISA gains are not a measured CCSN speedup.
- Related: [compressed-bank pilot](https://github.com/starccato/starccato_lvk/wiki/Banks_and_compression#compressed-search-bank), [lab notebook](https://github.com/starccato/starccato_lvk/wiki/lab_notebook).
