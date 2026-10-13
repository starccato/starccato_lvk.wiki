# VAE as a compressed search bank — 10 October 2026

- **Question:** can a VAE compress a fixed CCSN template bank while preserving candidate ranking?
- **Control:** keep the same template identities, weights, source split and nuisance priors; change only the reconstructed waveforms.
- **Status:** 96-case development comparison completed. Compression is measured; search performance is **not validated** because real-noise conditioning and six numerical cases failed.
- **Scope:** targeted candidates with supplied time/sky, historical O3b data and synthetic coherent injections. This does not measure a full-search false-alarm rate.

## What is being compared

- **Bank:** 1,065 training Richers waveforms, each with weight `1/1065`.
- **Methods:** original waveforms; exact training-only PCA4/8/16/32; VAE4/8 at all three existing training seeds.
- **Injections:** original development-heldout waveforms from EOS groups absent from training; no reconstruction is used as injection truth.
- **Cases:** 16 source-disjoint archived episodes; 8 calibration and 8 evaluation, each with noise, real blip and network-SNR4/6/8/12 injections.
- **Network:** H1/L1 time-slid real-noise pairs; known sky, inferred arrival time and polarization. The source family has zero cross polarization.
- **Score:** log Bayes factor of the finite signal bank versus Gaussian noise. Exact template-index sum, analytic signed-amplitude integral, normalized time/polarization quadrature.
- **Fair amplitude:** normalize every shape after the same localized taper; apply the same physical amplitude prior. Catalogue amplitude variation is discarded in this shape control.
- **Reserved:** the frozen final waveform and noise evaluation remain unopened.

## The first smoke caught a conditioning failure

- A raw rectangular 4 s L1 noise segment had band power **1,133 times** its Gaussian expectation; its signal/noise scores were **211–337 nats** across banks.
- Independent Fourier calculations confirmed the products. Low-frequency endpoint leakage drove the excess: the removed low-frequency component reproduced the large matched-filter peak.
- A tapered check returned the band power close to expectation. The failed raw-window scores are preserved locally and excluded from the corrected comparison.
- **Repair for this bounded pilot:** high-pass the complete acquired strain at 50 Hz before extracting the segment; include the zero-phase filter response in templates and PSDs. All methods receive identical conditioning.
- **Remaining limitation:** the rectangular, fixed-PSD periodic Gaussian model is an approximate ranking target for real data. Tapered full covariance and PSD uncertainty still need a publication-grade follow-up.
- The high-pass repair did **not** solve the full cohort: 7/32 labelled-noise detector segments still had band power >10 times expectation; the worst reached **59,310 times**. No episode was excluded.
- Independent tapered checks on three bad segments returned power close to expectation. Full-covariance checks retaining every eighth native frequency bin gave whitened power/expected power **1.08–1.25**, with solve residuals below `1.7e-15` and no covariance jitter. These are likelihood checks, not a scored search.
- **Native-band follow-up:** a tapered full-covariance probe on one pair completed in 3.5 seconds. Independent Gaussian controls gave norm/expected-norm **1.0025/0.9990**, but actual H1/L1 noise gave **2.26/1.49**. Thinning hid some mismatch; full covariance alone does not validate the saved-PSD model. See the [fixed-nuisance probe](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/covariance_fixed_probe.json).

## Storage already measured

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

## Heldout waveform fidelity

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

## Ranking and numerical checks

- **96 cases × 11 banks = 1,056 scores**, completed in about 7.1 minutes locally.
- **90/96 cases** passed the 0.01-nat grid-refinement tolerance for every bank. All six failures belong to the severely contaminated `L1_1260889000` episode; they are retained.
- Separately calibrated thresholds gave an apparent 1/8 detections at every SNR for every bank. **Every apparent detection came from that invalid episode. These counts cannot establish recovery or equivalence.**
- Independent amplitude/weight tests, training-only PCA replay, physical Fourier products, filter propagation and normalized polarization checks passed. The two declared weak-partner checks also passed offset-grid repeats.
- Source/archive/code/result hashes and paired denominators were independently verified; all three VAE seeds are retained. The sealed final evaluation remains reserved.
- [Full diagnostic plot](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/summary.png), [machine-readable summary](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/summary.json).

## What would support the paper

- Show preserved original-bank ranking at useful total storage/cost, against stronger PCA as well as matched dimensions.
- Use enough independent calibration/evaluation backgrounds to resolve the operating point; 8 evaluation episodes are only a feasibility check.
- **Next experiment:** validate tapered full covariance **and PSD/noise-scale treatment** on stationary noise controls, then rerun this fixed bank control. After that, add a coherent-versus-detector-local glitch denominator.
- Keep continuous VAE-prior evidence and posterior sanity as separate extensions. This finite-bank control does not validate a Gaussian latent prior.
- **Representation follow-up:** [WDM template-bank preflight](WDM_template_bank_investigation.md); JAX parity checks pass, while sparse WDM does not beat weighted PCA32 in the first single-PSD storage/fidelity comparison. Search cost remains unmeasured.

## Reproduce and inspect

- Local protocol/code: `starccato_lvk/studies/compressed_bank_20261010/`.
- Local results and failed-smoke archive: `starccato_lvk/out_compressed_bank_20261010/`.
- [Evidence index](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/evidence_index.md), [Protocol](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/PROTOCOL.md), [verification](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/study_verification.json), [independent audit](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/independent_audit.json), [fidelity CSV](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/fidelity_summary.csv), [storage CSV](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/compressed_bank_20261010/storage_summary.csv).
- Run from `starccato_lvk`: `uv run --no-sync python studies/compressed_bank_20261010/run.py`, then `uv run --no-sync python studies/compressed_bank_20261010/summarize.py`.
- Production models/inference and the manuscript are unchanged; no cluster execution.
- Related: [regularisation and posterior investigation](VAE_regularisation_investigation.md), [lab notebook](lab_notebook.md).
