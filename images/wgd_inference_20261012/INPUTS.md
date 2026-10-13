# Existing inputs for Gaussian-window inference

- Read-only inventory; no fitting, scoring, downloads, evaluation strain or sealed final waveform access.
- **Runtime:** existing LVK UV environment has Flax, NumPyro, Dynesty, JAXNS and JAX. Import updated WDM source with `PYTHONPATH`; disable bytecode writes. No install needed.
- **Source splits:** 1065 training / 177 checkpoint / 194 development waveforms; source names and EOS disjoint. All source templates have 407 samples.
- **Signal models:** frozen VAE4/8 seeds 0/1/2; exact training-only Gaussian and bounded uncentered PCA4/8/16/32. All model hashes verified; Gaussian PCA basis replayed on training data only.
- **Glitch control:** grouped O3a PCA8 with Gaussian coefficients, 512-sample peak-centered core. Grouped VAE5 seed0 is available but differs from shipped VAE5 seed2; use explicit artifact paths. The original loader standardizes waveform rows before fitting.
- **Support:** at 4096 Hz, 407-sample source and 512-sample glitch templates fit inside 0.5 s / N2048 plus narrow timing/delay guards; preserve the fractional signal grid offset.
- **Cases:** first H1/L1 calibration host assignments; noise, real blip, signals at SNR 4/8/16 and signal8 + blip each. Both source examples are heldout HSIUF; these cases do not cover the full population. No outcome-based selection.
- **Donors:** preserve source GPS, virtual GPS, lags, original amplitude and per-category PSD. The partner donors are shifted backgrounds, not simultaneous physical noise. DQ values are retained in JSON.
- **Glitch training overlap:** 97 train / 25 validation O3a events; neither proposed calibration episode nor its donors match any grouped training/validation detector + GPS identity.
- **Compute:** a frozen 48-run two-case initial matrix is practical; the 480-run full all-seed matrix plus extra hypotheses can require hours. Measure the actual likelihood first; preserve incomplete runs and fixed caps.

| Episode | Host | Source waveform | Inherited response label | Archive hash |
|---|---|---|---|---|
| H1_1258965492 | H1 | A467w3.00_HSIUF | weak partner | `5c746676d34fe3582d371fdc7f78f28b4787234b2170514e6cd80f326bf7e6e7` |
| L1_1260008183 | L1 | A300w9.50_HSIUF | balanced-labelled | `31c0282a2d14bc452dbc024ad55f782087370188886d5051d5dac7de2983091b` |

- `input_inventory.json` contains exact model/source paths, hashes, donor intervals/flags, support, priors, package versions and historical development runtime metadata.
- Freeze a new protocol before scoring; this inventory does not validate covariance, evidence accuracy, operational false-alarm rate or VAE prior coverage.
