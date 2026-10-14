# WDG glitch-bank pilot: evidence bundle

13 October 2026. [Short results page](https://github.com/starccato/starccato_lvk/wiki/Glitch_models#wdg-glitch-bank) · [Detailed methods, scope and reproduction](source/README.md) · [Snapshot checksums](SHA256.json).

- 97 training/25 historical development-validation O3a blips; eight separate calibration-noise contexts. Data/PSD/episode overlap checks pass. No final/evaluation waveform or strain pool was used.
- **Main result:** exact PCA16/32 beats the tested dense VAE compression. The original empirical glitch bank often misclassifies an unseen analytic pulse as signal. That coverage problem blocks a search-performance claim.
- This bundle contains figures, scalar tables, source snapshots and hashes. Strain, bank coefficients, decoder parameters, predictions, full per-case evidence/joint tables and preserved failed attempts stay in `starccato_lvk/out_wdg_glitch_bank_20261013/`.

## Denoising and recovery

![Known-truth recovery: metric dependence and stronger controls](recovery.png)

- Top: whitened relative squared error; bottom: primary short-grid stationary PSD-weighted diagnostic. Fixed true crop, separate confirmation backgrounds. Local WDG has more effective capacity and performs worse at low SNR and in the physical weighted control.
- [Recovery medians](confirmation_recovery_summary.csv), [all recovery scalars](recovery.csv), [stronger PCA64/96 and capacity controls](capacity_controls.json), [source-only extraction floors](source_floors.csv), [CCSN response](overlap.csv), [independent audit](audit.json).
- Source-only loss floors, inverse-filter tails and noisy teacher estimates remain separate from surrogate compression. Noise covariance approximations used during extraction are not reused as independent-pixel likelihoods.

![First three validation blips: conditioned WDG coefficient power](real_glitch_views.png)

- Same event/crop order for every method; no visual selection. Power is divided by estimated extraction variance. White inactive edge slots contain no coordinate. These are conditioned extraction views, rather than the unwhitened physical-bank coefficients.

## Compression and cost

![Shape compression compared with PCA](compression_shape_fidelity_cost.png)

- Each VAE marker is one seed/objective; latent8, beta0/1 and common time/Meyer/Gaussian training. PCA uses the identical training-only sources. The 25 development events select VAE checkpoints and supply these residuals; they are not a fresh holdout. Teachers remain noisy/reference-denoised estimates; no surrogate renormalization removes amplitude error.
- [Shape fidelity](compression_shape_summary.csv), [physical deployment/cached-score cost](compression_shape_costs.csv), [original raw-bank comparison](compression_fidelity_cost.png), [raw fidelity](compression_summary.csv), [raw costs](compression_costs.csv).
- Model payload includes the original 97 event coordinates, but excludes encoder/training state. Optional caches and shared operator are explicit. Direct WDG deployment has separate precision/storage reporting; these physical float32 payloads must not be confused with float64 WDG archives.
- [Raw independent checkpoint/PCA checks](compression_independent_checks.json), [shape checks](shape_compression_independent_checks.json), [preserved float32 score-gate failure](compression_float32_score_failure.json), [shape freeze](shape_compression_freeze.json).

## Signed WDG deployment

- Two signed physical training banks, 97 event indices each; 20 direct shape generators (PCA4/8/16/32 and beta1 VAE8 across three domains/two seeds). The VAE final affine and PCA basis are pretransformed, so generation needs no per-draw inverse. No coefficient sparsity or novel latent prior is claimed.
- [Archive identities and per-array bytes](wdg_codec/manifest.json), [separate parameter/index accounting](wdg_codec/storage_accounting.json), [physical alignment/conditioning provenance](wdg_codec/provenance.json), [precision/replay checks](wdg_codec/checks.json).
- [Loading/generation API, units and packing](source/WDG_CODEC.md).
- [Independent codec replay](wdg_codec/independent_replay.md), [all replay checks](wdg_codec/independent_replay.json), [completion](wdg_codec/completion.json), [edge-slot clarification](wdg_codec/packing_clarification.json). All 44 archives pass; all 20 float64 generators × 25 real validation observations reproduce the exact published finite bank within 5.10e−5 nat under the native covariance. Float32 candidates have only the separately declared stationary probe coverage.
- Float64 payloads: physical bank 1.596 MB, PCA16 generator 0.291 MB, PCA32 0.560 MB, VAE8 1.084 MB; shared alignment adds 27,345 B. Float32 candidates are retained with their separate precision checks. Archive bytes differ from tensor payload; caches are extra. These sizes differ from the physical float32 deployments above.
- All coefficients/models remain local under `out_wdg_glitch_bank_20261013/wdg_codec/`. The bank is an extraction point estimate, without propagated uncertainty. Generator code/index arrays preserve a finite empirical prior; Gaussian timing draws do not validate a continuous latent distribution.

## Original-data evidence

![Conditional confirmation counts; glitch acceptance is a false classification](evidence_acceptance.png)

- Proper finite event/arrival priors and one Gaussian physical amplitude integral. The observation is original strain; its native 4 s PSD is projected through the actual short crop/mean/taper. Fourier/WDG parity holds with full supported covariance.
- [All 22 glitch versions and limitations](evidence_screen/README.md), [all 660 acceptance rows and descriptive intervals](evidence_screen/acceptance.csv), [paired compression changes](evidence_screen/paired_differences.csv), [prior norms/morphology coverage](evidence_screen/prior_predictive.csv), [noise-power diagnostics](evidence_screen/noise_audit.csv).
- [Post-run real-observation counts](real_observation_acceptance.csv): apply the existing Gaussian thresholds unchanged to all 66 model pairs. Original global/local models accept 5/25 or 8/25 validation blips and 2/8 or 3/8 real-noise crops as signals. Historically exposed/peak-selected observations and eight noise crops cannot establish a real-data FAR; these are conditional diagnostics.
- [Frozen scoring plan](evidence_screen/plan.json), [numerical controls](evidence_screen/controls.json), [summary](evidence_screen/summary.json), [completion identities](evidence_screen/completion.json), [failed-attempt numerical replay](evidence_screen/replay_check.json).
- [Independent evidence audit](evidence_independent_audit.md), [full replay/provenance](evidence_independent_audit.json), [all count/delta-table audit](evidence_table_audit.json). The independent dense native-crop replay differs by at most 1.36e−6 nat: below the 0.01 nat gate, above the 1e−8 aspiration. Its actual NumPy WDG template/observation check agrees within 4.27e−13 nat.
- Confirmation uses four fixed PSDs and 128 paired Gaussian draws per condition, with one morphology per class. Original real-event crops are peak-selected and historically exposed. Joint evidence keeps cross terms but fixes arrivals at truth. Neither these counts nor eight real-noise power checks establish operational FAR or a calibrated population search.

## Reproduction

- [Frozen extraction protocol](source/PROTOCOL.md), [data](source/DATA.md), [raw training](source/COMPRESSION.md), [shape follow-up](source/SHAPE_COMPRESSION.md), [scoring](source/SCORING.md), [run commands and paper gates](source/README.md).
- [Acquisition/preprocessing manifest](data_manifest.json), [bank freeze](bank_freeze.json), [denoising](denoising.json), [recovery](recovery.json), [report provenance](report.json). Reused geometry/model sources are under `reused_source/`; the transform package remains an external read-only dependency.
- The scalar snapshot can be inspected independently. Full numerical replay also requires the local archives identified by their original hashes; this export does not contain detector strain or model arrays.
