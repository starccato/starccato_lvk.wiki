# WDG glitch-bank and PCA/VAE development pilot

13 October 2026. The candidate pipeline is implemented and tested. It does not yet establish a useful search replacement for SMEE.

- **Question:** raw Gravity Spy strain → signed Gaussian-Wilson denoising → physical glitch bank → PCA/VAE compression → evidence on original data.
- **Completed:** 97 O3a training and 25 historical development-validation events; eight independent calibration-noise contexts; 768 analytic recovery cases; 72 VAE fits and 16 exact compression-PCA controls; 2,690 original-observation evidence cases. No final/evaluation strain or waveform pool was opened.
- **Main result:** stronger PCA is more faithful and compact than the tested dense VAEs. Local WDG improves some conditioned recovery measures, but has greater effective capacity and worse low-SNR/noise-weighted controls.
- **Blocking scientific result:** the empirical glitch bank frequently classifies the unseen analytic pulse as signal. Compression does not repair that coverage failure. Coherent network classification, operational FAR, evolving-within-segment noise and published SMEE reproduction remain untested.

## What each result means

- **Extraction recovery:** six analytic glitch families, both signs, fractional arrival offsets and SNR4/8/16/32 in separate real and matched Gaussian backgrounds. Truth crops are fixed; noisy peak-location performance is untested. At SNR16 in real confirmation noise, whitened relative squared error is 0.556 for global PCA8, 0.200 for local WDG4 and 0.244 for local WDG8. The corresponding primary stationary PSD-weighted diagnostic favors global PCA8: about 1.06 versus 5.40 for local WDG4. This short-grid norm is distinct from the native-covariance evidence model.
- **Capacity controls:** local4/8 have conditional traces about 91/144, rather than 4/8 global degrees of freedom. The separately declared PCA64/96 follow-up retains the same cases and old banks; rank96 is still smaller than local8's trace. This is not an exactly capacity-matched local/global comparison.
- **Extraction variance:** four offset quiet crops come from each conditioned 4 s frame, with partial overlap. Their smoothed diagonal coefficient-power estimate is an algorithmic regularizer, not independent noise samples, a fitted evolving PSD or a transient-masked covariance estimate. Long glitch tails can contaminate those crops.
- **Physical support:** whitening inversion is performed on the original 4 s grid. Cropping the denoised patch imposes an explicit source-only loss floor. Median full-synthesis energy outside the 0.5 s bank is about 51–53% for the selected targets; this includes inverse-filter noise/tails and is not the fraction of clean glitch energy lost. Bank templates are point estimates; extraction uncertainty is not marginalized.
- **Signal overlap:** local denoisers retain more added CCSN response than PCA8, and stronger PCA retains more too. The test measures linear denoiser response, not proven astrophysical signal removal. Inference uses original observations and a separate joint signal/glitch reference.
- **Compression:** physical time/Meyer/Gaussian VAE4/8, beta0/1 and two seeds were fitted first (48 fits). The separately frozen shape follow-up factors out teacher hRSS and fits VAE8 with the same domains/objectives/seeds (24 fits). All receive 8,000 updates; earliest deterministic validation minima select checkpoints. That fixed budget does not prove convergence. All negative raw-bank results remain visible.
- **Shape fidelity:** global PCA32's validation reference-PSD residual is 0.0102 versus Gaussian beta1 VAE8's 0.2269–0.3240; local-target values are 0.0510 versus 0.2510–0.2513. These compare surrogate predictions with estimated teacher templates, not clean truth. No surrogate output is renormalized.
- **Cost:** physical shape deployments use 145,472 B for PCA16, 282,752 B for PCA32 and 553,380 B for each VAE8, including the 97 original-event coordinates. Optional score caches add 2,184/8,456/33,288 B. Warm cached 4,096-draw scores take about 0.09/0.23/1.18–1.23 ms on this CPU. The shared reference operator is another 16.3 MB in float64; setup/JIT and decoder storage are reported separately. These synthetic score probes are not a search-throughput or continuous-prior benchmark. Direct WDG exports have their own precision/storage manifest.

## Original-observation inference

- **Noise model:** native 4 s PSD → time covariance → actual 0.5 s crop/mean/taper/FFT observation operator. Using the interpolated short-grid PSD as a periodic crop covariance is incorrect for this control. Every hypothesis uses the same observed-data measure and covariance; Gaussian coefficients are not independent pixels.
- **Prior:** 97 equal glitch-event indices or 32 equal CCSN indices, 33 equal native zero-filled shifts and a proper signed Gaussian physical hRSS amplitude prior. Amplitude is analytically marginalized; the finite index/arrival sum is exact. VAE coordinates only label the reconstructed empirical bank. No continuous latent evidence is calculated.
- **Coordinate control:** Fourier and complete supported WDG log Bayes factors agree within 1.27e−11 nat. The independent audit additionally checks actual template transformation. Coordinate parity supplies no intrinsic detection gain.
- **Gaussian controls:** 256 independent full-length draws over eight saved PSDs; calibration and confirmation use four disjoint PSD groups each. Morphologies/SNRs share paired noise. One held-out development CCSN and one analytic pulse are illustrative conditions, not a population.
- **Noise checks:** Gaussian mean whitened power 502.72 for rank502. Eight real calibration crops have power/rank 0.855–1.111, inside the declared diagnostic interval. These checks do not validate a search background or PSD uncertainty.
- **Acceptance:** separate thresholds accept 12/128 calibration-noise draws. With the original CCSN numerator, original global/local glitch banks accept 6/128 confirmation noise, 121/128 CCSN SNR6 and 128/128 or 118/128 analytic glitches at SNR20 **as signal**. PCA/VAE versions retain this problem. Counts and descriptive intervals apply only to these fixed conditions.
- **Real-event comparison:** the 25 validation crops were selected around observed peaks and have historical exposure; 97 training observations self-match their bank. Scores and paired compression deltas are conditional diagnostics. Large high-percentile evidence changes remain visible, even when median changes are small.
- **Conditional evidence fidelity:** for PCA32, real validation median/p90-absolute logBF changes are +0.18/9.00 nat against the original global bank and +3.66/43.66 nat against the local bank. Gaussian VAE seeds have p90-absolute changes 11.30–17.74/35.09–45.69 nat. These are reconstructed model changes, distinct from numerical coordinate parity; neither small median error nor low target MSE establishes interchangeable evidence.
- **Post-run real diagnostic:** applying the unchanged Gaussian-calibrated thresholds with the original CCSN numerator accepts 5/25 or 8/25 real validation blips as signal for original global/local banks. Gaussian VAE seeds give 6–8/25 or 9–14/25; time VAE gives 13–15/25 or 13–17/25; PCA32 gives 6/25 or 4/25. The original models also accept 2/8 or 3/8 real-noise crops. Those small conditional counts are not real-background calibration, despite passing the power diagnostic. `real_observation_acceptance.csv` retains all 66 model pairs; thresholds/models are not retuned.
- **Joint reference:** two Gaussian amplitudes retain signal–glitch cross terms. Arrivals are fixed to truth; this is separate from the 33-shift single-bank screen. It does not establish full joint search marginalization.

## Reproduction and artifacts

- Read [PROTOCOL.md](PROTOCOL.md), [DATA.md](DATA.md), [COMPRESSION.md](COMPRESSION.md), [SHAPE_COMPRESSION.md](SHAPE_COMPRESSION.md), [SCORING.md](SCORING.md) and [WDG_CODEC.md](WDG_CODEC.md). Protocol and shape/scoring freezes precede the corresponding outcomes. Capacity controls and deployment exports are explicitly later follow-ups.
- Local output: `starccato_lvk/out_wdg_glitch_bank_20261013/`; strain, model parameters, predictions and bank archives stay local. Small scalar results, figures, source snapshots and audits are copied to the linked wiki bundle.
- Source/data/role hashes are checked by every stage. Raw data preparation, inverse conditioning, denoising projections, recovery replay, training-only PCA optima and all selected checkpoints were independently checked. See `audit.json`, `compression_independent_checks.json`, `shape_compression_independent_checks.json` and the evidence/codec independent audits.
- Precision failure is preserved: float32 direct/cache scores differed by 0.010696 nat against the unchanged 0.01 nat gate. Float32 hidden layers with float64 final-affine/operator/cache scores pass. Distinct association, quantization and published-waveform drifts are recorded separately.
- Direct physical WDG banks/generators are complete: all 44 archives pass independent packing/synthesis checks; all 20 float64 shape generators × 25 real validation cases differ from exact published finite-bank evidence by at most 5.10e−5 nat. This arithmetic fidelity does not repair the much larger surrogate-versus-original model differences. Float32 candidate codecs have stationary probe coverage only. See `wdg_codec/completion.json`, `independent_replay.json` and `packing_clarification.json`.
- Initial data-schema/audit failures and two evidence JSON-serialization failures are preserved. The final evidence replay agrees with first numerical tables within 2.73e−12; counts/thresholds and joint values are unchanged.
- Preparation and reporting use existing local development inputs. Acquisition is not timed. Denoising took about 3.50 s; summed raw-fit wall times about 253.7 s; shape workflow about 135.6 s; evidence screen about 23.76 s including setup and both-coordinate controls. These stages have different timing boundaries and must not be treated as an optimized search benchmark.

From `starccato_lvk/`, with the installed environment and the recorded local input archives available:

```bash
export UV_CACHE_DIR=/private/tmp/starccato_uv_cache
export PYTHONPATH=/Users/avi/Documents/projects/wdm/wdm_transform/src
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/starccato_mpl
uv run --no-sync python studies/wdg_glitch_bank_20261013/data.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/denoising.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/recovery.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/audit.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/capacity_controls.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/train_banks.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/shape_training.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/bank_scoring.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/evidence_audit.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/wdg_codec.py
uv run --no-sync python studies/wdg_glitch_bank_20261013/report.py
```

- Scripts use frozen default output paths. Preserve the recorded outputs before a full replay; existing fit files are reused only after identity checks. Hashes identify the completed run, rather than promising ZIP-byte-identical regenerated archives across environments. WDM and reused model/geometry modules were read-only; production likelihood/dependencies were not changed.

## Next experiment toward a paper

- Build broader class-stratified glitch banks on designated training events; test likelihood coverage before tuning compression. Do not add the failed analytic example to a bank and call the resulting retest blind validation.
- Retain longer support, model extraction uncertainty, and test estimated PSDs that evolve within a candidate. Compare full covariance with a diagonal approximation at declared error budgets.
- Freeze PCA16/32 and VAE challengers, physical priors, coherent/incoherent/joint hypotheses and thresholds before new background/source evaluation. Use independent livetime for FAR and varied source/glitch morphologies for sensitivity.
- Add long 3D CCSN families and both polarizations; reproduce a specified published SMEE baseline. A useful alternative may be efficient PCA-based inference with explicit glitches; VAE earns inclusion through measured fidelity, cost or calibrated discrimination gains.
