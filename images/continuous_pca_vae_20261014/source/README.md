# Continuous PCA VAE execution record

14 October 2026. [Short wiki findings](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#continuous-pca-vae).
Local run: `starccato_lvk/out_continuous_pca_vae_20261014_v5/`.

## Protocol and data

- **Question:** comparative signal efficiency at 10% mixed-background acceptance. Backgrounds have equal blip/noise and host weights; signals have equal SNR 4/6/8/12 weights. The five-point margin is a practical screen for this archive, with paired 95% intervals and 2,000 grouped bootstrap replicates.
- **Population preserved:** 96 archived two-detector episodes; 96 calibration backgrounds, 96 evaluation backgrounds and 192 injections. Catalogue roles remain 1,065 training, 177 checkpoint validation, 194 evidence development and 269 evaluation waveforms. Catalogue identities, source/PSD intervals, augmentation groups and model hashes were audited.
- **Scope:** known sky, shared plus-only source waveform, amplitude, arrival and Uniform(0, π) polarization. Detector-local glitches have independent times/amplitudes and the same continuous grouped O3a Gaussian PCA8 prior in every arm.
- **Score:** `log B_C − sum_d log[0.5 + 0.5 B_G,d]`, with unit top-level prior odds. The empirical 50:50 background weighting is distinct from these hypothesis weights.
- **Priors:** preserve the prepared faithful native amplitude convention: coherent HalfNormal quotient of the signed Normal prior, scale `1e-22`; signed Normal for local glitches. Preserve ±10 ms time and IG(100,99) noise-scale priors. This is not restoration of the historical log-amplitude campaign. Gaussian PCA coefficients integrate analytically without normalizing individual draws; VAE generation is deterministic with original float32 weights.
- **Selection:** at most two dimensions per family from checkpoint-validation flat-PSD mismatch, with VAE seed chosen by checkpoint MSE then seed ID. Shortlisted: bounded PCA32, Gaussian PCA32, VAE4/seed0, VAE12/seed2. No primary evidence choice is frozen.

[Frozen protocol](PROTOCOL.md) · [Resolved configuration](resolved_config.json) ·
[Audit](audit.json) · [Reuse audit](audit_reuse.csv) ·
[Provenance and identities](provenance.json) · [Selection record](model_selection.csv) ·
[Full representation curves](representation_curves.csv).

## Likelihood correction and limits

- Historical diagonal vs full-window-covariance discrepancies reached **34.7557129 nats**. The corrected metric includes both Fourier quadratures, excluded-frequency PSD leakage, waveform mean removal and time-dependent Gram products.
- The first 33-node Gram grid failed at **0.160826 nat**; 129 nodes still exceeded 0.01 nat. The final prescribed 257-node grid passed the fixed direct checks, with maximum **0.004390516 nat** across eight development cases. Earlier outputs remain local and unchanged; the fourth version was audit-only.
- Independent coloured time-domain simulations passed the covariance controls. The stationary periodic Gaussian model remains an approximation to real detector noise.
- Reference injections cover SNR 4/12 but **both geometries have weak partners**: weak-detector power fractions 0.028915 and 0.000169. Balanced-response evidence validation is still required. These shared episodes/waveforms are not independent population trials.
- The scalar injection table records SNR under the frozen campaign conditioning. It does not establish posterior recovery or a separate covariance-adjusted SNR recalibration.

[Likelihood checks](likelihood_checks.csv) · [Preflight status](preflight.json) ·
[Covariance controls](covariance_controls.csv) · [Injection integrity](injection_integrity.csv) ·
[Checkpoint precision](checkpoint_precision.csv) ·
[Prior-predictive draws](prior_predictive_draws.csv).

## Evidence and cost

The 20 attempts reached four of 48 candidate reference targets. Four integrations
completed: two methods for one H1-local glitch term, one L1-local glitch term and
one coherent Gaussian-PCA32 numerator. No VAE evidence integration completed.

| Same development SNR12 observation | Method | log B | Reported error |
|---|---|---:|---:|
| Local H1 Gaussian PCA8 glitch | JAXNS, 500 live | −0.925207 | 0.037047 |
| Local H1 Gaussian PCA8 glitch | Dynesty, 1,000 live | −0.968558 | 0.030170 |
| Local L1 Gaussian PCA8 glitch | Dynesty, 1,000 live | 30.908021 | 0.079686 |
| Coherent Gaussian PCA32 | Dynesty, 1,000 live | 25.582851 | 0.139393 |

- The latter two errors exceed the preserved **0.05-nat** limit. Limited agreement on the H1 term does not validate full odds; required terms, repeated references, refinement and mode coverage remain incomplete.
- Initial JAXNS workers failed because their top-level sampler import required `PYTHONPATH=studies`. The shell wrapper corrected the launch; failures and costs remain recorded. One completed metadata record was accidentally replaced during interruption bookkeeping; its evidence/error were restored at logged precision from its untouched log, with the original posterior retained. It remains unvalidated.
- Charged execution was **900.01 s**: earlier controls 336.42 s, final preflight 355.63 s, completed attempts 99.73 s and failed attempts 108.23 s. Audit/tests/untimed diagnosis are separate. Peak final-preflight memory was **1.73 GB**. These are not validated complete-candidate deployment timings.
- **57 focused tests pass.** No evaluation score has been opened. Failed backgrounds are not counted as correct rejections; calibrated thresholds and full-cohort metrics remain unavailable.

[All attempts](raw_evidence_attempts.csv) · [Numerical gate](numerical_gate.json) ·
[Failure table](failure_table.csv) · [Runtime table](runtime_table.csv) ·
[Verification](verification.json) · [Test log](tests.log) ·
[Execution amendment](execution_amendments.json) · [Deliverable status](deliverables_status.json).

## Reproduce and resume

Use the existing local `starccato_lvk` environment and archives, from that repo:

```sh
bash studies/run_continuous_candidate.sh audit
bash studies/run_continuous_candidate.sh preflight
bash studies/run_continuous_candidate.sh reference
bash studies/run_continuous_candidate.sh select
bash studies/run_continuous_candidate.sh calibrate
bash studies/run_continuous_candidate.sh evaluate
bash studies/run_continuous_candidate.sh summarize
uv run --no-sync python studies/plot_continuous_controls.py out_continuous_pca_vae_20261014_v5
uv run --no-sync pytest -q tests/test_continuous_candidate.py tests/test_faithful_pilot.py tests/test_faithful_likelihood_normalization.py tests/test_window_covariance_reference.py
```

The wrapper supplies the sampler import path and one worker/BLAS thread. Existing
targets use data/PSD/model/prior/conditioning/source/precision fingerprints;
resume does not reset spent compute. Extending inference needs a new resource
amendment, adequate development geometry and matching numerical checks. The
campaign, efficiency comparisons and four intended population/posterior figures
remain blocked. The [source snapshot](code/starccato_lvk/studies/faithful_pca_vae.py)
and [recorded identities](provenance.json) require the separately stored local
inputs; checkpoints and arrays are not included here.
