# Continuous PCA–VAE candidate study — frozen amendment v5

14 October 2026. Archive-specific known-sky H1/L1 rotating-collapse follow-up.
No blind confirmation, search FAR, broader CCSN or signal-plus-glitch claim.
The local notebook matches the supplied SHA256 exactly. Historical experiments
used these archives for development. New evaluation scores remain sealed.

| Rule | Prepared faithful protocol | This amendment |
|---|---|---|
| Endpoint | Main SNR 6/8; broader diagnostics | Equal SNR 4/6/8/12 weights at 10% mixed-background acceptance |
| Denominator | 0.5 noise + 0.25 glitch + 0.25 independent CCSN | 0.5 noise + 0.5 common glitch per detector |
| Models | Evidence-regret curves over grid | At most two dimensions/family, checkpoint-only shortlist, bounded task fallback |
| Seed | Development-evidence seed choice | Checkpoint MSE then seed ID; other seeds only fixed robustness cases |
| Controls | Population mixture/physical amplitude and joint overlap | Off critical path; no new joint injections or model families |
| Reference set | 12 cases, all H1 hosts | Eight metadata-selected cases; both hosts, SNR4/12 and weak response |
| Covariance | Diagonal saved PSD; later exact development reference | Require exact finite-grid covariance control; invalidate diagonal caches |
| Numerical tolerance | .01 likelihood, .1 evidence disagreement, .05 reference error | Preserve all three stricter tolerances; .02 refinement and .5 full-score checks |
| Interpretation | Pilot | Five-point non-inferiority screen; paired 95% intervals with 2000 grouped draws |
| Amplitude | Signed Normal sigma 1e-22; corrected coherent HalfNormal quotient | Preserve exact faithful native prior, sign quotient and original noise priors |
| Window metric repair | v1 controls found up to 34.7557 nat disagreement | v2 uses the shared full-covariance metric with timed Gram products; repeat independent direct checks |
| Timing refinement | v2 33-node Gram grid failed at .160826 nat | v3 freezes 129 nodes before new evidence; unchanged covariance and priors |
| Final bounded refinement | v3 still exceeded .01 nat | v4 freezes 257 nodes; stop and report if unresolved, charge previous failed controls to budget |
| Resume accounting | v4 audit only | v5 keeps 257 nodes; debit saved attempts on resume and require distinct estimator seeds |

Amplitude is taken from the faithful machine-readable protocol, not the separate
conditional importance pilot. This prepared study does not specify a log-amplitude
prior. No log bounds are invented and no Gaussian prior is substituted to enable
an analytic shortcut. The Gaussian coefficient integral applies only to the
unnormalized empirical Gaussian PCA model; bounded PCA and VAE remain continuous
sampled priors. Full Uniform(0,pi) polarization is required. VAE weights/decoder
remain float32; likelihood and evidence arithmetic use float64.

Coherent source: shared waveform, amplitude, geocentric time and polarization;
known sky and source cross=0. Local glitches: independent signed amplitudes and
times, Gaussian PCA8 latent prior, no antenna factor or source delay. The score is
`log B_C - sum_d logaddexp(0,log B_G,d) + 2 log(2)`, with unit top-level odds.
The empirical background mix is a separate 50:50 weighting. Signal/noise is a
diagnostic. Paired score differences cancel the shared denominator exactly.

The original 96 episodes and 384 cases are unchanged. Preserve source GPS, virtual
epoch, time slides, PSD donor intervals, source blocks and acquisition flags.
Canonical EOS defines waveform roles; sign augmentations remain within glitch
events. Evaluation arrays receive only fixed identity/finite integrity checks.
Raw catalogue waveforms, with original shape standardization and the declared
external amplitude, supply injections. No decoder reconstructions are injected.

The primary ROC endpoint interpolates whole tied score blocks to exactly .10;
report its adjacent deterministic points and separate noise/blip acceptances.
Calibration uses the smallest observed threshold with weighted acceptance <=.10,
strict `score > threshold`; it requires every eligible calibration score. Freeze
before evaluation summaries. Recalibrate within bootstrap calibration resamples.
Use paired connected components of episode, waveform and donor dependencies,
stratified by component membership signatures; retained weights restore planned
class/host/SNR proportions. Conditional catalogue uncertainty is not unseen-EOS
generalization. Failed cases abstain and remain in raw and weighted bounds.

All decisions, identities, seeds, resource caps and original priors are in
`resolved_config.json`. Primary models are explicitly pending, not automatic.
The local execution cap is 900 seconds, one worker, one BLAS thread, 8 GiB; each
attempt is capped at 180 seconds. Nested profiles are 500x2, 1000x2 then 2000x1,
with explicit slice/sample settings. Independent Dynesty validation is required.
Do not execute dependent stages after a failed covariance/likelihood gate.
No public wiki, manuscript, checkpoint, dependency or Git publication changes.
