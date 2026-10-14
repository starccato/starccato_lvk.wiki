# Continuous PCA–VAE pilot: L1 timing resolved; H1 validation incomplete

Date: 15 October 2026 (Pacific/Auckland) | Run: `out_continuous_pca_vae_20261014_pilot_v6_r1` | Status: bounded development continuation; 1/5 complete observations validated

## Question and scope

Can Gaussian PCA32 and frozen VAE4/seed0 independently validate complete coherent-signal versus local-glitch/noise odds? The five-case protocol (`PROTOCOL.md`) fixes ordinary noise, H1 blip, L1 blip, balanced SNR-12 injection and weak-partner SNR-12 injection, in that order. This continuation resolves L1 timing with priors and gates retained. Bounded PCA32 and VAE12/seed2 remain in the eventual comparison; no final paper model is selected.

## What changed

The timing amendment (`TIMING_AMENDMENT.md`) replaces sampled timing-bin indicators with their conditional posterior expectations for every exactly zero-mean local Gaussian target. For each retained amplitude/noise-scale draw, integrate the likelihood over the same 32 timing bins and full Uniform support, normalize within that draw, then average using that run's original weights. This Rao-Blackwell identity estimates the same timing marginal with less indicator variance. Runs are never pooled; original samples, raw histogram failures and precise evidence crosschecks remain recorded.

Additional quadrature convergence must be <0.0001 nat and <0.0001 bin-mass TV for every draw; saved likelihood parity must be <1e-9 nat. The original ESS, weight, 0.10 histogram-TV, branch-mass, 0.01-nat direct likelihood, 0.02-nat refinement, 0.05-nat evidence-error, 0.1-nat reference-agreement and 0.5-nat full-score gates remain fixed. This is finite consistency evidence, with no global mode-coverage claim.

All statistical priors, conditioning, checkpoints, source splits and target fingerprints are unchanged. Coherent amplitude stays HalfNormal at physical scale `1e-22`; local amplitude stays signed Normal, timing ±10 ms, polarization Uniform(0,π), and underlying noise scales IG(100,99). Gaussian PCA retains its mean and variable norm. Both signal arms share the training-only continuous grouped-O3a Gaussian PCA8 glitch denominator. VAE generation remains frozen float32; likelihood/evidence arithmetic is float64.

The performance amendment (`PERFORMANCE_AMENDMENT.md`) optimizes an identical Gaussian posterior matrix contraction. A retained 2,500-sample PCA replay preserves evidence/refinement arrays and changes physical observables by at most **5.33e-15**. Earlier diagnostics retain verified producer snapshots. The controller pause was charged; no estimate or source identity was replaced. Source revisions (`workflow_revisions/0009.json`) preserve each implementation.

## Results and validation

| Check/product | Measured result | Scope |
|---|---|---|
| First-case L1 timing | Raw pair TV **0.104018** retained; conditional maximum pair TV **0.007780**, versus fixed **0.10** | All seven original integrations; maximum TV to independent target quadrature **0.004636** |
| Independent L1 control | log B **−0.94935084956**; successive quadrature differences ≤**4.09e-8 nat**; saved likelihood parity ≤**1.27e-13 nat** | Same normalized local target, not a substitute for required nested references |
| Ordinary-noise full odds | PCA score **0.091673**, VAE **0.268321**; paired difference **0.176648 nat**, estimated numerical SE **0.052877 nat** | Four terms plus prescribed independent full-score checks pass; one observation |
| Attempts / integrations / targets | **39 attempts**, **36 completed integrations**, **8/20 targets attempted**, **5/20 terms validated** | Two observations attempted; two earlier no-estimate VAE failures and one H1 timeout retained |
| Deterministic metric refinement | **36/36** completed products pass; largest measured bound **7.78e-5 nat**, below **0.02** | Complete refinement inventory (`timing_refinement_inventory.csv`); separate from conditional timing integration |
| H1 blip precision | VAE 2,000-live error **0.059662 nat**; best completed H1 local error **0.198468 nat**, versus **0.05** | H1 local 2,000-live attempt timed out after its remaining **34.755-s** allowance; no estimate saved |
| Software controls | **93 focused tests pass** | Covariance/likelihood, workflow, conditional timing, contraction/source-integrity and successful synthetic downstream stages |

Attempts and diagnostic status (`pilot_results.csv`), full-odds availability (`pilot_odds.csv`) and numerical gate (`numerical_gate.json`) retain failures and missing values. H1 PCA also lacks the prescribed higher independent reference: its 1,000-live error **0.051582 nat** exceeds the gate. Conditional timing convergence remains unresolved for the stronger H1 local target. L1 blip and both injections were not inferred; their posteriors and scores are unavailable.


![Ordinary-noise evidence stability](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/continuous_pca_vae_pilot_20261015/figures/evidence_stability.png)

Ordinary-noise evidence estimates from the 16 completed integrations at the first milestone. Error bars show estimated numerical standard errors; failed attempts remain counted. This figure does not cover H1 precision or classification performance.

![L1 timing resolution](https://raw.githubusercontent.com/wiki/starccato/starccato_lvk/images/continuous_pca_vae_pilot_20261015/figures/l1_timing_resolution.png)

The same seven retained L1 integrations before and after conditional timing integration, compared with an independent deterministic marginal. Timing is in milliseconds; posterior probabilities refer to the same 32 bins on the fixed ±10-ms support. Raw failures remain recorded. Agreement here does not establish global posterior coverage.

## Interpretation, cost and decision

**0.1 nat is a small evidence difference:** a factor of `exp(0.1) = 1.105`, about 10.5% in Bayes factor. It matters for close comparisons such as the 0.177-nat ordinary-noise score gap. H1 local estimates around 323 nats strongly favor glitch over noise at the level of these estimates, while their numerical precision remains unvalidated under this contract. An accuracy-gate failure alone is no model-inferiority or classification finding. The original timing TV is a different quantity from nats.

The continuation reached the original cap/reserve boundary, leaving **1/5 complete observations** validated. Additional charged execution is **7190.755 s** of 7200; inherited expense **900.010 s**, cumulative **8090.765 s**. This includes a **1200-s conservative missing-parent reservation**, **10-s review/QA allowance**, all executed attempts and the controller pause. Cost records (`cost_assessment.json`) and worker lower bounds (`standalone_cost_lower_bounds.csv`) distinguish experimental shared-glitch reuse, standalone work, incomplete work and reservations. Deployment/campaign cost is unresolved. Tests and untimed development are separately labelled.

Stop dependent cases. Further work requires a newly bounded effort addressing H1 precision, independent-reference completion and conditional timing convergence while preserving this target. The 48-target reference campaign and 384-case campaign remain unlaunched. Calibration/evaluation stay sealed; no ROC/AUC, search FAR, posterior calibration, representation superiority or final model choice follows.

## Reproducibility and review

Execution record (`execution_record.json`), configuration (`resolved_config.json`), timing investigation (`l1_timing_investigation.json`), preservation checks (`timing_preservation_final.json`) and provenance limits (`timing_provenance_limitations.json`) identify this run. All 50 original raw files and 16 original diagnostic metadata files remain unchanged, as do earlier exports. Two investigation-only pre-estimate control failures are separately retained; hashes of their transient failed script variants were not captured.

Detailed protocols, amendments, tables, source snapshots and failed-attempt records named above are retained in the local run directory `out_continuous_pca_vae_20261014_pilot_v6_r1`. The immutable review archive `out_continuous_pca_vae_20261014_pilot_v6_r1_review_r3.zip` remains local, with SHA-256 `a2c316d9e17449b17e943c169ca60488120d8c7b60809f113803e60243f525c2`; its 602 payload files and extracted checksums were verified. Large strain, checkpoint and posterior arrays remain external and identified in that review, so it is not standalone.

This wiki publication contains the report, its two figures and the status summaries. The complete review and historical implementation record remain local. [Home](https://github.com/starccato/starccato_lvk/wiki/Home) is authoritative for the current decision. No further inference or manuscript publication is part of this update.
