# Investigation evidence index - 10 October 2026

## New paired objective screen

- Local study: `starccato_jax/docs/studies/regularisation_20261010/` in the three-repository workspace.
- `run.py`: 48 paired VAE fits, exact training-only PCA, input/source hashes, model checkpoints and objective/gradient probe.
- `summarize.py`: seed summaries, 16 paired stochastic reconstructions per test waveform with dropout disabled, and inspected figure.
- Full checkpoints/predictions remain local under `results/raw/`; wiki assets contain metrics and verification records, not production models.
- `metrics.csv`: all 48 neural fits and 17 deterministic PCA controls; MSE/shape metrics, raw KL, encoder variation and parameter hashes.
- `per_seed.csv`: neural rows plus stochastic reconstruction metrics.
- `summary.csv`: seed medians and ranges; these are not confidence intervals. Published CSV line endings are normalized to LF; numerical records are unchanged.
- `prior_shape.csv`: 256 paired standard-normal latent draws per fit against a 4096-member exact shift/chirp grid. Metric is nearest sign-invariant time-domain overlap mismatch; no time maximization or amplitude/density calibration.
- `manifest.json`: effective losses, split/source hashes, versions and limits. Capacity ramp is 500 optimizer updates in this benchmark, matching the earlier control study; production scheduling is per epoch.
- `objective_probe.json`: beta has exactly zero loss/gradient effect in capacity mode; fixed-beta loss/gradient differences equal raw KL within floating-point precision.
- `verification.json`: disjoint partitions, finite fits, matching initialization hashes and 48 exact checkpoint replays.
- `stochastic_check.json`: stochastic diagnostic contract and 48 restored checkpoints.
- `independent_audit.json`: separate NumPy recomputation of all 48 saved MSE/KL rows and all 17 training-only PCA controls; input/code hashes verified.

Reproduce from the nested `starccato_jax` package, using a fresh output directory:

```bash
uv run --no-sync python docs/studies/regularisation_20261010/run.py --out NEW_RESULTS --steps 3000
uv run --no-sync python docs/studies/regularisation_20261010/summarize.py --out NEW_RESULTS
```

The scripts require the earlier saved nonlinear-manifold split bundles. See the local study README for the exact methods. The archived known split is a development control, not a new independent source holdout.

## Existing project evidence

- `status_sources.json`: source paths, SHA-256 hashes and independent scalar recomputations for Richers bounce, BBH PSD-weighted fitting, calibrated chirp priors and faithful-campaign role inventory.
- Richers source: `starccato_jax/docs/studies/nonlinear_manifold/low_data/RESULTS.md` and `out_confirm_budget/metrics.csv`.
- BBH source: `starccato_lvk/studies/feasibility_20261004/bbh_followup/RESULTS.md` and `per_source.csv`.
- Chirp prior source: `starccato_jax/docs/studies/feasibility_20261004/prior_followup/RESULTS.md` and `out/per_case.csv`.
- Latest overall follow-up: `starccato_lvk/studies/feasibility_20261004/FOLLOWUP_RESULTS.md`.
- Joint evidence source: `starccato_jax/docs/studies/joint_vae_lnz/RESULTS.md`, `starccato_lvk/out_joint_vae_lnz/audit.json`, `ranking_summary.csv` and `bootstrap.csv`.
- PCA-to-VAE proposal source: `starccato_lvk/docs/time_marginal_importance.md`, `studies/time_marginal_importance.py`, `out_time_marginal_followup/method_summary.csv`.
- Learned-posterior source: `starccato_lvk/docs/conditional_posterior_pilot.md` and `out_conditional_posterior_factorized_run1/reference_refinement/summary.json`.
- Full-network numerical status: `starccato_lvk/docs/evidence_reliability_implementation.md` and `out_faithful_pca_vae/normalization_audit/covariance_reference_summary.json`.
- Faithful inventory: 34 completed development evidence JSON records were found, all with role `development`; this is additional development work, not a released held-out ranking campaign.
- Default loss/architecture: `starccato_jax/src/starccato_jax/vae/{config.py,core/loss.py,core/model.py,core/trainer/trainer.py}`. Legacy checkpoints can use a different decoder/normalization contract; compare recorded artifact metadata rather than assuming current defaults.

These sources were inspected locally. The wiki assets preserve the numerical summaries and provenance; they do not upload the full waveform/noise archives.
