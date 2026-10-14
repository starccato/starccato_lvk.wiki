# Direct WDM-VAE evidence bundle

- [Results and every seed](https://github.com/starccato/starccato_lvk/wiki/Models_and_training#direct-wdm-vae), [compression plot](comparison.png), [paired beta plot](beta_effect.png), [learning curves](training_diagnostics.png).
- [Protocol](PROTOCOL.md), [reproduction](run_README.md), [training/scoring code](run.py), [summary code](summarize.py).
- [All fidelity summaries](fidelity_summary.csv), [latent/checkpoint diagnostics](model_diagnostics.csv), [paired differences](paired_beta_summary.csv).
- [Independent audit](independent_audit.json), [model freeze](models_frozen.json), [assessment provenance](manifest.json), [preparation](prepare.json), [deployment accounting](deployments.json).
- All 12 per-fit scalar metadata and training histories are under `models/`. Waveform arrays, parameters, deployments and predictions remain in the local experiment output.
- [SHA256.json](SHA256.json) verifies this bundle. Exact copies include their original local source paths; this README is bundle-specific.
- This is development reconstruction under one reference PSD; search performance, prior validity and convergence remain unvalidated.
