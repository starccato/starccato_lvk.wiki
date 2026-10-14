# Bayesian WDM evidence bundle

- [Wiki investigation](https://github.com/starccato/starccato_lvk/wiki/Likelihood_and_noise#bayesian-wdm), [time/signed-WDM comparison](time_wdm_examples.png), [figure provenance](time_wdm_examples.json).
- [Compact numerical summary](likelihood_summary.json), [all four likelihood cases](likelihood_probe.json), [actual retained-band rank](band_rank_probe.json), [independent audit](independent_audit.json).
- [Reproduction](run_README.md), [colored probe code](likelihood_probe.py), [rank probe code](band_rank_probe.py), [figure code](plot_time_wdm_examples.py), [summary code](summarize_likelihood_probe.py).
- Input manifests retain hashes and runtime/package provenance. All copied sources and scalar artifacts are listed in [sources.json](sources.json); [SHA256.json](SHA256.json) verifies this bundle.
- Full-covariance parity is synthetic and full rank. The actual feature-rank probe reads training support metadata only. The illustration uses historical development sources/calibration strain; it does not validate real-noise likelihoods or search sensitivity.
- Raw strain, waveform arrays and numerical replay NPZ files remain local. The auxiliary transform-determinant repair and earlier illustration are preserved in the local output provenance.
