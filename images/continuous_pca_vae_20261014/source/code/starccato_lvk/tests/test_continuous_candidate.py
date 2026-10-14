"""Independent candidate arithmetic, identity and release-boundary regressions."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"studies"))
from faithful_pilot.candidate_statistics import (acceptance_bounds, calibrate_threshold,
    dependency_groups, design_weights, matched_acceptance, paired_bootstrap, ranking_score, weighted_roc)
from faithful_pilot.candidate_gate import full_odds_gate, target_fingerprint, term_gate
from faithful_pilot.likelihood import gaussian_coefficients, draw_conditional_coefficients
from faithful_pilot.models import fit_linear


def test_local_mixture_matches_four_explicit_hypotheses():
    h, l, signal = 2.3, -1.4, 4.2
    denominator = logsumexp([0., h, l, h+l])-np.log(4.)
    assert ranking_score(signal, [h, l]) == pytest.approx(signal-denominator)


def test_common_denominator_cancellation_and_extreme_log_stability():
    a, b = np.array([2., -5.]), np.array([3., 9.])
    glitch = np.array([[1e4, -1e4], [3., -2.]])
    assert np.isfinite(ranking_score(a, glitch)).all()
    np.testing.assert_allclose(ranking_score(a, glitch)-ranking_score(b, glitch), a-b, atol=1e-11)


@pytest.mark.parametrize("field", ["coherent", "local"])
def test_failed_evidence_never_becomes_rejection(field):
    with pytest.raises(ValueError, match="Unresolved"):
        ranking_score(np.nan if field == "coherent" else 0., [np.nan, 0.] if field == "local" else [0., 0.])


def test_all_tied_roc_is_chance_and_threshold_rejects_tie():
    s, y, w = [7., 7., 7., 7.], [False, False, True, True], [.5]*4
    point = matched_acceptance(s, y, w)
    assert point["efficiency"] == pytest.approx(.1)
    assert point["auc"] == pytest.approx(.5)
    threshold = calibrate_threshold([7., 7.], [.5, .5])
    assert threshold["threshold"] == 7.
    assert threshold["acceptance"] == 0.
    assert threshold["ties"] == 2


def test_interpolation_moves_whole_tied_block():
    # Highest block contains half the background and all the signals.
    r = matched_acceptance([3, 1, 3, 3], [False, False, True, True], [.5, .5, .5, .5])
    assert r["efficiency"] == pytest.approx(.2)
    assert r["randomization_fraction"] == pytest.approx(.2)
    assert r["neighbours"][1]["tie_block_count"] == 3


def test_pure_signal_vertical_roc_and_strict_calibration_boundary():
    point = matched_acceptance([3., 2., 1.], [True, False, False], [1., .5, .5])
    assert point["efficiency"] == 1.
    threshold = calibrate_threshold([0., 1., 2.], [.8, .1, .1])
    assert threshold["threshold"] == 1.
    assert threshold["acceptance"] == pytest.approx(.1)


def test_nonuniform_roc_matches_manual_arithmetic():
    curve = weighted_roc([4, 3, 2, 1], [False, True, False, True], [.2, .75, .8, .25])
    np.testing.assert_allclose(curve["background_acceptance"], [0., .2, .2, 1., 1.])
    np.testing.assert_allclose(curve["signal_efficiency"], [0., 0., .75, .75, 1.])
    assert matched_acceptance([4, 3, 2, 1], [False, True, False, True], [.2, .75, .8, .25])["efficiency"] == 0.


def cohort():
    rows = []
    for e in range(8):
        for category in ["noise", "glitch", "signal"]:
            snrs = [4, 12] if category == "signal" else [0]
            for snr in snrs:
                rows.append(dict(id=f"{e}-{category}-{snr}", episode=str(e), category=category,
                                 host="H1" if e < 4 else "L1", snr=snr,
                                 waveform=dict(name=f"source{e//2}") if category == "signal" else None))
    return rows


def test_design_weights_are_equal_class_host_and_snr():
    rows = cohort(); weights = design_weights(rows)
    for category in ["noise", "glitch"]:
        for host in ["H1", "L1"]:
            assert weights[[r["category"] == category and r["host"] == host for r in rows]].sum() == pytest.approx(.25)
    for snr in [4, 12]:
        assert weights[[r["category"] == "signal" and r["snr"] == snr for r in rows]].sum() == pytest.approx(.5)


def test_shared_waveform_groups_connect_episode_backgrounds_and_all_snrs():
    rows = cohort(); groups = dependency_groups(rows)
    assert len(np.unique(groups)) == 4
    assert len(set(groups[:8])) == 1
    assert groups[0] != groups[8]


def test_donor_link_merges_physical_source_groups():
    rows = cohort()
    assert len(np.unique(dependency_groups(rows, [(rows[0]["id"], rows[8]["id"])]))) == 3


def test_bootstrap_identical_scores_zero_paired_difference_and_repeatable():
    rows = cohort(); s = np.arange(len(rows), dtype=float)
    scores = np.column_stack([s, s, s])
    one = paired_bootstrap(rows, scores, replicates=31, seed=18)
    two = paired_bootstrap(rows, scores, replicates=31, seed=18)
    assert one["groups"] == 4
    np.testing.assert_array_equal(one["paired_differences"], 0.)
    np.testing.assert_array_equal(one["draws"], two["draws"])


def test_calibration_bootstrap_recalibrates_without_row_independence():
    rows = cohort(); cal = [r for r in rows if r["category"] != "signal"]
    s = np.arange(len(rows), dtype=float); c = np.arange(len(cal), dtype=float)
    result = paired_bootstrap(rows, np.column_stack([s, s]), cal, np.column_stack([c, c]), replicates=21)
    np.testing.assert_array_equal(result["paired_differences"], 0.)


def test_unresolved_calibration_and_population_metrics_are_blocked():
    with pytest.raises(ValueError): calibrate_threshold([1., np.nan], [.5, .5])
    with pytest.raises(ValueError): paired_bootstrap(cohort(), np.full((32, 3), np.nan))


def test_unresolved_bounds_keep_all_eligible_cases():
    bound = acceptance_bounds([2., 0., np.nan, np.nan], 1.)
    assert bound == dict(lower=.25, upper=.75, accepted=1, unresolved=2, denominator=4)


def target(**changed):
    values = dict(data="strain-sha", psd="psd-sha", model="model-sha", conditioning={"window": .2},
                  priors={"psi": [0., float(np.pi)]}, hypothesis="H_C", source="source-sha", precision="float64")
    values.update(changed)
    return target_fingerprint(**values)


@pytest.mark.parametrize("key,value", [("data", "new-data"), ("psd", "new-psd"), ("model", "new-model"),
                                      ("conditioning", {"window": .3}), ("priors", {"psi": "fixed"}),
                                      ("hypothesis", "H_G,H1"), ("source", "new-code"), ("precision", "float32")])
def test_each_statistical_target_change_invalidates_cache(key, value):
    assert target(**{key: value}) != target()


def attempts():
    return [dict(target_fingerprint=target(), seed=seed, state="complete", mode_coverage_checked=True, likelihood_validated=True,
                 log_bayes_factor=1+offset, error=.03, direct_error=.0001, refinement_error=.001,
                 posterior_path="draws.npz", posterior_sha256="sha", integration_method=method)
            for seed, offset, method in [(10, 0., "nested"), (11, .02, "nested"), (12, .01, "quadrature")]]


def test_full_odds_requires_every_term_and_preserves_stricter_error():
    assert term_gate(attempts(), target=target())["passed"]
    assert not full_odds_gate([target(), "missing-local-glitch"], {target(): attempts()})["passed"]
    bad = attempts(); bad[1]["error"] = .099
    assert not term_gate(bad, target=target())["passed"]


def test_repeat_disagreement_and_missing_modes_block_release():
    bad = attempts(); bad[1]["log_bayes_factor"] += .2
    assert not term_gate(bad, target=target())["passed"]
    bad = attempts()
    for a in bad: a["seed"] = 10
    assert not term_gate(bad, target=target())["passed"]
    bad = attempts(); bad[1]["mode_coverage_checked"] = False
    assert not term_gate(bad, target=target())["passed"]


def test_gaussian_integral_matches_direct_multivariate_normal_density():
    from scipy.stats import multivariate_normal
    mean = np.array([.3, -.4, .2]); basis = np.array([[1., .1], [-.3, .8], [.2, .4]])
    data = np.array([1.2, -.2, .6]); cols = np.column_stack([mean, basis])
    value, post_mean, precision = gaussian_coefficients(cols.T@data, cols.T@cols)
    expected = multivariate_normal.logpdf(data, mean=mean, cov=np.eye(3)+basis@basis.T)-multivariate_normal.logpdf(data, mean=np.zeros(3), cov=np.eye(3))
    assert value == pytest.approx(expected)
    draws = draw_conditional_coefficients(cols.T@data, cols.T@cols, np.random.default_rng(101).normal(size=(40000, 2)))
    np.testing.assert_allclose(draws.mean(0), post_mean, atol=.014)
    np.testing.assert_allclose(np.cov(draws.T), np.linalg.inv(precision), atol=.014)


def test_bounded_uniform_prior_is_normalized_and_training_only():
    train = np.random.default_rng(3).normal(size=(15, 8))
    model, _ = fit_linear(train, 2, "pca_smee")
    # Independent rectangle volume cancels its proper uniform density.
    assert np.exp(-np.log(model.upper-model.lower).sum())*np.prod(model.upper-model.lower) == pytest.approx(1.)
    np.testing.assert_allclose(model.transform(np.full(2, .5)), (model.lower+model.upper)/2)
    assert not np.any(model.mean)


def test_selection_cannot_unlock_or_read_reserved_scores(tmp_path, monkeypatch):
    module = importlib.import_module("faithful_pilot.continuous")
    monkeypatch.setattr(module, "check_study", lambda out: {})
    from faithful_pilot.common import write_json
    write_json(tmp_path/"preflight.json", dict(passed=False, reasons=["covariance defect"]))
    result = module.dependent_stage(tmp_path, "select")
    assert result["status"] == "blocked" and result["executed_targets"] == 0
    assert not result["evaluation_scores_opened"]


def test_shared_window_metric_matches_direct_covariance_for_arbitrary_shapes():
    from faithful_pilot.window_metric import WindowMetric
    from faithful_pilot.likelihood import Segment
    n, fs = 128, 128
    freq = np.fft.rfftfreq(n, 1/fs); bins = np.arange(12, 29)
    psd = 1+.2*np.cos(freq); weight = 4/psd[bins]
    rng = np.random.default_rng(22)
    data = (rng.normal(size=len(bins))+1j*rng.normal(size=len(bins)))/np.sqrt(weight)
    segment = Segment(freq[bins], data, weight, -.5, n, fs)
    times = np.arange(9)/fs-.03125
    metric = WindowMetric(segment, psd, times, sigma=1., gram_nodes=65, oversample=128)
    audit = metric.audit(rng.normal(size=(7, 9)), [-.02013, -.00112, .01018])
    assert audit["passed"]
    assert audit["maximum_direct_loglike_error"] < 1e-5


def test_corrected_gaussian_network_target_matches_independent_numpy_products():
    import jax
    jax.config.update("jax_enable_x64", True)
    from faithful_pilot.window_metric import WindowMetric, build_window_target
    from faithful_pilot.likelihood import Segment, cubic
    from faithful_pilot.candidate_reference import dynesty_functions
    from numpyro.infer.util import log_density
    n, fs = 128, 128
    freq = np.fft.rfftfreq(n, 1/fs); bins = np.arange(12, 29)
    psd = np.ones(len(freq)); weight = 4/psd[bins]
    rng = np.random.default_rng(19)
    segment = Segment(freq[bins], (rng.normal(size=len(bins))+1j*rng.normal(size=len(bins)))/2, weight, -.5, n, fs)
    metric = WindowMetric(segment, psd, np.arange(9)/fs-.03125, sigma=1., gram_nodes=65, oversample=128)
    linear, _ = fit_linear(rng.normal(size=(20, 9)), 2, "pca_gaussian")
    response = dict(H1=dict(plus_zero=.5, plus_quarter=.3, delay=0.), L1=dict(plus_zero=-.2, plus_quarter=.4, delay=.003))
    cfg = dict(time_prior=[-.01, .01], noise_scale_prior=dict(shape=100., scale=99.))
    model, properties = build_window_target(dict(H1=metric, L1=metric), response, cfg, linear=linear)
    params = dict(amplitude=1.2, time=.0015, psi=.7, eta_H1=.9, eta_L1=1.1)
    _, trace = log_density(model, (), {}, params)
    actual = float(trace["noise_relative_log_likelihood"]["fn"].log_prob(trace["noise_relative_log_likelihood"]["value"]))
    b, g = np.zeros(3), np.zeros((3, 3)); columns = np.column_stack([linear.mean, linear.basis])
    for detector in ["H1", "L1"]:
        r = response[detector]
        a = params["amplitude"]*(r["plus_zero"]*np.cos(2*params["psi"])+r["plus_quarter"]*np.sin(2*params["psi"]))
        real = metric.real_matrix(params["time"]+r["delay"])@columns
        from scipy.linalg import cho_solve
        b += a*(real.T@metric.invdata)/params["eta_"+detector]
        g += a*a*(real.T@cho_solve((metric.chol, True), real))/params["eta_"+detector]
    expected = gaussian_coefficients(b, g)[0]
    assert actual == pytest.approx(expected, abs=1e-7)
    transform, likelihood, ndim, names = dynesty_functions(model, properties, dict(H1=metric, L1=metric), linear, cfg)
    assert ndim == 5
    assert likelihood(np.array([params[name] for name in names])) == pytest.approx(actual)
    assert np.isfinite(transform(np.array([.5]*5))).all()
