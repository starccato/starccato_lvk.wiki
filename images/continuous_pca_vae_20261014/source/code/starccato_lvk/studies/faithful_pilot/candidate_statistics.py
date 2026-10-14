"""Continuous-prior candidate endpoints; no access to study files or selection data.

The interpolated ROC point represents randomization over a whole tied score
block. It is deliberately separate from calibration of a strict threshold.
"""
from __future__ import annotations

import numpy as np


def ranking_score(coherent, local_glitch):
    """Unit top-level odds, independent 50:50 noise/glitch local hypotheses."""
    coherent = np.asarray(coherent, dtype=np.float64)
    glitch = np.asarray(local_glitch, dtype=np.float64)
    if glitch.shape != coherent.shape + (2,):
        raise ValueError("Expected one H1/L1 denominator per coherent term")
    if not np.isfinite(coherent).all() or not np.isfinite(glitch).all():
        raise ValueError("Unresolved evidence cannot become a score")
    return coherent - np.logaddexp(0., glitch).sum(axis=-1) + 2*np.log(2.)


def design_weights(rows, multiplicity=None):
    """Equal background class/host and signal SNR/host weights, as frozen.

    Geometry retains the campaign's empirical balance. Group resampling changes
    multiplicity together for every derived row; weights then restore strata.
    Missing planned strata are an error, never silently dropped.
    """
    n = len(rows)
    mult = np.ones(n) if multiplicity is None else np.asarray(multiplicity, float)
    if mult.shape != (n,) or np.any(mult < 0) or not np.isfinite(mult).all():
        raise ValueError("Invalid group multiplicities")
    weights = np.zeros(n)
    signal = [i for i, r in enumerate(rows) if r["category"] == "signal"]
    background = [i for i, r in enumerate(rows) if r["category"] in {"noise", "glitch"}]
    if len(signal) + len(background) != n:
        raise ValueError("Unknown case class")
    for ix, key in [(signal, lambda r: (r["snr"], r["host"])),
                    (background, lambda r: (r["category"], r["host"]))]:
        strata = sorted({key(rows[i]) for i in ix})
        for stratum in strata:
            selected = np.array([i for i in ix if key(rows[i]) == stratum], dtype=int)
            mass = mult[selected].sum()
            if mass <= 0:
                raise ValueError("Bootstrap replicate has an empty planned stratum")
            weights[selected] = mult[selected] / mass / len(strata)
    return weights


def _vectors(scores, signal, weights):
    s, y, w = np.asarray(scores, float), np.asarray(signal, bool), np.asarray(weights, float)
    if s.ndim != 1 or y.shape != s.shape or w.shape != s.shape or not len(s):
        raise ValueError("Mismatched or empty score arrays")
    if not np.isfinite(s).all() or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("ROC requires complete finite scores and nonnegative weights")
    if w[y].sum() <= 0 or w[~y].sum() <= 0:
        raise ValueError("Both populations are required")
    return s, y, w


def weighted_roc(scores, signal, weights):
    s, y, w = _vectors(scores, signal, weights)
    levels = np.unique(s)[::-1]
    fp, tp, thresholds, ties = [0.], [0.], [float(levels[0])], [int(np.sum(s == levels[0]))]
    f, t = 0., 0.
    for level in levels:
        block = s == level
        f += w[block & ~y].sum()/w[~y].sum()
        t += w[block & y].sum()/w[y].sum()
        fp.append(float(f)); tp.append(float(t))
        thresholds.append(float(np.nextafter(level, -np.inf)))
        ties.append(int(block.sum()))
    # Eliminate roundoff at the endpoints without perturbing intermediate points.
    fp[-1], tp[-1] = 1., 1.
    return dict(background_acceptance=fp, signal_efficiency=tp,
                threshold=thresholds, tie_block_count=ties,
                auc=float(np.trapezoid(tp, fp)))


def matched_acceptance(scores, signal, weights, alpha=.1):
    if not 0 < alpha < 1:
        raise ValueError("Acceptance must lie in (0,1)")
    curve = weighted_roc(scores, signal, weights)
    f, t = np.array(curve["background_acceptance"]), np.array(curve["signal_efficiency"])
    lower = int(np.flatnonzero(f <= alpha)[-1])
    if f[lower] == alpha:
        upper, fraction, efficiency = lower, 0., t[lower]
    else:
        upper = lower + 1
        fraction = (alpha-f[lower])/(f[upper]-f[lower])
        efficiency = t[lower] + fraction*(t[upper]-t[lower])
    points = [{key: curve[key][i] for key in ("background_acceptance", "signal_efficiency", "threshold", "tie_block_count")}
              for i in (lower, upper)]
    return dict(alpha=float(alpha), efficiency=float(efficiency),
                randomization_fraction=float(fraction), neighbours=points,
                meaning="Randomized/interpolated empirical operating point", auc=curve["auc"])


def calibrate_threshold(scores, weights, alpha=.1):
    s, w = np.asarray(scores, float), np.asarray(weights, float)
    if s.ndim != 1 or s.shape != w.shape or not len(s) or not np.isfinite(s).all():
        raise ValueError("Calibration requires every eligible background score")
    if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0 or not 0 < alpha < 1:
        raise ValueError("Invalid calibration weights/acceptance")
    for threshold in np.unique(s):
        accepted = s > threshold
        acceptance = float(w[accepted].sum()/w.sum())
        if acceptance <= alpha:
            return dict(threshold=float(threshold), acceptance=acceptance,
                        accepted=int(accepted.sum()), denominator=len(s),
                        ties=int(np.sum(s == threshold)), convention="strict score > threshold")
    raise AssertionError("Maximum score must reject every case")


def acceptance_bounds(scores, threshold, weights=None):
    """NaN is abstention. Retain all eligible cases in both bounds."""
    s = np.asarray(scores, float)
    if np.isinf(s).any() or not np.isfinite(threshold):
        raise ValueError("Invalid score or threshold")
    w = np.ones(len(s)) if weights is None else np.asarray(weights, float)
    if s.ndim != 1 or w.shape != s.shape or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("Invalid eligible cohort")
    known = np.isfinite(s)
    accepted = known & (s > threshold)
    return dict(lower=float(w[accepted].sum()/w.sum()),
                upper=float((w[accepted].sum()+w[~known].sum())/w.sum()),
                accepted=int(accepted.sum()), unresolved=int((~known).sum()), denominator=len(s))


def dependency_groups(rows, additional_links=()):
    """Connected components of shared episode/source/donor identities.

    Callers supply interval-overlap links from the audited donor manifest.
    Waveform reuse connects its two episodes and every SNR, across hosts.
    """
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def join(i, j):
        parent[find(j)] = find(i)
    seen = {}
    ids = {r["id"]: i for i, r in enumerate(rows)}
    if len(ids) != len(rows):
        raise ValueError("Duplicate case identity")
    for i, row in enumerate(rows):
        tokens = [("episode", row["episode"])]
        if row.get("waveform"):
            tokens.append(("waveform", row["waveform"]["name"]))
        tokens += [("donor", d) for d in row.get("donor_ids", [])]
        for token in tokens:
            if token in seen: join(i, seen[token])
            else: seen[token] = i
    for a, b in additional_links:
        join(ids[a], ids[b])
    return np.array([find(i) for i in range(len(rows))])


def paired_bootstrap(rows, scores, calibration_rows=None, calibration_scores=None,
                     alpha=.1, seed=2026101401, replicates=2000):
    """Paired connected-group bootstrap, optional separate recalibration.

    The same group multiplicities apply to every model. Intervals are conditional
    on the represented catalogue; they are not extrapolation across EOS families.
    """
    matrix = np.asarray(scores, float)
    if matrix.ndim != 2 or matrix.shape[0] != len(rows) or not np.isfinite(matrix).all():
        raise ValueError("Primary metrics require the complete paired cohort")
    if replicates < 2:
        raise ValueError("At least two bootstrap replicates")
    groups = dependency_groups(rows)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    def resample(source_rows, source_groups):
        # A component can span hosts and SNRs. Stratify its entire membership,
        # never split a shared source to force row-level stratification.
        strata = {}
        for group in np.unique(source_groups):
            signature = tuple(sorted({(r["category"], r["host"], r.get("snr", 0))
                                      for i, r in enumerate(source_rows) if source_groups[i] == group}))
            strata.setdefault(signature, []).append(group)
        sampled = np.concatenate([rng.choice(values, len(values), replace=True) for values in strata.values()])
        return np.array([np.sum(sampled == g) for g in source_groups])
    y = np.array([r["category"] == "signal" for r in rows])
    draws = np.empty((replicates, matrix.shape[1]))
    if calibration_rows is not None:
        cg = dependency_groups(calibration_rows)
        cm = np.asarray(calibration_scores, float)
        if cm.shape != (len(calibration_rows), matrix.shape[1]) or not np.isfinite(cm).all():
            raise ValueError("Unresolved calibration cannot define thresholds")
    for b in range(replicates):
        mult = resample(rows, groups)
        w = design_weights(rows, mult)
        if calibration_rows is not None:
            cw = design_weights(calibration_rows, resample(calibration_rows, cg))
        for m in range(matrix.shape[1]):
            if calibration_rows is None:
                draws[b, m] = matched_acceptance(matrix[:, m], y, w, alpha)["efficiency"]
            else:
                observed = cw > 0
                threshold = calibrate_threshold(cm[observed, m], cw[observed], alpha)["threshold"]
                draws[b, m] = w[y & (matrix[:, m] > threshold)].sum()/w[y].sum()
    return dict(draws=draws, intervals=np.quantile(draws, [.025, .975], axis=0),
                paired_differences=draws[:, -1, None]-draws[:, :-1], groups=len(unique))
