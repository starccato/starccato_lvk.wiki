"""Content identities and conservative numerical release checks."""
from __future__ import annotations

import numpy as np

from .common import object_sha


def target_fingerprint(*, data, psd, model, conditioning, priors, hypothesis,
                       source, precision):
    """No event-ID-only cache. Sampler attempts are separate from the target."""
    values = dict(data=data, psd=psd, model=model, conditioning=conditioning,
                  priors=priors, hypothesis=hypothesis, source=source, precision=precision)
    if any(v is None for v in values.values()):
        raise ValueError("Incomplete statistical target identity")
    return object_sha(values)


def term_gate(attempts, *, target, tolerance=.1, reference_error=.05):
    """Two repeats and a distinct checked integrator; no averaging into a pass."""
    reasons = []
    if len(attempts) < 3:
        reasons.append("Missing repeat or independent integration reference")
    methods = set()
    for a in attempts:
        methods.add(a.get("integration_method"))
        if a.get("target_fingerprint") != target:
            reasons.append("Target fingerprint mismatch")
        if a.get("state") != "complete" or not a.get("mode_coverage_checked", False):
            reasons.append("Incomplete integration or unchecked mode coverage")
        if not a.get("likelihood_validated", False):
            reasons.append("Likelihood not validated")
        if not np.isfinite(a.get("log_bayes_factor", np.nan)) or not np.isfinite(a.get("error", np.nan)):
            reasons.append("Nonfinite evidence/error")
        elif not 0 <= a["error"] <= reference_error:
            reasons.append("Evidence standard error exceeds frozen tolerance")
        for field, limit in [("direct_error", .01), ("refinement_error", .02)]:
            value = a.get(field, np.nan)
            if not np.isfinite(value) or value < 0 or value >= limit:
                reasons.append(field + " fails frozen tolerance")
        if not a.get("posterior_path") or not a.get("posterior_sha256"):
            reasons.append("Missing retained posterior identity")
    if len(methods - {None}) < 2:
        reasons.append("No genuinely different integration check")
    if len({a.get("seed") for a in attempts} - {None}) < 2:
        reasons.append("Independent estimator seeds missing")
    for i, a in enumerate(attempts):
        for b in attempts[i+1:]:
            z = [a.get("log_bayes_factor", np.nan), b.get("log_bayes_factor", np.nan)]
            errors = [a.get("error", np.nan), b.get("error", np.nan)]
            if not np.isfinite(z + errors).all():
                continue
            difference = abs(z[0]-z[1])
            if difference > tolerance or difference > max(.1, 3*np.hypot(*errors)):
                reasons.append("Independent evidence disagreement")
    return dict(passed=not reasons, reasons=sorted(set(reasons)), attempts=len(attempts))


def full_odds_gate(required_targets, attempt_table, **tolerances):
    reports = {key: term_gate(attempt_table.get(key, []), target=key, **tolerances)
               for key in required_targets}
    return dict(passed=bool(reports) and all(r["passed"] for r in reports.values()), terms=reports)
