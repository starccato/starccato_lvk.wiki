"""Compare corrected analytic and explicit PCA posterior/evidence records."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance

from .common import DEFAULT_OUT, read_json
from .likelihood import cubic, gaussian_coefficients
from .models import load_linear
from .sampling import load_projection


def _record(out, *, analytic, repeat, dimension, case_id, projection_sha,
            amplitude_prior, nlive):
    matches = []
    for path in (out / "development_evidence").glob("*.json"):
        record = read_json(path)
        identity = record.get("identity", {})
        if ("diagnostics" in record and identity["case"]["id"] == case_id
                and identity["dimension"] == dimension
                and identity["family"] == "pca_gaussian"
                and identity["projection_sha256"] == projection_sha
                and identity["repeat"] == repeat
                and identity["properties"].get("amplitude_prior", "normal") == amplitude_prior
                and (nlive is None or identity["nlive"] == nlive)
                and identity["properties"]["analytic_gaussian_coefficients"] == analytic):
            # Indexing an NpzFile in the per-sample loop re-decompresses the
            # entire array each time. Materialize the small posterior archive.
            with np.load(path.with_suffix(".npz")) as archive:
                samples = {key: archive[key] for key in archive.files}
            matches.append((record, samples))
    if len(matches) > 1:
        raise ValueError("Ambiguous evidence records: specify live points or isolate the implementation")
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Missing {'analytic' if analytic else 'sampled'} result")


def compare(out=DEFAULT_OUT, case_id="dev_H1_409_signal_4", dimension=4, repeat=0,
            amplitude_prior="half_normal", nlive=None):
    out = Path(out)
    preflight_entry = read_json(out / "preflight_index.json")[case_id]
    projection_sha = read_json(out / preflight_entry["path"])["artifact_sha256"]
    analytic, a = _record(out, analytic=True, repeat=repeat,
                          dimension=dimension, case_id=case_id,
                          projection_sha=projection_sha, amplitude_prior=amplitude_prior, nlive=nlive)
    sampled, s = _record(out, analytic=False, repeat=repeat,
                         dimension=dimension, case_id=case_id,
                         projection_sha=projection_sha, amplitude_prior=amplitude_prior, nlive=nlive)
    if analytic["identity"]["projection_sha256"] != sampled["identity"]["projection_sha256"]:
        raise ValueError("Results do not use the same data preparation")
    case = analytic["identity"]["case"]
    projections, preflight = load_projection(out, case)
    linear, _ = load_linear(out / "models" / f"pca_gaussian_d{dimension}.npz")
    columns = {name: np.column_stack([linear.mean, linear.basis]).T @ p.root
               for name, p in projections.items()}
    wa = np.exp(a["log_weights"] - logsumexp(a["log_weights"]))
    ws = np.exp(s["log_weights"] - logsumexp(s["log_weights"]))
    conditional_mean = np.zeros(dimension)
    conditional_second = np.zeros(dimension)
    for i, weight in enumerate(wa):
        b = np.zeros(dimension + 1)
        gram = np.zeros((dimension + 1, dimension + 1))
        for name, p in projections.items():
            r = preflight["response"][name]
            psi = float(a["psi"][i])
            factor = r["plus_zero"] * np.cos(2 * psi) + r["plus_quarter"] * np.sin(2 * psi)
            amp = float(a["amplitude"][i]) * factor
            eta = float(a["eta_" + name][i])
            table = cubic(p.table, p.first, p.spacing,
                          float(a["time"][i]) + r["delay"])
            b += amp * (columns[name] @ table) / eta
            gram += amp ** 2 * (columns[name] @ columns[name].T) / eta
        _, mean, precision = gaussian_coefficients(b, gram)
        conditional_mean += weight * mean
        conditional_second += weight * (mean ** 2 + np.diag(np.linalg.inv(precision)))
    sampled_mean = ws @ s["latent"]
    sampled_second = ws @ (s["latent"] ** 2)
    metrics = {}
    for name in ("amplitude", "time", "psi"):
        metrics[name] = dict(
            analytic_mean=float(wa @ a[name]), sampled_mean=float(ws @ s[name]),
            wasserstein=float(wasserstein_distance(a[name], s[name], wa, ws)))
    return dict(case=case_id, dimension=dimension, repeat=repeat,
                analytic_logz=analytic["diagnostics"]["logZ"],
                sampled_logz=sampled["diagnostics"]["logZ"],
                delta_logz=analytic["diagnostics"]["logZ"] - sampled["diagnostics"]["logZ"],
                analytic_error=analytic["diagnostics"]["logZ_err"],
                sampled_error=sampled["diagnostics"]["logZ_err"],
                analytic_seconds=analytic["seconds"], sampled_seconds=sampled["seconds"],
                nuisance=metrics,
                analytic_coefficient_mean=conditional_mean.tolist(),
                sampled_coefficient_mean=sampled_mean.tolist(),
                analytic_coefficient_sd=np.sqrt(conditional_second - conditional_mean ** 2).tolist(),
                sampled_coefficient_sd=np.sqrt(sampled_second - sampled_mean ** 2).tolist())


if __name__ == "__main__":
    print(json.dumps([compare(repeat=i) for i in (0, 1)], indent=2))
