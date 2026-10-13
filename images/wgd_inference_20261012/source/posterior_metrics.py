"""Conditioned waveform diagnostics from saved, same-index posterior draws.

Use the actual independently prepared observation columns, including physical
amplitude scale, detector response and all conditioning. No inference is run,
no data are acquired, and no raw waveforms are exported by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from model_adapters import load_models, sha
from run import target_arrays, target_specs
from targets import FS, N, SIGMA_H, physical_raw

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "out_wgd_inference_20261012"
DOMAINS = ("fourier", "gaussian")
DETECTORS = ("H1", "L1")
MAX_DRAWS = 256
QUANTILES = np.array([.05, .5, .95])


def read(path):
    def invalid(value):
        raise ValueError("Nonfinite JSON constant: " + value)
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def write(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def quantiles(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite posterior metric")
    return np.quantile(values, QUANTILES).tolist()


def target_fingerprint(models, coordinates, observed):
    """Check the frozen input identity without constructing a Gram factor."""
    digest = hashlib.sha256(json.dumps([m.artifact_record for m in models],
                                      sort_keys=True).encode())
    digest.update(np.asarray([SIGMA_H, FS, N, .2], dtype=np.float64).tobytes())
    for domain in DOMAINS:
        digest.update(np.ascontiguousarray(np.concatenate(coordinates[domain])).tobytes())
        digest.update(np.ascontiguousarray(np.concatenate(observed[domain])).tobytes())
    return digest.hexdigest()


def check_identity(result, fingerprint, case_name, label, dimension):
    identity = result["identity"]
    required = dict(case_name=case_name, model_name=label, dimension=dimension,
                    target_fingerprint=fingerprint,
                    engine_sha256=sha(HERE / "importance.py"),
                    protocol_sha256=sha(HERE / "PROTOCOL.md"),
                    target_source_sha256=sha(HERE / "targets.py"))
    differences = {key: dict(recorded=identity.get(key), expected=value)
                   for key, value in required.items() if identity.get(key) != value}
    if differences:
        raise ValueError("Saved inference identity differs: " + json.dumps(differences))


def validity(result, case):
    return dict(
        importance_status=result["status"],
        importance_gates_passed=bool(result.get("importance_gates_passed", False)),
        paired_domain_requirement_passed=bool(result.get("paired_domain_parity", {})
                                              .get("requirement_passed", False)),
        independent_evidence_reference_validated=bool(result.get(
            "independent_evidence_reference_validated", False)),
        real_noise_adequacy_validated=False,
        observed_data_quadratic_over_rank=case["data_dd_over_rank"],
        conditional_on_fixed_sky_polarization_and_arrival=True,
        population_coverage_or_search_sensitivity_assessed=False,
        interpretation="Descriptive posterior under the declared fixed covariance; "
                       "retain failed importance gates and real-noise mismatch.",
    )


def signal_comparison(draws, truth):
    truth_norm = float(truth @ truth)
    norms = np.sum(draws * draws, axis=1)
    cross = draws @ truth
    valid = (norms > 0) & (truth_norm > 0)
    overlaps = cross[valid] / np.sqrt(norms[valid] * truth_norm)
    if np.any(abs(overlaps) > 1 + 1e-10):
        raise ValueError("Conditioned overlap violates Cauchy--Schwarz")
    overlaps = np.clip(overlaps, -1., 1.)
    distance = np.sum((draws - truth) ** 2, axis=1)
    mean = draws.mean(axis=0)
    mean_norm = float(mean @ mean)
    mean_overlap = (float(mean @ truth / np.sqrt(mean_norm * truth_norm))
                    if mean_norm > 0 and truth_norm > 0 else None)
    if mean_overlap is not None:
        mean_overlap = float(np.clip(mean_overlap, -1., 1.))
    return dict(
        truth_conditioned_norm_squared=truth_norm,
        posterior_mean_squared_distance_to_truth=float(np.sum((mean - truth) ** 2)),
        posterior_draw_squared_distance_to_truth_quantiles=quantiles(distance),
        posterior_draw_mean_squared_distance_to_truth=float(distance.mean()),
        posterior_mean_signed_overlap=mean_overlap,
        posterior_mean_signed_mismatch=(1 - mean_overlap if mean_overlap is not None else None),
        posterior_draw_signed_overlap_quantiles=(quantiles(overlaps) if len(overlaps) else None),
        posterior_draw_signed_mismatch_quantiles=(quantiles(1 - overlaps) if len(overlaps) else None),
        zero_norm_draws_excluded_from_overlap=int(np.sum(~valid)),
        alignment="None: preserve signed amplitude and the fixed inferred-coordinate timing; "
                  "no sign, amplitude or time maximization against truth.",
    )


def summarize_domain(components, observed, component_roles, detector_sizes, truth):
    total = np.sum(np.stack(components, axis=0), axis=0)
    mean = total.mean(axis=0)
    residual = observed[None, :] - total
    residual_squared = np.sum(residual * residual, axis=1)
    total_squared = np.sum(total * total, axis=1)
    separate_squared = np.sum([np.sum(x * x, axis=1) for x in components], axis=0)
    output = dict(
        observation_dimension=len(observed), posterior_draws=len(total),
        observed_data_norm_squared=float(observed @ observed),
        posterior_mean_waveform_norm_squared=float(mean @ mean),
        posterior_mean_residual_norm_squared=float(np.sum((observed - mean) ** 2)),
        posterior_draw_residual_norm_squared_quantiles=quantiles(residual_squared),
        posterior_draw_mean_residual_norm_squared=float(residual_squared.mean()),
        posterior_draw_residual_norm_quantiles=quantiles(np.sqrt(residual_squared)),
        posterior_draw_total_waveform_norm_squared_quantiles=quantiles(total_squared),
        additive_cross_contribution_quantiles=quantiles(total_squared - separate_squared),
        additive_cross_contribution_mean=float(np.mean(total_squared - separate_squared)),
        metric="Squared norm in actual conditioned, covariance-whitened supported "
               "observation coordinates: r.T C^-1 r. The total residual sums additive "
               "components before squaring, retaining all signal--glitch cross terms.",
        detector_residuals={}, components=[],
    )
    first = 0
    for detector, size in zip(DETECTORS, detector_sizes, strict=True):
        sl = slice(first, first + size)
        first += size
        norms = np.sum(residual[:, sl] ** 2, axis=1)
        output["detector_residuals"][detector] = dict(
            dimension=size,
            observed_data_norm_squared=float(observed[sl] @ observed[sl]),
            posterior_mean_residual_norm_squared=float(np.sum((observed[sl] - mean[sl]) ** 2)),
            posterior_draw_residual_norm_squared_quantiles=quantiles(norms),
        )
    for index, (draws, role) in enumerate(zip(components, component_roles, strict=True)):
        component = dict(index=index, role=role,
                         posterior_mean_conditioned_norm_squared=float(np.sum(draws.mean(axis=0) ** 2)),
                         posterior_draw_conditioned_norm_squared_quantiles=quantiles(np.sum(draws * draws, axis=1)))
        if role == "signal" and truth is not None:
            component["injected_signal_comparison"] = signal_comparison(draws, truth)
        output["components"].append(component)
    output["injected_signal_comparison_available"] = truth is not None and "signal" in component_roles
    return output


def process_target(case, label, role, host, selected, arrays, model_raw, maximum_draws):
    directory = OUT / "inference" / case["name"] / label
    complete_path = directory / "complete.json"
    result_path = directory / "result.json"
    result = read(result_path)
    coordinates, observations = target_arrays(case, arrays, role, host)
    fingerprint = target_fingerprint(selected, coordinates, observations)
    dimension = sum(m.latent_dimension for m in selected)
    check_identity(result, fingerprint, case["name"], label, dimension)
    record = dict(case=case["name"], kind=case["kind"], episode=case["episode"],
                  model=label, hypothesis=role, host=host,
                  model_names=[m.name for m in selected], target_fingerprint=fingerprint,
                  inference_validity=validity(result, case),
                  result_sha256=sha(result_path), complete_sha256=sha(complete_path),
                  status="completed", domains={})
    if not result.get("posterior_file"):
        record.update(status="no_saved_posterior", reason=result.get("error", result["status"]))
        return record
    latent_path = directory / result["posterior_file"]
    amplitude_path = directory / "posterior_physical.npz"
    if sha(latent_path) != result["posterior_sha256"]:
        raise ValueError("Posterior latent file changed")
    record["latent_file_sha256"] = sha(latent_path)
    record["amplitude_file_sha256"] = sha(amplitude_path)
    with np.load(latent_path, allow_pickle=False) as zfile, np.load(amplitude_path, allow_pickle=False) as afile:
        counts = [len(zfile[domain]) for domain in DOMAINS]
        if counts[0] != counts[1] or counts[0] < 1:
            raise ValueError("Paired saved posterior counts differ or are empty")
        count = min(maximum_draws, counts[0])
        # The saved latents are equal-weight systematic posterior resamples.
        # Select identical deterministic row positions for both domains and
        # their conditional amplitude draws; do not independently resample A.
        rows = np.linspace(0, counts[0] - 1, count, dtype=int)
        record["sample_selection"] = dict(saved_posterior_draws=counts[0], selected_draws=count,
            selection="Evenly spaced saved equal-weight posterior-resample rows; same row for latent and amplitude",
            index_sha256=hashlib.sha256(rows.tobytes()).hexdigest())
        truths = {}
        injected = case["nominal_network_snr"] > 0
        if injected:
            truths["fourier"] = np.concatenate([arrays[case["name"] + "__" + det + "__truth_observed"]
                                                 for det in DETECTORS])
            native = arrays[case["name"] + "__truth_native"] / SIGMA_H
            truths["gaussian"] = np.concatenate([arrays[case["name"] + "__" + det + "__signal_gaussian"] @ native
                                                  for det in DETECTORS])
            record["injected_truth_supported_domain_max_difference"] = float(np.max(abs(
                truths["gaussian"] - truths["fourier"])))
        else:
            record["injected_truth_comparison"] = "Absent: no injected signal in noise/blip cases"
        for domain in DOMAINS:
            all_z = np.asarray(zfile[domain], dtype=float)
            all_a = np.asarray(afile[domain + "_amplitudes"], dtype=float)
            if all_z.shape != (counts[0], dimension) or all_a.shape != (counts[0], len(selected)):
                raise ValueError("Saved latent/amplitude shapes do not match target")
            z, amplitude = all_z[rows], all_a[rows]
            if not np.isfinite(z).all() or not np.isfinite(amplitude).all():
                raise ValueError("Nonfinite saved posterior coordinates/amplitudes")
            columns = np.concatenate(coordinates[domain])
            observed = np.concatenate(observations[domain])
            components = []
            latent_first = raw_first = 0
            for index, model in enumerate(selected):
                native = np.asarray(model_raw[model.name](jnp.asarray(
                    z[:, latent_first:latent_first + model.latent_dimension])), dtype=float)
                sl = slice(raw_first, raw_first + model.data_dim)
                # Coordinates already contain SIGMA_H, detector response and
                # the complete source/data-conditioning maps. Do not scale again.
                components.append((native @ columns[:, sl].T) * amplitude[:, index, None])
                latent_first += model.latent_dimension
                raw_first += model.data_dim
            record["domains"][domain] = summarize_domain(
                components, observed, [m.role for m in selected],
                [len(v) for v in observations[domain]], truths.get(domain))
        record["paired_mean_residual_norm_squared_difference"] = abs(
            record["domains"]["fourier"]["posterior_mean_residual_norm_squared"]
            - record["domains"]["gaussian"]["posterior_mean_residual_norm_squared"])
        record["domain_comparison_note"] = (
            "Saved same-index draws are used; if latent resamples differ between domains, "
            "metric differences include finite posterior-resampling variation.")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--model")
    parser.add_argument("--maximum-draws", type=int, default=MAX_DRAWS)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT / "posterior_metrics.json")
    args = parser.parse_args()
    if not 1 <= args.maximum_draws <= MAX_DRAWS:
        parser.error("maximum-draws must be between1 and256")
    started = time.perf_counter()
    case_record = read(OUT / "cases.json")
    for path, expected in [(OUT / "prepared.npz", case_record["prepared_sha256"]),
                           (OUT / "input_inventory.json", case_record["inventory_sha256"]),
                           (HERE / "PROTOCOL.md", case_record["protocol_sha256"])]:
        if sha(path) != expected:
            raise ValueError("Frozen preparation identity changed: " + str(path))
    models = load_models()
    selected_specs = []
    for case in case_record["cases"]:
        if args.case and case["name"] != args.case:
            continue
        for label, role, host, selected in target_specs(case, list(models.values())):
            if args.model and label != args.model:
                continue
            selected_specs.append((case, label, role, host, selected))
    if not selected_specs:
        raise ValueError("No matching frozen case/model target")
    missing = [dict(case=case["name"], model=label) for case, label, _, _, _ in selected_specs
               if not (OUT / "inference" / case["name"] / label / "complete.json").exists()]
    if missing and not args.allow_partial:
        raise ValueError(f"{len(missing)} selected targets have not completed; wait or explicitly allow partial diagnostics")
    model_raw = {name: jax.jit(lambda z, model=m: physical_raw(model.generate(z)))
                 for name, m in models.items()}
    records = []
    with np.load(OUT / "prepared.npz", allow_pickle=False) as prepared:
        cached_case = None
        arrays = None
        for case, label, role, host, selected in selected_specs:
            directory = OUT / "inference" / case["name"] / label
            if not (directory / "complete.json").exists():
                continue
            if cached_case != case["name"]:
                prefix = case["name"] + "__"
                arrays = {key: prepared[key] for key in prepared.files if key.startswith(prefix)}
                cached_case = case["name"]
            try:
                record = process_target(case, label, role, host, selected, arrays,
                                        model_raw, args.maximum_draws)
            except Exception as error:
                record = dict(case=case["name"], model=label, hypothesis=role,
                              status="posterior_metrics_failed", error=repr(error))
            records.append(record)
            print("POSTERIOR_METRICS", case["name"], label, record["status"], flush=True)
    output = dict(
        status="partial" if missing else "completed",
        scope="Conditional fixed-sky/polarization/arrival posterior diagnostics of the frozen "
              "development examples. No population coverage, search sensitivity or real-noise adequacy claim.",
        observation_metric="Full mean/taper/all-source covariance-whitened retained Fourier coordinates, "
                           "and the independently transformed Gaussian supported coordinates.",
        amplitude_convention="Use each saved dimensionless amplitude with its same-index latent draw. "
                             "Observation columns already contain SIGMA_H; no second amplitude-scale multiplication.",
        quantile_levels=QUANTILES.tolist(), maximum_draws_per_domain=args.maximum_draws,
        requested_targets=len(selected_specs), completed_targets=len(records),
        targets_with_conditioned_posterior_metrics=sum(r["status"] == "completed" for r in records),
        failed_or_absent_posteriors=sum(r["status"] != "completed" for r in records),
        missing_targets=missing, records=records,
        code_sha256=sha(__file__),
        input_hashes={str(path): sha(path) for path in [OUT / "cases.json", OUT / "prepared.npz",
                     OUT / "input_inventory.json", HERE / "PROTOCOL.md", HERE / "run.py",
                     HERE / "targets.py", HERE / "importance.py", HERE / "model_adapters.py"]},
        runtime=dict(python=sys.version, jax=jax.__version__, numpy=np.__version__,
                     jax_backend=jax.default_backend()),
        waveform_generation_note="Frozen generators retain float32 where specified. Re-decoding saved latents "
                                 "may have small compiler-rounding differences; target_controls reports those separately.",
        seconds=time.perf_counter() - started,
    )
    write(args.output, output)
    print(json.dumps({key: output[key] for key in ("status", "requested_targets", "completed_targets",
                     "targets_with_conditioned_posterior_metrics", "failed_or_absent_posteriors", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
