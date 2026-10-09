"""One-episode tapered full-covariance finite-bank numerical preflight.

This is a development probe, not a search comparison: time and polarization
are fixed to injection truth. It cannot establish nuisance-integrated ranking,
false-alarm rates, continuous-latent prior validity, or broad real-noise adequacy.
Only plan assignment 4 is permitted; no sealed final evaluation is loaded.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.signal.windows import tukey

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from bank_math import finite_bank_log_bayes_factor
from studies.faithful_pilot.common import check_hash, read_json, sha, write_json
from studies.faithful_pilot.full_window_reference import covariance
from studies.faithful_pilot.likelihood import (
    Segment,
    prepare_segment,
    response,
    template_matrix,
)

OUT = REPO / "out_compressed_bank_20261010"
FROZEN = REPO / "out_faithful_pca_vae"
ASSIGNMENT = 4
CFG = dict(
    fs=4096,
    duration=4,
    band=[300.0, 800.0],
    data_tukey_alpha=0.2,
    template_tukey_alpha=0.2,
    amplitude_sigma=1e-22,
)


def normalization_simulation(psd, window, bins, scale, chol, seed, draws=32):
    """Independent time-series simulation through mean/window/FFT, not C draws."""
    rng = np.random.default_rng(seed)
    n, fs = len(window), CFG["fs"]
    source = (
        rng.normal(size=(len(psd), draws))
        + 1j * rng.normal(size=(len(psd), draws))
    ) / np.sqrt(2)
    source[[0, -1]] = rng.normal(size=(2, draws))
    source *= np.sqrt(psd[:, None] / (2 * (fs / n)))
    simulated = fs * np.fft.irfft(source, n=n, axis=0)
    simulated -= simulated.mean(axis=0, keepdims=True)
    observed = np.fft.rfft(simulated * window[:, None], axis=0) / fs
    coordinates = np.concatenate(
        [observed[bins].real * scale[:, None], observed[bins].imag * scale[:, None]]
    )
    white = solve_triangular(chol, coordinates, lower=True)
    norms = np.sum(white**2, axis=0)
    dimension = len(coordinates)
    return dict(
        draws=draws,
        seed=seed,
        mean_dd=float(norms.mean()),
        expected_dd=dimension,
        mean_dd_to_expectation=float(norms.mean() / dimension),
        mean_standard_error=float(np.sqrt(2 * dimension / draws)),
        discrepancy_standard_errors=float(
            (norms.mean() - dimension) / np.sqrt(2 * dimension / draws)
        ),
        independent_map="full PSD Fourier draws -> real time series -> demean -> taper -> FFT -> selected bins",
    )


def run():
    wall = time.monotonic()
    plan_path = OUT / "plan.json"
    plan = read_json(plan_path)
    assignment = plan["assignments"][ASSIGNMENT]
    episode = assignment["episode"]
    if episode["event"]["id"] != "H1_1257280365":
        raise ValueError("Probe permits only the declared development episode")
    if episode["event"]["split"] != "calibration":
        raise ValueError("Probe must use the original calibration archive")
    data_path = REPO.parent / episode["path"]
    check_hash(data_path, episode["sha256"])
    held_path = FROZEN / "waveforms_evidence_validation.npz"
    check_hash(held_path, plan["heldout_sha256"])
    bank_path = OUT / "banks.npz"
    with np.load(bank_path) as saved:
        banks = {k: np.asarray(saved[k], dtype=float) for k in saved.files}
    with np.load(held_path) as held:
        grid = np.asarray(held["time"], dtype=float)
        original = np.asarray(held["x"][assignment["waveform"]["row"]], dtype=float)
        original /= np.sqrt(np.mean((original * tukey(len(grid), 0.2)) ** 2))
    if any(x.shape != (1065, 407) for x in banks.values()):
        raise ValueError("Probe requires every complete fixed 1065-template bank")
    methods = list(banks)
    combined = np.concatenate([banks[k] for k in methods])
    slices = {k: slice(i * 1065, (i + 1) * 1065) for i, k in enumerate(methods)}
    factors = response(episode["event"]["gps"], assignment["sky"])
    result = dict(
        scope="One historical development noise pair only; fixed truth arrival/polarization; amplitude analytic and finite template index exact; covariance/numerical preflight, not nuisance-integrated search comparison",
        episode=episode["event"]["id"],
        plan_assignment=ASSIGNMENT,
        maximum_episodes=1,
        input_role="original-calibration noise archive and evidence-validation waveform; sealed final evaluation untouched",
        waveform=assignment["waveform"],
        weak_partner=assignment["weak_partner"],
        sky=assignment["sky"],
        cfg=CFG,
        priors=dict(template_index="Uniform over the same 1065 identities", amplitude="Signed Normal(0,1) multiplying 1e-22-scaled normalized templates", arrival="fixed at truth, not marginalized", polarization="fixed at truth, not marginalized"),
        likelihood_assumption="Stationary periodic Gaussian noise with the saved full-grid PSD; exact taper/mean covariance includes all source bins; no PSD uncertainty, scale marginalization, filtering, covariance regularization or search calibration",
        template_mean_control="Subtract amplitude_sigma/fs * (FFT(data_window)/N)[selected bins] * sum(local_taper * waveform), after applying fractional arrival+detector-delay phase; localized support lies in flat data-window region",
        hashes=dict(
            implementation=sha(__file__),
            bank_math=sha(HERE / "bank_math.py"),
            covariance_source=sha(REPO / "studies/faithful_pilot/full_window_reference.py"),
            plan=sha(plan_path),
            banks=sha(bank_path),
            original_development_noise_archive=sha(data_path),
            evidence_validation_waveforms=sha(held_path),
            models_record=sha(OUT / "models.json"),
        ),
        variants=[],
    )
    output = OUT / "covariance_fixed_probe.json"
    write_json(output, result)
    with np.load(data_path) as saved:
        for stride in (8, 1):
            started = time.monotonic()
            gram = np.zeros((407, 407))
            linear = np.zeros(407)
            detectors = {}
            for det in ("H1", "L1"):
                step = time.monotonic()
                prefix = "noise_" + det
                full = np.asarray(saved[prefix + "_full"], dtype=float)
                psd = np.asarray(saved[prefix + "_psd"], dtype=float)
                segment = prepare_segment(
                    full,
                    float(saved[prefix + "_t0"]),
                    float(saved[prefix + "_gps"]),
                    psd,
                    CFG,
                )
                native = np.rint(segment.frequency / (segment.fs / segment.nfft)).astype(int)
                select = native % stride == 0
                segment = Segment(
                    segment.frequency[select], segment.data[select],
                    segment.weight[select], segment.start_seconds,
                    segment.nfft, segment.fs,
                )
                bins = native[select]
                window = tukey(segment.nfft, CFG["data_tukey_alpha"])
                cov_start = time.monotonic()
                cov = covariance(psd, window, bins)
                chol = cholesky(cov, lower=True)
                cov_seconds = time.monotonic() - cov_start
                scale = np.sqrt(segment.weight)
                data = np.r_[segment.data.real * scale, segment.data.imag * scale]
                inverse_data = cho_solve((chol, True), data)
                covariance_dd = float(data @ inverse_data)
                residual = float(np.linalg.norm(cov @ inverse_data - data) / np.linalg.norm(data))
                r = factors[det]
                psi = assignment["sky"]["psi"]
                fplus = r["plus_zero"] * np.cos(2 * psi) + r["plus_quarter"] * np.sin(2 * psi)
                shift = assignment["sky"]["arrival"] + r["delay"]
                shifted_times = grid + shift - segment.start_seconds
                flat_lo = CFG["data_tukey_alpha"] / 2 * (segment.nfft - 1) / segment.fs
                flat_hi = (1 - CFG["data_tukey_alpha"] / 2) * (segment.nfft - 1) / segment.fs
                if shifted_times.min() < flat_lo or shifted_times.max() > flat_hi:
                    raise ValueError("Compact template lies outside flat data-window region")
                fd = template_matrix(segment, grid, CFG["amplitude_sigma"], 0.2)
                fd *= np.exp(-2j * np.pi * segment.frequency[:, None] * shift)
                correction = (
                    CFG["amplitude_sigma"] / segment.fs
                    * (np.fft.fft(window) / segment.nfft)[bins, None]
                    * tukey(len(grid), 0.2)[None, :]
                )
                fd = (fd - correction) * fplus
                matrix = np.concatenate([fd.real * scale[:, None], fd.imag * scale[:, None]])
                white = solve_triangular(chol, matrix, lower=True)
                det_gram = white.T @ white
                det_linear = matrix.T @ inverse_data
                gram += det_gram
                linear += det_linear
                truth = matrix @ original
                truth_inverse = cho_solve((chol, True), truth)
                truth_q = float(truth @ truth_inverse)
                # Independently compare a direct waveform solve to the shared
                # compact metric and check actual covariance linear solves.
                direct = np.array([truth @ inverse_data, truth_q])
                compact = np.array([original @ det_linear, original @ det_gram @ original])
                parity = float(np.max(abs(direct - compact)))
                simulation = normalization_simulation(
                    psd, window, bins, scale, chol,
                    2026101010 + stride + (0 if det == "H1" else 1),
                )
                detectors[det] = dict(
                    selected_frequency_bins=len(bins), real_dimension=len(data),
                    native_bin_rule=f"retained native line-masked band bins modulo {stride} == 0",
                    diagonal_dd=float(data @ data), covariance_dd=covariance_dd,
                    diagonal_dd_to_gaussian_expectation=float(data @ data / len(data)),
                    covariance_dd_to_gaussian_expectation=covariance_dd / len(data),
                    relative_cholesky_solve_residual=residual,
                    compact_direct_product_max_error=parity,
                    unit_amplitude_truth_snr2=truth_q,
                    response_plus=float(fplus), arrival_plus_detector_delay=float(shift),
                    mean_correction_max_fourier_magnitude=float(np.max(abs(correction))),
                    covariance_diagonal_range=[float(cov.diagonal().min()), float(cov.diagonal().max())],
                    cholesky_diagonal_range=[float(chol.diagonal().min()), float(chol.diagonal().max())],
                    covariance_and_cholesky_seconds=cov_seconds,
                    detector_total_seconds=time.monotonic() - step,
                    independent_noise_simulation=simulation,
                    truth_data_inner_product=float(truth @ inverse_data),
                )
                print(json.dumps(dict(stride=stride, detector=det, **detectors[det])), flush=True)
            q = np.einsum("ij,ij->i", combined @ gram, combined)
            base_b = combined @ linear
            truth_cross = combined @ gram @ original
            truth_q = float(original @ gram @ original)
            rows = []
            for snr in (0, 8, 12):
                amplitude = snr / np.sqrt(truth_q) if snr else 0.0
                b = base_b + amplitude * truth_cross
                values = {}
                for method in methods:
                    indices = slices[method]
                    values[method] = float(finite_bank_log_bayes_factor(
                        b[indices, None], q[indices, None], 1.0,
                    ))
                retained_snr2 = {
                    d: amplitude**2 * a["unit_amplitude_truth_snr2"]
                    for d, a in detectors.items()
                }
                rows.append(dict(
                    scenario="noise" if not snr else "original_heldout_injection",
                    retained_covariance_network_snr=snr,
                    injected_dimensionless_amplitude=float(amplitude),
                    retained_detector_snr2=retained_snr2,
                    data_dd={
                        d: a["covariance_dd"]
                        + 2 * amplitude * a["truth_data_inner_product"]
                        + retained_snr2[d]
                        for d, a in detectors.items()
                    },
                    bank_log_bayes_factors=values,
                    log_bayes_factor_difference_from_original={k: v - values["original"] for k, v in values.items()},
                ))
            variant = dict(
                stride=stride, detectors=detectors,
                unit_amplitude_truth_network_snr2=truth_q,
                scenarios=rows, seconds=time.monotonic() - started,
                numerical_passed=bool(
                    all(a["relative_cholesky_solve_residual"] < 1e-8
                        and a["compact_direct_product_max_error"] < 1e-8
                        and abs(a["independent_noise_simulation"]["discrepancy_standard_errors"]) < 5
                        for a in detectors.values())
                    and np.all(np.isfinite(q)) and np.all(q >= 0)
                ),
                real_noise_adequacy="Single-episode dd ratios are diagnostic only; numerical correctness does not prove the saved PSD is adequate",
            )
            result["variants"].append(variant)
            result["wall_seconds"] = time.monotonic() - wall
            write_json(output, result)
            print(json.dumps(variant), flush=True)
    return result


if __name__ == "__main__":
    run()
