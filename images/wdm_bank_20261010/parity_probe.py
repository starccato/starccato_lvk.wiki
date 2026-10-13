"""Independent white-Gaussian WDM/JAX and finite-bank parity preflight.

Run with the existing wdm_psd environment; no production package is modified.
The packed metric retains every independent degree of freedom, including
normalized unique DC/Nyquist edge coordinates. This does not test colored
noise, saved real PSDs, approximate sparse masks, or search sensitivity.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
import wdm_transform
from wdm_transform import FrequencySeries, TimeSeries, WDM, wdm_inner_product, wdm_noise_variance

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "studies/compressed_bank_20261010"))
from bank_math import finite_bank_log_bayes_factor

OUT = REPO / "out_wdm_bank_20261010/parity_probe.json"
SEED = 2026101031
DT = 1 / 4096
jax.config.update("jax_enable_x64", True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(result):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def pack(coeffs, xp=np):
    """N independent coordinates from the redundant (nt,nf+1) grid.

    Edge channels repeat after nt/2. Each unique raw edge coefficient has
    white-noise variance N*variance/2; multiplying it by sqrt(2) gives the
    same N*variance normalization as every interior coordinate.
    """
    nt, columns = coeffs.shape[-2:]
    interior = coeffs[..., :, 1:-1].reshape(coeffs.shape[:-2] + (nt * (columns - 2),))
    return xp.concatenate(
        [interior, xp.sqrt(2.0) * coeffs[..., :nt // 2, 0],
         xp.sqrt(2.0) * coeffs[..., :nt // 2, -1]], axis=-1,
    )


def forward(data, nt, backend="numpy", a=1 / 3):
    return TimeSeries(data, dt=DT, backend=backend).to_wdm(nt=nt, a=a)


def unpack(packed, nt, nf):
    """Restore the redundant coefficient grid from normalized unique edges."""
    raw = np.zeros((nt, nf + 1))
    interior = nt * (nf - 1)
    raw[:, 1:-1] = packed[:interior].reshape(nt, nf - 1)
    dc = packed[interior:interior + nt // 2] / np.sqrt(2)
    nyquist = packed[interior + nt // 2:] / np.sqrt(2)
    raw[:, 0] = np.tile(dc, 2)
    raw[:, -1] = np.tile(nyquist, 2)
    return raw


def norm_error(actual, expected):
    return float(np.linalg.norm(np.asarray(actual) - expected) / max(np.linalg.norm(expected), 1e-30))


def transform_case(n, nt, a, rng):
    started = time.monotonic()
    noise_sigma = 0.7
    samples = rng.normal(scale=noise_sigma, size=(8, n))
    # Explicit edge probes; parity must hold even when they carry all energy.
    samples[0] = 0.3
    samples[1] = 0.4 * (-1.0) ** np.arange(n)
    samples[2] += 0.2 + 0.15 * (-1.0) ** np.arange(n)
    start = time.perf_counter()
    wn = forward(samples, nt, "numpy", a)
    cnp = np.asarray(wn.coeffs)
    numpy_forward_seconds = time.perf_counter() - start
    start = time.perf_counter()
    wj = forward(samples, nt, "jax", a)
    cjax = np.asarray(wj.coeffs)
    jax_first_forward_seconds = time.perf_counter() - start
    warm = []
    for _ in range(5):
        start = time.perf_counter()
        np.asarray(forward(samples, nt, "jax", a).coeffs)
        warm.append(time.perf_counter() - start)
    recovered_numpy = np.asarray(wn.to_time_series().data)
    recovered_jax = np.asarray(wj.to_time_series().data)
    pn, pj = pack(cnp), pack(cjax)
    time_gram = samples @ samples.T / noise_sigma**2
    fft = np.fft.fft(samples, axis=-1)
    fourier_gram = np.real(fft.conj() @ fft.T) / (n * noise_sigma**2)
    packed_gram = pn @ pn.T / (n * noise_sigma**2)
    jax_gram = pj @ pj.T / (n * noise_sigma**2)
    redundant_gram = cnp.reshape(8, -1) @ cnp.reshape(8, -1).T / (n * noise_sigma**2)
    nf = n // nt
    variance = wdm_noise_variance(np.full(nf + 1, 2 * DT * noise_sigma**2), nt=nt, nf=nf, dt=DT)
    dropped_norms = [wdm_inner_product(cnp[i], cnp[i], variance) for i in range(8)]
    row = dict(
        n=n, nt=nt, nf=nf, window_a=a, batch=8,
        redundant_grid_coordinates=nt * (nf + 1), independent_packed_coordinates=pn.shape[-1],
        edge_duplicate_max_error=float(max(np.max(abs(cnp[:, :nt // 2, 0] - cnp[:, nt // 2:, 0])), np.max(abs(cnp[:, :nt // 2, -1] - cnp[:, nt // 2:, -1])))),
        numpy_jax_forward_relative_error=norm_error(cjax, cnp),
        numpy_inverse_relative_error=norm_error(recovered_numpy, samples),
        jax_inverse_relative_error=norm_error(recovered_jax, samples),
        packed_time_inner_product_max_absolute_error=float(np.max(abs(packed_gram - time_gram))),
        packed_fourier_inner_product_max_absolute_error=float(np.max(abs(packed_gram - fourier_gram))),
        jax_time_inner_product_max_absolute_error=float(np.max(abs(jax_gram - time_gram))),
        redundant_full_grid_time_inner_product_max_absolute_error=float(np.max(abs(redundant_gram - time_gram))),
        redundant_grid_note="Full-grid weighted energy also equals time energy, because the duplicated raw edges have half the independent normalized variance; full-grid coordinates are not independent Gaussian DOFs",
        helper_edge_drop_note="Public wdm_noise_variance marks edges NaN and wdm_inner_product skips them; this is not a full-space likelihood parity test",
        helper_edge_drop_norm=[float(x) for x in dropped_norms],
        full_norm=np.diag(time_gram).tolist(),
        helper_edge_drop_lost_energy_fraction=(1 - np.array(dropped_norms) / np.diag(time_gram)).tolist(),
        numpy_forward_seconds=numpy_forward_seconds,
        jax_first_forward_seconds=jax_first_forward_seconds,
        jax_warm_forward_median_seconds=float(np.median(warm)),
        seconds=time.monotonic() - started,
    )
    row["passed"] = bool(
        row["numpy_jax_forward_relative_error"] < 1e-10
        and row["numpy_inverse_relative_error"] < 1e-10
        and row["jax_inverse_relative_error"] < 1e-10
        and row["packed_time_inner_product_max_absolute_error"] < 1e-8
        and row["packed_fourier_inner_product_max_absolute_error"] < 1e-8
        and row["jax_time_inner_product_max_absolute_error"] < 1e-8
        and pn.shape[-1] == n
    )
    return row


def basis_audit(n=1024, nt=32):
    started = time.monotonic()
    # Transform every unit basis vector: covariance is computed exactly,
    # without Monte Carlo or an assumed diagonal coefficient covariance.
    raw = np.asarray(forward(np.eye(n), nt, "jax").coeffs)
    packed = pack(raw)
    gram = packed.T @ packed / n
    raw_variance = np.sum(raw**2, axis=0) / n
    off = gram - np.diag(gram.diagonal())
    rng = np.random.default_rng(SEED + 9)
    vector, cotangent = rng.normal(size=(2, n))
    def normalized_forward(x):
        return pack(forward(x, nt, "jax").coeffs, xp=jnp)[0] / np.sqrt(n)
    projected, pullback = jax.vjp(normalized_forward, jnp.asarray(vector))
    adjoint = np.asarray(pullback(jnp.asarray(cotangent))[0])
    inverse = np.asarray(WDM(unpack(np.sqrt(n) * cotangent, nt, n // nt), dt=DT).to_time_series().data)[0]
    row = dict(
        n=n, nt=nt, nf=n // nt,
        method="Transform every time-domain unit vector, then calculate A.T@A/N exactly",
        packed_variance_range=[float(gram.diagonal().min()), float(gram.diagonal().max())],
        packed_max_offdiagonal_covariance=float(np.max(abs(off))),
        raw_interior_variance_range=[float(raw_variance[:, 1:-1].min()), float(raw_variance[:, 1:-1].max())],
        raw_unique_edge_variance_range=[float(raw_variance[:nt // 2, [0, -1]].min()), float(raw_variance[:nt // 2, [0, -1]].max())],
        packed_covariance_identity_max_error=float(np.max(abs(gram - np.eye(n)))),
        arbitrary_cotangent_adjoint=dict(
            normalization="Q=packed_forward/sqrt(N); Q.T*v=inverse(unpack(sqrt(N)*v))",
            jax_vjp_vs_inverse_relative_error=norm_error(adjoint, inverse),
            dot_product_absolute_error=float(abs(np.asarray(projected) @ cotangent - vector @ adjoint)),
            cotangent_role="arbitrary independent coordinates, including unique edges; not restricted to a chosen template bank",
        ),
        seconds=time.monotonic() - started,
    )
    row["passed"] = bool(
        row["packed_covariance_identity_max_error"] < 1e-10
        and row["arbitrary_cotangent_adjoint"]["jax_vjp_vs_inverse_relative_error"] < 1e-10
        and row["arbitrary_cotangent_adjoint"]["dot_product_absolute_error"] < 1e-8
    )
    return row


def bank_and_shift_audit(rng, n=1024, nt=32):
    started = time.monotonic()
    sigma = 0.7
    t = np.arange(n) * DT
    bank = []
    for k in range(11):
        centre = t[-1] * (0.25 + 0.05 * k)
        pulse = np.exp(-0.5 * ((t - centre) / (0.007 + 0.0005 * k))**2)
        bank.append(pulse * np.cos(2 * np.pi * ((80 + 41 * k) * (t - centre) + 600 * (t - centre)**2)))
    bank.extend([np.ones(n), (-1.0)**np.arange(n)])
    bank = np.asarray(bank)
    bank *= (4 * sigma / np.linalg.norm(bank, axis=1))[:, None]
    data = rng.normal(scale=sigma, size=n) + 1.5 * bank[3]
    weights = np.arange(1, len(bank) + 1, dtype=float)
    weights /= weights.sum()
    btime, qtime = bank @ data / sigma**2, np.sum(bank**2, axis=1) / sigma**2
    coeffs_numpy = pack(np.asarray(forward(np.vstack([data, bank]), nt).coeffs))
    coeffs_jax = pack(np.asarray(forward(np.vstack([data, bank]), nt, "jax").coeffs))
    transform_values = {}
    for key, p in [("numpy", coeffs_numpy), ("jax", coeffs_jax)]:
        b = p[1:] @ p[0] / (n * sigma**2)
        q = np.sum(p[1:]**2, axis=1) / (n * sigma**2)
        transform_values[key] = dict(
            log_bayes_factor=float(finite_bank_log_bayes_factor(b[:, None], q[:, None], 1.0, weights)),
            b_max_error=float(np.max(abs(b - btime))),
            q_max_error=float(np.max(abs(q - qtime))),
        )
    time_value = float(finite_bank_log_bayes_factor(btime[:, None], qtime[:, None], 1.0, weights))
    spectrum = np.fft.rfft(bank, axis=-1)
    spectrum_data = np.fft.rfft(data)
    endpoint_weights = np.full(spectrum.shape[-1], 2.0)
    endpoint_weights[[0, -1]] = 1.0
    bfft = np.real(np.sum(spectrum.conj() * spectrum_data[None, :] * endpoint_weights, axis=1)) / (n * sigma**2)
    qfft = np.sum(abs(spectrum)**2 * endpoint_weights, axis=1) / (n * sigma**2)
    fft_value = float(finite_bank_log_bayes_factor(bfft[:, None], qfft[:, None], 1.0, weights))
    # Fractional shifts are exact periodic Fourier shifts. Remove Nyquist for
    # this separate probe so a noninteger shift preserves a real spectrum.
    shift_samples = 0.371
    shift_bank_spectrum = np.fft.fft(bank[:11], axis=-1)
    shift_bank_spectrum[:, n // 2] = 0
    phase = np.exp(-2j * np.pi * np.fft.fftfreq(n) * shift_samples)
    shifted_spectrum = shift_bank_spectrum * phase
    shifted_time_complex = np.fft.ifft(shifted_spectrum, axis=-1)
    shifted_time = shifted_time_complex.real
    wf = FrequencySeries(shifted_spectrum, df=1 / (n * DT), backend="jax").to_wdm(nt=nt)
    wt = forward(shifted_time, nt, "numpy")
    pshift = pack(np.asarray(wf.coeffs))
    bshift = pshift @ coeffs_jax[0] / (n * sigma**2)
    qshift = np.sum(pshift**2, axis=1) / (n * sigma**2)
    bshift_time = shifted_time @ data / sigma**2
    qshift_time = np.sum(shifted_time**2, axis=1) / sigma**2
    shift_value = float(finite_bank_log_bayes_factor(bshift[:, None], qshift[:, None], 1.0))
    shift_reference = float(finite_bank_log_bayes_factor(bshift_time[:, None], qshift_time[:, None], 1.0))
    # Check differentiation through the installed JAX transform at fixed
    # nuisance parameters against an independently derived time-domain score.
    jbank = jnp.asarray(coeffs_jax[1:])
    jq = jnp.sum(jbank**2, axis=1) / (n * sigma**2)
    jweights = jnp.log(jnp.asarray(weights))
    def score(alpha):
        w = forward(jnp.asarray(data) + alpha * jnp.asarray(bank[1]), nt, "jax")
        p = pack(w.coeffs, xp=jnp)[0]
        jb = jbank @ p / (n * sigma**2)
        return jax.scipy.special.logsumexp(jweights - 0.5 * jnp.log1p(jq) + 0.5 * jb**2 / (1 + jq))
    gradient = float(jax.grad(score)(0.0))
    cross = bank @ bank[1] / sigma**2
    logs = np.log(weights) - 0.5 * np.log1p(qtime) + 0.5 * btime**2 / (1 + qtime)
    posterior_weights = np.exp(logs - logsumexp(logs))
    gradient_reference = float(posterior_weights @ (btime * cross / (1 + qtime)))
    row = dict(
        n=n, nt=nt, templates=len(bank), template_weights=weights.tolist(),
        noise_time_sigma=sigma, amplitude_prior="signed Normal(0,1)", nuisance="fixed",
        time_log_bayes_factor=time_value, fourier_log_bayes_factor=fft_value,
        wdm=transform_values,
        log_bayes_factor_max_absolute_error=float(max(abs(fft_value - time_value), *[abs(v["log_bayes_factor"] - time_value) for v in transform_values.values()])),
        fractional_shift=dict(
            shift_samples=shift_samples, shift_seconds=shift_samples * DT,
            nyquist_rule="zero before fractional shift so the periodic signal remains real",
            maximum_ifft_imaginary_residue=float(np.max(abs(shifted_time_complex.imag))),
            frequency_jax_vs_time_numpy_coeff_relative_error=norm_error(np.asarray(wf.coeffs), np.asarray(wt.coeffs)),
            b_max_error=float(np.max(abs(bshift - bshift_time))),
            q_max_error=float(np.max(abs(qshift - qshift_time))),
            wdm_log_bayes_factor=shift_value, time_log_bayes_factor=shift_reference,
            log_bayes_factor_absolute_error=abs(shift_value - shift_reference),
        ),
        jax_score_gradient=gradient, time_analytic_score_gradient=gradient_reference,
        gradient_absolute_error=abs(gradient - gradient_reference),
        seconds=time.monotonic() - started,
    )
    row["passed"] = bool(
        row["log_bayes_factor_max_absolute_error"] < 1e-8
        and row["fractional_shift"]["frequency_jax_vs_time_numpy_coeff_relative_error"] < 1e-10
        and row["fractional_shift"]["log_bayes_factor_absolute_error"] < 1e-8
        and row["gradient_absolute_error"] < 1e-8
    )
    return row


def run():
    started = time.monotonic()
    source_root = Path(wdm_transform.__file__).parent
    source_paths = [
        "windows.py", "signal_processing.py", "datatypes/series.py", "datatypes/wdm.py",
        "backends/jax_backend.py", "transforms/__init__.py", "transforms/xp_backend.py", "transforms/jax_backend.py",
    ]
    result = dict(
        status="running",
        scope="Deterministic white-Gaussian numerical/normalization preflight only; no real data, colored PSD, sparse-cell approximation, t/psi marginalization, or search result",
        seed=SEED,
        independent_layout="All interior coefficients plus first nt/2 DC and Nyquist coefficients, unique edges multiplied by sqrt(2); divide inner products by N*time_variance",
        runtime=dict(python=platform.python_version(), numpy=np.__version__, jax=jax.__version__, scipy=importlib.metadata.version("scipy"), wdm_transform=importlib.metadata.version("wdm_transform"), jax_x64=bool(jax.config.jax_enable_x64), devices=[str(d) for d in jax.devices()]),
        provenance=dict(script_sha256=sha(__file__), bank_math_sha256=sha(REPO / "studies/compressed_bank_20261010/bank_math.py"), package_source_sha256={p: sha(source_root / p) for p in source_paths}),
        transform_cases=[],
    )
    save(result)
    try:
        if result["runtime"]["wdm_transform"] != "0.5.0":
            raise ValueError("This audited preflight is scoped to installed wdm_transform 0.5.0")
        rng = np.random.default_rng(SEED)
        for n, nt, a in [(1024, 32, 1 / 3), (2048, 64, 1 / 3), (1024, 32, 1 / 4)]:
            row = transform_case(n, nt, a, rng)
            result["transform_cases"].append(row)
            save(result)
            print(json.dumps(row), flush=True)
        result["exact_basis_covariance_audit"] = basis_audit()
        save(result)
        result["finite_bank_and_fractional_shift_audit"] = bank_and_shift_audit(rng)
        result["numerical_passed"] = bool(all(row["passed"] for row in result["transform_cases"]) and result["exact_basis_covariance_audit"]["passed"] and result["finite_bank_and_fractional_shift_audit"]["passed"])
        result["status"] = "completed"
    except Exception as error:
        result["status"] = "failed"
        result["numerical_passed"] = False
        result["exception"] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        result["wall_seconds"] = time.monotonic() - started
        save(result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    run()
