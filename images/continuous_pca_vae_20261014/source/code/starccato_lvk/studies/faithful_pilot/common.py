"""Portable provenance and atomic study records."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
DEFAULT_OUT = REPO / "out_faithful_pca_vae"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def object_sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path, value):
    write_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text())


def save_npz(path, **arrays):
    import io
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    write_bytes(path, stream.getvalue())


def relative(path):
    return str(Path(path).resolve().relative_to(WORKSPACE))


def check_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Input/artifact hash changed: {path}")


def contract():
    """Execution choices fixed without looking at new evaluation scores."""
    return dict(
        schema_version=1, seed=2026091801,
        scope="Historical-data development pilot, not blind confirmation",
        fs=4096, duration=4, band=[300., 800.],
        data_tukey_alpha=0.2, template_tukey_alpha=0.2,
        highpass_hz=50., highpass_order=6,
        source_cross_zero=True, known_sky=True,
        time_prior=[-0.01, 0.01], polarization_prior=[0., float(np.pi)],
        amplitude_sigma=1e-22,
        noise_scale_prior=dict(distribution="inverse_gamma", shape=100., scale=99.),
        background_weights=dict(noise=0.5, glitch=0.25, independent_signal=0.25),
        background_population_weights=dict(noise=0.5, glitch=0.5),
        target_background_acceptance=0.1, primary_snrs=[6, 8],
        injection_snrs=[4, 6, 8, 12], evaluation_waveforms=24,
        pca_dimensions=list(range(1, 17)) + [24, 32],
        vae_dimensions=[2, 4, 5, 6, 8, 12, 16], training_seeds=[0, 1, 2],
        pca_smee=dict(center=False, coefficient_prior="uniform",
                      bound_padding_fraction=0.1, padding="0.1 * (training max - min) at each endpoint"),
        pca_gaussian=dict(center=True, covariance_ddof=1),
        training=dict(initial_updates=8000, maximum_updates=16000,
                      batch_size=64, learning_rate=3e-4, final_lr_fraction=0.1,
                      gradient_clip=1., capacity=12., capacity_warmup_updates=500,
                      beta_capacity=5., normalize_decoder_output=True,
                      checkpoint_metric="deterministic mean squared error on checkpoint groups only",
                      extension="If any seed improves mean checkpoint-validation MSE by >1% in updates 7001-8000 versus 6001-7000, extend all three seeds at that dimension to 16000"),
        selection=dict(median_regret_nats=0.5, p90_regret_nats=1.,
                       validation_snrs=[8, 17], validation_waveforms=12,
                       noise_realizations=2, seed_tie_break="lowest seed"),
        evidence=dict(nlive=500, slices=10, repeats=2, dlogz=0.1,
                      max_samples=80000, direct_loglike_tolerance=0.01,
                      reference_logz_tolerance=0.1, reference_error=0.05),
        resource_policy="Measure development costs and freeze a finite resource cap before releasing population inference",
    )


def verify(out, sources=False):
    out = Path(out)
    manifest = read_json(out / "manifest.json")
    for name, digest in manifest["artifacts"].items():
        check_hash(out / name, digest)
    if sources:
        for path, digest in manifest["sources"].items():
            check_hash(WORKSPACE / path, digest)
    return manifest
