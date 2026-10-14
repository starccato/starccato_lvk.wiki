"""Explicit waveform priors, without substituting a Gaussian for SMEE."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.signal.windows import tukey

from .common import check_hash, read_json, save_npz, sha, verify, write_json


@dataclass
class LinearPrior:
    mean: np.ndarray
    basis: np.ndarray
    prior: str
    lower: np.ndarray
    upper: np.ndarray

    @property
    def dimension(self):
        return self.basis.shape[1]

    def transform(self, unit):
        unit = np.asarray(unit)
        if np.any((unit <= 0) | (unit >= 1)):
            raise ValueError("Use unit coordinates strictly inside (0,1)")
        return ndtri(unit) if self.prior == "normal" else self.lower + unit*(self.upper-self.lower)

    def generate(self, latent):
        return np.asarray(latent) @ self.basis.T + self.mean

    def project(self, x, bounded=False):
        coefficients = np.linalg.lstsq(self.basis, (np.asarray(x)-self.mean).T, rcond=None)[0].T
        if bounded and self.prior == "uniform":
            coefficients = np.clip(coefficients, self.lower, self.upper)
        return self.generate(coefficients)


def fit_linear(train, dimension, family):
    train = np.asarray(train, dtype=np.float64)
    if train.ndim != 2 or not np.isfinite(train).all():
        raise ValueError("Invalid training array")
    if dimension < 1 or dimension >= min(train.shape):
        raise ValueError("Dimension must be positive and below sample/feature rank")
    if family not in {"pca_gaussian", "pca_smee"}:
        raise ValueError(f"Unknown PCA prior: {family}")
    mean = train.mean(0) if family == "pca_gaussian" else np.zeros(train.shape[1])
    _, singular, vt = np.linalg.svd(train-mean, full_matrices=False)
    if singular[dimension-1] <= singular[0]*1e-12:
        raise ValueError("Requested PCA dimension exceeds numerical rank")
    # Canonical signs make training products reproducible across SVD sign choices.
    basis = vt[:dimension].T.copy()
    signs = np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(dimension)])
    basis *= signs
    if family == "pca_gaussian":
        basis *= singular[:dimension] / np.sqrt(len(train)-1)
        lower, upper = np.full(dimension, -np.inf), np.full(dimension, np.inf)
        prior = "normal"
    else:
        coefficients = train @ basis
        width = np.ptp(coefficients, axis=0)
        if np.any(width <= 0):
            raise ValueError("Degenerate SMEE training coefficient bounds")
        lower = coefficients.min(0) - .1*width
        upper = coefficients.max(0) + .1*width
        prior = "uniform"
    return LinearPrior(mean, basis, prior, lower, upper), singular**2 / np.sum(singular**2)


def load_linear(path):
    path = Path(path)
    metadata = read_json(path.with_suffix(".json"))
    check_hash(path, metadata["artifact_sha256"])
    with np.load(path, allow_pickle=False) as a:
        model = LinearPrior(a["mean"], a["basis"], str(a["prior"]), a["lower"], a["upper"])
    return model, metadata


def waveform_shapes(raw, fs, alpha=.2, common_amplitude=False):
    """Normalize *after* the declared taper so |amplitude| is physical h_rss."""
    raw = np.asarray(raw)
    shapes = raw * tukey(raw.shape[-1], alpha)
    if common_amplitude:
        energy = np.sum(shapes**2, axis=-1, keepdims=True) / fs
        if np.any(energy <= np.finfo(float).tiny):
            raise ValueError("Zero waveform has no normalized shape")
        shapes = shapes / np.sqrt(energy)
    return shapes


def metrics(truth, prediction, fs=4096, alpha=.2):
    """Unweighted time error and fixed flat-PSD band shape error; never a posterior."""
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    ft = np.fft.rfft(waveform_shapes(truth, fs, alpha), n=4096, axis=-1)
    fp = np.fft.rfft(waveform_shapes(prediction, fs, alpha), n=4096, axis=-1)
    f = np.fft.rfftfreq(4096, 1/fs)
    band = (f >= 300) & (f <= 800)
    cross = np.real(np.sum(ft[:, band].conj()*fp[:, band], axis=-1))
    denom = np.sqrt(np.sum(abs(ft[:, band])**2, axis=-1)*np.sum(abs(fp[:, band])**2, axis=-1))
    mismatch = 1 - abs(cross)/np.maximum(denom, np.finfo(float).tiny)
    mse = np.mean((truth-prediction)**2, axis=-1)
    return dict(mean_mse=float(mse.mean()), median_mse=float(np.median(mse)),
                mismatch_median=float(np.median(mismatch)), mismatch_p90=float(np.quantile(mismatch, .9)),
                metric="Flat-PSD 300-800 Hz overlap, sign optimized, no time maximization; time MSE keeps amplitude")


def fit_pcas(out):
    out = Path(out)
    verify(out)
    config = read_json(out / "protocol.json")
    with np.load(out / "waveforms_train.npz") as a:
        train = a["x"]
    with np.load(out / "waveforms_checkpoint_validation.npz") as a:
        validation = a["x"]
    records = []
    for family in ["pca_smee", "pca_gaussian"]:
        # One full SVD per rank is inexpensive at this scale; no held-out inputs fit it.
        for dimension in config["pca_dimensions"]:
            stem = out / "models" / f"{family}_d{dimension}"
            if stem.with_suffix(".json").exists():
                _, record = load_linear(stem.with_suffix(".npz"))
                if record["manifest_sha256"] != sha(out / "manifest.json") or record["code_sha256"] != sha(__file__):
                    raise ValueError("Existing PCA artifact uses another contract or implementation")
            else:
                model, variance = fit_linear(train, dimension, family)
                path = stem.with_suffix(".npz")
                save_npz(path, mean=model.mean, basis=model.basis, prior=np.asarray(model.prior),
                         lower=model.lower, upper=model.upper, variance_fraction=variance)
                record = dict(family=family, dimension=dimension, artifact_sha256=sha(path),
                              manifest_sha256=sha(out / "manifest.json"), code_sha256=sha(__file__),
                              train_sha256=sha(out / "waveforms_train.npz"),
                              variance_fraction=float(variance[:dimension].sum()),
                              checkpoint_validation=metrics(validation, model.project(validation)),
                              centered=family == "pca_gaussian", prior=model.prior,
                              inference_selected=False)
                if model.prior == "uniform":
                    record["bounded_checkpoint_validation"] = metrics(validation, model.project(validation, bounded=True))
                    record["padding"] = config["pca_smee"]["padding"]
                write_json(stem.with_suffix(".json"), record)
            records.append(record)
    write_json(out / "pca_candidates.json", records)
    return dict(state="PCA candidates fitted; evidence dimension selection pending", candidates=len(records))
