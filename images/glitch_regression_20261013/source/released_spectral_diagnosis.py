"""Source/band diagnostics of already frozen released templates and fits.

No optimization, training, evidence or source-data acquisition. Spectra use
the explicitly declared4096Hz study grid, not an inferred H5 time coordinate.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
LVK = HERE.parents[1]
OUT = LVK / "out_glitch_regression_20261013/released"
BASE = LVK / "out_wdg_glitch_bank_20261013"
sys.path.insert(0, str(LVK / "studies/wdg_glitch_bank_20261013"))
import bank_scoring as scoring

MODELS = ("released_o2_gengli", "released_o3_pca8")
FS, N = 4096, 2048


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qs(values):
    return dict(zip(("min", "p10", "median", "p90", "max"),
                    map(float, np.quantile(values, (0, .1, .5, .9, 1)))))


def metadata_only(path):
    """Read schema/attributes only, never archived waveform dataset values."""
    with h5py.File(path, "r") as file:
        result = dict(root_attributes={str(k): str(v) for k, v in file.attrs.items()},
                      top_keys=list(file))
        if "blip" in file:
            result["blip_dataset_shape"] = list(file["blip"].shape)
            result["blip_dataset_attributes"] = {str(k): str(v) for k, v in file["blip"].attrs.items()}
        return result


def main():
    input_names = ("released_training_shapes.npz", "released_input_freeze.json",
        "released_input_provenance.json", "continuous_fit_predictions.npz",
        "continuous_fit_summary.json", "continuous_fits.csv")
    inputs = [OUT / name for name in input_names]
    freeze = json.loads((OUT / "released_input_freeze.json").read_text())
    provenance = json.loads((OUT / "released_input_provenance.json").read_text())
    fits = json.loads((OUT / "continuous_fit_summary.json").read_text())
    if sha(OUT / "released_input_freeze.json") != provenance["freeze_sha256"] or sha(OUT / "released_training_shapes.npz") != provenance["archive_sha256"]:
        raise ValueError("Released finite sources changed")
    for name in ("continuous_fit_predictions.npz", "continuous_fits.csv"):
        if sha(OUT / name) != fits["output_hashes"][name]:
            raise ValueError("Frozen completed predictions/results changed")
    if fits["completed"] != 52 or fits["status"] != "complete":
        raise ValueError("Expected the complete52 prior-free fits")
    inputs += [BASE / "calibration_noise.npz", BASE / "data_manifest.json", Path(__file__),
        LVK / "studies/wdg_glitch_bank_20261013/bank_scoring.py",
        LVK / "studies/glitch_regression_20261013/released_inputs.py",
        LVK / "studies/build_blip_training_set.py"]
    model_metadata = {}
    for record in freeze["models"]:
        path = Path(record["model_path"])
        if sha(path) != record["model_sha256"]:
            raise ValueError("Released model identity changed")
        inputs.append(path)
        model_metadata[record["tag"]] = metadata_only(path)
    aligned = LVK.parent / "starccato_jax/src/starccato_jax/data/datasets/aligned_data.h5"
    aligned_metadata = metadata_only(aligned) if aligned.exists() else None
    # It supplies schema context only; do not read/hash its waveform bytes.
    hashes = {str(p): sha(p) for p in inputs}
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    if sha(BASE / "calibration_noise.npz") != manifest["calibration_noise_sha256"]:
        raise ValueError("Reference calibration PSD source changed")
    with np.load(BASE / "calibration_noise.npz", allow_pickle=False) as file:
        psd, longpsd = np.asarray(file["psd_short"])[0], np.asarray(file["psd_long"])[0]
        psd_id = str(file["ids"][0])
    chol, weights, covariance = scoring.metric(psd, longpsd)
    with (OUT / "continuous_fits.csv").open() as stream:
        fitted = {(r["model"], r["case"]): r for r in csv.DictReader(stream)}
    values = []
    with np.load(OUT / "released_training_shapes.npz", allow_pickle=False) as file:
        ids = np.asarray(file["event_ids"])
        for model in MODELS:
            shapes = np.asarray(file[model], dtype=float)
            for event, shape in zip(ids, shapes):
                values.append((model, "finite97_encoded_O3_training_core", str(event), shape, None))
    with np.load(OUT / "continuous_fit_predictions.npz", allow_pickle=False) as file:
        for model in MODELS:
            for case in fits["case_setup"]:
                key = model + "__" + case + "__native512"
                row = fitted[(model, case)]
                source = np.pad(np.asarray(file[key], dtype=float) * np.sqrt(8.), (768, 768))
                source = scoring.zero_shift(source, int(row["selected_shift_samples"]))
                cohort = "continuous_bestfound_noisy_validation25" if case.startswith("observed_") else "continuous_bestfound_clean_pulse1"
                values.append((model, cohort, case, source, row))
    shapes = np.asarray([v[3] for v in values])
    features = scoring.white(scoring.raw_features(shapes * scoring.SIGMA_H), chol, weights)
    reference_q = np.sum(features * features, axis=1)
    frequencies = np.fft.rfftfreq(N, 1 / FS)
    masks = dict(below30=frequencies < 30, from30to300=(frequencies >= 30) & (frequencies < 300),
        from300to800=(frequencies >= 300) & (frequencies <= 800),
        above800=frequencies > 800)
    spectral = abs(np.fft.rfft(shapes, axis=1)) ** 2
    spectral[:, 1:-1] *= 2
    total = spectral.sum(1)
    rows = []
    for index, (model, cohort, event, shape, fit) in enumerate(values):
        p = spectral[index]
        inband = masks["from300to800"]
        row = dict(model=model, cohort=cohort, event_or_case=event,
            shape_hrss=float(np.sqrt(np.sum(shape ** 2) / FS)),
            peak_physical_frequency_hz=float(frequencies[np.argmax(p)]),
            energy_centroid_frequency_hz=float(np.sum(frequencies * p) / total[index]),
            peak_retained_band_frequency_hz=float(frequencies[inband][np.argmax(p[inband])]),
            reference_psd_template_q=float(reference_q[index]))
        row.update({"physical_energy_fraction_" + name: float(p[mask].sum() / total[index]) for name, mask in masks.items()})
        row.update(actual_fit_q=float(fit["template_norm_q"]) if fit else None,
            actual_fit_absolute_amplitude_sigma=abs(float(fit["signed_amplitude_mle_sigma"])) if fit else None,
            actual_fit_best_overlap=float(fit["best_found_absolute_overlap"]) if fit else None,
            actual_fit_latent_norm=float(fit["latent_norm"]) if fit else None)
        rows.append(row)
    columns = list(rows[0])
    with (OUT / "released_spectral_diagnosis.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    summary = {}
    for model in MODELS:
        summary[model] = {}
        for cohort in sorted({r["cohort"] for r in rows}):
            selected = [r for r in rows if r["model"] == model and r["cohort"] == cohort]
            summary[model][cohort] = dict(n=len(selected), metrics={name: qs([r[name] for r in selected])
                for name in columns[3:] if all(r[name] is not None for r in selected)})
    result = dict(status="complete, unchanged frozen inputs", rows=len(rows), source_hashes=hashes,
        summary=summary, sampling=dict(study_rate_hz=FS, frame_samples=N, native_decoder_samples=512,
            embedding=freeze["embedding"], declared_fourier_bin_width_hz=FS/N,
            released_H5_metadata=model_metadata, original_O2_loader_h5_metadata_only=aligned_metadata,
            training_time_grid="No sampling rate/time grid encoded in either releasedH5 or aligned_data.h5 attributes;4096Hz is verified studyadapter/O3extraction convention. IndependentO2trainingtimegrid certification remains unavailable.",
            no_sample_rate_defect_established=True),
        definitions=dict(shape_hrss="Norm of unit-hRSS shape in s^-1/2; external physicalstrain sqrt(s) amplitude still required",
            fractions="Unwindowed2048 physicalshape Parseval energy, not colored-noise SNR or evidence",
            reference_psd_q="Common firstcalibrationPSD, originalnative4scrop covariance, sigma_Hfixed; continuous uses selectedarrival, finiteuseszeroarrival",
            actual_fit_q="The original fitted observation-specificPSD/arrival metric; distinct from referencePSD diagnostic"),
        reference_psd=dict(id=psd_id, covariance_sha256=covariance["covariance_sha256"],
            native_psd_sha256=covariance["native_psd_sha256"], physical_sigma_H=scoring.SIGMA_H),
        warnings=["Finite97codes encode O3narrow targets into each releasedmodel; this artificial empirical prior is not its historicalNormal latentprior.",
            "No prior draws or new fits are performed; spectra characterize these97/25 fixedpoints only.",
            "Very small retained-band fractions permit profileoverlap to be achieved with large physicalamplitudes; neither fixes morphology nor validates evidence.",
            "The supplied fixed-width ablation does not rescue O2finitebank classifications; no amplitude-only explanation is asserted.",
            "No full physical waveform/sample-rate defect is inferred merely from a lowfrequency model in a higherfrequency likelihood band.",
            "The25noisy development observations may overlap releasedO3training; no cleantruth/generalization claim.",
            "The existingO2float32 gradient finite-difference discrepancy remains recorded in continuous_fit_readout.json."],
        output_csv_sha256=sha(OUT / "released_spectral_diagnosis.csv"))
    result["inputs_unchanged"] = all(sha(p) == h for p, h in hashes.items())
    if not result["inputs_unchanged"]:
        raise ValueError("Source changed during read-only diagnosis")
    path = OUT / "released_spectral_diagnosis.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(dict(status=result["status"], rows=len(rows), sha256=sha(path))))


if __name__ == "__main__":
    main()
