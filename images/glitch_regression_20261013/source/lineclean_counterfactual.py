"""Frozen synthesis-only counterfactual for the original97 training events.

Apply the historical PSD-only line mask when inverting the already fitted
wide-band denoiser outputs. No denoiser/model refit, waveform renormalization,
arrival change, likelihood scoring or validation template prior is performed.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from extraction_diagnosis import CURRENT, HERE, LONG, FS, FRAME, fractions, line_masks, quantiles, sha


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def array_sha(array):
    import hashlib
    x = np.ascontiguousarray(array)
    h = hashlib.sha256(str((x.dtype.str, x.shape)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def main():
    began = time.perf_counter()
    paths = [CURRENT / p for p in ("prepared.npz", "bank_arrays.npz", "bank_freeze.json",
        "data_manifest.json", "denoising.json")]
    paths += [Path(__file__), HERE / "extraction_diagnosis.py", HERE / "extraction_diagnosis.json"]
    hashes = {str(p): sha(p) for p in paths}
    plan = dict(
        study="Synthesis-only line-masked counterfactual,13October2026",
        design_status="Post-protocol diagnostic designed after original evidence results; no independent ranking validation claim",
        scope="Original97 training events only; no refit or validation/evaluation template prior",
        mask_recipe=dict(frequency_grid_hz=.25, primary_band_hz=[30., 1024.],
            running_median_width_hz=4., running_median_kernel_bins=17,
            edge_behavior="scipy.signal.medfilt zero padding; replace nonpositive floor with global positive-PSD median",
            threshold=8., seed_condition="PSD>8*median_floor, within primary band",
            dilation_native_bins=3, dilation_hz=.75,
            active_mask="primary_mask_long AND NOT dilated_seed_mask",
            provenance="Same verified historical _line_notch_mask recipe; expanded from old300–800 to current30–1024 support"),
        operation_order=["Read existing train97 primarywhite globalPCA8/localWDGPCA8 predictions",
            "Zero pad at each unchanged original4s crop index",
            "FFT to original16384 grid",
            "Retain primary band minus PSD-only line mask",
            "Divide by original per-event primary whitening gains",
            "Inverse FFT and extract original2048 crop"],
        preserved=["Denoiser and all learned parameters", "Event IDs/order/split", "Original PSD/gain",
            "White predictions", "Crop/epoch/sign", "Frame/band", "No extra taper or mean subtraction"],
        outputs=dict(archive="lineclean_banks.npz",
            fields=["physical_global", "physical_local", "event_ids"],
            waveform_units="Physical strain, unnormalized; caller applies declared original-observation priors",
            expected_shape=[97, 2048]),
        no_evidence_computed=True, no_fit=True, source_hashes=hashes)
    planpath = HERE / "lineclean_plan.json"
    if planpath.exists():
        if json.loads(planpath.read_text()) != plan:
            raise ValueError("Existing frozen counterfactual plan differs")
    else:
        write(planpath, plan)  # Freeze recipe before any new scoring outcome.
    with np.load(CURRENT / "prepared.npz", allow_pickle=False) as f:
        train = np.asarray(f["roles"]) == "train"
        event_ids = np.asarray(f["event_ids"])[train]
        psd = np.asarray(f["psd_long"])[train]
        gain = np.asarray(f["primary_gain_long"])[train]
        primary_mask = np.asarray(f["primary_mask_long"])
        crop = np.asarray(f["crop_start"])[train]
        freq = np.asarray(f["frequencies_long"])
    if len(event_ids) != 97 or len(set(event_ids)) != 97 or len(freq) != LONG // 2 + 1:
        raise ValueError("Training support/order contract failed")
    if not np.array_equal(primary_mask, (freq >= 30) & (freq <= 1024)):
        raise ValueError("Primary band differs from frozen recipe")
    lines = line_masks(psd, primary_mask)
    supported = primary_mask & ~lines
    arrays = dict(event_ids=event_ids)
    checks = {}
    with np.load(CURRENT / "bank_arrays.npz", allow_pickle=False) as f:
        if not np.array_equal(np.asarray(f["event_ids"])[train], event_ids):
            raise ValueError("Target-bank event ordering differs")
        for label, method in (("global", "time_pca8"), ("local", "wdg_local8")):
            white = np.asarray(f["white_" + method])[train]
            original = np.asarray(f["physical_" + method])[train]
            original_full = np.asarray(f["full_physical_" + method])[train]
            padded = np.zeros((97, LONG))
            for i, start in enumerate(crop):
                padded[i, start:start + FRAME] = white[i]
            spectrum = np.fft.rfft(padded, axis=1)
            direct_original = np.fft.irfft(np.divide(spectrum, gain,
                out=np.zeros_like(spectrum), where=primary_mask & (gain > 0)), n=LONG, axis=1)
            replay_error = np.linalg.norm(direct_original - original_full, axis=1) / np.linalg.norm(original_full, axis=1)
            if replay_error.max() > 1e-10:
                raise ValueError("Unmodified original synthesis replay failed")
            selected = np.where(supported, spectrum, 0.)
            physical_full = np.fft.irfft(np.divide(selected, gain,
                out=np.zeros_like(spectrum), where=supported & (gain > 0)), n=LONG, axis=1)
            physical = np.asarray([row[start:start + FRAME] for row, start in zip(physical_full, crop)])
            if physical.shape != (97, FRAME) or not np.isfinite(physical).all():
                raise ValueError("Invalid counterfactual bank")
            norm = np.sqrt(np.sum(physical ** 2, axis=1) / FS)
            if np.any(norm <= 0):
                raise ValueError("Null counterfactual template; no prior-weight omission allowed")
            projected_white = np.fft.irfft(selected, n=LONG, axis=1)
            fullenergy = np.sum(physical_full ** 2, axis=1)
            checks[label] = dict(
                original_synthesis_relative_replay=quantiles(replay_error),
                synthesis_support_loss=quantiles(np.sum((padded - projected_white) ** 2, axis=1) / np.sum(padded ** 2, axis=1)),
                original_physical_tail=quantiles(1 - np.sum(original ** 2, axis=1) / np.sum(original_full ** 2, axis=1)),
                lineclean_physical_tail=quantiles(1 - np.sum(physical ** 2, axis=1) / fullenergy),
                original_frame_physical_fractions={k: quantiles(v) for k, v in fractions(original).items()},
                lineclean_frame_physical_fractions={k: quantiles(v) for k, v in fractions(physical).items()},
                frame_hrss_ratio_clean_to_original=quantiles(norm / np.sqrt(np.sum(original ** 2, axis=1) / FS)),
                full_physical_energy_ratio_clean_to_original=quantiles(fullenergy / np.sum(original_full ** 2, axis=1)),
                null_templates=0,
                physical_array_sha256=array_sha(physical))
            arrays["physical_" + label] = physical
    output = HERE / "lineclean_banks.npz"
    if output.exists():
        with np.load(output, allow_pickle=False) as f:
            if set(f.files) != set(arrays) or any(not np.array_equal(f[k], v) for k, v in arrays.items()):
                raise ValueError("Refusing overwrite of different frozen counterfactual bank")
    else:
        np.savez_compressed(output, **arrays)
    unchanged = all(sha(p) == h for p, h in hashes.items())
    if not unchanged:
        raise ValueError("Counterfactual source/input changed")
    result = dict(status="PASS; frozen synthesis-only counterfactual; no evidence outcome",
        plan_sha256=sha(planpath), source_hashes=hashes, inputs_unchanged=unchanged,
        output_path=str(output), output_sha256=sha(output), archive_bytes=output.stat().st_size,
        array_shapes={k: list(v.shape) for k, v in arrays.items()},
        training_event_ids=event_ids.tolist(), line_mask_sha256=array_sha(lines),
        removed_native_bins=quantiles(lines.sum(1)), methods=checks,
        limitations=["Designed after observed original-bank weaknesses; assessment will be a diagnostic ablation",
            "PSD-outlier masks and energy/tail summaries do not establish clean real-glitch truth",
            "No waveform prior or inference statistic changed here; complete-hRSS normalization remains a caller choice",
            "Line exclusion removes available source/noise frequencies; it is an extraction hypothesis, not a claim to recover them"],
        wall_seconds=time.perf_counter() - began)
    write(HERE / "lineclean_diagnostics.json", result)
    print(json.dumps(dict(status=result["status"], bank_sha256=result["output_sha256"],
        plan_sha256=result["plan_sha256"], diagnostics_sha256=sha(HERE / "lineclean_diagnostics.json"),
        wall_seconds=result["wall_seconds"])))


if __name__ == "__main__":
    main()
