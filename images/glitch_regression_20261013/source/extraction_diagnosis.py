"""Read-only source/support diagnostics for the existing 97/25 glitch split.

No fitting, inference, model selection or scientific protocol changes. The
historical extraction is replayed with its frozen denoiser, then compared with
existing physical bank estimates. These are noisy estimates, not clean truth.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.signal import medfilt
from scipy.signal.windows import tukey

HERE = Path(__file__).resolve().parent
LVK = HERE.parent
CURRENT = LVK / "out_wdg_glitch_bank_20261013"
OLD = LVK.parent / "blip_train_grouped"
FS, LONG, FRAME = 4096, 16384, 2048


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantiles(values):
    return dict(zip(("min", "p10", "median", "p90", "max"),
                    map(float, np.quantile(values, (0, .1, .5, .9, 1)))))


def power(values):
    result = abs(np.fft.rfft(values, axis=1)) ** 2
    result[:, 1:-1] *= 2
    return result


def fractions(values):
    p = power(values)
    f = np.fft.rfftfreq(values.shape[1], 1 / FS)
    total = p.sum(1)
    return {name: p[:, mask].sum(1) / total for name, mask in (
        ("below30", f < 30), ("30to300", (f >= 30) & (f < 300)),
        ("300to800", (f >= 300) & (f <= 800)), ("above800", f > 800))}


def line_masks(psds, band):
    """Replay the old PSD-only threshold8 and +/-3 native-bin line rule."""
    result = []
    for psd in psds:
        floor = medfilt(psd, 17)  # 4 Hz smoothing on the 0.25 Hz grid.
        floor = np.where(floor > 0, floor, np.median(psd[psd > 0]))
        lines = (psd > 8 * floor) & band
        indices = np.flatnonzero(lines)
        for shift in range(1, 4):
            lines[np.clip(indices - shift, 0, len(psd) - 1)] = True
            lines[np.clip(indices + shift, 0, len(psd) - 1)] = True
        result.append(lines & band)
    return np.asarray(result)


def main():
    began = time.perf_counter()
    paths = [CURRENT / p for p in ("prepared.npz", "bank_arrays.npz",
        "data_manifest.json", "denoising.json", "bank_freeze.json")]
    paths += [OLD / p for p in ("blip_o3a_grouped.npz",
        "blip_o3a_grouped.json", "blip_o3a_grouped_denoiser.npz", "selection.json")]
    paths += [LVK / "studies" / p for p in ("build_blip_training_set.py",
        "blip_core_extract.py", "wdg_glitch_bank_20261013/denoising.py",
        "wdg_glitch_bank_20261013/SCORING.md")]
    paths += [LVK / "src/starccato_lvk/analysis/multidet_data_prep.py", Path(__file__)]
    hashes = {str(p): sha(p) for p in paths}
    with np.load(CURRENT / "prepared.npz", allow_pickle=False) as f:
        data = {k: f[k].copy() for k in ("raw_long", "psd_long", "event_ids",
            "roles", "peak_index", "frequencies_long", "secondary_white_long",
            "primary_gain_long")}
    with np.load(CURRENT / "bank_arrays.npz", allow_pickle=False) as f:
        bank = {k: f[k].copy() for k in f.files if k.startswith(("white_",
            "physical_", "full_physical_", "tail_"))}
    meta = json.loads((CURRENT / "data_manifest.json").read_text())
    oldmeta = json.loads((OLD / "blip_o3a_grouped.json").read_text())
    with np.load(OLD / "blip_o3a_grouped_denoiser.npz", allow_pickle=False) as f:
        mean, basis = f["mean"].copy(), f["basis"].copy()
    archived = {}
    with np.load(OLD / "blip_o3a_grouped.npz", allow_pickle=False) as f:
        for role in ("train", "val"):
            for row, event in zip(f[role], f[role + "_groups"]):
                archived.setdefault(str(event), row * oldmeta["train_fitted_scale"])
    ids, roles = data["event_ids"], data["roles"]
    if sum(roles == "train") != 97 or sum(roles == "validation") != 25:
        raise ValueError("Expected the original development97/25 split")
    if set(ids) != set(archived):
        raise ValueError("Historical and current source event sets differ")
    for role, oldkey in (("train", "train_event_ids"), ("validation", "validation_event_ids")):
        if set(ids[roles == role]) != set(oldmeta[oldkey]):
            raise ValueError("Role membership changed")
    raw, psds, freq = data["raw_long"], data["psd_long"], data["frequencies_long"]
    narrow = (freq >= 300) & (freq <= 800)
    narrow_lines = line_masks(psds, narrow)
    keep = narrow & ~narrow_lines
    # Historical whiten_bundle gain: dt * sqrt(4*df/PSD), df=.25 Hz.
    gain = keep / (FS * np.sqrt(psds))
    white = np.fft.irfft(np.fft.rfft((raw - raw.mean(1)[:, None]) *
        tukey(LONG, .05), axis=1) * gain, n=LONG, axis=1)
    catalog = np.asarray([r["catalog_index_native"] for r in meta["source_records"]])
    index = np.arange(len(raw))[:, None]
    search = catalog[:, None] + np.arange(-1024, 1024)
    oldpeak = catalog + np.argmax(abs(white[index, search]), axis=1) - 1024
    same_window_secondary_peak = catalog + np.argmax(
        abs(data["secondary_white_long"][index, search]), axis=1) - 1024
    core = white[index, oldpeak[:, None] + np.arange(-256, 256)]
    core *= np.sign(core[:, 256])[:, None]
    denoised = mean + (core - mean) @ basis.T @ basis
    padded = np.zeros_like(raw)
    oldindices = oldpeak[:, None] + np.arange(-256, 256)
    padded[index, oldindices] = denoised
    oldfull = np.fft.irfft(np.divide(np.fft.rfft(padded, axis=1), gain,
        out=np.zeros((len(raw), len(freq)), complex), where=gain > 0), n=LONG, axis=1)
    replay = oldfull[index, oldindices]
    original = np.asarray([archived[str(event)] for event in ids])
    replay_error = np.linalg.norm(replay - original, axis=1) / np.linalg.norm(original, axis=1)
    if replay_error.max() > 1e-10:
        raise ValueError("Historical extraction replay failed")
    old_tail = 1 - np.sum(replay ** 2, axis=1) / np.sum(oldfull ** 2, axis=1)
    wide_lines = line_masks(psds, (freq >= 30) & (freq <= 1024))
    full_stats = {}
    for method in ("time_pca8", "wdg_local8"):
        p = power(bank["full_physical_" + method])
        rewhite = power(np.fft.irfft(np.fft.rfft(bank["full_physical_" + method],
            axis=1) * data["primary_gain_long"], n=LONG, axis=1))
        full_stats[method] = dict(physical_line_fraction=(p * wide_lines).sum(1) / p.sum(1),
            rewhitened_line_fraction=(rewhite * wide_lines).sum(1) / rewhite.sum(1),
            dominant_physical_frequency_hz=freq[np.argmax(p, axis=1)])
    physical = {method: fractions(bank["physical_" + method]) for method in
                ("identity", "time_pca8", "wdg_local8")}
    physical["historical_grouped512"] = fractions(original)
    whitefrac = {method: fractions(bank["white_" + method])["300to800"] for method in
                 ("identity", "time_pca8", "wdg_local8")}
    result = dict(status="PASS historical source replay and unchanged-input gates",
        scope="Read-only97train/25validation development extraction diagnosis; no fit or evidence rerun",
        versions=dict(numpy=np.__version__, scipy=scipy.__version__),
        source_hashes=hashes, historical_replay_relative_error=quantiles(replay_error),
        definitions=dict(energy_fraction="Unwindowed native-frame Parseval physical energy; not detector SNR or logBF",
            full_synthesis_tail="Energy outside retained physical frame after full4s inverse whitening; noisy estimate, not clean-truth signal loss",
            lines="PSD-only running-median threshold8 plus/minus3 native0.25Hz bins; descriptive mask, not identification of a physical noise source",
            peak_comparison="Historical exact narrow/notched extraction versus new primary; also narrow with same current Tukey window"),
        comparison=dict(old="300–800Hz with PSD-line notches;512samples;sign-aligned centered training-only PCA8; row-standardized continuous model",
            current="30–1024Hz unnotched;2048samples;sign-symmetric zero-mean extraction; physical unit-hRSS finite97-event bank"),
        roles={})
    for role in ("train", "validation"):
        use = roles == role
        displacement = abs(data["peak_index"] - oldpeak)
        current_displacement = abs(data["peak_index"] - same_window_secondary_peak)
        result["roles"][role] = dict(n=int(use.sum()),
            historical_peak_displacement_ms=quantiles(displacement[use] * 1000 / FS),
            historical_peak_displacement_exceeds_16samples=int(sum(displacement[use] > 16)),
            same_current_window_secondary_peak_displacement_ms=quantiles(current_displacement[use] * 1000 / FS),
            historical_narrow_removed_bins=quantiles(narrow_lines.sum(1)[use]),
            old512_physical_synthesis_tail=quantiles(old_tail[use]),
            physical_energy_fractions={m: {b: quantiles(v[use]) for b, v in parts.items()}
                                       for m, parts in physical.items()},
            primary_white300to800_fraction={m: quantiles(v[use]) for m, v in whitefrac.items()},
            new2048_physical_synthesis_tail={m: quantiles(bank["tail_" + m][use])
                                             for m in ("identity", "time_pca8", "wdg_local8")},
            full4s_line_and_frequency={m: {k: quantiles(v[use]) for k, v in parts.items()}
                                      for m, parts in full_stats.items()})
    result["all122_full_synthesis"] = {m: {k: quantiles(v) for k, v in parts.items()}
                                       for m, parts in full_stats.items()}
    result["limitations"] = [
        "No clean real glitch truth; line/tail fractions are noisy extraction estimates.",
        "Physical energy outside the scoring band changes a complete-hRSS shape prior but is not a measured Bayes-factor cause.",
        "Old512 and new2048 tail fractions use different frame lengths and extraction recipes.",
        "Same observed-event split controls membership; hypotheses, amplitude/time priors, covariance, and detector coherence differ across historical inference runs.",
        "Finite97 templates cannot access arbitrary continuous PCA/VAE combinations;32-template signal bank also differs from prior continuous models.",
        "The exact covariance score is invariant under supported Fourier/WDG coordinates; extraction/locality may change the model.",
    ]
    result["wall_seconds"] = time.perf_counter() - began
    result["inputs_unchanged"] = all(sha(p) == h for p, h in hashes.items())
    if not result["inputs_unchanged"]:
        raise ValueError("Input changed during diagnosis")
    output = HERE / "extraction_diagnosis.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(dict(status=result["status"], path=str(output), sha256=sha(output),
                         old_replay_max=float(replay_error.max()), wall_seconds=result["wall_seconds"])))


if __name__ == "__main__":
    main()
