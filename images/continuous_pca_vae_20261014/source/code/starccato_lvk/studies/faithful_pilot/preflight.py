"""Development-only Fourier parity and resource measurements, not ranking."""
from __future__ import annotations

from pathlib import Path
import time

import h5py
import numpy as np

from .common import WORKSPACE, check_hash, object_sha, read_json, save_npz, sha, verify, write_json
from .data import extrinsics
from .likelihood import Projection, Segment, prepare_segment, response, template_matrix


def load_segments(episode, category, config):
    result = {}
    if episode.get("format") == "hdf5":
        for detector, record in episode["bundles"][category].items():
            path = WORKSPACE / record["path"]
            check_hash(path, record["sha256"])
            with h5py.File(path) as f:
                full = f["full_strain/values"][:]
                t0 = float(f["full_strain"].attrs["t0"])
                gps = float(f.attrs["trigger_time"])
                psd = f["psd/values"][:]
                np.testing.assert_allclose(f["psd/frequencies"][:], np.fft.rfftfreq(16384, 1/4096))
            result[detector] = prepare_segment(full, t0, gps, psd, config)
    else:
        path = WORKSPACE / episode["path"]
        check_hash(path, episode["sha256"])
        with np.load(path) as a:
            for detector in ["H1", "L1"]:
                prefix = category+"_"+detector
                result[detector] = prepare_segment(a[prefix+"_full"], float(a[prefix+"_t0"]),
                    float(a[prefix+"_gps"]), a[prefix+"_psd"], config)
    return result


def freeze_preflight(out):
    out = Path(out)
    verify(out)
    path = out / "preflight_cases.json"
    if path.exists():
        return read_json(path)
    cfg = read_json(out / "protocol.json")
    development = read_json(out / "development.json")
    validation = read_json(out / "validation_injections.json")["waveforms"]
    rng = np.random.default_rng(cfg["seed"]+100)
    cases = []
    for i, episode in enumerate(development[:3]):
        sky = extrinsics(rng)
        gps = episode["bundles"]["noise"]["H1"]["source_gps"]
        # Development diagnostic deliberately includes a weak second response.
        if i == 1:
            for _ in range(10000):
                r = response(gps, sky)
                power = np.array([(v["plus_zero"]*np.cos(2*sky["psi"])+v["plus_quarter"]*np.sin(2*sky["psi"]))**2 for v in r.values()])
                if power.sum() > 1e-6 and power.min()/power.sum() < .01:
                    break
                sky = extrinsics(rng)
            else:
                raise RuntimeError("Unable to construct weak-response development diagnostic")
        for category, snr in [("noise", 0), ("glitch", 0), ("signal", 4), ("signal", 17)]:
            cases.append(dict(id=f"dev_{episode['id']}_{category}_{snr}", episode=episode["id"],
                category=category, snr=snr, waveform=validation[i], extrinsics=sky, virtual_gps=gps,
                role="development", response_diagnostic="weak_second" if i == 1 else "random"))
    record = dict(manifest_sha256=sha(out / "manifest.json"), cases=cases,
                  selection="First three frozen development episodes; first validation identities; random sky with one declared weak-response diagnostic")
    write_json(path, record)
    return record


def prepare_case(out, case):
    out = Path(out)
    cfg = read_json(out / "protocol.json")
    episodes = read_json(out / ("development.json" if case["role"] == "development" else "episodes.json"))
    episode = next(e for e in episodes if e.get("id", e.get("event", {}).get("id")) == case["episode"])
    segments = load_segments(episode, "glitch" if case["category"] == "glitch" else "noise", cfg)
    partition = "evidence_validation" if case["role"] == "development" else "evaluation"
    with np.load(out / f"waveforms_{partition}.npz") as a:
        times = a["time"]
        raw = a["x"][np.flatnonzero(a["source_rows"] == case["waveform"]["row"])[0]] if case["waveform"] else None
    factors = response(case["virtual_gps"], case["extrinsics"])
    truth, power = {}, {}
    if case["category"] == "signal":
        for detector, segment in segments.items():
            spec = factors[detector]
            fplus = spec["plus_zero"]*np.cos(2*case["extrinsics"]["psi"])+spec["plus_quarter"]*np.sin(2*case["extrinsics"]["psi"])
            fd = template_matrix(segment, times, cfg["amplitude_sigma"], cfg["template_tukey_alpha"]) @ raw
            fd *= fplus*np.exp(-2j*np.pi*segment.frequency*(case["extrinsics"]["arrival"]+spec["delay"]))
            truth[detector] = fd
            power[detector] = float(np.sum(abs(fd)**2*segment.weight))
        amplitude = case["snr"]/np.sqrt(sum(power.values()))
        for detector, segment in list(segments.items()):
            truth[detector] *= amplitude
            segments[detector] = Segment(segment.frequency, segment.data+truth[detector], segment.weight,
                                        segment.start_seconds, segment.nfft, segment.fs)
        power = {d: amplitude**2*p for d, p in power.items()}
    return segments, times, factors, truth, power


def parity(out, index):
    out = Path(out)
    record = freeze_preflight(out)
    if record["manifest_sha256"] != sha(out / "manifest.json"):
        raise ValueError("Preflight manifest mismatch")
    case = record["cases"][index]
    cfg = read_json(out / "protocol.json")
    start = time.monotonic()
    segments, times, factors, truth, power = prepare_case(out, case)
    # Only development/checkpoint waveforms are used in preflight probes.
    with np.load(out / "waveforms_checkpoint_validation.npz") as a:
        probes = a["x"][:3]
    rng = np.random.default_rng(cfg["seed"]+index)
    probes = np.vstack([probes, rng.normal(size=(2, len(times)))])
    audits = {}
    arrays = dict(time=times)
    for detector, segment in segments.items():
        t0 = time.monotonic()
        projection = Projection(segment, times, cfg["amplitude_sigma"], cfg["template_tukey_alpha"])
        audits[detector] = projection.audit(probes, [-.03213, -.02013, -.003217, 0., .008731, .01981, .03281])
        audits[detector]["seconds"] = time.monotonic()-t0
        audits[detector]["source_sample_start_relative_seconds"] = segment.start_seconds
        for key, value in dict(frequency=segment.frequency, data=segment.data, weight=segment.weight,
                               root=projection.root, table=projection.table,
                               first=projection.first, spacing=projection.spacing,
                               start_seconds=segment.start_seconds,
                               truth=truth.get(detector, np.zeros_like(segment.data))).items():
            arrays[detector+"_"+key] = value
    import inspect
    from . import likelihood
    implementation = object_sha({"preflight": sha(__file__), "likelihood": sha(inspect.getfile(likelihood))})
    dest = out / "preflight" / (case["id"]+"_"+implementation[:12])
    save_npz(dest.with_suffix(".npz"), **arrays)
    result = dict(case=case, manifest_sha256=sha(out / "manifest.json"),
                  preflight_cases_sha256=sha(out / "preflight_cases.json"),
                  code_sha256=implementation, artifact_sha256=sha(dest.with_suffix(".npz")),
                  artifact_path=str(dest.with_suffix(".npz").relative_to(out)),
                  response=factors, injection_snr_squared=power, audits=audits,
                  seconds=time.monotonic()-start, passed=all(a["passed"] for a in audits.values()),
                  meaning="Direct/compact likelihood parity only; no evidence or ranking calculated")
    write_json(dest.with_suffix(".json"), result)
    index_path = out / "preflight_index.json"
    available = read_json(index_path) if index_path.exists() else {}
    available[case["id"]] = dict(path=str(dest.with_suffix(".json").relative_to(out)), sha256=sha(dest.with_suffix(".json")))
    write_json(index_path, available)
    return result
