"""Freeze physical splits and source-disjoint, score-independent cases."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re

import h5py
import numpy as np

from .common import (REPO, WORKSPACE, check_hash, contract, read_json,
                     relative, save_npz, sha, verify, write_json)


def parse_identity(name):
    match = re.fullmatch(r"A([0-9.]+)w([0-9.]+)_(.+)", str(name))
    if match is None:
        raise ValueError(f"Unrecognized verified Richers identity: {name}")
    a, omega, eos = match.groups()
    return eos.split("_ecapture_")[0], float(a), float(omega)


def waveform_partition(names):
    physical = [parse_identity(name) for name in names]
    eos_order = sorted({p[0] for p in physical})
    validation = [e for i, e in enumerate(eos_order) if i % 5 == 2]
    if len(validation) < 2:
        raise ValueError("Need separate checkpoint and evidence-validation EOS groups")
    evidence = set(validation[1::2])
    rows = []
    for i, (name, (eos, a, omega)) in enumerate(zip(names, physical)):
        residue = eos_order.index(eos) % 5
        role = ("evaluation" if residue == 3 else
                ("evidence_validation" if eos in evidence else "checkpoint_validation")
                if residue == 2 else "train")
        rows.append(dict(row=i, name=str(name), eos=eos, a_km=a, omega=omega, role=role))
    return rows


def standardize(waves):
    waves = np.asarray(waves, dtype=np.float64)
    if waves.ndim != 2 or not np.isfinite(waves).all():
        raise ValueError("Invalid waveform matrix")
    sigma = waves.std(axis=1, keepdims=True)
    if np.any(sigma <= np.finfo(float).eps):
        raise ValueError("Zero-variance waveform")
    return (waves - waves.mean(axis=1, keepdims=True)) / sigma


def stratified_rows(rows, role, count, seed):
    """Round-robin EOS and rotation terciles, random within strata; no fit scores."""
    rng = np.random.default_rng(seed)
    by_eos = defaultdict(list)
    for row in rows:
        if row["role"] == role:
            by_eos[row["eos"]].append(row)
    pools = []
    for eos, values in sorted(by_eos.items()):
        ordered = sorted(values, key=lambda r: (r["omega"], r["a_km"], r["name"]))
        for third in np.array_split(np.arange(len(ordered)), 3):
            pool = [ordered[int(i)] for i in rng.permutation(third)]
            if pool:
                pools.append(pool)
    if sum(map(len, pools)) < count:
        raise ValueError("Insufficient held-out physical identities")
    chosen = []
    while len(chosen) < count:
        for pool in pools:
            if pool:
                chosen.append(pool.pop())
                if len(chosen) == count:
                    break
    return chosen


def source_intervals(episodes):
    rows = []
    for episode in episodes:
        for key, source in episode["sources"].items():
            first, last = source["sample_range"]
            start = source["frame_gps"] + first / 4096
            end = source["frame_gps"] + last / 4096
            rows.append(dict(detector=key.rsplit("_", 1)[1], start=start, end=end,
                             episode=episode["event"]["id"], role=episode["event"]["split"]))
    return rows


def assert_no_overlap(intervals):
    for detector in {r["detector"] for r in intervals}:
        ordered = sorted((r for r in intervals if r["detector"] == detector), key=lambda r: r["start"])
        for i, row in enumerate(ordered):
            if row["end"] <= row["start"]:
                raise ValueError("Non-positive source interval")
            for other in ordered[i + 1:]:
                if other["start"] >= row["end"]:
                    break
                raise ValueError(f"Source overlap: {row} / {other}")


def development_inventory(main_intervals, sources):
    """Read existing local development bundles; never acquire or inspect scores."""
    episodes = []
    excluded = []
    main_blocks = {int(r["start"] // 4096) for r in main_intervals}
    for path in sorted((REPO / "out_frozen_paired_coherence/data").glob("*/manifest.json")):
        m = read_json(path)
        intervals, bundles = [], {}
        for category, old_name in [("noise", "noise"), ("glitch", "real_glitch")]:
            bundles[category] = {}
            for detector, rel in m["bundles"][old_name].items():
                p = WORKSPACE / rel
                check_hash(p, m["bundle_sha256"][rel])
                with h5py.File(p) as f:
                    # Acquisition includes the 64-s PSD segment and analysis guards.
                    gps = float(f.attrs.get("source_trigger_time", f.attrs["trigger_time"]))
                intervals.append(dict(detector=detector, start=gps-67., end=gps+3.,
                                      episode=path.parent.name, role="development"))
                bundles[category][detector] = dict(path=relative(p), sha256=sha(p), source_gps=gps)
        blocks = {int(t // 4096) for r in intervals for t in (r["start"], r["end"])}
        overlaps = any(a["detector"] == b["detector"] and a["start"] < b["end"] and b["start"] < a["end"]
                       for a in intervals for b in main_intervals)
        if blocks & main_blocks or overlaps:
            excluded.append(dict(episode=path.parent.name, reason="Main source block or interval overlap"))
            continue
        sources[relative(path)] = sha(path)
        for group in bundles.values():
            sources.update({v["path"]: v["sha256"] for v in group.values()})
        episodes.append(dict(id=path.parent.name, host=m["glitch_det"],
                             format="hdf5", bundles=bundles, intervals=intervals))
    # Different historical episodes can share a frame even without sample overlap.
    # They remain development-only and are never counted as independent evaluation data.
    return episodes, excluded


def extrinsics(rng):
    return dict(ra=float(rng.uniform(0, 2*np.pi)), dec=float(np.arcsin(rng.uniform(-1, 1))),
                psi=float(rng.uniform(0, np.pi)), arrival=float(rng.uniform(-.01, .01)))


def build_cases(episodes, wave_rows, cfg):
    rng = np.random.default_rng(cfg["seed"])
    evaluation = sorted([e for e in episodes if e["event"]["split"] == "evaluation"], key=lambda e: e["event"]["id"])
    selected = stratified_rows(wave_rows, "evaluation", 24, cfg["seed"])
    # Permute episodes without looking at strain or any previous model output.
    order = rng.permutation(len(evaluation))
    assignments = {}
    for i, ix in enumerate(order):
        assignments[evaluation[int(ix)]["event"]["id"]] = (selected[i // 2], i % 2)
    cases = []
    for episode in sorted(episodes, key=lambda e: e["event"]["id"]):
        event = episode["event"]
        ext = extrinsics(rng)
        base = dict(episode=event["id"], host=event["host"], role=event["split"],
                    source_block=event["block"], virtual_gps=event["gps"], extrinsics=ext)
        for category in ["noise", "glitch"]:
            cases.append(dict(**base, id=f"{event['id']}_{category}", category=category,
                              snr=0., waveform=None))
        if event["split"] == "evaluation":
            waveform, realization = assignments[event["id"]]
            for snr in cfg["injection_snrs"]:
                cases.append(dict(**base, id=f"{event['id']}_signal_snr{snr}", category="signal",
                                  snr=float(snr), waveform=waveform, realization=realization))
    return cases


def freeze(out):
    out = Path(out)
    if (out / "manifest.json").exists():
        return verify(out, sources=True)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Unsealed output directory exists; inspect it or use a new directory")
    cfg = contract()
    source = WORKSPACE / "starccato_jax/docs/studies/nonlinear_manifold/inputs/richers_verified.npz"
    meta = read_json(source.with_suffix(".json"))
    check_hash(source, meta["prepared_sha256"])
    with np.load(source, allow_pickle=False) as a:
        raw, times, names = a["waveforms"], a["time"], a["group_names"]
    # The archive inherited float32 timestamp rounding (about two nanoseconds).
    # Preserve those source timestamps, and explicitly declare a uniform FFT grid.
    source_times = times.copy()
    times = times[0] + np.arange(len(times))/cfg["fs"]
    grid_roundoff = float(np.max(abs(source_times-times)))
    if grid_roundoff > 3e-9:
        raise ValueError("Source timestamps are not a 4096-Hz grid within recorded float32 precision")
    if raw.shape != (1705, 407):
        raise ValueError("Verified waveform archive changed")
    rows = waveform_partition(names)
    waves = standardize(raw)
    catalogue = REPO / "out_o3_gravityspy_prior_test/episodes.json"
    episodes = read_json(catalogue)
    sources = {relative(source): sha(source), relative(source.with_suffix(".json")): sha(source.with_suffix(".json")),
               relative(catalogue): sha(catalogue)}
    for episode in episodes:
        p = Path(episode["path"])
        # Resolve the archived absolute path portably from its known archive root.
        if not p.exists():
            p = catalogue.parent / "data" / p.name
        check_hash(p, episode["sha256"])
        episode["path"] = relative(p)
        sources[relative(p)] = sha(p)
    counts = Counter((e["event"]["split"], e["event"]["host"]) for e in episodes)
    if set(counts.values()) != {24} or len(counts) != 4:
        raise ValueError("Archive membership changed")
    intervals = source_intervals(episodes)
    assert_no_overlap(intervals)
    development, excluded = development_inventory(intervals, sources)
    if len(development) < 4:
        raise ValueError("Fewer than four disjoint development episodes; freeze a documented fallback before training")
    out.mkdir(parents=True, exist_ok=True)
    cfg.update(waveform_samples=len(times), waveform_time_start=float(times[0]),
               common_hrss_sigma=cfg["amplitude_sigma"]*np.sqrt(len(times)/cfg["fs"]),
               main_cases=384, development_episodes=len(development))
    write_json(out / "protocol.json", cfg)
    write_json(out / "waveform_split.json", rows)
    write_json(out / "episodes.json", episodes)
    write_json(out / "development.json", development)
    cases = build_cases(episodes, rows, cfg)
    write_json(out / "cases.json", cases)
    # Quarantine evaluation arrays. The training program never opens this file.
    for role in ["train", "checkpoint_validation", "evidence_validation", "evaluation"]:
        ix = np.array([r["row"] for r in rows if r["role"] == role])
        save_npz(out / f"waveforms_{role}.npz", x=waves[ix], raw=raw[ix], time=times, source_time=source_times,
                 source_rows=ix, names=names[ix])
    selected = stratified_rows(rows, "evidence_validation", 12, cfg["seed"]+1)
    write_json(out / "validation_injections.json", dict(waveforms=selected,
               episode_ids=[e["id"] for e in development[:2]], snrs=cfg["selection"]["validation_snrs"]))
    rng = np.random.default_rng(cfg["seed"]+2)
    controls = []
    for role in ["calibration", "evaluation"]:
        for category in ["noise", "glitch"]:
            group = [c for c in cases if c["role"] == role and c["category"] == category]
            controls.extend(group[int(i)]["id"] for i in rng.choice(len(group), 8, replace=False))
    for snr in cfg["injection_snrs"]:
        group = [c for c in cases if c["category"] == "signal" and c["snr"] == snr]
        controls.extend(group[int(i)]["id"] for i in rng.choice(len(group), 8, replace=False))
    write_json(out / "control_cases.json", controls)
    audit = dict(archive_files_verified=len(episodes), source_intervals=len(intervals),
                 source_overlaps=0, development_exclusions=excluded,
                 waveform_counts=dict(Counter(r["role"] for r in rows)),
                 case_counts=dict(Counter(c["role"]+"/"+c["category"] for c in cases)),
                 history="All catalogues and detector cohorts have prior development exposure",
                 evaluation_waveform_identities=len({c["waveform"]["name"] for c in cases if c["waveform"]}),
                 sub_sample_time_origin_seconds=float(times[np.argmin(abs(times))]),
                 source_timestamp_roundoff_seconds=grid_roundoff)
    write_json(out / "data_audit.json", audit)
    files = sorted(p for p in out.iterdir() if p.is_file())
    manifest = dict(schema_version=1, state="data_frozen", sources=sources,
                    artifacts={p.name: sha(p) for p in files},
                    freeze_code_sha256=sha(__file__))
    write_json(out / "manifest.json", manifest)
    return verify(out, sources=True)
