"""Prepare aligned observed glitches and separate development noise controls.

Only raw bundles explicitly referenced by the frozen grouped O3a manifest
and eight original-calibration host-noise archives are read. Existing targets
and bundles are immutable. Conditioning is a declared linear four-second
operation; its half-second crop is not treated as an independently whitened
series or a clean physical glitch. No model is fitted and no data fetched.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.signal.windows import tukey


LVK = Path(__file__).resolve().parents[2]
WORKSPACE = LVK.parent
OUT = LVK / 'out_wdg_glitch_bank_20261013'
GROUPED = WORKSPACE / 'blip_train_grouped' / 'blip_o3a_grouped.json'
EPISODES = LVK / 'out_o3_gravityspy_prior_test' / 'episodes.json'
FS, N_LONG, N_FRAME = 4096, 16384, 2048
ALPHA = .2
BANDS = {'primary': (30., 1024.), 'secondary': (300., 800.)}
PEAK_HALF_WIDTH = 1024  # 250 ms around the catalog time, not a fitted delay


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(str((value.dtype.str, value.shape)).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def write_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def intervals_overlap(first, second):
    return max(first[0], second[0]) < min(first[1], second[1])


def source_metadata(source, role):
    path = Path(source['bundle']).resolve()
    if not path.is_relative_to(WORKSPACE / 'blip_train_o3a'):
        raise ValueError('Source path is outside the explicitly authorized O3a cache')
    if sha(path) != source['sha256']:
        raise ValueError('Raw O3a bundle differs from the frozen grouped manifest')
    with h5py.File(path, 'r') as bundle:
        trigger = float(bundle.attrs['trigger_time'])
        short, full, psd = bundle['strain'], bundle['full_strain'], bundle['psd']
        dt, full_dt = float(short.attrs['dt']), float(full.attrs['dt'])
        start, full_start = float(short.attrs['t0']), float(full.attrs['t0'])
        ns, nf = short['values'].shape[0], full['values'].shape[0]
        if (ns, nf, len(psd['values']), dt, full_dt) != (N_LONG, 69 * FS, N_LONG // 2 + 1, 1 / FS, 1 / FS):
            raise ValueError('Expected the audited 4s/69s/full-PSD bundle schema')
        if str(short.attrs['unit']) != 'strain' or str(psd.attrs['unit']) not in ('1 / Hz', 'strain2 / Hz', 'strain**2 / Hz'):
            # GWpy commonly writes dimensionless strain PSD as 1/Hz. Record
            # other unit strings without silently changing the physical data.
            unit_note = 'Units retained verbatim; acquisition source defines physical strain/PSD convention'
        else:
            unit_note = 'Physical strain; one-sided strain squared per Hz PSD'
        short_index = int(round((start - full_start) * FS))
        if short_index < 0 or short_index + ns > nf:
            raise ValueError('Saved analysis interval lies outside its full raw context')
        raw = np.asarray(short['values'], dtype=np.float64)
        raw_from_context = np.asarray(full['values'][short_index:short_index + ns], dtype=np.float64)
        if not np.array_equal(raw, raw_from_context):
            raise ValueError('Analysis samples do not replay their original raw context')
        frequencies = np.asarray(psd['frequencies'], dtype=np.float64)
        values = np.asarray(psd['values'], dtype=np.float64)
        expected = np.fft.rfftfreq(N_LONG, 1 / FS)
        if not np.array_equal(frequencies, expected):
            raise ValueError('Saved PSD is not on the complete 4s Fourier grid')
        if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError('Invalid raw source/PSD; no silent event rejection')
        if source['event_id'] != f"{source['ifo']}:{int(trigger)}":
            raise ValueError('Bundle event identity differs from the frozen group')
        meta = dict(
            event_id=source['event_id'], role=role, detector=source['ifo'],
            bundle=str(path), bundle_sha256=source['sha256'], catalog_gps=trigger,
            original_filtered_catalog_row=int(source['row']),
            legacy_narrow_peak_to_floor=float(source['ptf']),
            analysis_epoch=start, raw_context_epoch=full_start,
            analysis_interval=[start, start + ns / FS],
            raw_context_interval=[full_start, full_start + nf / FS],
            psd_requested_interval=[trigger - 66.5, trigger - 2.5],
            # PSD groups do not store a time epoch. The conservative sample
            # padding covers native rounding in the documented producer crop.
            psd_conservative_interval=[trigger - 66.5 - 1 / FS, trigger - 2.5 + 1 / FS],
            psd_context_provenance='64s ending0.5s before the centered4s segment; inferred from frozen strain-loader recipe',
            detector_frame_block=int(trigger // 4096) * 4096,
            raw_context_samples=nf, analysis_samples=ns,
            analysis_index_within_raw_context=short_index,
            strain_unit=str(short.attrs['unit']), psd_unit=str(psd.attrs['unit']), unit_note=unit_note,
            observed_glitch_includes_noise=True, clean_truth=False,
        )
    return meta, raw, values


def overlap_audit(records):
    """No relabeling: exclude colliding validation sources under fixed policy."""
    collisions, global_blocks = [], []
    for train in records:
        if train['role'] != 'train':
            continue
        for val in records:
            if val['role'] != 'validation':
                continue
            if train['detector_frame_block'] == val['detector_frame_block']:
                global_blocks.append(dict(train=train['event_id'], validation=val['event_id'],
                                          detectors=[train['detector'], val['detector']],
                                          block=train['detector_frame_block']))
            if train['detector'] != val['detector']:
                continue
            kinds = [name for name in ('analysis_interval', 'raw_context_interval', 'psd_conservative_interval')
                     if intervals_overlap(train[name], val[name])]
            if train['detector_frame_block'] == val['detector_frame_block']:
                kinds.append('same_detector_4096s_frame_block')
            if kinds:
                collisions.append(dict(train=train['event_id'], validation=val['event_id'], reasons=kinds))
    excluded = sorted({c['validation'] for c in collisions})
    return dict(
        policy='Preserve original97/25 role labels; exclude validation events sharing same-detector raw/PSD/analysis intervals or4096s source blocks with training; no score-dependent filtering',
        collisions=collisions, excluded_validation_event_ids=excluded,
        global_cross_role_frame_blocks=global_blocks,
        global_block_note='Different-detector block coincidence is reported separately; physical raw/PSD overlap uses detector identity',
        same_detector_context_disjoint=not collisions,
    )


def band_operators(psds):
    frequency = np.fft.rfftfreq(N_LONG, 1 / FS)
    result = {}
    for label, (low, high) in BANDS.items():
        mask = (frequency >= low) & (frequency <= high)
        if mask[0] or mask[-1]:
            raise ValueError('Declared bands require only interior positive frequencies')
        real_directions = 2 * int(mask.sum())
        band_rms_scale = float(np.sqrt(N_LONG / real_directions))
        gain = np.zeros_like(psds, dtype=np.float64)
        gain[..., mask] = np.sqrt(2 / (FS * psds[..., mask])) * band_rms_scale
        result[label] = dict(mask=mask, gain=gain, real_directions=real_directions,
                             band_rms_scale=band_rms_scale)
    return result


def condition(raw_long, psds, peak_indices=None, catalog_indices=None):
    """Return both full linear outputs and their identically anchored crops."""
    raw = np.asarray(raw_long, dtype=np.float64)
    psds = np.asarray(psds, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_LONG or psds.shape != (len(raw), N_LONG // 2 + 1):
        raise ValueError('Expected raw4s and full4s PSD batches')
    mean = raw.mean(axis=-1)
    window = tukey(N_LONG, ALPHA)
    conditioned = (raw - mean[:, None]) * window
    spectrum = np.fft.rfft(conditioned, axis=-1)
    operators = band_operators(psds)
    long_white, long_bandraw = {}, {}
    inverse_errors = {}
    for label, operator in operators.items():
        long_white[label] = np.fft.irfft(spectrum * operator['gain'], n=N_LONG, axis=-1)
        long_bandraw[label] = np.fft.irfft(spectrum * operator['mask'], n=N_LONG, axis=-1)
        inverse = np.zeros_like(operator['gain'])
        inverse[:, operator['mask']] = 1 / operator['gain'][:, operator['mask']]
        replay = np.fft.irfft(np.fft.rfft(long_white[label], axis=-1) * inverse, n=N_LONG, axis=-1)
        norm = np.linalg.norm(long_bandraw[label], axis=-1)
        inverse_errors[label] = np.linalg.norm(replay - long_bandraw[label], axis=-1) / np.maximum(norm, 1e-300)
    if peak_indices is None:
        if catalog_indices is None:
            raise ValueError('Observed-peak search requires recorded catalog sample positions')
        peaks = []
        for row, center in enumerate(catalog_indices):
            low, high = int(center) - PEAK_HALF_WIDTH, int(center) + PEAK_HALF_WIDTH
            if low < N_FRAME // 2 or high + N_FRAME // 2 > N_LONG:
                raise ValueError('Peak search/crop does not fit the retained4s frame')
            peaks.append(low + int(np.argmax(abs(long_white['primary'][row, low:high]))))
        peak_indices = np.asarray(peaks, dtype=np.int32)
    else:
        peak_indices = np.asarray(peak_indices, dtype=np.int32)
    start = peak_indices - N_FRAME // 2
    if np.any(start < 0) or np.any(start + N_FRAME > N_LONG):
        raise ValueError('Same-peak halfsecond crop exceeds long context')
    indices = start[:, None] + np.arange(N_FRAME)[None, :]
    arrays = dict(raw_long=raw, conditioned_long=conditioned, raw_mean_long=mean,
                  raw_frame=np.take_along_axis(raw, indices, axis=1),
                  peak_index_long=peak_indices, crop_start_long=start,
                  crop_stop_long=start + N_FRAME, psd_long=psds,
                  psd_short=psds[:, ::N_LONG // N_FRAME],
                  raw_frame_h_rss=np.sqrt(np.sum(np.take_along_axis(raw, indices, axis=1) ** 2, axis=1) / FS))
    for label in BANDS:
        arrays['white_long_' + label] = long_white[label]
        arrays['bandraw_long_' + label] = long_bandraw[label]
        arrays['white_frame_' + label] = np.take_along_axis(long_white[label], indices, axis=1)
        arrays['bandraw_frame_' + label] = np.take_along_axis(long_bandraw[label], indices, axis=1)
        arrays['gain_' + label] = operators[label]['gain']
        arrays['full_inverse_relative_error_' + label] = inverse_errors[label]
    arrays['peak_signed_white_primary'] = long_white['primary'][np.arange(len(raw)), peak_indices]
    arrays['observed_peak_sign'] = np.sign(arrays['peak_signed_white_primary']).astype(np.int8)
    if any(not np.all(np.isfinite(a)) for a in arrays.values()):
        raise FloatingPointError('Nonfinite prepared arrays; no silent repair')
    if max(float(np.max(v)) for v in inverse_errors.values()) > 1e-10:
        raise ValueError('Full-grid conditioning/inverse arithmetic control failed')
    return arrays, operators


def noise_contexts(episodes):
    """Eight fixed original-calibration host-noise contexts, without blip reads."""
    selected = []
    for host in ('H1', 'L1'):
        candidates = [e for e in episodes if e['event']['split'] == 'calibration' and e['event']['host'] == host]
        if len(candidates) < 4:
            raise ValueError('Missing predeclared calibration noise donors')
        selected.extend(candidates[:4])
    records, raws, psds = [], [], []
    for episode in selected:
        host = episode['event']['host']
        path = Path(episode['path']).resolve()
        if not path.is_relative_to(LVK / 'out_o3_gravityspy_prior_test' / 'data'):
            raise ValueError('Noise path is outside the original calibration cache')
        if sha(path) != episode['sha256']:
            raise ValueError('Calibration noise archive changed')
        prefix = 'noise_' + host
        with np.load(path, allow_pickle=False) as archive:
            # Do not access glitch arrays or other-detector/evaluation strain.
            full = np.asarray(archive[prefix + '_full'], dtype=np.float64)
            psd = np.asarray(archive[prefix + '_psd'], dtype=np.float64)
            t0, gps = float(archive[prefix + '_t0']), float(archive[prefix + '_gps'])
        center = int(round((gps - t0) * FS))
        first = center - N_LONG // 2
        raw = full[first:first + N_LONG]
        if first < 0 or raw.shape != (N_LONG,) or psd.shape != (N_LONG // 2 + 1,):
            raise ValueError('Calibration raw/PSD support differs from declared frame')
        if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(psd)) or np.any(psd <= 0):
            raise ValueError('Invalid calibration donor; no outcome-dependent replacement')
        epoch = t0 + first / FS
        records.append(dict(
            event_id=episode['event']['id'], detector=host, role='original_calibration_development_noise',
            archive=str(path), archive_sha256=episode['sha256'], category=prefix,
            source_gps=gps, virtual_catalog_gps=episode['event']['gps'],
            source_lag_seconds=gps - episode['event']['gps'],
            full_context_epoch=t0, full_context_samples=len(full),
            raw_context_interval=[t0, t0 + len(full) / FS],
            analysis_epoch=epoch, analysis_interval=[epoch, epoch + N_LONG / FS],
            psd_requested_interval=[gps - 66.5, gps - 2.5],
            psd_conservative_interval=[gps - 66.5 - 1 / FS, gps - 2.5 + 1 / FS],
            analysis_index_within_context=first,
            center_native_epoch=epoch + N_LONG / (2 * FS),
            catalog_native_offset_seconds=gps - (epoch + N_LONG / (2 * FS)),
            detector_frame_block=int(gps // 4096) * 4096,
            source_provenance=episode['sources'][prefix],
            selection='First4 calibration host episodes per detector in original episodes.json order; no strain/score/quietness cuts',
            noise_and_own_psd_disjoint=not intervals_overlap([epoch, epoch + N_LONG / FS],
                                                         [gps - 66.5 - 1 / FS, gps - 2.5 + 1 / FS]),
            glitch_free_or_stationary_noise_asserted=False,
        ))
        raws.append(raw); psds.append(psd)
    arrays, _ = condition(np.asarray(raws), np.asarray(psds),
                          peak_indices=np.full(len(raws), N_LONG // 2, dtype=np.int32))
    return records, arrays


def canonical_keys(arrays):
    """Published naming contract; no duplicate copies of large arrays."""
    result = {}
    for key, value in arrays.items():
        if key in ('peak_index_long', 'crop_start_long', 'crop_stop_long'):
            name = key.removesuffix('_long')
        elif key == 'peak_signed_white_primary':
            name = 'primary_peak_signed_value'
        elif key.startswith(('white_long_', 'white_frame_', 'bandraw_long_', 'bandraw_frame_')):
            prefix, label = key.rsplit('_', 1)
            name = label + '_' + prefix
        elif key.startswith('gain_'):
            name = key.removeprefix('gain_') + '_gain_long'
        elif key.startswith('mask_'):
            name = key.removeprefix('mask_') + '_mask_long'
        elif key.startswith('band_rms_scale_'):
            name = key.removeprefix('band_rms_scale_') + '_band_rms_scale'
        else:
            name = key
        result[name] = value
    return result


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    grouped = json.loads(GROUPED.read_text())
    if len(grouped['train_event_ids']) != 97 or len(grouped['validation_event_ids']) != 25:
        raise ValueError('Original grouped97/25 cohort changed')
    roles = {event: 'train' for event in grouped['train_event_ids']}
    if set(roles) & set(grouped['validation_event_ids']):
        raise ValueError('Original physical event groups overlap')
    roles.update({event: 'validation' for event in grouped['validation_event_ids']})
    sources = {source['event_id']: source for source in grouped['sources']}
    if len(sources) != 122 or set(sources) != set(roles):
        raise ValueError('Frozen grouped source manifest is incomplete or duplicated')
    ordered = grouped['train_event_ids'] + grouped['validation_event_ids']
    records, raw, psds = [], [], []
    for event in ordered:
        meta, values, psd = source_metadata(sources[event], roles[event])
        records.append(meta); raw.append(values); psds.append(psd)
    audit = overlap_audit(records)
    excluded = set(audit['excluded_validation_event_ids'])
    retained = [i for i, record in enumerate(records) if record['event_id'] not in excluded]
    all_records = records
    records = [records[i] for i in retained]
    raw = np.asarray(raw)[retained]; psds = np.asarray(psds)[retained]
    catalog_indices = np.asarray([round((r['catalog_gps'] - r['analysis_epoch']) * FS) for r in records], dtype=np.int32)
    arrays, operators = condition(raw, psds, catalog_indices=catalog_indices)
    for i, record in enumerate(records):
        peak = int(arrays['peak_index_long'][i])
        peak_epoch = record['analysis_epoch'] + peak / FS
        record.update(
            chosen_observed_peak_index=peak, chosen_observed_peak_epoch=peak_epoch,
            observed_peak_relative_catalog_seconds=peak_epoch - record['catalog_gps'],
            crop_indices=[int(arrays['crop_start_long'][i]), int(arrays['crop_stop_long'][i])],
            frame_epoch=record['analysis_epoch'] + int(arrays['crop_start_long'][i]) / FS,
            catalog_index_native=int(catalog_indices[i]),
            catalog_fractional_native_sample=(record['catalog_gps'] - record['analysis_epoch']) * FS - int(catalog_indices[i]),
            observed_peak_sign=int(arrays['observed_peak_sign'][i]),
            primary_peak_selection='Largest absolute primaryband observed whitened sample within +/-250ms of recorded catalog center; not a clean/oracle peak',
            same_peak_used_for_all_bands_and_raw_frames=True,
        )
    episodes = json.loads(EPISODES.read_text())
    noise_records, noise_arrays = noise_contexts(episodes)
    noise_overlap = []
    for noise in noise_records:
        for source in all_records:
            if noise['detector'] != source['detector']:
                continue
            for nfield in ('raw_context_interval', 'psd_conservative_interval'):
                for sfield in ('raw_context_interval', 'psd_conservative_interval'):
                    if intervals_overlap(noise[nfield], source[sfield]):
                        noise_overlap.append(dict(noise=noise['event_id'], source=source['event_id'], intervals=[nfield, sfield]))
    donor_overlap = []
    for i, a in enumerate(noise_records):
        for b in noise_records[i + 1:]:
            if a['detector'] == b['detector'] and intervals_overlap(a['raw_context_interval'], b['raw_context_interval']):
                donor_overlap.append(dict(first=a['event_id'], second=b['event_id']))
    if noise_overlap or donor_overlap or not all(n['noise_and_own_psd_disjoint'] for n in noise_records):
        raise ValueError('Predetermined independent noise contexts overlap; no silent donor replacement')
    arrays.update(
        event_ids=np.asarray([r['event_id'] for r in records]),
        roles=np.asarray([r['role'] for r in records]), detectors=np.asarray([r['detector'] for r in records]),
        catalog_gps=np.asarray([r['catalog_gps'] for r in records]),
        analysis_epochs=np.asarray([r['analysis_epoch'] for r in records]),
        peak_epochs=np.asarray([r['chosen_observed_peak_epoch'] for r in records]),
        frame_epochs=np.asarray([r['frame_epoch'] for r in records]),
        catalog_fractional_native_samples=np.asarray([r['catalog_fractional_native_sample'] for r in records]),
        frame_time=(np.arange(N_FRAME) - N_FRAME // 2) / FS,
        long_time_index=np.arange(N_LONG) / FS,
        frequencies_long=np.fft.rfftfreq(N_LONG, 1 / FS), frequencies_short=np.fft.rfftfreq(N_FRAME, 1 / FS),
        window_long=tukey(N_LONG, ALPHA),
        mask_primary=operators['primary']['mask'], mask_secondary=operators['secondary']['mask'],
        band_rms_scale_primary=np.asarray(operators['primary']['band_rms_scale']),
        band_rms_scale_secondary=np.asarray(operators['secondary']['band_rms_scale']),
    )
    arrays = canonical_keys(arrays)
    noise_arrays.update(
        ids=np.asarray([r['event_id'] for r in noise_records]),
        detectors=np.asarray([r['detector'] for r in noise_records]),
        gps=np.asarray([r['source_gps'] for r in noise_records]),
        t0=np.asarray([r['analysis_epoch'] for r in noise_records]),
        full_context_t0=np.asarray([r['full_context_epoch'] for r in noise_records]),
        virtual_gps=np.asarray([r['virtual_catalog_gps'] for r in noise_records]),
        lag_seconds=np.asarray([r['source_lag_seconds'] for r in noise_records]),
        center=np.full(len(noise_records), N_LONG // 2, dtype=np.int32),
        frame_epochs=np.asarray([r['analysis_epoch'] + (N_LONG // 2 - N_FRAME // 2) / FS for r in noise_records]),
        frame_time=(np.arange(N_FRAME) - N_FRAME // 2) / FS,
        long_time_index=np.arange(N_LONG) / FS,
        frequencies_long=np.fft.rfftfreq(N_LONG, 1 / FS), frequencies_short=np.fft.rfftfreq(N_FRAME, 1 / FS),
        window_long=tukey(N_LONG, ALPHA),
        mask_primary=operators['primary']['mask'], mask_secondary=operators['secondary']['mask'],
        band_rms_scale_primary=np.asarray(operators['primary']['band_rms_scale']),
        band_rms_scale_secondary=np.asarray(operators['secondary']['band_rms_scale']),
    )
    noise_arrays = canonical_keys(noise_arrays)
    code_identity = dict(data_py_sha256=sha(__file__), grouped_manifest_sha256=sha(GROUPED),
                         calibration_episode_metadata_sha256=sha(EPISODES),
                         strain_loader_recipe_sha256=sha(LVK / 'src/starccato_lvk/acquisition/io/strain_loader.py'))
    identity = dict(**code_identity, source_bundle_sha256={r['event_id']: r['bundle_sha256'] for r in all_records},
                    noise_archive_sha256={r['event_id']: r['archive_sha256'] for r in noise_records})
    manifest_path, prepared_path = OUT / 'data_manifest.json', OUT / 'prepared.npz'
    noise_path = OUT / 'calibration_noise.npz'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if (old['identity'] != identity or sha(prepared_path) != old['prepared_sha256']
                or sha(noise_path) != old['calibration_noise_sha256']):
            raise ValueError('Completed preparation changed; preserve old attempt instead of overwriting')
        return old
    temporary = OUT / 'prepared.tmp.npz'
    np.savez_compressed(temporary, **arrays)
    prepared_hash = sha(temporary)
    noise_temporary = OUT / 'calibration_noise.tmp.npz'
    np.savez_compressed(noise_temporary, **noise_arrays)
    noise_hash = sha(noise_temporary)
    temporary.replace(prepared_path)
    noise_temporary.replace(noise_path)
    manifest = dict(
        status='Observed development data prepared; not clean glitch truth or validated real-noise whitening',
        identity=identity, prepared_path=str(prepared_path.resolve()), prepared_sha256=prepared_hash,
        prepared_archive_bytes=prepared_path.stat().st_size,
        array_schema={key: dict(shape=list(value.shape), dtype=str(value.dtype), bytes=value.nbytes,
                                sha256=array_sha(value)) for key, value in arrays.items()},
        calibration_noise_path=str(noise_path.resolve()), calibration_noise_sha256=noise_hash,
        calibration_noise_archive_bytes=noise_path.stat().st_size,
        calibration_noise_array_schema={key: dict(shape=list(value.shape), dtype=str(value.dtype), bytes=value.nbytes,
                                                  sha256=array_sha(value)) for key, value in noise_arrays.items()},
        original_groups=dict(train=grouped['train_event_ids'], validation=grouped['validation_event_ids']),
        retained_counts={role: sum(r['role'] == role for r in records) for role in ('train', 'validation')},
        source_records=records, excluded_source_records=[r for r in all_records if r['event_id'] in excluded],
        overlap_audit=audit, independent_noise_records=noise_records,
        independent_noise_audit=dict(source_context_collisions=noise_overlap, donor_context_collisions=donor_overlap,
                                     analysis_disjoint_from_own_psd=True, no_evaluation_noise_read=True),
        conditioning=dict(
            fs=FS, long_samples=N_LONG, frame_samples=N_FRAME, tukey_alpha=ALPHA, mean_removal=True,
            bands_hz={k: list(v) for k, v in BANDS.items()},
            formula='white_long=irfft(rfft((raw_long-mean(raw_long))*Tukeyalpha0.2)*mask*sqrt(2/(fs*PSD))*sqrt(Nlong/Rband))',
            raw_units='Physical strain; no event amplitude normalization or forced sign',
            whitened_units='Dimensionless, stationary untapered band-noise RMS normalization; no eventRMS rescaling',
            band_normalization={k: dict(real_long_frequency_directions=v['real_directions'],
                                       expected_untapered_stationary_noise_rms=1., band_rms_scale=v['band_rms_scale']) for k, v in operators.items()},
            covariance='L C_raw L.T with declared full4s mean/taper/mask/gain, then crop at recorded indices. Taper/crop/Wilson pixels are correlated; no diagonal or real-noise adequacy assertion.',
            crop_covariance_support='Long spectral mask dimension is not the independent rank of cropped2048 coordinates; cropped covariance/rank must be assessed separately',
            short_psd='Complete1025-bin subgrid of the8193-bin4sPSD; conditioning uses only the long grid',
            inverse='Full4s irfft(rfft(white_long)/gain on active bins; outside mask=0) returns bandraw_long. It does not restore removed mean/taper/out-of-band content.',
            short_synthesis_warning='A denoised2048white patch must be embedded at the SAME long crop and inverted on full4s; truncation/tails impose a measurable extraction floor, never clean truth',
            full_inverse_max_relative_error={k: float(np.max(arrays['full_inverse_relative_error_' + k])) for k in BANDS},
        ),
        historical_exposure='Original O3a grouped development collection; original-calibration O3b noise donors have prior project exposure',
        clean_real_signal_asserted=False, no_per_event_rms_normalization=True, no_forced_sign=True,
        no_model_fit=True, no_download=True, no_sealed_or_evaluation_strain_read=True,
        versions={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'h5py')},
    )
    write_atomic(manifest_path, manifest)
    return manifest


if __name__ == '__main__':
    result = prepare()
    print(json.dumps(dict(status=result['status'], counts=result['retained_counts'],
                         prepared_sha256=result['prepared_sha256'], prepared_archive_bytes=result['prepared_archive_bytes'],
                         calibration_noise_sha256=result['calibration_noise_sha256'],
                         same_detector_collisions=len(result['overlap_audit']['collisions']),
                         global_frame_coincidences=len(result['overlap_audit']['global_cross_role_frame_blocks']),
                         independent_noise_count=len(result['independent_noise_records']),
                         inverse_error=result['conditioning']['full_inverse_max_relative_error']), indent=2))
