"""Frozen shared Gaussian-amplitude width diagnostic; no historical-prior claim."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
LVK = HERE.parents[1]
BASE = LVK / 'out_glitch_regression_20261013'
OUT = BASE / 'released'
sys.path.insert(0, str(LVK / 'studies/wdg_glitch_bank_20261013'))
import bank_scoring as s

WIDTHS = (1., 10., 100., 1000.)
NAMES = ('released_o2_gengli', 'released_o3_pca8', 'new_global_original',
         'new_local_original', 'old_grouped_pca8_reconstruction',
         'old_grouped_vae5_reconstruction')
SIGNAL = 'signal__original'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def csvwrite(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def width_terms(products, norms, width):
    """Integrate a~Normal(0,width**2), with templates already scaled by SIGMA_H."""
    squared = width * width
    return .5 * squared * products * products / (1. + squared * norms) - .5 * np.log1p(squared * norms)


def main():
    began = time.perf_counter()
    paths = [BASE / 'comparison_training_shapes.npz', OUT / 'released_training_shapes.npz']
    plan = dict(status='frozen before amplitude-width outcomes', source_sha256=sha(__file__),
                widths=list(WIDTHS), glitch_models=list(NAMES), signal_model=SIGNAL,
                inputs={str(p): sha(p) for p in paths},
                reference_scores={str(p): sha(p) for p in (BASE / 'scores.csv', OUT / 'released_scores.csv')},
                prior='Same shared signed Gaussian amplitude width for signal and glitch;97 uniform glitch indices,32 signal indices,33 uniform shifts',
                observations='Same2593 development cases and native-crop covariance; no new strain/waveform evaluation arrays',
                calibration='Each width/model strict10percent threshold from same128 Gaussian-noise calibration draws; retain all fixed widths without selection',
                algebra='-.5log(1+c^2g)+.5c^2b^2/(1+c^2g), exact finite-template/time average',
                scope='Post-diagnostic development ablation, not restored historical LogNormal amplitude/continuous-latent/noise-scale evidence, not FAR or tuned search performance')
    planpath = OUT / 'amplitude_width_plan.json'
    if planpath.exists():
        if json.loads(planpath.read_text()) != plan:
            raise ValueError('Changed frozen amplitude-width plan; preserve original')
    else:
        write(planpath, plan)
    _, data, noise, banks, signal_truth, glitch_truth, hashes, _ = s.load_inputs()
    signal = next(b for b in banks if b.name == SIGNAL)
    arrays = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            if not np.array_equal(f['event_ids'], next(b for b in banks if b.name == 'globalPCA8__original').event_ids):
                raise ValueError('Finite event-index prior changed')
            arrays.update({name: np.asarray(f[name], dtype=float) for name in NAMES if name in f.files})
    if set(arrays) != set(NAMES):
        raise ValueError('Incomplete fixed model roster')
    features = {name: np.concatenate([s.raw_features(s.zero_shift(x * s.SIGMA_H, shift))
                 for shift in s.SHIFTS], axis=0) for name, x in arrays.items()}
    features[SIGNAL] = s.template_features(signal)
    reference = {}
    for path in (BASE / 'scores.csv', OUT / 'released_scores.csv'):
        with path.open() as f:
            reference.update({(r['case'], r['model']): float(r['logBF']) for r in csv.DictReader(f)})
    records, profile, replay = [], [], []

    def score(raw, metadata, chol, weights):
        observed = s.white(s.raw_features(raw), chol, weights)
        for name, feat in features.items():
            templates = s.white(feat, chol, weights)
            b = templates @ observed.T
            g = np.sum(templates * templates, axis=1)
            for width in WIDTHS:
                values = logsumexp(width_terms(b, g[:, None], width), axis=0) - np.log(len(g))
                for m, value in zip(metadata, values):
                    if width == 1.:
                        replay.append(abs(float(value) - reference[(m['case'], name)]))
                    records.append(dict(**m, model=name, width_multiplier=width, logBF=float(value)))
            if metadata[0]['kind'] == 'observed_blip':
                for column, m in enumerate(metadata):
                    dd = float(observed[column] @ observed[column])
                    overlap2 = b[:, column] ** 2 / np.maximum(g * dd, 1e-300)
                    best = int(np.argmax(overlap2))
                    profile.append(dict(case=m['case'], model=name,
                        best_absolute_overlap=float(np.sqrt(overlap2[best])),
                        best_profile_amplitude_sigma=float(b[best, column] / g[best]),
                        template_squared_snr_at_sigma=float(g[best]),
                        scope='Best finite template/arrival with unrestricted signed amplitude; no prior/evidence interpretation'))

    for group in range(8):
        chol, weights, _ = s.metric(noise['psd_short'][group], noise['psd_long'][group])
        raw, metadata, _, _ = s.synthetic_cases(group, noise['psd_long'][group], chol, weights, signal_truth, glitch_truth)
        score(raw, metadata, chol, weights)
    for index in np.flatnonzero(data['roles'] == 'validation'):
        chol, weights, _ = s.metric(data['psd_short'][index], data['psd_long'][index])
        metadata = [dict(case='observed_' + data['event_ids'][index], kind='observed_blip', role='validation',
                        psd_group=-1, repeat=-1, nominal_snr=-1., fixed_crop=False)]
        score(data['raw_frame'][index:index+1], metadata, chol, weights)
    for group in range(8):
        chol, weights, _ = s.metric(noise['psd_short'][group], noise['psd_long'][group])
        metadata = [dict(case='real_noise_' + noise['ids'][group], kind='real_noise', role='original_calibration_development',
                        psd_group=group, repeat=-1, nominal_snr=-1., fixed_crop=True)]
        score(noise['raw_frame'][group:group+1], metadata, chol, weights)
    if len(replay) != 2593 * 7 or max(replay) > 1e-8:
        raise ValueError('Width1 reference replay failed')
    lookup = {(r['case'], r['model'], r['width_multiplier']): r['logBF'] for r in records}
    cases = {r['case']: {k: v for k, v in r.items() if k not in ('model', 'width_multiplier', 'logBF')} for r in records}
    acceptance, statistics = [], []
    for width in WIDTHS:
        for model in NAMES:
            stat = {c: lookup[(c, SIGNAL, width)] - np.logaddexp(np.log(.5), np.log(.5) + lookup[(c, model, width)]) for c in cases}
            cal = np.asarray([stat[c] for c, m in cases.items() if m['kind'] == 'noise' and m['role'] == 'calibration'])
            if len(cal) != 128:
                raise ValueError('Changed calibration cases')
            threshold = float(np.sort(cal)[115])
            for kind, snr, role in [('noise', 0., 'confirmation')] + [(k, n, 'confirmation') for k in ('signal', 'glitch', 'overlap') for n in s.NOMINAL_SNRS] + [('observed_blip', -1., 'validation'), ('real_noise', -1., 'original_calibration_development')]:
                selected = [c for c, m in cases.items() if m['kind'] == kind and m['nominal_snr'] == snr and m['role'] == role]
                acceptance.append(dict(glitch_model=model, width_multiplier=width, kind=kind, nominal_snr=snr, role=role,
                    trials=len(selected), accepted_as_signal=sum(stat[c] > threshold for c in selected), threshold=threshold,
                    calibration_trials=128, calibration_accepts=int(np.sum(cal > threshold)), scope=plan['scope']))
            statistics.extend(dict(**cases[c], glitch_model=model, width_multiplier=width, statistic=float(value)) for c, value in stat.items())
    profile_summary = []
    for model in (*NAMES, SIGNAL):
        rows = [r for r in profile if r['model'] == model]
        profile_summary.append(dict(model=model, count=len(rows),
             absolute_amplitude_sigma_median=float(np.median([abs(r['best_profile_amplitude_sigma']) for r in rows])),
             best_absolute_overlap_median=float(np.median([r['best_absolute_overlap'] for r in rows])),
             scope=rows[0]['scope']))
    for name, rows in [('amplitude_width_scores.csv', records), ('amplitude_width_statistics.csv', statistics),
                       ('amplitude_width_acceptance.csv', acceptance), ('amplitude_width_profiles.csv', profile),
                       ('amplitude_width_profile_summary.csv', profile_summary)]:
        csvwrite(OUT / name, rows)
    write(OUT / 'amplitude_width_summary.json', dict(status='complete', plan_sha256=sha(planpath),
        source_sha256=sha(__file__), source_inputs=hashes, cases=len(cases), score_rows=len(records), acceptance_rows=len(acceptance),
        width1_replay_rows=len(replay), width1_replay_max_error=float(max(replay)), elapsed_seconds=time.perf_counter()-began,
        output_sha256={p.name: sha(p) for p in OUT.glob('amplitude_width_*.csv')}, scope=plan['scope']))
    print(json.dumps(dict(status='complete', score_rows=len(records), width1_replay_max_error=float(max(replay)), elapsed_seconds=time.perf_counter()-began)))


if __name__ == '__main__':
    main()
