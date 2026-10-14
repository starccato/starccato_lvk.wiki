"""Diagnose window/scale calibration and equivalent posterior branches.

Run from the repository with:
  uv run python -m studies.faithful_pilot.reliability_diagnostics
Only existing development artifacts and generated Gaussian noise are used.
"""
import json
import numpy as np
from scipy.signal.windows import tukey
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance

from .common import DEFAULT_OUT, read_json, write_json


def window_check(repeats=1000):
    n, fs = 16384, 4096
    df, psd = fs / n, 2 / fs
    window = tukey(n, .2)
    frequency = np.fft.rfftfreq(n, 1 / fs)
    keep = (frequency >= 300) & (frequency <= 800)
    bins = int(keep.sum())
    t = np.arange(n) / fs - 2
    signal = np.cos(2 * np.pi * 450 * t) * np.exp(-.5 * (t / .012)**2)
    hf = np.fft.rfft(window * signal) / fs
    hf *= 8 / np.sqrt(4 * df * np.sum(abs(hf[keep])**2 / psd))
    rng = np.random.default_rng(80123)
    dd, cross = [], []
    for _ in range(repeats):
        nf = np.fft.rfft(window * rng.normal(size=n)) / fs
        dd.append(4 * df * np.sum(abs(nf[keep])**2 / psd))
        cross.append(4 * df * np.real(np.vdot(hf[keep], nf[keep])) / psd)
    u, fourth = np.mean(window**2), np.mean(window**4)
    return dict(repeats=repeats, bins=bins, window_energy=float(u),
                expected_dd=float(2 * bins * u), mean_dd=float(np.mean(dd)),
                expected_var_dd_approx=float(4 * bins * fourth),
                var_dd=float(np.var(dd, ddof=1)), rho_squared=64.,
                cross_mean=float(np.mean(cross)),
                cross_variance=float(np.var(cross, ddof=1)),
                mean_eta_posterior=float((99 + .5 * np.mean(dd)) / (100 + bins - 1)),
                effective_bins_approx=float(bins * u * u / fourth))


def symmetry_check():
    index = read_json(DEFAULT_OUT / 'preflight_index.json')
    preflight = read_json(DEFAULT_OUT / index['dev_H1_409_signal_17']['path'])
    rows, arrays = [], []
    for key in ('235757e6411be6e8773c', '0ebfdc91adab16bd3f3b'):
        base = DEFAULT_OUT / 'development_evidence' / key
        record = read_json(base.with_suffix('.json'))
        with np.load(base.with_suffix('.npz')) as archive:
            w = np.exp(archive['log_weights'] - logsumexp(archive['log_weights']))
            amp, psi = archive['amplitude'], archive['psi']
            canonical = (psi + np.where(amp < 0, np.pi / 2, 0)) % np.pi
            obs = dict(abs_amplitude=abs(amp), canonical_psi=canonical)
            symmetry_error = 0.
            for name, response in preflight['response'].items():
                def factor(angle):
                    return (response['plus_zero'] * np.cos(2 * angle)
                            + response['plus_quarter'] * np.sin(2 * angle))
                obs[name + '_amplitude'] = amp * factor(psi)
                symmetry_error = max(symmetry_error, float(np.max(abs(
                    amp * factor(psi) - abs(amp) * factor(canonical)))))
            arrays.append((w, obs))
            rows.append(dict(artifact=str(base),
                             analytic=record['identity']['properties']['analytic_gaussian_coefficients'],
                             negative_mass=float(w @ (amp < 0)),
                             expected_negative_mass=.5,
                             symmetry_max_error=symmetry_error,
                             means={k: float(w @ v) for k, v in obs.items()}))
    distances = {k: float(wasserstein_distance(arrays[0][1][k], arrays[1][1][k],
                                               arrays[0][0], arrays[1][0]))
                 for k in arrays[0][1]}
    return dict(runs=rows, wasserstein=distances)


if __name__ == '__main__':
    result = dict(window=window_check(), symmetry=symmetry_check())
    write_json(DEFAULT_OUT / 'normalization_audit' / 'reliability_diagnostics.json', result)
    print(json.dumps(result, indent=2))
