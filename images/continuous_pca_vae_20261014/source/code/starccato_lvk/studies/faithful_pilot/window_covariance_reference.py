"""Small exact Gaussian reference for windowing, masking and mean removal."""
import json
import numpy as np
from scipy.linalg import solve_triangular
from scipy.signal.windows import tukey
from scipy.special import gammaln
from .common import DEFAULT_OUT, write_json
from .gaussian_evidence_audit import dense_exact, scale_integral
from .likelihood import gaussian_coefficients


def run(repeats=2000):
    n, fs = 512, 128
    time = np.arange(n)/fs
    freq = np.fft.rfftfreq(n, 1/fs)
    selected = freq[(freq >= 20) & (freq <= 30)]
    phase = 2*np.pi*selected[:, None]*time
    fourier = np.concatenate([np.cos(phase), -np.sin(phase)])*np.sqrt(2/n)
    rng = np.random.default_rng(7301)
    noise = rng.normal(size=(n, repeats))
    rows = []
    for alpha in (0., .2, .5):
        window = tukey(n, alpha)
        operator = fourier*window
        operator -= operator.mean(axis=1, keepdims=True)
        covariance = operator@operator.T
        chol = np.linalg.cholesky(covariance)
        data = operator@noise
        white = solve_triangular(chol, data, lower=True)
        q = np.sum(white**2, axis=0)
        m = len(operator)
        signal = np.cos(2*np.pi*25*time)*np.exp(-.5*((time-2)/.08)**2)
        h = operator@signal
        h *= 8/np.linalg.norm(solve_triangular(chol, h, lower=True))
        hw = solve_triangular(chol, h, lower=True)
        # An independent dense Gaussian evidence integrates a two-PC prior.
        basis = operator@np.column_stack([signal, np.roll(signal, 2)])
        basis = solve_triangular(chol, basis, lower=True)
        basis /= np.linalg.norm(basis, axis=0)
        basis *= 2
        observation = white[:, 0]+hw
        columns = np.column_stack([np.zeros(len(operator)), basis])
        analytic = gaussian_coefficients(columns.T@observation, columns.T@columns)[0]
        dense = dense_exact(observation, np.zeros(len(operator)), basis)
        diagonal_observation = data[:, 0]+h
        raw_basis = chol@basis
        diagonal_bf = dense_exact(diagonal_observation, np.zeros(m), raw_basis)
        diagonal_scale_bf = scale_integral(diagonal_observation, np.zeros(m), raw_basis)
        # Absolute fixed-scale normalizer includes the full covariance determinant.
        logdet = 2*np.log(np.diag(chol)).sum()
        absolute_noise = -.5*(m*np.log(2*np.pi)+logdet+q[0])
        a, b = 100., 99.
        absolute_scale_noise = (-.5*(m*np.log(2*np.pi)+logdet)+a*np.log(b)
                                -gammaln(a)+gammaln(a+m/2)-(a+m/2)*np.log(b+q[0]/2))
        rows.append(dict(alpha=alpha, real_dimension=m,
            covariance_condition=float(np.linalg.cond(covariance)),
            exact_mean_q=float(q.mean()), expected_mean_q=m,
            diagonal_mean_q=float(np.mean(np.sum(data**2, axis=0))),
            exact_eta_mean=float(np.mean((99+q/2)/(100+m/2-1))),
            diagonal_eta_mean=float(np.mean((99+np.sum(data**2,axis=0)/2)/(100+m/2-1))),
            exact_cross_variance=float(np.var(hw@white, ddof=1)), expected_cross_variance=64.,
            exact_truth_loglr=float(hw@observation-32),
            diagonal_truth_loglr=float(h@(data[:,0]+h)-h@h/2),
            exact_log_bf=float(dense), analytic_log_bf=float(analytic),
            diagonal_log_bf=float(diagonal_bf),
            diagonal_scale_log_bf=float(diagonal_scale_bf),
            scale_log_bf=float(scale_integral(observation,np.zeros(m),basis)),
            absolute_log_noise=float(absolute_noise), absolute_scale_log_noise=float(absolute_scale_noise)))
    write_json(DEFAULT_OUT/'normalization_audit'/'window_covariance_reference.json', rows)
    return rows


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
