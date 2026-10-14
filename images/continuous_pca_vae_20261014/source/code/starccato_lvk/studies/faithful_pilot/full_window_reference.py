"""Exact finite-grid stationary PSD covariance after taper and mean removal.

This development reference includes positive/negative Fourier coupling and
leakage from every source bin. It does not assume the measured O3 PSD is exact.
"""
import json
import time
from itertools import product
import h5py
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.signal.windows import tukey
from scipy.special import gammaln
from .common import DEFAULT_OUT, REPO, write_json, sha
from .likelihood import prepare_segment
from .common import contract


def absolute_noise_log_evidence(chol, dd, weights, shape=100., scale=99.):
    """Density in original real/imaginary Fourier coordinates, eta integrated.

    The internal real coordinates are multiplied by sqrt(weights) in both
    quadratures. Restore that Jacobian for an absolute Fourier density.
    """
    bins = len(weights)
    logdet = 2*np.log(np.diag(chol)).sum()-2*np.log(weights).sum()
    return float(-bins*np.log(2*np.pi)-.5*logdet+shape*np.log(scale)
                 -gammaln(shape)+gammaln(shape+bins)
                 -(shape+bins)*np.log(scale+dd/2))


def covariance(psd, window, bins, block=256):
    n = len(window)
    w = np.fft.fft(window)/n
    bins = np.asarray(bins)
    count = len(bins)
    result = np.zeros((2*count, 2*count))
    # Independent standard Normal real and imaginary Fourier coordinates.
    # The zero-frequency source is removed by time-domain mean subtraction.
    for first in range(1, n//2, block):
        source = np.arange(first, min(first+block, n//2))
        ratio = np.sqrt(psd[source][None, :]/psd[bins, None])
        positive = w[(bins[:, None]-source[None, :]) % n]*ratio
        negative = w[(bins[:, None]+source[None, :]) % n]*ratio
        plus, minus = positive+negative, positive-negative
        operator = np.block([[plus.real, -minus.imag], [plus.imag, minus.real]])
        result += operator@operator.T
    nyquist = np.sqrt(2*psd[n//2]/psd[bins])*w[(bins-n//2) % n]
    vector = np.r_[nyquist.real, nyquist.imag]
    result += np.outer(vector, vector)
    return result


def run():
    cfg = contract()
    rows = []
    for episode, category, detector in product(('H1_409','H1_838'),('noise','realg'),('H1','L1')):
        paths=list((REPO/'out_frozen_paired_coherence'/'data'/episode/category/detector).glob('analysis_bundle_*.hdf5'))
        if len(paths) != 1:
            raise ValueError('Expected exactly one frozen development bundle')
        path=paths[0]
        with h5py.File(path) as bundle:
            psd = bundle['psd/values'][:]
            segment = prepare_segment(bundle['full_strain/values'][:],
                float(bundle['full_strain'].attrs['t0']), float(bundle.attrs['trigger_time']), psd, cfg)
        n, fs = segment.nfft, segment.fs
        bins = np.rint(segment.frequency/(fs/n)).astype(int)
        start = time.monotonic()
        window=tukey(n, cfg['data_tukey_alpha'])
        cov = covariance(psd, window, bins)
        chol = cholesky(cov, lower=True)
        scale = np.sqrt(segment.weight)
        data = np.r_[segment.data.real*scale, segment.data.imag*scale]
        solution = cho_solve((chol, True), data)
        exact_dd = float(data@solution)
        # Central diagnostic template follows the same full time-domain map.
        times = np.arange(n)/fs-2
        signal = np.cos(2*np.pi*450*times)*np.exp(-.5*(times/.012)**2)
        hf = np.fft.rfft((signal-signal.mean())*tukey(n, .2))/fs
        h = np.r_[hf[bins].real*scale, hf[bins].imag*scale]
        h *= 8/np.linalg.norm(h)
        invh = cho_solve((chol, True), h)
        row = dict(episode=episode,category=category,detector=detector,source_sha256=sha(path),
            real_dimension=len(data), diagonal_dd=segment.dd,
            covariance_dd=exact_dd, covariance_eta_mean=(99+exact_dd/2)/(100+len(bins)-1),
            diagonal_eta_mean=(99+segment.dd/2)/(100+len(bins)-1),
            relative_solve_residual=float(np.linalg.norm(cov@solution-data)/np.linalg.norm(data)),
            template_diagonal_hh=float(h@h), template_covariance_hh=float(h@invh),
            template_diagonal_dh=float(data@h), template_covariance_dh=float(data@invh),
            seconds=time.monotonic()-start,
            assumption='Stationary periodic Gaussian noise with the saved full-grid PSD; no covariance regularization')
        if category == 'noise':
            # Independently simulate the real time series, then run the actual
            # demeaning/window/FFT map; do not draw from the constructed matrix.
            rng=np.random.default_rng(9124)
            draws=200
            source=(rng.normal(size=(len(psd),draws))+1j*rng.normal(size=(len(psd),draws)))/np.sqrt(2)
            source[[0,-1]]=rng.normal(size=(2,draws))
            source*=np.sqrt(psd[:,None]/(2*(fs/n)))
            simulated=fs*np.fft.irfft(source,n=n,axis=0)
            simulated-=simulated.mean(axis=0,keepdims=True)
            observed=np.fft.rfft(simulated*window[:,None],axis=0)/fs
            real=np.concatenate([observed[bins].real*scale[:,None],observed[bins].imag*scale[:,None]])
            white=solve_triangular(chol,real,lower=True)
            q=np.sum(white**2,axis=0)
            row['simulation']=dict(draws=draws,mean_q=float(q.mean()),expected_q=len(data),
                mean_standard_error=float(np.sqrt(2*len(data)/draws)),
                eta_mean=float(np.mean((99+q/2)/(100+len(bins)-1))))
        rows.append(row)
        write_json(DEFAULT_OUT/'normalization_audit'/'full_window_reference.json', rows)
        print(json.dumps(row), flush=True)
    return rows


if __name__ == '__main__':
    run()
