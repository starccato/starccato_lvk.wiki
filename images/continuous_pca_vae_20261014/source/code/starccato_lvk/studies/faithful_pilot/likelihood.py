"""Common physical Fourier likelihood and audited compact waveform products.

Data conditioning follows o3_prior_likelihood.prepare_segment. Source-grid
offsets and sample-centre offsets are kept explicitly instead of rounded away.
The inverse-gamma noise-scale integral follows analysis.noise_evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal.windows import tukey

from starccato_lvk.analysis.multidet_data_prep import _line_notch_mask


@dataclass
class Segment:
    frequency: np.ndarray
    data: np.ndarray
    weight: np.ndarray
    start_seconds: float
    nfft: int
    fs: int

    @property
    def dd(self):
        return float(np.sum(abs(self.data)**2*self.weight))


def prepare_segment(full, t0, source_gps, psd, config):
    fs, n = config["fs"], int(config["fs"]*config["duration"])
    centre = int(round((source_gps-t0)*fs))
    start = centre-n//2
    if start < 0 or start+n > len(full):
        raise ValueError("Source strain does not cover analysis window")
    full = np.asarray(full, dtype=float)
    if not np.isfinite(full).all():
        raise ValueError("Nonfinite source strain")
    # Match production prepare_multi_detector_data: the saved analysis strain is
    # not filtered again.  The previous call to butter omitted btype="highpass"
    # and silently *low-passed* at 50 Hz, removing the 300--800 Hz noise band.
    x = full[start:start+n]
    data = np.fft.rfft((x-x.mean())*tukey(n, config["data_tukey_alpha"])) / fs
    freq = np.fft.rfftfreq(n, 1/fs)
    if np.shape(psd) != freq.shape:
        raise ValueError("PSD frequency grid mismatch")
    mask = (freq >= config["band"][0]) & (freq <= config["band"][1])
    mask = _line_notch_mask(freq, np.asarray(psd), mask,
                            threshold=8.0, width_bins=3)
    if not np.all(np.isfinite(psd[mask]) & (psd[mask] > 0)):
        raise ValueError("Invalid PSD in analysis band")
    whitened_power = 2*(fs/n)*abs(data[mask])**2/np.asarray(psd)[mask]
    if np.median(whitened_power) < 0.1:
        raise ValueError("Whitened band power is implausibly low: check strain/PSD filtering and units")
    # Avoid cancellation of two ~1e9 GPS numbers after adding a tiny offset.
    start_seconds = (t0-source_gps) + start/fs
    return Segment(freq[mask], data[mask], 4*(fs/n)/np.asarray(psd)[mask], start_seconds, n, fs)


def template_matrix(segment, times, sigma, alpha):
    phase = np.exp(-2j*np.pi*segment.frequency[:, None]*(np.asarray(times)[None, :]-segment.start_seconds))
    return sigma/segment.fs * phase*tukey(len(times), alpha)[None, :]


def noise_relative_loglike(delta, dd, bins, shape=100., scale=99.):
    """Exactly integrate eta: ratio of marginal likelihood to marginal noise Z."""
    delta = np.asarray(delta)
    rate = scale+.5*dd
    if np.any(delta >= rate):
        raise ValueError("Unphysical negative residual norm")
    return -(shape+bins)*np.log1p(-delta/rate)


def gaussian_coefficients(products, gram):
    """Integral over N(0,I) coefficients, plus conditional mean and precision."""
    k = np.eye(len(products)-1)+gram[1:, 1:]
    v = products[1:]-gram[1:, 0]
    mean = np.linalg.solve(k, v)
    logdet = np.linalg.slogdet(k)[1]
    value = products[0]-.5*gram[0, 0]+.5*v@mean-.5*logdet
    return float(value), mean, k


def draw_conditional_coefficients(products, gram, standard_normal):
    _, mean, precision = gaussian_coefficients(products, gram)
    chol = np.linalg.cholesky(precision)
    return mean + np.linalg.solve(chol.T, np.asarray(standard_normal).T).T


def cubic(table, first, spacing, time):
    x = np.asarray(time)/spacing-first
    index = np.floor(x).astype(int)
    fraction = x-index
    if np.any(index < 1) or np.any(index+2 >= len(table)):
        raise ValueError("Time outside the audited guarded grid")
    f = fraction[..., None]
    return (-f*(f-1)*(f-2)*table[index-1] + 3*(f+1)*(f-1)*(f-2)*table[index]
            -3*(f+1)*f*(f-2)*table[index+1] + (f+1)*f*(f-1)*table[index+2])/6


class Projection:
    """PSD metric compression, not a learned signal basis; shared by all models."""
    def __init__(self, segment, times, sigma=1e-22, alpha=.2, oversample=32, half_time=.04):
        self.segment, self.times = segment, np.asarray(times)
        self.sigma, self.alpha = sigma, alpha
        self.fd = template_matrix(segment, times, sigma, alpha)
        gram = np.real(self.fd.conj().T @ (segment.weight[:, None]*self.fd))
        values, vectors = np.linalg.eigh((gram+gram.T)/2)
        keep = values > values.max()*1e-12
        self.root = vectors[:, keep]*np.sqrt(values[keep])
        self.inverse = vectors[:, keep]/np.sqrt(values[keep])
        orthogonal_fd = self.fd @ self.inverse
        self.spacing = 1/(segment.fs*oversample)
        self.first = int(np.floor(-half_time/self.spacing))-2
        indices = np.arange(self.first, int(np.ceil(half_time/self.spacing))+4)
        self.table = np.empty((len(indices), self.root.shape[1]))
        size = segment.nfft*oversample
        bins = np.rint(segment.frequency/(segment.fs/segment.nfft)).astype(int)
        # Four columns per FFT keep peak scratch memory below ~35 MB.
        for first in range(0, self.root.shape[1], 4):
            stop = min(first+4, self.root.shape[1])
            spectrum = np.zeros((segment.nfft//2+1, stop-first), dtype=complex)
            spectrum[bins] = orthogonal_fd[:, first:stop].conj() * (segment.data*segment.weight)[:, None]
            correlation = .5*size*np.fft.irfft(spectrum, n=size, axis=0)
            self.table[:, first:stop] = correlation[indices % size]

    def coordinates(self, raw, common_amplitude=False):
        raw = np.asarray(raw)
        if common_amplitude:
            norm = np.sqrt(np.sum((raw*tukey(len(self.times), self.alpha))**2, axis=-1, keepdims=True)/self.segment.fs)
            if np.any(norm <= np.finfo(float).tiny):
                raise ValueError("Degenerate normalized waveform")
            raw = raw/norm*np.sqrt(len(self.times)/self.segment.fs)
        return raw @ self.root

    def products(self, raw, shift, common_amplitude=False):
        q = self.coordinates(raw, common_amplitude)
        return np.sum(cubic(self.table, self.first, self.spacing, shift)*q, axis=-1), np.sum(q*q, axis=-1)

    def direct_products(self, raw, shift, common_amplitude=False):
        raw = np.asarray(raw)
        if common_amplitude:
            norm = np.sqrt(np.sum((raw*tukey(len(self.times), self.alpha))**2, axis=-1, keepdims=True)/self.segment.fs)
            raw = raw/norm*np.sqrt(len(self.times)/self.segment.fs)
        fd = self.fd @ raw.T
        fd = fd*np.exp(-2j*np.pi*self.segment.frequency*np.asarray(shift))[..., None] if fd.ndim == 2 else fd*np.exp(-2j*np.pi*self.segment.frequency*shift)
        if fd.ndim == 2:
            return np.real(np.sum(fd.conj()*(self.segment.data*self.segment.weight)[:, None], axis=0)), np.sum(abs(fd)**2*self.segment.weight[:, None], axis=0)
        return float(np.real(np.sum(fd.conj()*self.segment.data*self.segment.weight))), float(np.sum(abs(fd)**2*self.segment.weight))

    def audit(self, waves, shifts):
        errors, noise_errors = [], []
        for raw in np.asarray(waves):
            for shift in shifts:
                for normalized in [False, True]:
                    b, c = self.products(raw, shift, normalized)
                    bd, cd = self.direct_products(raw, shift, normalized)
                    for amplitude in [-3., 0., .5, 3.]:
                        fast = amplitude*b-.5*amplitude**2*c
                        direct = amplitude*bd-.5*amplitude**2*cd
                        errors.append(abs(fast-direct))
                        noise_errors.append(abs(noise_relative_loglike(fast, self.segment.dd, len(self.segment.data))-
                                                noise_relative_loglike(direct, self.segment.dd, len(self.segment.data))))
        return dict(rank=self.root.shape[1], maximum_gaussian_loglike_error=float(max(errors)),
                    maximum_noise_marginal_loglike_error=float(max(noise_errors)),
                    passed=bool(max(errors) < .01 and max(noise_errors) < .01))


def response(virtual_gps, sky):
    from bilby.gw.detector import get_empty_interferometer
    result = {}
    for name in ["H1", "L1"]:
        detector = get_empty_interferometer(name)
        result[name] = dict(
            plus_zero=float(detector.antenna_response(sky["ra"], sky["dec"], virtual_gps, 0., "plus")),
            plus_quarter=float(detector.antenna_response(sky["ra"], sky["dec"], virtual_gps, np.pi/4, "plus")),
            delay=float(detector.time_delay_from_geocenter(sky["ra"], sky["dec"], virtual_gps)))
    return result
