"""Shared finite-grid window metric for arbitrary continuous waveform generators.

The covariance is the existing independently tested reference. Compression is
only a noise metric: it does not fit waveforms. Both correlations and timed Gram
matrices include the inserted waveform's mean subtraction before the data taper.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.signal.windows import tukey

from .full_window_reference import covariance
from .likelihood import cubic, template_matrix, noise_relative_loglike


class WindowMetric:
    def __init__(self, segment, psd, times, sigma=1e-22, template_alpha=.2,
                 data_alpha=.2, gram_nodes=33, half_time=.028, oversample=32, covariance_chol=None):
        self.segment, self.times, self.sigma = segment, np.asarray(times), sigma
        self.scale = np.sqrt(segment.weight)
        bins = np.rint(segment.frequency/(segment.fs/segment.nfft)).astype(int)
        window = tukey(segment.nfft, data_alpha)
        self.chol = covariance_chol
        if self.chol is None:
            cov = covariance(psd, window, bins)
            self.chol = cholesky(cov, lower=True)
        self.fd = template_matrix(segment, times, sigma, template_alpha)
        sums = tukey(len(times), template_alpha)
        self.correction = sigma/segment.fs*(np.fft.fft(window)/segment.nfft)[bins, None]*sums[None, :]
        self.data = np.r_[segment.data.real*self.scale, segment.data.imag*self.scale]
        self.invdata = cho_solve((self.chol, True), self.data)
        self.dd = float(self.data@self.invdata)
        real = self.real_matrix(0.)
        gram = real.T@cho_solve((self.chol, True), real)
        eigen, vectors = np.linalg.eigh((gram+gram.T)/2)
        if eigen[-1] <= 0:
            raise ValueError("Empty waveform metric")
        keep = eigen > eigen[-1]*1e-12
        self.root = vectors[:, keep]*np.sqrt(eigen[keep])
        self.inverse = vectors[:, keep]/np.sqrt(eigen[keep])
        self.orthogonal_fd = self.fd@self.inverse
        self.orthogonal_correction = self.correction@self.inverse
        self.spacing = 1/(segment.fs*oversample)
        self.first = int(np.floor(-half_time/self.spacing))-2
        indices = np.arange(self.first, int(np.ceil(half_time/self.spacing))+4)
        self.table = np.empty((len(indices), self.root.shape[1]))
        size = segment.nfft*oversample
        correlated_data = (self.invdata[:len(bins)]+1j*self.invdata[len(bins):])*self.scale
        correction_product = np.real(self.orthogonal_correction.conj().T@correlated_data)
        for first in range(0, self.root.shape[1], 4):
            stop = min(first+4, self.root.shape[1])
            spectrum = np.zeros((segment.nfft//2+1, stop-first), dtype=complex)
            spectrum[bins] = self.orthogonal_fd[:, first:stop].conj()*correlated_data[:, None]
            correlation = .5*size*np.fft.irfft(spectrum, n=size, axis=0)
            self.table[:, first:stop] = correlation[indices % size]-correction_product[first:stop]
        self.gram_spacing = 2*half_time/(gram_nodes-1)
        # A half-grid origin avoids a rounding assumption about half_time/spacing.
        self.gram_first = -(gram_nodes-1)//2-2
        grid = np.arange(self.gram_first, (gram_nodes-1)//2+4)*self.gram_spacing
        rank = self.root.shape[1]
        self.gram_table = np.empty((len(grid), rank*rank))
        for first in range(0, len(grid), 4):
            at = grid[first:first+4]
            fd = self.orthogonal_fd[None]*np.exp(-2j*np.pi*segment.frequency[None, :, None]*at[:, None, None])-self.orthogonal_correction[None]
            rhs = np.concatenate([fd.real*self.scale[None, :, None], fd.imag*self.scale[None, :, None]], axis=1)
            solved = cho_solve((self.chol, True), rhs.transpose(1, 0, 2).reshape(len(self.data), -1))
            solved = solved.reshape(len(self.data), len(at), rank).transpose(1, 0, 2)
            self.gram_table[first:first+len(at)] = np.einsum("nri,nrj->nij", rhs, solved).reshape(len(at), -1)

    def real_matrix(self, shift):
        fd = self.fd*np.exp(-2j*np.pi*self.segment.frequency[:, None]*shift)-self.correction
        return np.r_[fd.real*self.scale[:, None], fd.imag*self.scale[:, None]]

    def products(self, raw, shift):
        q = np.asarray(raw)@self.root
        b = cubic(self.table, self.first, self.spacing, shift)
        g = cubic(self.gram_table, self.gram_first, self.gram_spacing, shift).reshape(self.root.shape[1], -1)
        return np.asarray(q@b), np.einsum("...i,ij,...j->...", q, g, q)

    def direct_products(self, raw, shift):
        h = self.real_matrix(shift)@np.asarray(raw).T
        solved = cho_solve((self.chol, True), h)
        return h.T@self.invdata, np.sum(h*solved, axis=0)

    def audit(self, raw, shifts, amplitudes=(-3., .5, 3., 8.)):
        maximum = 0.
        for shift in shifts:
            b, g = self.products(raw, shift)
            direct_b, direct_g = self.direct_products(raw, shift)
            for a in amplitudes:
                fast = noise_relative_loglike(a*b-.5*a*a*g, self.dd, len(self.segment.data))
                direct = noise_relative_loglike(a*direct_b-.5*a*a*direct_g, self.dd, len(self.segment.data))
                maximum = max(maximum, float(np.max(abs(fast-direct))))
        return dict(maximum_direct_loglike_error=maximum, passed=maximum<.01, rank=self.root.shape[1])


def build_window_target(projections, response, cfg, linear=None, decoder=None,
                        latent_dimension=None, detector=None, sampled_gaussian=False):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from .inference import interpolate
    from jax.scipy.linalg import solve_triangular
    def gaussian_integral(b, gram):
        chol = jnp.linalg.cholesky(jnp.eye(len(b)-1)+gram[1:, 1:])
        white = solve_triangular(chol, b[1:]-gram[1:, 0], lower=True)
        return b[0]-.5*gram[0, 0]+.5*(white@white)-jnp.log(jnp.diag(chol)).sum()
    coherent = detector is None
    names = ["H1", "L1"] if coherent else [detector]
    analytic = linear is not None and linear.prior == "normal" and not sampled_gaussian
    dimension = linear.dimension if linear is not None else latent_dimension
    prepared = {}
    for name in names:
        p = projections[name]
        rank = p.root.shape[1]
        columns = np.column_stack([linear.mean, linear.basis]).T@p.root if linear is not None else None
        b, g = p.table, p.gram_table
        if columns is not None:
            b = b@columns.T
            g = np.einsum("ir,nrs,js->nij", columns, g.reshape(-1, rank, rank), columns).reshape(len(g), -1)
            rank = dimension+1
        prepared[name] = dict(root=jnp.asarray(p.root), b=jnp.asarray(b), g=jnp.asarray(g),
                              first=p.first, spacing=p.spacing, gfirst=p.gram_first, gspacing=p.gram_spacing,
                              rank=rank, dd=p.dd, bins=len(p.segment.data), columns=jnp.asarray(columns) if columns is not None else None)
    mean = jnp.asarray(linear.mean) if linear is not None else None
    basis = jnp.asarray(linear.basis) if linear is not None else None
    def model():
        amp = numpyro.sample("amplitude", dist.HalfNormal(1.) if coherent else dist.Normal(0., 1.))
        arrival = numpyro.sample("time", dist.Uniform(*cfg["time_prior"]))
        psi = numpyro.sample("psi", dist.Uniform(0., jnp.pi)) if coherent else 0.
        if not analytic:
            prior = dist.Uniform(jnp.asarray(linear.lower), jnp.asarray(linear.upper)) if linear is not None and linear.prior == "uniform" else dist.Normal(jnp.zeros(dimension), jnp.ones(dimension))
            z = numpyro.sample("latent", prior.to_event(1))
            raw = mean+basis@z if linear is not None else decoder(z.astype(jnp.float32)).astype(jnp.float64)
        total = 0.
        btotal, gtotal = jnp.zeros(dimension+1), jnp.zeros((dimension+1, dimension+1))
        for name in names:
            p, r = prepared[name], response[name]
            a = amp*(r["plus_zero"]*jnp.cos(2*psi)+r["plus_quarter"]*jnp.sin(2*psi)) if coherent else amp
            at = arrival+r["delay"] if coherent else arrival
            b = interpolate(p["b"], p["first"], p["spacing"], at)
            g = interpolate(p["g"], p["gfirst"], p["gspacing"], at).reshape(p["rank"], p["rank"])
            shape = cfg["noise_scale_prior"]["shape"]+p["bins"]
            rate = cfg["noise_scale_prior"]["scale"]+.5*p["dd"]
            if analytic:
                eta = numpyro.sample("eta_"+name, dist.InverseGamma(shape, rate))
                btotal += a*b/eta
                gtotal += a*a*g/eta
            else:
                q = jnp.concatenate([jnp.ones(1), z]) if linear is not None else raw@p["root"]
                delta = a*(q@b)-.5*a*a*(q@g@q)
                total -= shape*jnp.log1p(-delta/rate)
        numpyro.factor("noise_relative_log_likelihood", gaussian_integral(btotal, gtotal) if analytic else total)
    return model, dict(analytic_gaussian_coefficients=analytic, dimension=dimension, coherent=coherent,
                       noise_scale="noise-only posterior density ratio" if analytic else "exact conjugate marginal",
                       covariance="finite-grid window, both Fourier quadratures, full PSD leakage, timed Gram matrices")
