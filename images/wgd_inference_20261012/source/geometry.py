"""Matched Fourier and Gaussian-Wilson geometry for conditioned observations.

The Gaussian route transforms actual whitened data/template vectors and uses
the exact supported range of the finite-support Wilson operator. It does not
reuse Fourier products. Full PSD taper leakage, mean removal, fractional
source offsets, and the original Fourier-density Jacobian remain explicit.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.signal.windows import tukey
from wdm_transform import TimeSeries

jax.config.update('jax_enable_x64', True)


def independent_pack(coefficients, xp=np):
    nt, columns = coefficients.shape[-2:]
    interior = coefficients[..., :, 1:-1].reshape(coefficients.shape[:-2] + (nt*(columns-2),))
    return xp.concatenate([interior, xp.sqrt(2.)*coefficients[..., :nt//2, 0], xp.sqrt(2.)*coefficients[..., :nt//2, -1]], axis=-1)


def window_covariance(psd, window, bins, block=256):
    """Same all-source map as faithful_pilot.full_window_reference.covariance.

    Time mean subtraction removes the DC source; the real Nyquist source is
    retained. Both positive and conjugate-negative Fourier lobes contribute.
    The coordinates are real/imag Fourier observations scaled by sqrt(4df/S).
    """
    n = len(window); bins = np.asarray(bins, dtype=int)
    window_fft = np.fft.fft(window)/n
    result = np.zeros((2*len(bins), 2*len(bins)))
    for first in range(1, n//2, block):
        source = np.arange(first, min(first+block, n//2))
        ratio = np.sqrt(psd[source][None, :]/psd[bins, None])
        positive = window_fft[(bins[:,None]-source[None,:]) % n]*ratio
        negative = window_fft[(bins[:,None]+source[None,:]) % n]*ratio
        plus, minus = positive+negative, positive-negative
        operator = np.block([[plus.real, -minus.imag], [plus.imag, minus.real]])
        result += operator@operator.T
    nyquist = np.sqrt(2*psd[n//2]/psd[bins])*window_fft[(bins-n//2) % n]
    vector = np.r_[nyquist.real, nyquist.imag]
    result += np.outer(vector, vector)
    return result


def fractional_delay(columns, seconds, fs, xp=np):
    """Real periodic Fourier interpolation, before all data conditioning.

    The self-conjugate Nyquist coefficient uses its real cosine projection,
    as supplied by irfft. No samples are rounded, clipped, or renormalized.
    """
    columns = xp.asarray(columns)
    if columns.ndim == 1: columns = columns[:,None]
    frequency = xp.fft.rfftfreq(columns.shape[0], d=1/fs)
    spectrum = xp.fft.rfft(columns, axis=0)
    spectrum = spectrum*xp.exp(-2j*xp.pi*frequency[:,None]*seconds)
    return xp.fft.irfft(spectrum, n=columns.shape[0], axis=0)


def affine_gaussian_log_bayes_factor(products, gram, amplitude=1., xp=np):
    """Integrate z~N(0,I) in h=A*(column0 + remaining_columns*z).

    The amplitude is fixed in this conditional conjugate reference. A
    draw-dependent shape/h_rss normalization makes the coefficients nonlinear
    and invalidates this formula; such normalization belongs to the runner.
    """
    b, g = xp.asarray(products), xp.asarray(gram)
    a = amplitude
    precision = xp.eye(len(b)-1)+a*a*g[1:,1:]
    linear = a*b[1:]-a*a*g[1:,0]
    chol = xp.linalg.cholesky(precision)
    logdet = 2*xp.log(xp.diag(chol)).sum()
    white_linear = xp.linalg.solve(chol,linear)
    return a*b[0]-.5*a*a*g[0,0]+.5*white_linear@white_linear-.5*logdet


@dataclass(frozen=True)
class SourceColumns:
    """Native full-frame columns with an unapplied fractional source offset.

    Keeping the offset separate applies source and nuisance phases together
    exactly once, including the declared real Nyquist projection.
    """
    columns: np.ndarray
    offset_seconds: float


@dataclass
class Geometry:
    n: int
    fs: int
    nt: int
    bins: np.ndarray
    weight: np.ndarray
    window: np.ndarray
    covariance_fourier: np.ndarray
    chol_fourier: np.ndarray
    embed_independent: np.ndarray
    gaussian_operator: np.ndarray
    gaussian_gram: np.ndarray
    gaussian_reduction: np.ndarray
    observed_fourier: np.ndarray
    observed_gaussian: np.ndarray
    observed_gaussian_supported: np.ndarray
    frame_start_seconds: float
    nu: float
    support: int
    audit: dict

    @classmethod
    def from_time_data(cls, data, psd, bins, *, fs=4096, nt=64,
                       data_tukey_alpha=.2, frame_start_seconds=None,
                       nu=.5, support=16, max_operator_elements=8_500_000):
        data = np.asarray(data, dtype=float)
        n = len(data)
        if data.ndim != 1 or not np.all(np.isfinite(data)):
            raise ValueError('Expected one finite, already extracted time frame')
        window = tukey(n, data_tukey_alpha)
        spectrum = np.fft.rfft((data-data.mean())*window)/fs
        return cls.from_fourier_vector(spectrum[np.asarray(bins,dtype=int)], psd, bins,
            n=n, fs=fs, nt=nt, data_tukey_alpha=data_tukey_alpha,
            frame_start_seconds=frame_start_seconds, nu=nu, support=support,
            max_operator_elements=max_operator_elements)

    @classmethod
    def from_segment(cls, segment, psd, *, nt=64, data_tukey_alpha=.2,
                     nu=.5, support=16, max_operator_elements=8_500_000):
        """A preconditioned segment must use the declared mean/window map."""
        bins = np.rint(np.asarray(segment.frequency)*segment.nfft/segment.fs).astype(int)
        if not np.allclose(segment.frequency, bins*segment.fs/segment.nfft, rtol=0, atol=1e-8):
            raise ValueError('Segment frequencies do not lie on native bins')
        return cls.from_fourier_vector(segment.data, psd, bins,
            n=segment.nfft, fs=segment.fs, nt=nt, data_tukey_alpha=data_tukey_alpha,
            frame_start_seconds=segment.start_seconds, nu=nu, support=support,
            max_operator_elements=max_operator_elements)

    @classmethod
    def from_fourier_vector(cls, data, psd, bins, *, n=2048, fs=4096, nt=64,
                            data_tukey_alpha=.2, frame_start_seconds=None,
                            nu=.5, support=16, max_operator_elements=8_500_000):
        psd = np.asarray(psd,dtype=float); bins = np.asarray(bins,dtype=int)
        data = np.asarray(data,dtype=complex)
        if psd.shape != (n//2+1,) or data.shape != bins.shape:
            raise ValueError('Full native PSD and retained data dimensions differ')
        if np.any(~np.isfinite(psd[1:])) or np.any(psd[1:] <= 0):
            raise ValueError('All non-DC source PSD bins must be finite and positive')
        if len(np.unique(bins)) != len(bins) or np.any(bins <= 0) or np.any(bins >= n//2):
            raise ValueError('This adapter retains unique interior positive Fourier bins')
        if not np.all(np.isfinite(data)): raise ValueError('Nonfinite observed Fourier data')
        window = tukey(n,data_tukey_alpha)
        weight = 4*(fs/n)/psd[bins]
        observed = np.r_[data.real*np.sqrt(weight),data.imag*np.sqrt(weight)]
        covariance = window_covariance(psd,window,bins)
        return cls.from_operators(observed,covariance,weight,bins,n=n,fs=fs,nt=nt,
            window=window,frame_start_seconds=frame_start_seconds,nu=nu,support=support,
            max_operator_elements=max_operator_elements)

    @classmethod
    def from_operators(cls, observed, covariance, weight, bins, *, n=2048, fs=4096,
                       nt=64, window=None, frame_start_seconds=None,
                       nu=.5, support=16, max_operator_elements=8_500_000):
        """Reusable exact measurement/covariance setup; no covariance jitter."""
        bins = np.asarray(bins,dtype=int); weight=np.asarray(weight,dtype=float)
        observed=np.asarray(observed,dtype=float);covariance=np.asarray(covariance,dtype=float)
        r=2*len(bins)
        if n*r > max_operator_elements:
            raise ValueError('Dense supported Gaussian operator exceeds declared local budget; do not build a4s operator implicitly')
        if n % nt or n//nt % 2 or nt % 2:
            raise ValueError('Wilson nt/nf must both be even and multiply to n')
        if observed.shape != (r,) or covariance.shape != (r,r) or weight.shape != bins.shape:
            raise ValueError('Measurement/covariance dimensions differ')
        if np.any(weight <= 0) or not np.all(np.isfinite(covariance)):
            raise ValueError('Invalid covariance/weights')
        if window is None: window=tukey(n,.2)
        window=np.asarray(window,dtype=float)
        chol=cholesky(covariance,lower=True)
        phases=2*np.pi*np.arange(n)[:,None]*bins[None,:]/n
        embedding=np.sqrt(2/n)*np.concatenate([np.cos(phases),-np.sin(phases)],axis=1)
        # Build actual Gaussian-transformed unit columns in bounded batches.
        operator=np.empty((n,r))
        for first in range(0,r,16):
            x=embedding[:,first:first+16].T
            w=TimeSeries(x,dt=1/fs,backend='jax').to_wdm(nt=nt,window='gaussian',nu=nu,support=support)
            operator[:,first:first+16]=np.asarray(independent_pack(w.coeffs,jnp)).T/np.sqrt(n)
        gram=operator.T@operator;gram_chol=cholesky(gram,lower=True)
        reduction=cho_solve((gram_chol,True),operator.T)
        white=solve_triangular(chol,observed,lower=True)
        # Observation is transformed separately, not assigned operator@white.
        time=embedding@white
        obj=TimeSeries(time,dt=1/fs,backend='jax').to_wdm(nt=nt,window='gaussian',nu=nu,support=support)
        gaussian=np.asarray(independent_pack(obj.coeffs,jnp))[0]/np.sqrt(n)
        supported=reduction@gaussian
        gram_logdet=float(2*np.log(gram_chol.diagonal()).sum())
        covariance_logdet=float(2*np.log(chol.diagonal()).sum())
        audit=dict(n=n,nt=nt,nf=n//nt,retained_fourier_complex_bins=len(bins),retained_real_dimension=r,
                   gaussian_coordinate_count=n,gaussian_range_rank=r,dependent_gaussian_directions=n-r,
                   embedding_isometry_max_error=float(np.max(abs(embedding.T@embedding-np.eye(r)))),
                   finite_gaussian_gram_identity_max_error=float(np.max(abs(gram-np.eye(r)))),
                   supported_left_inverse_max_error=float(np.max(abs(reduction@operator-np.eye(r)))),
                   observed_supported_vs_fourier_white_max_error=float(np.max(abs(supported-white))),
                   data_dd_fourier=float(white@white),data_dd_gaussian_supported=float(supported@supported),
                   data_dd_to_stationary_gaussian_expectation=float((white@white)/r),
                   data_dd_raw_gaussian=float(gaussian@gaussian),
                   real_noise_adequacy_validated=False,
                   covariance_logdet=covariance_logdet,gaussian_supported_log_volume=.5*gram_logdet,
                   measurement_log_jacobian=float(np.log(weight).sum()),
                   original_weighted_density_mapping_log_jacobian=.5*gram_logdet-.5*covariance_logdet,
                   covariance_assumption='Saved full-grid stationary periodic Gaussian PSD, exact mean/taper/all-source leakage, then declared retained Fourier bins; PSD adequacy remains separate',
                   gaussian_metric='Exact supported inverse B^+=(B.T B)^−1 B.T; raw Gaussian pixels are not independent. Actual Gaussian observations and template columns are transformed separately.',
                   delay_convention='Real periodic Fourier interpolation including Nyquist cosine projection, before mean subtraction/taper/band; no source-grid rounding',
                   template_normalization='None in geometry; caller controls source taper and physical amplitude/shape convention')
        if frame_start_seconds is None: frame_start_seconds=-n/(2*fs)
        return cls(n,fs,nt,bins,weight,window,covariance,chol,embedding,operator,gram,reduction,
                   white,gaussian,supported,float(frame_start_seconds),float(nu),int(support),audit)

    @property
    def real_dimension(self):return 2*len(self.bins)

    @property
    def log_noise_normalization_weighted(self):
        return -.5*(self.real_dimension*np.log(2*np.pi)+self.audit['covariance_logdet'])

    @property
    def log_noise_normalization_physical(self):
        return self.log_noise_normalization_weighted+self.audit['measurement_log_jacobian']

    def embed_source_columns(self, values, source_time, *, source_taper_alpha=None):
        """Embed arbitrary native-grid source columns without normalization."""
        values=np.asarray(values,dtype=float);source_time=np.asarray(source_time,dtype=float)
        if values.ndim == 1:values=values[:,None]
        if values.shape[0] != len(source_time) or not np.allclose(np.diff(source_time),1/self.fs,rtol=0,atol=1e-12):
            raise ValueError('Source columns must use the declared native cadence')
        position=(source_time[0]-self.frame_start_seconds)*self.fs
        first=int(np.floor(position));fraction=(position-first)/self.fs
        if first < 0 or first+len(source_time) > self.n:
            raise ValueError('Source support does not fit frame; no clipping/wrapping of source support')
        if source_taper_alpha is not None:values=values*tukey(len(values),source_taper_alpha)[:,None]
        full=np.zeros((self.n,values.shape[1]));full[first:first+len(values)]=values
        return SourceColumns(full,float(fraction))

    def _fourier_coordinates(self, columns, delay=0., xp=np):
        if isinstance(columns,SourceColumns):
            delay=delay+columns.offset_seconds
            columns=columns.columns
        columns=fractional_delay(columns,delay,self.fs,xp=xp)
        if columns.shape[0] != self.n:raise ValueError('Expected full-frame template columns')
        conditioned=(columns-xp.mean(columns,axis=0))*xp.asarray(self.window)[:,None]
        spectrum=xp.fft.rfft(conditioned,axis=0)/self.fs
        selected=spectrum[xp.asarray(self.bins)]
        selected=selected*xp.sqrt(xp.asarray(self.weight))[:,None]
        y=xp.concatenate([selected.real,selected.imag],axis=0)
        if xp is np:return solve_triangular(self.chol_fourier,y,lower=True)
        return jax.scipy.linalg.solve_triangular(xp.asarray(self.chol_fourier),y,lower=True)

    def gaussian_coefficients(self, columns, delay=0., *, xp=np):
        """Actual full independent Gaussian coefficients of whitened measurement."""
        white=self._fourier_coordinates(columns,delay,xp=xp)
        time=xp.asarray(self.embed_independent)@white
        obj=TimeSeries(time.T,dt=1/self.fs,backend='jax').to_wdm(nt=self.nt,window='gaussian',nu=self.nu,support=self.support)
        result=independent_pack(obj.coeffs,jnp).T/np.sqrt(self.n)
        return np.asarray(result) if xp is np else result

    def coordinates(self, columns, delay=0., *, domain='gaussian', xp=np):
        if domain == 'fourier':return self._fourier_coordinates(columns,delay,xp=xp)
        if domain != 'gaussian':raise ValueError('Domain must be fourier or gaussian')
        return xp.asarray(self.gaussian_reduction)@self.gaussian_coefficients(columns,delay,xp=xp)

    def products(self, columns, delay=0., *, domain='gaussian', xp=np):
        coordinates=self.coordinates(columns,delay,domain=domain,xp=xp)
        data=self.observed_fourier if domain == 'fourier' else self.observed_gaussian_supported
        return coordinates.T@xp.asarray(data),coordinates.T@coordinates

    def loglike(self, waveform, delay=0., *, domain='gaussian', physical_density=True, xp=np):
        columns=self.coordinates(waveform,delay,domain=domain,xp=xp)
        if columns.shape[1] != 1:raise ValueError('loglike expects one waveform')
        data=self.observed_fourier if domain == 'fourier' else self.observed_gaussian_supported
        residual=xp.asarray(data)-columns[:,0]
        constant=self.log_noise_normalization_physical if physical_density else self.log_noise_normalization_weighted
        return constant-.5*residual@residual

    def noise_loglike(self, *, domain='gaussian', physical_density=True):
        data=self.observed_fourier if domain == 'fourier' else self.observed_gaussian_supported
        constant=self.log_noise_normalization_physical if physical_density else self.log_noise_normalization_weighted
        return float(constant-.5*data@data)

    def metrics(self, truth, prediction, delay=0., *, domain='gaussian'):
        x=self.coordinates(truth,delay,domain=domain)[:,0]
        y=self.coordinates(prediction,delay,domain=domain)[:,0]
        return dict(truth_norm=float(x@x),prediction_norm=float(y@y),signed_overlap=float(x@y/np.sqrt((x@x)*(y@y))),residual_norm=float((x-y)@(x-y)))
