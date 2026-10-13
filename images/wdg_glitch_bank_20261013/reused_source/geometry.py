"""Matched clean-waveform coordinates and physical compression geometry.

Raw source samples receive one local taper, full-frame Nyquist removal and
their exact fractional grid offset. All decoders project to this same source
range. Full Wilson coordinates are signed and independent, including unique
edges. The hybrid quadratic is a compression objective, not a detector ELBO.
No source archives are opened by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.signal.windows import tukey
from wdm_transform import TimeSeries

jax.config.update("jax_enable_x64", True)
DOMAINS = ("time", "meyer", "gaussian", "compact")
N, FS, NT = 2048, 4096, 64


def independent_pack(coefficients, xp=np):
    nt, columns = coefficients.shape[-2:]
    interior = coefficients[..., :, 1:-1].reshape(coefficients.shape[:-2] + (nt*(columns-2),))
    return xp.concatenate([interior, xp.sqrt(2.)*coefficients[..., :nt//2, 0],
                           xp.sqrt(2.)*coefficients[..., :nt//2, -1]], axis=-1)


def independent_unpack(values, nt=NT, xp=np):
    nf = values.shape[-1]//nt
    interior_count = nt*(nf-1)
    interior = values[..., :interior_count].reshape(values.shape[:-1]+(nt,nf-1))
    dc = values[..., interior_count:interior_count+nt//2]/xp.sqrt(2.)
    nyquist = values[..., interior_count+nt//2:]/xp.sqrt(2.)
    dc = xp.concatenate([dc,dc],axis=-1)[..., :, None]
    nyquist = xp.concatenate([nyquist,nyquist],axis=-1)[..., :, None]
    return xp.concatenate([dc,interior,nyquist],axis=-1)


def packed_to_grid(values, nt=NT, xp=np):
    """Independent edges occupy even physical time rows; odd sites inactive."""
    nf = values.shape[-1]//nt; interior_count=nt*(nf-1)
    output = xp.zeros(values.shape[:-1]+(nt,nf+1),dtype=values.dtype)
    interior = values[..., :interior_count].reshape(values.shape[:-1]+(nt,nf-1))
    if xp is np:
        output[..., :, 1:-1]=interior
        output[..., ::2, 0]=values[..., interior_count:interior_count+nt//2]
        output[..., ::2, -1]=values[..., interior_count+nt//2:]
        return output
    output=output.at[..., :, 1:-1].set(interior)
    output=output.at[..., ::2, 0].set(values[..., interior_count:interior_count+nt//2])
    return output.at[..., ::2, -1].set(values[..., interior_count+nt//2:])


def grid_to_packed(grid, xp=np):
    nt,nc=grid.shape[-2:]
    return xp.concatenate([grid[..., :,1:-1].reshape(grid.shape[:-2]+(nt*(nc-2),)),
                           grid[..., ::2,0],grid[..., ::2,-1]],axis=-1)


def _transform(frames, domain, nt=NT, nu=.5, support=16):
    frames=np.asarray(frames,dtype=float)
    if domain=="time": return frames.copy()
    if domain not in ("meyer","gaussian"): raise ValueError(domain)
    options=dict(window=domain)
    if domain=="gaussian": options.update(nu=nu,support=support)
    parts=[]
    for first in range(0,len(frames),32):
        transformed=TimeSeries(frames[first:first+32],dt=1/FS,backend="jax").to_wdm(nt=nt,**options)
        parts.append(independent_pack(np.asarray(transformed.coeffs))/np.sqrt(frames.shape[-1]))
    return np.concatenate(parts)


def _window_covariance(psd,window,bins,block=256):
    """All-source covariance after time mean removal and data Tukey taper.

    Same audited normalized real/imag map as the inference geometry. Selected
    Fourier observations use sqrt(4 df / PSD); DC source is removed by the
    data mean, positive/conjugate-negative sources and real Nyquist remain.
    """
    n=len(window);wf=np.fft.fft(window)/n
    result=np.zeros((2*len(bins),2*len(bins)))
    for first in range(1,n//2,block):
        source=np.arange(first,min(first+block,n//2))
        ratio=np.sqrt(psd[source][None,:]/psd[bins,None])
        positive=wf[(bins[:,None]-source[None,:])%n]*ratio
        negative=wf[(bins[:,None]+source[None,:])%n]*ratio
        plus,minus=positive+negative,positive-negative
        operator=np.block([[plus.real,-minus.imag],[plus.imag,minus.real]])
        result+=operator@operator.T
    nyquist=np.sqrt(2*psd[n//2]/psd[bins])*wf[(bins-n//2)%n]
    vector=np.r_[nyquist.real,nyquist.imag]
    return result+np.outer(vector,vector)


def array_sha(value):
    value=np.ascontiguousarray(value)
    digest=hashlib.sha256(str((value.dtype.str,value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


@dataclass
class TrainingGeometry:
    source_time: np.ndarray
    source_embedding: np.ndarray
    source_basis: np.ndarray
    images: dict
    reductions: dict
    covariance_band: np.ndarray
    band_observation: np.ndarray
    band_factor: np.ndarray
    gram_band: np.ndarray
    gram_hybrid: np.ndarray
    factor_hybrid: np.ndarray
    reference_psd: np.ndarray
    metadata: dict

    @classmethod
    def build(cls,source_time,full_ref_psd,*,nu=.5,support=16,
              source_taper_alpha=.2,data_taper_alpha=.2,physical_penalty=.05,
              source_sigma=1e-22):
        grid=np.asarray(source_time,dtype=float);psd=np.asarray(full_ref_psd,dtype=float)
        if grid.ndim!=1 or len(grid)!=407 or not np.allclose(np.diff(grid),1/FS,atol=1e-12,rtol=0):
            raise ValueError("Expected the frozen uniform407 source grid at4096Hz")
        if psd.shape!=(N//2+1,) or not np.isfinite(psd).all() or np.any(psd<=0):
            raise ValueError("A positive full1025-bin reference PSD is required")
        if physical_penalty<=0: raise ValueError("Hybrid source metric requires a positive physical penalty")
        start=N//2+int(np.floor(grid[0]*FS))
        fraction=grid[0]-(start-N//2)/FS
        window=tukey(len(grid),source_taper_alpha)
        embedding=np.zeros((N,len(grid)))
        embedding[start:start+len(grid)]=np.diag(window)
        nyquist=(-1.)**np.arange(N)
        embedding-=nyquist[:,None]*(nyquist@embedding)[None,:]/N
        frequency=np.fft.rfftfreq(N,1/FS)
        embedding=np.fft.irfft(np.fft.rfft(embedding,axis=0)*np.exp(-2j*np.pi*frequency[:,None]*fraction),n=N,axis=0)
        active=np.flatnonzero(window>0)
        basis,qr=np.linalg.qr(embedding[:,active],mode="reduced")
        signs=np.where(np.diag(qr)<0,-1.,1.)
        basis*=signs[None,:]
        rank=basis.shape[1]
        images={"time":basis,"compact":np.eye(rank)}
        for domain in ("meyer","gaussian"):
            images[domain]=_transform(basis.T,domain,nu=nu,support=support).T
        reductions={};domain_audits={}
        for domain,image in images.items():
            gram=image.T@image
            chol=np.linalg.cholesky(gram)
            reductions[domain]=image@cho_solve((chol,True),np.eye(rank))
            domain_audits[domain]=dict(feature_count=len(image),source_rank=rank,
                source_image_gram_max_error=float(np.max(abs(gram-np.eye(rank)))),
                pseudoinverse_max_error=float(np.max(abs(reductions[domain].T@image-np.eye(rank)))),
                source_image_sha256=array_sha(image),reduction_sha256=array_sha(reductions[domain]))
        bins=np.arange(150,401);data_window=tukey(N,data_taper_alpha)
        covariance=_window_covariance(psd,data_window,bins)
        chol_cov=np.linalg.cholesky(covariance)
        spectral=np.fft.rfft((basis-basis.mean(axis=0))*data_window[:,None],axis=0)*(source_sigma/FS)
        weight=np.sqrt(4*(FS/N)/psd[bins])
        observation=np.r_[spectral[bins].real*weight[:,None],spectral[bins].imag*weight[:,None]]
        observation=solve_triangular(chol_cov,observation,lower=True)
        raw_gram=observation.T@observation
        trace_scale=float(np.trace(raw_gram)/rank)
        if not np.isfinite(trace_scale) or trace_scale<=0: raise ValueError("Degenerate reference source metric")
        band_factor=observation.T/np.sqrt(trace_scale)
        gram_band=band_factor@band_factor.T
        gram_hybrid=gram_band+physical_penalty*np.eye(rank)
        factor=np.linalg.cholesky(gram_hybrid)
        metadata=dict(n=N,fs=FS,nt=NT,nf=N//NT,source_width=len(grid),source_rank=rank,
            source_start_index=start,source_fractional_offset_seconds=fraction,
            source_taper_alpha=source_taper_alpha,data_taper_alpha=data_taper_alpha,
            active_native_indices=active.tolist(),nu=nu,support=support,
            full_ref_psd_sha256=array_sha(psd),source_time_sha256=array_sha(grid),
            physical_source_sigma=source_sigma,band_hz=[300,800],band_real_coordinates=2*len(bins),
            raw_band_gram_trace_per_source_coordinate=trace_scale,physical_penalty=physical_penalty,
            metric="Gband from complete mean/taper/all-source fixed-PSD covariance; normalized by trace(Gband)/D; Ghybrid=Gband_normalized+0.05I",
            training_metric_independent_of_waveforms=True,detector_ELBO=False,
            source_normalization="Optional complete source squared frame norm407, h_rss=sqrt(407/4096) before physical amplitude",
            physical_source_basis_orthogonality_max_error=float(np.max(abs(basis.T@basis-np.eye(rank)))),
            covariance_cholesky_residual=float(np.linalg.norm(chol_cov@chol_cov.T-covariance)/np.linalg.norm(covariance)),
            domains=domain_audits,
            deployment="Analytic local taper, Nyquist removal, fractional offset and source projection specifications are sufficient; dense training/cached matrices are optional and must be counted if deployed",
            code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return cls(grid,embedding,basis,images,reductions,covariance,observation,band_factor,gram_band,gram_hybrid,factor,psd.copy(),metadata)

    @property
    def source_rank(self): return self.source_basis.shape[1]

    @property
    def source_images(self): return self.images

    @property
    def Ghybrid(self): return self.gram_hybrid

    @property
    def Gband(self): return self.gram_band

    @property
    def noise_operator(self): return self.band_observation

    def measurement_operator(self,fullPSD=None,delay=0.):
        """Source405 ->502 exact conditioned whitened observations at sigma.

        Fractional arrival is applied to the complete source before data mean,
        taper or band. A supplied PSD must retain all1025 source frequencies.
        The returned columns include the physical sigma1e-22, not trace scaling.
        """
        if fullPSD is None and delay==0: return self.band_observation.copy()
        psd=self.reference_psd if fullPSD is None else np.asarray(fullPSD,dtype=float)
        if psd.shape!=self.reference_psd.shape or not np.isfinite(psd).all() or np.any(psd<=0):
            raise ValueError("Positive full-grid PSD required")
        bins=np.arange(150,401);window=tukey(N,self.metadata['data_taper_alpha'])
        covariance=self.covariance_band if fullPSD is None else _window_covariance(psd,window,bins)
        chol=np.linalg.cholesky(covariance)
        basis=self.source_basis
        if delay:
            spectrum=np.fft.rfft(basis,axis=0)*np.exp(-2j*np.pi*np.fft.rfftfreq(N,1/FS)[:,None]*delay)
            basis=np.fft.irfft(spectrum,n=N,axis=0)
        spectral=np.fft.rfft((basis-basis.mean(axis=0))*window[:,None],axis=0)*(self.metadata['physical_source_sigma']/FS)
        weight=np.sqrt(4*(FS/N)/psd[bins])
        observed=np.r_[spectral[bins].real*weight[:,None],spectral[bins].imag*weight[:,None]]
        return solve_triangular(chol,observed,lower=True)

    def native_to_source(self,native,*,normalize=True,xp=np):
        native=xp.asarray(native)
        a=native@xp.asarray(self.source_embedding.T@self.source_basis)
        if normalize:
            norm=xp.sum(a*a,axis=-1)
            if xp is np and np.any(norm<=0): raise ValueError("Degenerate source")
            a=a*xp.sqrt(len(self.source_time)/xp.maximum(norm,1e-30))[...,None]
        return a

    def physical(self,native,*,normalize=True,xp=np):
        return self.native_to_source(native,normalize=normalize,xp=xp)@xp.asarray(self.source_basis.T)

    def features(self,native,domain,*,normalize=True,xp=np):
        return self.from_source(self.native_to_source(native,normalize=normalize,xp=xp),domain,xp=xp)

    def to_source_matrix(self,domain): return self.reductions[domain]

    def from_source_matrix(self,domain): return self.images[domain].T

    def to_source(self,features,domain,*,xp=np):
        return xp.asarray(features)@xp.asarray(self.reductions[domain])

    def from_source(self,a,domain,*,xp=np):
        return xp.asarray(a)@xp.asarray(self.images[domain].T)

    def project(self,features,domain,*,xp=np):
        return self.from_source(self.to_source(features,domain,xp=xp),domain,xp=xp)

    def loss_operator(self,domain,metric="hybrid"):
        factor={"hybrid":self.factor_hybrid,"band":self.band_factor,"physical":np.eye(self.source_rank)}[metric]
        return self.reductions[domain]@factor

    def loss_factor(self,domain,metric="hybrid"): return self.loss_operator(domain,metric)

    def reconstruction_loss(self,prediction,truth,domain,*,metric="hybrid",xp=np):
        weighted=(xp.asarray(prediction)-xp.asarray(truth))@xp.asarray(self.loss_operator(domain,metric))
        return .5*xp.sum(weighted*weighted,axis=-1)

    def unsupported_fraction(self,features,domain,*,xp=np):
        values=xp.asarray(features);discarded=values-self.project(values,domain,xp=xp)
        return xp.sum(discarded*discarded,axis=-1)/xp.maximum(xp.sum(values*values,axis=-1),1e-30)

    def fit_pca(self,train_source,*,ranks=(4,8,16,32),metric="hybrid"):
        """Exact training-only weighted PCA; physical lifts from training SVD.

        Band-only whitening is ill-conditioned. The physical loading is lifted
        from training left singular vectors, avoiding an inverse band metric.
        The transform-specific bases are coordinates of the same fitted model.
        """
        train=np.asarray(train_source,dtype=float)
        if train.ndim!=2 or train.shape[1]!=self.source_rank: raise ValueError("Expected training source coordinates")
        mean=train.mean(axis=0);centered=train-mean
        factor={"hybrid":self.factor_hybrid,"band":self.band_factor,"physical":np.eye(self.source_rank)}[metric]
        u,s,vt=np.linalg.svd(centered@factor,full_matrices=False)
        result={}
        for rank in ranks:
            if rank>len(s) or s[rank-1]<=np.finfo(float).eps*s[0]: raise ValueError("PCA requested a numerically null component")
            loadings=centered.T@u[:,:rank]/s[:rank]
            score_map=factor@vt[:rank].T
            result[rank]=dict(mean_source=mean.copy(),basis_source=loadings,score_map=score_map,
                training_scores=centered@score_map,singular_values=s[:rank].copy(),
                gaussian_prior_basis=loadings*(s[:rank]/np.sqrt(len(train)-1))[None,:],
                metric=metric,rank=rank,train_source_sha256=array_sha(train),
                mean_features={d:self.from_source(mean,d) for d in DOMAINS},
                basis_features={d:self.images[d]@loadings for d in DOMAINS})
        return result

    def save(self,path):
        arrays=dict(source_time=self.source_time,source_embedding=self.source_embedding,source_basis=self.source_basis,
                    covariance_band=self.covariance_band,band_observation=self.band_observation,band_factor=self.band_factor,
                    gram_band=self.gram_band,gram_hybrid=self.gram_hybrid,factor_hybrid=self.factor_hybrid,
                    reference_psd=self.reference_psd,metadata_json=np.asarray(json.dumps(self.metadata,sort_keys=True)))
        for domain in DOMAINS:
            arrays["image_"+domain]=self.images[domain];arrays["reduction_"+domain]=self.reductions[domain]
        np.savez_compressed(path,**arrays)
        return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                    optional_cache_array_bytes={k:v.nbytes for k,v in arrays.items()})

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            metadata=json.loads(str(data['metadata_json']))
            if metadata['code_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
                raise ValueError("Saved geometry source changed")
            return cls(np.asarray(data['source_time']),np.asarray(data['source_embedding']),np.asarray(data['source_basis']),
                {d:np.asarray(data['image_'+d]) for d in DOMAINS},{d:np.asarray(data['reduction_'+d]) for d in DOMAINS},
                np.asarray(data['covariance_band']),np.asarray(data['band_observation']),np.asarray(data['band_factor']),
                np.asarray(data['gram_band']),np.asarray(data['gram_hybrid']),np.asarray(data['factor_hybrid']),
                np.asarray(data['reference_psd']),metadata)
