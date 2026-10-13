"""Continuous existing-model targets with a common physical amplitude prior."""
from __future__ import annotations
import time
import hashlib
import json
import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal.windows import tukey
from geometry import SourceColumns

FS, N = 4096, 2048
SIGMA_H = 1e-22*np.sqrt(407/4096)
jax.config.update('jax_enable_x64', True)


def source_columns(geometry, grid):
    source = geometry.embed_source_columns(np.eye(len(grid)), grid, source_taper_alpha=.2)
    nyquist = (-1.)**np.arange(N)
    columns = source.columns-nyquist[:,None]*(nyquist@source.columns)[None,:]/N
    return SourceColumns(columns, source.offset_seconds)


def physical_raw(raw):
    """Unit h_rss after local taper and global Nyquist removal, before observing."""
    raw = jnp.asarray(raw,dtype=jnp.float64)
    width=raw.shape[-1];window=jnp.asarray(tukey(width,.2))
    tapered=raw*window
    energy=(jnp.sum(tapered*tapered,axis=-1)-jnp.square(tapered@jnp.asarray((-1.)**np.arange(width)))/N)/FS
    return raw/jnp.sqrt(jnp.maximum(energy,1e-30))[:,None]


class Target:
    def __init__(self, models, coordinates, data, *, name, role):
        self.models=list(models);self.name=name;self.role=role
        self.dimension=sum(m.latent_dimension for m in models)
        self.slices=[];self.raw_slices=[];first=0;raw_first=0
        for model in models:
            self.slices.append(slice(first,first+model.latent_dimension));first+=model.latent_dimension
            self.raw_slices.append(slice(raw_first,raw_first+model.data_dim));raw_first+=model.data_dim
        self.products={};self.audit={}
        identity=hashlib.sha256(json.dumps([m.artifact_record for m in models],sort_keys=True).encode())
        identity.update(np.asarray([SIGMA_H,FS,N,.2],dtype=np.float64).tobytes())
        for domain in ('fourier','gaussian'):
            cols=np.concatenate(coordinates[domain],axis=0)
            observed=np.concatenate(data[domain])
            identity.update(np.ascontiguousarray(cols).tobytes());identity.update(np.ascontiguousarray(observed).tobytes())
            gram=cols.T@cols;b=cols.T@observed
            values,vectors=np.linalg.eigh((gram+gram.T)/2)
            keep=values>max(values.max(),1e-30)*1e-14
            root=vectors[:,keep]*np.sqrt(values[keep])
            self.products[domain]=(jnp.asarray(b),jnp.asarray(root))
            self.audit[domain]=dict(raw_columns=raw_first,retained_signal_rank=int(keep.sum()),
                root_gram_max_error=float(np.max(abs(root@root.T-gram))),
                data_norm=float(observed@observed))
        self.fingerprint=identity.hexdigest()
        self._batch={};self._moments={}
        for domain in ('fourier','gaussian'):
            self._batch[domain]=jax.jit(lambda z,d=domain:self._evaluate(z,d)[0])
            self._moments[domain]=jax.jit(lambda z,d=domain:self._evaluate(z,d)[1:])
        def joint(z):
            return self._evaluate(z[None,:],'fourier')[0][0]-.5*jnp.dot(z,z)-.5*self.dimension*jnp.log(2*jnp.pi)
        self._joint_vg=jax.jit(jax.value_and_grad(joint))
        self._joint_hess=jax.jit(jax.hessian(joint))
        self._scalar={d:jax.jit(lambda z,dom=d:self._evaluate(z[None,:],dom)[0][0]) for d in ('fourier','gaussian')}

    def _raw(self,z):
        return [physical_raw(m.generate(z[:,s])) for m,s in zip(self.models,self.slices)]

    def _evaluate(self,z,domain):
        raw=self._raw(z);b,root=self.products[domain]
        ys=[x@root[s] for x,s in zip(raw,self.raw_slices)]
        bs=jnp.stack([x@b[s] for x,s in zip(raw,self.raw_slices)],axis=-1)
        gram=jnp.stack([jnp.stack([jnp.sum(x*y,axis=-1) for y in ys],axis=-1) for x in ys],axis=-2)
        precision=gram+jnp.eye(len(raw))[None,:,:]
        chol=jnp.linalg.cholesky(precision)
        covariance=jnp.linalg.solve(precision,jnp.broadcast_to(jnp.eye(len(raw)),precision.shape))
        means=jnp.einsum('bij,bj->bi',covariance,bs)
        loglike=.5*jnp.sum(bs*means,axis=-1)-jnp.log(jnp.diagonal(chol,axis1=-2,axis2=-1)).sum(-1)
        return loglike,means,covariance,bs,gram

    def loglike(self,z_batch,domain='fourier'):
        z=np.asarray(z_batch,dtype=float);parts=[]
        for first in range(0,len(z),256):
            chunk=z[first:first+256];count=len(chunk)
            if count<256:chunk=np.pad(chunk,((0,256-count),(0,0)))
            parts.append(np.asarray(self._batch[domain](jnp.asarray(chunk)))[:count])
        return np.concatenate(parts) if parts else np.empty(0)

    def scalar_loglike(self,z,domain='fourier'):
        return float(self._scalar[domain](jnp.asarray(z)))

    def joint_value_grad(self,z):
        value,grad=self._joint_vg(jnp.asarray(z));return float(value),np.asarray(grad,dtype=float)

    def joint_hessian(self,z):return np.asarray(self._joint_hess(jnp.asarray(z)),dtype=float)

    def posterior(self,z,domain='fourier',seed=1):
        z=np.asarray(z);moments=[]
        for first in range(0,len(z),256):
            chunk=z[first:first+256];count=len(chunk)
            if count<256:chunk=np.pad(chunk,((0,256-count),(0,0)))
            moments.append(tuple(np.asarray(a)[:count] for a in self._moments[domain](jnp.asarray(chunk))))
        means,covs,bs,grams=[np.concatenate([m[i] for m in moments]) for i in range(4)]
        rng=np.random.default_rng(seed);amp=means+np.einsum('bij,bj->bi',np.linalg.cholesky(covs),rng.normal(size=means.shape))
        waves=[[] for _ in self.models]
        for first in range(0,len(z),256):
            raw=self._raw(jnp.asarray(z[first:first+256]))
            for k,x in enumerate(raw):waves[k].append(np.asarray(x)*amp[first:first+len(x),k,None]*SIGMA_H)
        return amp,[np.concatenate(x) for x in waves]

    def metadata(self):
        return dict(name=self.name,role=self.role,latent_dimension=self.dimension,
            models=[m.name for m in self.models],physical_amplitude_sigma=SIGMA_H,
            physical_normalization='Complete local-tapered, Nyquist-projected source h_rss, before detector response/conditioning',
            amplitude_prior='Independent signed Normal(0,sigma_h^2); jointly integrated for additive components',
            latent_prior='Independent N(0,I) on each frozen model coordinates',product_audit=self.audit)
