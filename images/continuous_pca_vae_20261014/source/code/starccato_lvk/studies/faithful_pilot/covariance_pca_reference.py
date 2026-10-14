"""Isolated coherent PCA reference with full window covariance and timed norms.

Uses development data only. The existing production approximation is unchanged.
"""
import json
import sys
import time
from pathlib import Path
import h5py
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from scipy.linalg import cholesky, cho_solve
from scipy.signal.windows import tukey

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from .common import DEFAULT_OUT, REPO, read_json, write_json, save_npz, sha
from .sampling import load_projection, run_nested
from .models import load_linear
from .likelihood import template_matrix, cubic, gaussian_coefficients
from .full_window_reference import covariance
from .inference import interpolate, gaussian_integral


def prepare(case_id='dev_H1_409_signal_17', nodes=1025):
    index = read_json(DEFAULT_OUT/'preflight_index.json')[case_id]
    record = read_json(DEFAULT_OUT/index['path'])
    case = record['case']
    projections, _ = load_projection(DEFAULT_OUT, case)
    cfg = read_json(DEFAULT_OUT/'protocol.json')
    linear, metadata = load_linear(DEFAULT_OUT/'models'/'pca_gaussian_d4.npz')
    cols = np.column_stack([linear.mean, linear.basis])
    lo, hi = cfg['time_prior']
    spacing = (hi-lo)/(nodes-1)
    first = int(round(lo/spacing))-2
    times = np.arange(first, int(round(hi/spacing))+4)*spacing
    prepared, audits = {}, {}
    for name, p in projections.items():
        # The selected case is explicitly tied to this development noise bundle.
        if case['episode'] != 'H1_409' or case['category'] != 'signal':
            raise ValueError('This reference currently supports H1_409 signal cases only')
        path = REPO/'out_frozen_paired_coherence'/'data'/'H1_409'/'noise'/name/'analysis_bundle_1259990602.hdf5'
        with h5py.File(path) as bundle:
            psd = bundle['psd/values'][:]
        seg = p.segment
        bins = np.rint(seg.frequency/(seg.fs/seg.nfft)).astype(int)
        window = tukey(seg.nfft, cfg['data_tukey_alpha'])
        cov = covariance(psd, window, bins)
        chol = cholesky(cov, lower=True)
        scale = np.sqrt(seg.weight)
        data = np.r_[seg.data.real*scale, seg.data.imag*scale]
        invdata = cho_solve((chol, True), data)
        fd = template_matrix(seg, p.times, cfg['amplitude_sigma'], cfg['template_tukey_alpha'])@cols
        # Exact removal of the inserted waveform's time-domain mean before the
        # analysis taper. The short waveform remains in the flat window region.
        sums = tukey(len(p.times), cfg['template_tukey_alpha'])@cols
        correction = (cfg['amplitude_sigma']/seg.fs *
                      (np.fft.fft(window)/seg.nfft)[bins, None]*sums[None, :])
        delay = record['response'][name]['delay']
        def products(at):
            waves = fd[None, :, :]*np.exp(-2j*np.pi*seg.frequency[None, :, None]*(np.asarray(at)[:,None,None]+delay))-correction
            real = np.concatenate([waves.real*scale[None,:,None], waves.imag*scale[None,:,None]], axis=1)
            # Flatten many right-hand sides to share one covariance factorization.
            rhs = real.transpose(1, 0, 2).reshape(len(data), -1)
            solved = cho_solve((chol, True), rhs).reshape(len(data), len(at), 5).transpose(1,0,2)
            return (np.einsum('nmk,m->nk', real, invdata),
                    np.einsum('nmi,nmj->nij', real, solved))
        bs, gs = [], []
        for begin in range(0, len(times), 32):
            b, g = products(times[begin:begin+32])
            bs.append(b); gs.append(g)
        btable, gtable = np.concatenate(bs), np.concatenate(gs).reshape(len(times), -1)
        rng = np.random.default_rng(8291)
        test_times = rng.uniform(lo, hi, 31)
        bd, gd = products(test_times)
        bi = cubic(btable, first, spacing, test_times)
        gi = cubic(gtable, first, spacing, test_times).reshape(-1,5,5)
        error = 0.
        for z in [np.zeros(4), np.array([-1.5,1.3,1.3,3.9]), *rng.normal(size=(20,4))]:
            v = np.r_[1.,z]
            for amplitude in (1., 6., 8.):
                direct = amplitude*(bd@v)-.5*amplitude**2*np.einsum('i,nij,j->n',v,gd,v)
                approx = amplitude*(bi@v)-.5*amplitude**2*np.einsum('i,nij,j->n',v,gi,v)
                error=max(error,float(np.max(abs(direct-approx))))
        if error > .01:
            raise ValueError(f'{name}: time interpolation error {error} exceeds .01 nat')
        prepared[name]=dict(b=btable,g=gtable,first=first,spacing=spacing,
                            dd=float(data@invdata),bins=len(bins),response=record['response'][name])
        audits[name]=dict(maximum_direct_loglike_error=error,dd=float(data@invdata),
                         source_sha256=sha(path),projection_sha256=record['artifact_sha256'])
    return prepared, cfg, dict(case=case_id,nodes=nodes,audits=audits,
                               model_sha256=metadata['artifact_sha256'])


def target(prepared, cfg, analytic, polarization_origin=0.):
    arrays={name:dict(p, b=jnp.asarray(p['b']),g=jnp.asarray(p['g'])) for name,p in prepared.items()}
    def model():
        amp=numpyro.sample('amplitude',dist.HalfNormal(1.))
        time=numpyro.sample('time',dist.Uniform(*cfg['time_prior']))
        psi=numpyro.sample('psi',dist.Uniform(polarization_origin,polarization_origin+jnp.pi))
        if not analytic:
            z=numpyro.sample('latent',dist.Normal(jnp.zeros(4),jnp.ones(4)).to_event(1))
            v=jnp.concatenate([jnp.ones(1),z])
        btotal,gtotal,total=jnp.zeros(5),jnp.zeros((5,5)),0.
        for name,p in arrays.items():
            r=p['response']
            a=amp*(r['plus_zero']*jnp.cos(2*psi)+r['plus_quarter']*jnp.sin(2*psi))
            b=a*interpolate(p['b'],p['first'],p['spacing'],time)
            g=a*a*interpolate(p['g'],p['first'],p['spacing'],time).reshape(5,5)
            shape=cfg['noise_scale_prior']['shape']+p['bins']
            rate=cfg['noise_scale_prior']['scale']+p['dd']/2
            if analytic:
                eta=numpyro.sample('eta_'+name,dist.InverseGamma(shape,rate))
                btotal+=b/eta; gtotal+=g/eta
            else:
                delta=v@b-.5*v@g@v
                total-=shape*jnp.log1p(-delta/rate)
        numpyro.factor('noise_relative',gaussian_integral(btotal,gtotal) if analytic else total)
    return model


def polarization_marginal_target(prepared, cfg, nodes=512):
    """Explicit coefficients, conjugate eta, periodic quadrature over psi.

    Grid refinement is required before using this reference's evidence.
    """
    angle=jnp.arange(nodes)*jnp.pi/nodes
    arrays={name:dict(p,b=jnp.asarray(p['b']),g=jnp.asarray(p['g'])) for name,p in prepared.items()}
    factors={name:p['response']['plus_zero']*jnp.cos(2*angle)+p['response']['plus_quarter']*jnp.sin(2*angle)
             for name,p in arrays.items()}
    def model():
        amp=numpyro.sample('amplitude',dist.HalfNormal(1.))
        time=numpyro.sample('time',dist.Uniform(*cfg['time_prior']))
        z=numpyro.sample('latent',dist.Normal(jnp.zeros(4),jnp.ones(4)).to_event(1))
        v=jnp.concatenate([jnp.ones(1),z])
        total=jnp.zeros(nodes)
        for name,p in arrays.items():
            b=interpolate(p['b'],p['first'],p['spacing'],time)
            g=interpolate(p['g'],p['first'],p['spacing'],time).reshape(5,5)
            a=amp*factors[name]
            delta=a*(v@b)-.5*a*a*(v@g@v)
            shape=cfg['noise_scale_prior']['shape']+p['bins']
            rate=cfg['noise_scale_prior']['scale']+p['dd']/2
            total-=shape*jnp.log1p(-delta/rate)
        numpyro.factor('noise_relative',jax.scipy.special.logsumexp(total)-jnp.log(nodes))
    return model


def run():
    jax.config.update('jax_enable_x64',True)
    start=time.monotonic()
    prepared,cfg,audit=prepare()
    audit['setup_seconds']=time.monotonic()-start
    audit['implementation_sha256']=sha(__file__)
    output=DEFAULT_OUT/'normalization_audit'/'covariance_pca_reference.json'
    arrays={name+'_'+key:np.asarray(value) for name,p in prepared.items()
            for key,value in p.items() if key != 'response'}
    save_npz(output.with_suffix('.npz'),**arrays)
    audit['prepared_sha256']=sha(output.with_suffix('.npz'))
    rows=[]
    write_json(output,dict(audit=audit,rows=rows))
    for analytic in (False,True):
        for seed in (741,742):
            start=time.monotonic()
            diagnostics,samples=run_nested(target(prepared,cfg,analytic),seed,500,10,.1,80000)
            sample_path=output.parent/f'covariance_pca_{analytic}_{seed}.npz'
            save_npz(sample_path,**samples)
            rows.append(dict(analytic=analytic,seed=seed,diagnostics=diagnostics,
                             seconds=time.monotonic()-start,samples_sha256=sha(sample_path)))
            write_json(output,dict(audit=audit,rows=rows))
            print(json.dumps(rows[-1]),flush=True)


if __name__ == '__main__':
    run()
