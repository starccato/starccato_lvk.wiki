"""Training-only signed Gaussian-Wilson extraction algorithms.

Pixelwise variance is used to regularize the denoiser, never as an
independent-pixel detector likelihood. Physical synthesis uses the declared
long-grid support and whitening inverse at the original crop index.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import jax
import numpy as np
from scipy.ndimage import gaussian_filter
from wdm_transform import TimeSeries, WDM

jax.config.update('jax_enable_x64', True)
N, FS, NT = 2048, 4096, 64
RANKS = (4, 8, 16, 32)
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'out_wdg_glitch_bank_20261013'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + '\n')


def pack(w):
    nt, columns = w.shape[-2:]
    return np.concatenate([w[..., :, 1:-1].reshape(w.shape[:-2]+(nt*(columns-2),)),
        np.sqrt(2.)*w[..., :nt//2, 0], np.sqrt(2.)*w[..., :nt//2, -1]], axis=-1)


def unpack(q, nt=NT):
    nf = q.shape[-1]//nt
    count = nt*(nf-1)
    interior = q[..., :count].reshape(q.shape[:-1]+(nt,nf-1))
    dc = q[..., count:count+nt//2]/np.sqrt(2.)
    ny = q[..., count+nt//2:]/np.sqrt(2.)
    return np.concatenate([np.concatenate([dc,dc],axis=-1)[..., :,None], interior,
        np.concatenate([ny,ny],axis=-1)[..., :,None]],axis=-1)


def grid(q, nt=NT, inactive=0.):
    nf=q.shape[-1]//nt; count=nt*(nf-1)
    out=np.full(q.shape[:-1]+(nt,nf+1),inactive,dtype=float)
    out[..., :,1:-1]=q[..., :count].reshape(q.shape[:-1]+(nt,nf-1))
    out[..., ::2,0]=q[..., count:count+nt//2]
    out[..., ::2,-1]=q[..., count+nt//2:]
    return out


def from_grid(g):
    nt,columns=g.shape[-2:]
    return np.concatenate([g[..., :,1:-1].reshape(g.shape[:-2]+(nt*(columns-2),)),
        g[..., ::2,0],g[..., ::2,-1]],axis=-1)


def forward(x, domain='gaussian', nt=NT):
    x=np.asarray(x,dtype=float); scalar=x.ndim==1
    if scalar: x=x[None,:]
    if domain=='time': return x[0] if scalar else x.copy()
    opts={'window':domain}
    if domain=='gaussian': opts.update(nu=.5,support=16)
    parts=[]
    for start in range(0,len(x),32):
        value=TimeSeries(x[start:start+32],dt=1/FS,backend='jax').to_wdm(nt=nt,**opts)
        parts.append(pack(np.asarray(value.coeffs))/np.sqrt(x.shape[-1]))
    result=np.concatenate(parts)
    return result[0] if scalar else result


def inverse(q, domain='gaussian', nt=NT):
    q=np.asarray(q,dtype=float); scalar=q.ndim==1
    if scalar:q=q[None,:]
    if domain=='time':return q[0] if scalar else q.copy()
    opts={'window':domain}
    if domain=='gaussian':opts.update(nu=.5,support=16)
    parts=[]
    for start in range(0,len(q),32):
        values=WDM(unpack(q[start:start+32]*np.sqrt(q.shape[-1]),nt),
                   dt=1/FS,backend='jax',**opts).to_time_series()
        parts.append(np.asarray(values.data))
    result=np.concatenate(parts)
    return result[0] if scalar else result


def quiet_variance(white_long, peak_indices):
    """Estimate diagonal extraction variance from four event-local quiet crops.

    The crops lie outside the central transient and retain short-frame edge
    mixing. Smooth empirical cell power in time/frequency to stabilize four
    draws. This estimates extraction noise, not a complete likelihood C.
    """
    whites=np.asarray(white_long); peaks=np.asarray(peak_indices,dtype=int)
    frames=[]
    for x,p in zip(whites,peaks):
        for delta in (-4096,-2458,2458,4096):
            start=int(p+delta-N//2)
            if start<0 or start+N>len(x):raise ValueError('Quiet crop exceeds context')
            frames.append(x[start:start+N])
    q=forward(np.asarray(frames)).reshape(len(whites),4,N)
    raw=grid(np.mean(q*q,axis=1),inactive=np.nan)
    active=np.isfinite(raw)
    values=np.where(active,raw,0.)
    numerator=gaussian_filter(values,sigma=(0,2.,.6),mode='wrap')
    denominator=gaussian_filter(active.astype(float),sigma=(0,2.,.6),mode='wrap')
    smoothed=numerator/np.maximum(denominator,1e-12)
    result=from_grid(smoothed)
    floor=np.maximum(np.mean(result,axis=1,keepdims=True)*1e-6,1e-12)
    return np.maximum(result,floor),q


def block_indices():
    sites=grid(np.arange(N)+1).astype(int)-1
    time_starts=list(range(0,NT-8+1,4))
    freq_starts=list(range(0,N//NT+1-4+1,2))
    if freq_starts[-1]!=N//NT+1-4:freq_starts.append(N//NT+1-4)
    return [v[v>=0] for t in time_starts for f in freq_starts
            for v in [sites[t:t+8,f:f+4].ravel()]]


def fit_denoisers(x, noise_var):
    """Zero-mean PCA equals symmetric sign augmentation after the event split."""
    x=np.asarray(x,dtype=float); v=np.asarray(noise_var,dtype=float)
    q=forward(x); _,st,bt=np.linalg.svd(x,full_matrices=False)
    _,sg,bg=np.linalg.svd(q,full_matrices=False)
    pieces=[]
    for ids in block_indices():
        _,s,b=np.linalg.svd(q[:,ids],full_matrices=False)
        b=b[:8]
        projected_noise=(v[:,ids]@np.square(b).T).mean(axis=0)
        signal=np.maximum(s[:8]**2/len(x)-projected_noise,0.)
        pieces.append(dict(indices=ids,basis=b,signal_variance=signal))
    return dict(time_basis=bt[:32],gaussian_basis=bg[:32],time_singular=st,
        gaussian_singular=sg,local=pieces,training_count=len(x),
        global_signal_variance=np.maximum(sg[:32]**2/len(x)-(v@np.square(bg[:32]).T).mean(0),0.))


def apply_denoisers(model,x,noise_var):
    x=np.asarray(x,dtype=float);v=np.asarray(noise_var,dtype=float);q=forward(x)
    outputs={'identity':x.copy()}
    for r in RANKS:
        b=model['time_basis'][:r]
        outputs[f'time_pca{r}']=(x@b.T)@b
        b=model['gaussian_basis'][:r]
        outputs[f'wdg_global_pca{r}']=inverse((q@b.T)@b)
    b=model['gaussian_basis'][:8];signal=model['global_signal_variance'][:8]
    gain=signal/(signal+(v@np.square(b).T)+1e-30)
    outputs['wdg_global_shrink8']=inverse(((q@b.T)*gain)@b)
    for rank in (4,8):
        total=np.zeros_like(q);weight=np.zeros(N)
        for block in model['local']:
            ids=block['indices'];b=block['basis'][:rank];signal=block['signal_variance'][:rank]
            projected_noise=v[:,ids]@np.square(b).T
            gain=signal/(signal+projected_noise+1e-30)
            total[:,ids]+=((q[:,ids]@b.T)*gain)@b
            weight[ids]+=1
        if np.any(weight==0):raise ValueError('Local blocks omit independent coordinates')
        outputs[f'wdg_local{rank}']=inverse(total/weight)
    return outputs


def synthesize(white_frame,gains,masks,crop_starts,nlong=16384):
    white_frame=np.asarray(white_frame); scalar=white_frame.ndim==1
    if scalar:white_frame=white_frame[None,:]
    gains=np.asarray(gains);masks=np.asarray(masks,dtype=bool)
    if gains.ndim==1:gains=np.broadcast_to(gains,(len(white_frame),len(gains)))
    if masks.ndim==1:masks=np.broadcast_to(masks,(len(white_frame),len(masks)))
    padded=np.zeros((len(white_frame),nlong))
    starts=np.broadcast_to(np.asarray(crop_starts,dtype=int),(len(white_frame),))
    for row,(x,start) in enumerate(zip(white_frame,starts)):padded[row,start:start+N]=x
    spectrum=np.fft.rfft(padded,axis=1)
    supported=np.where(masks,spectrum,0.)
    reprojected=np.fft.irfft(supported,n=nlong,axis=1)
    physical=np.fft.irfft(np.divide(supported,gains,out=np.zeros_like(supported),
        where=masks & (gains>0)),n=nlong,axis=1)
    frames=np.array([x[start:start+N] for x,start in zip(physical,starts)])
    white_loss=np.sum((padded-reprojected)**2,axis=1)/np.maximum(np.sum(padded**2,axis=1),1e-300)
    full_energy=np.sum(physical**2,axis=1)
    tail=1-np.sum(frames**2,axis=1)/np.maximum(full_energy,1e-300)
    if scalar:return frames[0],physical[0],white_loss[0],tail[0]
    return frames,physical,white_loss,tail


def save_model(path,model):
    arrays={k:v for k,v in model.items() if isinstance(v,np.ndarray)}
    for i,block in enumerate(model['local']):
        arrays.update({f'block{i}_{k}':v for k,v in block.items()})
    arrays['local_count']=np.asarray(len(model['local']))
    arrays['training_count']=np.asarray(model['training_count'])
    np.savez_compressed(path,**arrays)


def load_model(path):
    with np.load(path,allow_pickle=False) as f:
        model={k:f[k].copy() for k in ['time_basis','gaussian_basis','time_singular','gaussian_singular','global_signal_variance']}
        model['training_count']=int(f['training_count'])
        model['local']=[{k:f[f'block{i}_{k}'].copy() for k in ['indices','basis','signal_variance']}
                        for i in range(int(f['local_count']))]
    return model


def run(data_path,outdir=OUT):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    with np.load(data_path,allow_pickle=False) as f:data={k:f[k].copy() for k in f.files}
    x=data['primary_white_frame'];v,quiet=quiet_variance(data['primary_white_long'],data['peak_index'])
    train=np.flatnonzero(data['roles']=='train');val=np.flatnonzero(data['roles']=='validation')
    began=time.perf_counter();model=fit_denoisers(x[train],v[train]);fit_seconds=time.perf_counter()-began
    save_model(outdir/'denoiser.npz',model)
    began=time.perf_counter();outputs=apply_denoisers(model,x,v);apply_seconds=time.perf_counter()-began
    arrays=dict(event_ids=data['event_ids'],roles=data['roles'],noise_variance=v,
                white_input=x,quiet_coefficients=quiet,crop_start=data['crop_start'])
    checks={};timings={}
    for method,white in outputs.items():
        began=time.perf_counter()
        physical,full,support_loss,tail=synthesize(white,data['primary_gain_long'],
            data['primary_mask_long'],data['crop_start'])
        timings[method]=time.perf_counter()-began
        arrays['white_'+method]=white;arrays['physical_'+method]=physical
        arrays['support_loss_'+method]=support_loss;arrays['tail_'+method]=tail
        if method in ('time_pca8','wdg_local8'):arrays['full_physical_'+method]=full
        checks[method]=dict(median_support_loss=float(np.median(support_loss)),
            median_synthesis_tail_energy=float(np.median(tail)),
            noise_input_retained_energy=float(np.sum(white**2)/np.sum(x**2)))
    roundtrip=inverse(forward(x[:3]))
    parity={str(r):float(np.max(np.abs(outputs[f'time_pca{r}']-outputs[f'wdg_global_pca{r}']))/
        max(np.max(abs(x)),1e-30)) for r in RANKS}
    if max(parity.values())>1e-8:raise ValueError('Global PCA coordinate parity failed')
    np.savez_compressed(outdir/'bank_arrays.npz',**arrays)
    meta=dict(data_path=str(Path(data_path).resolve()),data_sha256=sha(data_path),
        core_sources={str(p.name):sha(p) for p in (HERE/'denoising.py',HERE/'PROTOCOL.md')},
        n_train=len(train),n_validation=len(val),training_event_ids=data['event_ids'][train].tolist(),
        fit_seconds=fit_seconds,apply_all_methods_seconds=apply_seconds,synthesis_seconds=timings,
        total_seconds=time.perf_counter()-start,roundtrip_relative_max=float(np.max(abs(roundtrip-x[:3]))/
        max(np.max(abs(x[:3])),1e-30)),pca_parity_relative_max=parity,methods=checks,
        denoiser_sha256=sha(outdir/'denoiser.npz'),bank_arrays_sha256=sha(outdir/'bank_arrays.npz'),
        noise_variance='four event-local quiet .5s crops; smoothed diagonal power for denoising only',
        scope='Development extraction estimates; real clean glitches are unavailable; no pixel-independence likelihood claim')
    save_json(outdir/'denoising.json',meta)
    print('DENOISING',len(train),len(val),'parity',max(parity.values()),'seconds',meta['total_seconds'],flush=True)
    return meta


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=OUT/'prepared.npz')
    parser.add_argument('--outdir',type=Path,default=OUT);args=parser.parse_args()
    run(args.data,args.outdir)
