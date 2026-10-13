"""Training-only physical WDM sparsity; fixed-reference PSD fidelity preflight."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import time

import jax
import numpy as np
from scipy.signal.windows import tukey
from wdm_transform import TimeSeries, WDM

from parity_probe import pack

jax.config.update('jax_enable_x64', True)
REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = REPO / 'out_wdm_bank_20261010'
FROZEN = REPO / 'out_faithful_pca_vae'
OLD = REPO / 'out_compressed_bank_20261010'
N, FS = 2048, 4096
COUNTS = (8,16,24,32,48,64,96,128,192,256,384,512,1024,2048)
TRAIN_SHIFTS = (-.04,-.02,0.,.02,.04)
HELD_SHIFTS = (-.04,-.013173,0.,.003173,.04)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shapes(x):
    x = np.asarray(x,dtype=float)
    scale = np.sqrt(np.mean((x*tukey(x.shape[-1],.2))**2,axis=1,keepdims=True))
    if np.any(scale <= 0): raise ValueError('Degenerate source waveform')
    return x/scale


def embed(x, source_time, shift=0.):
    start = N//2 + int(np.floor(source_time[0]*FS))
    residual = source_time[0] - (start-N//2)/FS
    result = np.zeros((len(x),N))
    result[:,start:start+x.shape[1]] = x*tukey(x.shape[1],.2)
    return delay(result,residual+shift)


def delay(x, shift):
    return np.fft.irfft(np.fft.rfft(x,axis=1)*np.exp(-2j*np.pi*np.fft.rfftfreq(N,1/FS)*shift),n=N,axis=1)


def forward(x, nt):
    return pack(np.asarray(TimeSeries(x,dt=1/FS,backend='jax').to_wdm(nt=nt).coeffs))/np.sqrt(N)


def inverse(q, nt):
    nf=N//nt
    m=nt*(nf-1)
    raw=np.zeros((len(q),nt,nf+1))
    raw[:,:,1:-1]=q[:,:m].reshape(len(q),nt,nf-1)
    raw[:,:,0]=np.tile(q[:,m:m+nt//2]/np.sqrt(2),(1,2))
    raw[:,:,-1]=np.tile(q[:,m+nt//2:]/np.sqrt(2),(1,2))
    return np.asarray(WDM(raw*np.sqrt(N),dt=1/FS,backend='jax').to_time_series().data)


def quantile(x):
    return dict(median=float(np.median(x)),p90=float(np.quantile(x,.9)),maximum=float(np.max(x)))


def main():
    wall=time.monotonic()
    OUT.mkdir(exist_ok=True)
    plan=json.loads((OLD/'plan.json').read_text())
    train_path=FROZEN/'waveforms_train.npz'
    held_path=FROZEN/'waveforms_evidence_validation.npz'
    for path,key in ((train_path,'train_sha256'),(held_path,'heldout_sha256')):
        if sha(path)!=plan[key]: raise ValueError('Frozen source hash mismatch')
    with np.load(train_path) as f:
        train=shapes(f['x']); source_time=np.asarray(f['time']); names_train=f['names'].copy()
    with np.load(held_path) as f:
        held=shapes(f['x']); names_held=f['names'].copy()
        if not np.array_equal(source_time,f['time']): raise ValueError('Source grid mismatch')
    if set(names_train)&set(names_held): raise ValueError('Source overlap')
    eos=lambda name:re.sub(r'^A[^_]+_', '',str(name)).split('_ecapture_')[0]
    eos_train={eos(name) for name in names_train};eos_held={eos(name) for name in names_held}
    if eos_train&eos_held: raise ValueError('EOS group overlap')
    ep=plan['assignments'][0]['episode']
    if plan['assignments'][0]['cohort']!='calibration': raise ValueError('Reference must be calibration')
    archive=REPO.parent/ep['path']
    if sha(archive)!=ep['sha256']: raise ValueError('Reference archive hash mismatch')
    freq=np.fft.rfftfreq(N,1/FS)
    band=(freq>=300)&(freq<=800)
    with np.load(archive) as f:
        psd=np.interp(freq,np.fft.rfftfreq(16384,1/FS),f['noise_H1_psd'])
    if np.any(~np.isfinite(psd[band])) or np.any(psd[band]<=0): raise ValueError('Bad reference PSD')
    gain=np.zeros(len(freq)); gain[band]=np.sqrt(np.median(psd[band])/psd[band])
    weighted=lambda x:np.fft.irfft(np.fft.rfft(x,axis=1)*gain,n=N,axis=1)
    target=embed(held,source_time); train_time=embed(train,source_time)
    truth=weighted(target); truth_norm=np.sum(truth**2,axis=1)
    physical_norm=np.sum(target**2,axis=1)
    rows=[]; guards=[]; validations=[]; deployments=[]
    deployment=OUT/'deployment';deployment.mkdir(exist_ok=True)

    def save_bank(name,arrays):
        path=deployment/(name+'.npz');np.savez(path,**arrays)
        deployments.append(dict(name=name,payload_bytes=int(sum(a.nbytes for a in arrays.values())),artifact_bytes=path.stat().st_size,sha256=sha(path)))

    def record(method,tiling,pred,payload,count=0):
        wp=weighted(pred)
        cross=np.sum(truth*wp,axis=1)
        pnorm=np.sum(wp**2,axis=1)
        degenerate=pnorm/truth_norm<=1e-24
        mismatch=1-np.abs(cross)/np.sqrt(truth_norm*np.maximum(pnorm,1e-300))
        mismatch[degenerate]=1.
        residual=np.sum((truth-wp)**2,axis=1)/truth_norm
        fullres=np.sum((target-pred)**2,axis=1)/physical_norm
        outside=np.fft.rfft(pred,axis=1); outside[:,band]=0
        outside_power=np.sum(np.fft.irfft(outside,n=N,axis=1)**2,axis=1)/np.maximum(np.sum(pred**2,axis=1),1e-300)
        outside_error=np.fft.rfft(pred-target,axis=1);outside_error[:,band]=0
        outside_residual=np.sum(np.fft.irfft(outside_error,n=N,axis=1)**2,axis=1)/physical_norm
        for i in range(len(held)):
            rows.append(dict(method=method,tiling=tiling,count=count,payload_bytes=int(payload),waveform=i,
                             mismatch=float(mismatch[i]),psd_residual_fraction=float(residual[i]),
                             full_residual_fraction=float(fullres[i]),out_of_band_fraction=float(outside_power[i]),
                             out_of_band_residual_fraction=float(outside_residual[i]),band_degenerate=bool(degenerate[i])))

    record('original','source',target,4*train.size,len(source_time))

    # Exact weighted PCA, recovered as a 407-sample source basis for fair storage.
    mean=train.mean(axis=0)
    wt=weighted(train_time); wc=wt-wt.mean(axis=0)
    u,s,vt=np.linalg.svd(wc,full_matrices=False)
    origin=embed(mean[None,:],source_time)
    for rank in (4,8,16,32):
        source_basis=(train-mean).T@u[:,:rank]/s[:rank]
        coeff=(weighted(target)-weighted(origin))@vt[:rank].T
        rawpred=mean+coeff@source_basis.T
        pred=embed(rawpred,source_time)
        expected=weighted(origin)+coeff@vt[:rank]
        error=float(np.max(abs(weighted(pred)-expected)))
        if error>1e-8: raise ValueError('Weighted PCA source-basis replay failed')
        validations.append(dict(check='weighted_pca_source_replay',rank=rank,max_error=error))
        stored_mean=mean.astype(np.float32);stored_basis=source_basis.astype(np.float32)
        stored_coeff=(wc@vt[:rank].T).astype(np.float32)
        save_bank(f'weighted_pca{rank}',dict(mean=stored_mean,basis=stored_basis,coefficients=stored_coeff))
        rawpred=stored_mean.astype(float)+coeff.astype(np.float32).astype(float)@stored_basis.astype(float).T
        pred=embed(rawpred,source_time)
        payload=4*(len(mean)+source_basis.size+len(train)*rank)
        record(f'weighted_pca{rank}','source',pred,payload,rank)
    # Existing models are not retrained on WDM coefficients.
    models={a['method']:a for a in json.loads((OLD/'models.json').read_text())}
    with np.load(OLD/'heldout_reconstructions.npz') as f:
        for method in models:
            if method.startswith('vae'):
                record('existing_'+method,'source',embed(f[method],source_time),models[method]['payload_bytes'],models[method]['rank'])

    masks={}
    for nt in (64,32):
        nf=N//nt; tiling=f'nt{nt}_nf{nf}'
        print('transform',tiling,flush=True)
        qtrain=forward(train_time,nt); qheld=forward(target,nt)
        error=float(np.max(abs(inverse(qheld,nt)-target)))
        norm_error=float(np.max(abs(np.sum(qheld*qheld,axis=1)/physical_norm-1)))
        if error>1e-9 or norm_error>1e-9: raise ValueError('Waveform transform parity failed')
        validations.append(dict(check='source_roundtrip',tiling=tiling,max_error=error,norm_relative_error=norm_error))
        importance=np.zeros(N)
        for shift in TRAIN_SHIFTS:
            q=forward(delay(train_time,shift),nt)
            importance+=np.mean(q*q/np.sum(q*q,axis=1,keepdims=True),axis=0)/len(TRAIN_SHIFTS)
        order=np.argsort(-importance,kind='stable')
        masks[tiling]=order.astype(np.uint16)
        individual_order=np.argsort(-abs(qheld),axis=1,kind='stable')
        shifted=[forward(delay(target,shift),nt) for shift in HELD_SHIFTS]
        for k in COUNTS:
            for common in (True,False):
                sparse=np.zeros_like(qheld)
                if common:
                    idx=order[:k]; sparse[:,idx]=qheld[:,idx]
                    payload=4*len(train)*k+2*k
                    method=f'shared_mask_k{k}'
                else:
                    idx=individual_order[:,:k]; np.put_along_axis(sparse,idx,np.take_along_axis(qheld,idx,axis=1),axis=1)
                    payload=6*len(train)*k
                    method=f'per_template_topk_k{k}'
                sparse=sparse.astype(np.float32).astype(float)
                if k in (32,64,128):
                    if common:
                        arrays=dict(coefficients=qtrain[:,order[:k]].astype(np.float32),indices=order[:k].astype(np.uint16))
                    else:
                        bank_idx=np.argsort(-abs(qtrain),axis=1,kind='stable')[:,:k]
                        arrays=dict(coefficients=np.take_along_axis(qtrain,bank_idx,axis=1).astype(np.float32),indices=bank_idx.astype(np.uint16))
                    save_bank(f'{tiling}_{method}',arrays)
                    if deployments[-1]['payload_bytes']!=payload:raise ValueError('Stored payload count mismatch')
                record(method,tiling,inverse(sparse,nt),payload,k)
            for shift,q in zip(HELD_SHIFTS,shifted):
                sparse=np.zeros_like(q); sparse[:,order[:k]]=q[:,order[:k]]
                sparse=sparse.astype(np.float32).astype(float)
                t=delay(target,shift); p=inverse(sparse,nt)
                wtrue=weighted(t); wpred=weighted(p)
                guards.append(dict(tiling=tiling,count=k,shift_seconds=shift,
                                   psd_residual_fraction=quantile(np.sum((wtrue-wpred)**2,axis=1)/np.sum(wtrue**2,axis=1)),
                                   full_residual_fraction=quantile(np.sum((t-p)**2,axis=1)/physical_norm)))
        record('dense_wdm',tiling,inverse(qheld.astype(np.float32).astype(float),nt),4*len(train)*N,N)
    with (OUT/'fidelity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez(OUT/'training_masks.npz',**masks)
    meta=dict(status='Representation preflight only; no real-noise scores or WDM VAE retraining',
              n_train=len(train),n_heldout=len(held),n_padded=N,fs=FS,source_samples=len(source_time),band_hz=[300,800],
              original_payload_bytes=int(4*train.size),reference_episode=ep['event']['id'],reference_detector='H1',
              reference_psd='Archived calibration noise_H1_psd; no strain read',counts=list(COUNTS),
              training_shifts=list(TRAIN_SHIFTS),heldout_shifts=list(HELD_SHIFTS),guards=guards,validations=validations,
              eos_train=sorted(eos_train),eos_heldout=sorted(eos_held),deployments=deployments,
              source_only_preflight=True,models_retrained=False,noise_adequacy_validated=False,search_speed_measured=False,
              payload_note='Float32 deployment coefficients and PCA mean/bases rounded before fidelity scoring; uint16 sparse locations; shared configuration and likelihood PSD excluded equally',
              band_degenerate_convention='Prediction band norm / truth band norm <= 1e-24: mismatch set to 1; do not normalize FFT roundoff. Clarified after independent replay; masks and K rules unchanged.',
              source_hashes={str(p):sha(p) for p in (train_path,held_path,archive,OLD/'plan.json',OLD/'heldout_reconstructions.npz',OLD/'models.json',HERE/'PROTOCOL.md',Path(__file__),HERE/'parity_probe.py')},
              versions={p:importlib.metadata.version(p) for p in ('wdm-transform','jax','numpy','scipy')},
              fidelity_csv_sha256=sha(OUT/'fidelity.csv'),training_masks_sha256=sha(OUT/'training_masks.npz'),
              wall_seconds=time.monotonic()-wall)
    (OUT/'sparsity_probe.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:meta[k] for k in ('n_train','n_heldout','wall_seconds','status')}),flush=True)


if __name__=='__main__': main()
