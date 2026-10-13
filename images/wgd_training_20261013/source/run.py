"""Train matched clean time/Meyer/Gaussian VAEs before development assessment."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from geometry import TrainingGeometry, DOMAINS, N, FS, array_sha
import models

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'out_wgd_training_20261013'
FROZEN=REPO/'out_faithful_pca_vae'
UPDATES,CHUNK,BATCH=8000,100,128
DIMENSIONS,BETAS,SEEDS=(4,8),(0,1),(0,1,2)
VARIANTS=(('time_dense','time','dense'),('meyer_dense','meyer','dense'),
          ('gaussian_dense','gaussian','dense'),('gaussian_local','gaussian','gaussian_local'),
          ('compact_time','compact','dense'))
jax.config.update('jax_enable_x64',True)
optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(optax.cosine_decay_schedule(1e-3,UPDATES,alpha=.1)))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
def eos(name):return re.sub(r'^A[^_]+_','',str(name)).split('_ecapture_')[0]
def sources():
    return {str(p.resolve()):sha(p) for p in (HERE/'PROTOCOL.md',HERE/'models.py',HERE/'geometry.py',HERE/'run.py')}
def load_source(role):
    if role not in ('train','checkpoint_validation','evidence_validation'):raise ValueError('Reserved role forbidden')
    path=FROZEN/f'waveforms_{role}.npz';manifest=json.loads((FROZEN/'manifest.json').read_text())
    if sha(path)!=manifest['artifacts'][path.name]:raise ValueError('Targeted waveform hash differs')
    with np.load(path,allow_pickle=False) as a:return np.asarray(a['x'],dtype=float),np.asarray(a['time'],dtype=float),a['names'].copy()

def roster():
    for variant,domain,architecture in VARIANTS:
        for d in DIMENSIONS:
            for s in SEEDS:
                for b in BETAS:
                    yield dict(method=f'{variant}_beta{b}_d{d}_s{s}',variant=variant,domain=domain,architecture=architecture,dimension=d,seed=s,beta=b,updates=UPDATES)

def prepare():
    OUT.mkdir(exist_ok=True);dest=OUT/'prepare.json'
    if dest.exists():
        meta=json.loads(dest.read_text())
        if meta['core_sources']!=sources():raise ValueError('Core changed; preserve attempt and use fresh directory')
        for name,key in [('geometry.npz','geometry_sha256'),('features.npz','features_sha256')]:
            if sha(OUT/name)!=meta[key]:raise ValueError('Prepared arrays changed')
        return meta
    start=time.perf_counter();train,grid,names=load_source('train');val,vgrid,vnames=load_source('checkpoint_validation')
    if not np.array_equal(grid,vgrid) or set(names)&set(vnames) or {eos(n) for n in names}&{eos(n) for n in vnames}:raise ValueError('Frozen split mismatch')
    old=json.loads((REPO/'out_wgd_inference_20261012/input_inventory.json').read_text());episode=old['episodes'][0]
    if sha(episode['path'])!=episode['sha256']:raise ValueError('Reference archive changed')
    freq=np.fft.rfftfreq(N,1/FS)
    with np.load(episode['path'],allow_pickle=False) as a:
        psds={det:np.interp(freq,np.fft.rfftfreq(16384,1/FS),a['noise_'+det+'_psd']) for det in ('H1','L1')}
    g=TrainingGeometry.build(grid,psds['H1']);g.save(OUT/'geometry.npz')
    a=g.native_to_source(train);av=g.native_to_source(val);mean=a.mean(0)
    scale=float(np.sqrt(np.mean(np.sum((a-mean)**2,axis=1))/N))
    arrays=dict(train_source=a,checkpoint_validation_source=av,mean_source=mean,scale=np.asarray(scale),secondary_psd=psds['L1'],
        names_train=names,names_checkpoint_validation=vnames,source_time=grid,
        train_measure=((a-mean)/scale@g.factor_hybrid).astype(np.float32),
        checkpoint_validation_measure=((av-mean)/scale@g.factor_hybrid).astype(np.float32))
    for domain in DOMAINS:
        arrays['train_'+domain]=((g.from_source(a-mean,domain))/scale).astype(np.float32)
        arrays['checkpoint_validation_'+domain]=((g.from_source(av-mean,domain))/scale).astype(np.float32)
    np.savez_compressed(OUT/'features.npz',**arrays)
    # PCA fits use training values only, and freeze with VAE fits before heldout.
    pca=[]
    for metric in ('hybrid','physical','band'):
        for rank,entry in g.fit_pca(a,metric=metric).items():
            path=OUT/'pca'/f'pca_{metric}{rank}.npz';path.parent.mkdir(exist_ok=True)
            np.savez(path,**{k:v for k,v in entry.items() if isinstance(v,np.ndarray)})
            pca.append(dict(method=path.stem,metric=metric,rank=rank,artifact_sha256=sha(path),path=str(path),training_only=True))
    package=Path(__import__('wdm_transform').__file__).resolve().parent
    pkg_hashes={str(p):sha(p) for p in sorted(package.rglob('*.py'))}
    meta=dict(status='Training/selection inputs frozen; development heldout values unopened',core_sources=sources(),
        features_sha256=sha(OUT/'features.npz'),geometry_sha256=sha(OUT/'geometry.npz'),
        targeted_sources={role:sha(FROZEN/f'waveforms_{role}.npz') for role in ('train','checkpoint_validation')},
        source_manifest_sha256=sha(FROZEN/'manifest.json'),reference_archive=episode,reference_archive_sha256=episode['sha256'],
        wdm_sources=pkg_hashes,geometry=g.metadata,feature_scale=scale,n_train=len(a),n_checkpoint_validation=len(av),
        eos_train=sorted({eos(n) for n in names}),eos_checkpoint_validation=sorted({eos(n) for n in vnames}),pca=pca,
        fits=list(roster()),versions={p:importlib.metadata.version(p) for p in ('jax','jaxlib','optax','numpy','scipy','wdm-transform')},
        backend=jax.default_backend(),prepare_seconds=time.perf_counter()-start,
        scope='Hybrid compression and exact synthetic scoring only; no detector ELBO, calibrated real-noise likelihood, latent-prior or sensitivity claim')
    write(dest,meta);write(OUT/'geometry_metadata.json',g.metadata)
    print('PREPARED',len(a),len(av),'scale',scale,'seconds',round(meta['prepare_seconds'],2),flush=True)
    return meta

def predicted_measure(params,z,operator):return models.decode_operator(params,z,operator)

@jax.jit
def train_chunk(params,state,key,x,target,operator,beta):
    def step(carry,_):
        p,st,rng=carry;rng,ik,sk=jax.random.split(rng,3)
        indices=jax.random.randint(ik,(BATCH,),0,len(x));batch=x[indices];truth=target[indices]
        def objective(q):
            mu,lv=models.encode(q,batch)
            z=mu+jnp.exp(.5*lv)*jax.random.normal(sk,mu.shape,dtype=jnp.float32)
            pred=predicted_measure(q,z,operator)
            rec=jnp.mean(.5*jnp.sum((pred-truth)**2,axis=1))
            kl=jnp.mean(.5*jnp.sum(mu**2+jnp.exp(lv)-1-lv,axis=1))
            return rec+beta*kl,(rec,kl,jnp.mean(mu**2),jnp.mean(lv))
        (loss,diag),grad=jax.value_and_grad(objective,has_aux=True)(p)
        updates,st=optimizer.update(grad,st,p);p=optax.apply_updates(p,updates)
        return (p,st,rng),jnp.asarray((loss,*diag))
    (p,st,rng),history=jax.lax.scan(step,(params,state,key),None,length=CHUNK)
    return p,st,rng,jnp.mean(history,axis=0)

@jax.jit
def val_score(params,x,target,operator):
    mu,_=models.encode(params,x);prediction=predicted_measure(params,mu,operator)
    return jnp.mean(jnp.sum((prediction-target)**2,axis=1))

def train(meta,worker=0,workers=1):
    start=time.perf_counter();g=TrainingGeometry.load(OUT/'geometry.npz')
    with np.load(OUT/'features.npz',allow_pickle=False) as f:
        inputs={d:jnp.asarray(f['train_'+d]) for d in DOMAINS};val={d:jnp.asarray(f['checkpoint_validation_'+d]) for d in DOMAINS}
        target=jnp.asarray(f['train_measure']);vtarget=jnp.asarray(f['checkpoint_validation_measure'])
    operators={d:jnp.asarray(g.loss_operator(d),dtype=jnp.float32) for d in DOMAINS}
    for idx,entry in enumerate(meta['fits']):
        if idx%workers!=worker:continue
        folder=OUT/'models'/entry['method'];folder.mkdir(parents=True,exist_ok=True);fitpath=folder/'fit.json'
        if fitpath.exists():
            old=json.loads(fitpath.read_text())
            if old['prepare_sha256']!=sha(OUT/'prepare.json') or old['params_sha256']!=sha(folder/'params.npz'):raise ValueError('Completed fit changed')
            print('REUSE',entry['method'],flush=True);continue
        began=time.perf_counter();d=entry['domain'];p=models.init(entry['seed'],entry['dimension'],entry['architecture'],inputs[d].shape[1])
        initial_hash=models.tree_hash(p);state=optimizer.init(p)
        stream=2026101310+entry['seed'];rng=jax.random.PRNGKey(stream);best=p;bestscore=np.inf;beststep=0;history=[]
        print('START',entry['method'],flush=True)
        for step in range(CHUNK,UPDATES+1,CHUNK):
            p,state,rng,diag=train_chunk(p,state,rng,inputs[d],target,operators[d],jnp.asarray(entry['beta'],dtype=jnp.float32))
            diag=np.asarray(diag);score=float(val_score(p,val[d],vtarget,operators[d]))
            if not np.all(np.isfinite(diag)) or not np.isfinite(score):
                write(folder/'failure.json',dict(**entry,update=step,reason='Nonfinite fit',diagnostics=diag.tolist()));raise FloatingPointError(entry['method'])
            if score<bestscore:best,bestscore,beststep=p,score,step
            history.append(dict(update=step,loss=float(diag[0]),reconstruction_half_sse=float(diag[1]),kl_total=float(diag[2]),
                mu_squared_mean=float(diag[3]),logvar_mean=float(diag[4]),checkpoint_validation_sse=score,best_validation_sse=bestscore,best_update=beststep))
            if step%1000==0:print('PROGRESS',entry['method'],step,'validation',round(score,6),'best',round(bestscore,6),'seconds',round(time.perf_counter()-began,2),flush=True)
        np.savez(folder/'params.npz',**models.flat_params(best));np.savez(folder/'last_params.npz',**models.flat_params(p))
        with (folder/'history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        replay=float(val_score(models.read_params(folder/'params.npz'),val[d],vtarget,operators[d]))
        if abs(replay-bestscore)>1e-4+1e-6*abs(bestscore):raise ValueError('Checkpoint replay mismatch')
        mu,lv=models.encode(best,val[d]);params_report=models.parameter_report(best)
        write(fitpath,dict(**entry,status='trained',selected_update=beststep,checkpoint_validation_sse=bestscore,checkpoint_replay_sse=replay,
            initial_tree_sha256=initial_hash,random_stream_seed=stream,prepare_sha256=sha(OUT/'prepare.json'),params_sha256=sha(folder/'params.npz'),
            history_sha256=sha(folder/'history.csv'),last_params_sha256=sha(folder/'last_params.npz'),parameter_report=params_report,
            latent_diagnostics=dict(mean_kl_total=float(jnp.mean(.5*jnp.sum(mu**2+jnp.exp(lv)-1-lv,axis=1))),mean_mu_squared=float(jnp.mean(mu**2)),mean_variance=float(jnp.mean(jnp.exp(lv)))),
            training_seconds=time.perf_counter()-began))
        print('DONE',entry['method'],'best',beststep,'seconds',round(time.perf_counter()-began,2),flush=True)
    write(OUT/f'worker{worker}.json',dict(worker=worker,workers=workers,seconds=time.perf_counter()-start,prepare_sha256=sha(OUT/'prepare.json')))

def freeze(meta):
    entries=[]
    if meta['core_sources']!=sources():raise ValueError('Source changed after training preparation')
    for entry in meta['fits']:
        path=OUT/'models'/entry['method']/'fit.json'
        if not path.exists():raise ValueError('Fit missing: '+entry['method'])
        fit=json.loads(path.read_text())
        if fit['prepare_sha256']!=sha(OUT/'prepare.json') or sha(path.parent/'params.npz')!=fit['params_sha256']:raise ValueError('Selected fit changed')
        entries.append(dict(method=entry['method'],fit_sha256=sha(path),params_sha256=fit['params_sha256']))
    for entry in meta['fits']:
        if entry['beta']!=0:continue
        a=json.loads((OUT/'models'/entry['method']/'fit.json').read_text())
        b=json.loads((OUT/'models'/entry['method'].replace('beta0','beta1')/'fit.json').read_text())
        if a['initial_tree_sha256']!=b['initial_tree_sha256'] or a['random_stream_seed']!=b['random_stream_seed']:raise ValueError('Beta pair streams differ')
    write(OUT/'models_frozen.json',dict(status='All60 selected fits and12 training-only PCA controls frozen before development heldout read',
        fits=entries,prepare_sha256=sha(OUT/'prepare.json'),core_sources=sources(),pca=meta['pca'],no_final_waveform_or_strain_read=True))
    print('FROZEN',len(entries),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','train','freeze']);parser.add_argument('--worker',type=int,default=0);parser.add_argument('--workers',type=int,default=1);args=parser.parse_args()
    meta=prepare()
    if args.action=='train':train(meta,args.worker,args.workers)
    elif args.action=='freeze':freeze(meta)
if __name__=='__main__':main()
