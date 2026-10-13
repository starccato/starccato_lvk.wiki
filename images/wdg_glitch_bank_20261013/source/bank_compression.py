"""Matched compression of declared noisy/reference-denoised glitch targets.

Callers own acquisition, denoising, role assignment and target construction.
This module never opens detector strain or a waveform pool. Prepare accepts
arrays; train reads only its frozen training/checkpoint arrays. Assessment
requires every predeclared selected fit to freeze before new targets arrive.
"""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from wdm_transform import TimeSeries,WDM

MODEL_PATH=Path(__file__).resolve().parents[1]/'wgd_training_20261013/models.py'
_spec=importlib.util.spec_from_file_location('glitch_compression_shared_models',MODEL_PATH)
models=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models)
DOMAINS=('time','meyer','gaussian')
jax.config.update('jax_enable_x64',True)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
def read(path):return json.loads(Path(path).read_text())
def digest(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes());return h.hexdigest()
def require(condition,message):
    if not condition:raise ValueError(message)
def sources():
    package=Path(__import__('wdm_transform').__file__).resolve().parent
    return dict(compression=sha(__file__),shared_models=sha(MODEL_PATH),wdm={str(p):sha(p) for p in sorted(package.rglob('*.py'))})


def _forward(frames,domain,options):
    if domain=='time':return np.asarray(frames,dtype=float)
    kw=dict(window=domain)
    if domain=='gaussian':kw.update(nu=options['nu'],support=options['support'])
    coeff=np.asarray(TimeSeries(frames,dt=1/options['fs'],backend='jax').to_wdm(nt=options['nt'],**kw).coeffs)
    nt,nc=coeff.shape[-2:]
    return np.concatenate([coeff[:,:,1:-1].reshape(len(coeff),-1),np.sqrt(2)*coeff[:,:nt//2,0],np.sqrt(2)*coeff[:,:nt//2,-1]],axis=1)/np.sqrt(frames.shape[1])


def _inverse(features,domain,options):
    if domain=='time':return np.asarray(features,dtype=float)
    q=np.atleast_2d(features);nt=options['nt'];nf=q.shape[1]//nt;m=nt*(nf-1)
    raw=np.empty((len(q),nt,nf+1));raw[:,:,1:-1]=q[:,:m].reshape(len(q),nt,nf-1)
    raw[:,:,0]=np.tile(q[:,m:m+nt//2]/np.sqrt(2),(1,2));raw[:,:,-1]=np.tile(q[:,m+nt//2:]/np.sqrt(2),(1,2))
    kw=dict(window=domain)
    if domain=='gaussian':kw.update(nu=options['nu'],support=options['support'])
    return np.asarray(WDM(raw*np.sqrt(q.shape[1]),dt=1/options['fs'],backend='jax',**kw).to_time_series().data)


def _prepare_full(out,train,val,*,train_ids,val_ids,train_groups,val_groups,metadata,seeds,updates,batch_size,options,sign_augment):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);require(not(out/'compression_prepare.json').exists(),'Preserve existing compression preparation')
    train=np.asarray(train,dtype=float);val=np.asarray(val,dtype=float)
    require(train.ndim==2 and train.shape[1]==2048 and val.ndim==2 and val.shape[1]==2048 and len(train)>32 and len(val)>0,'Need declaredN2048 physical banks')
    require(np.isfinite(train).all() and np.isfinite(val).all(),'Nonfinite targetbank')
    require(metadata.get('target_definition') and metadata.get('parent_freeze_sha256'),'Declare banktarget and parentfreeze')
    ti=np.asarray(train_ids).astype(str);vi=np.asarray(val_ids).astype(str);tg=np.asarray(train_groups).astype(str);vg=np.asarray(val_groups).astype(str)
    require(len(ti)==len(train)==len(tg) and len(vi)==len(val)==len(vg) and len(set(ti))==len(train) and len(set(vi))==len(val),'Invalid bank index/group labels')
    require(not(set(ti)&set(vi)) and not(set(tg)&set(vg)),'Train/checkpoint source/group overlap')
    fit_train=np.r_[train,-train] if sign_augment else train;fit_val=np.r_[val,-val] if sign_augment else val
    mean=np.zeros(2048) if sign_augment else train.mean(0)
    scale=float(np.sqrt(np.mean((fit_train-mean)**2)));require(scale>0 and np.isfinite(scale),'Degenerate training scale')
    arrays=dict(train_source=fit_train,checkpoint_source=fit_val,train_source_original=train,checkpoint_source_original=val,
        mean_source=mean,scale=np.asarray(scale),train_ids=ti,checkpoint_ids=vi,train_groups=tg,checkpoint_groups=vg)
    probes=np.random.default_rng(2026101329).normal(size=(8,2048));geometry={}
    for domain in DOMAINS:
        p=_forward(probes,domain,options);back=_inverse(p,domain,options)
        inverse_error=float(np.max(abs(back-probes)));energy_error=float(np.max(abs(np.sum(p*p,axis=1)/np.sum(probes*probes,axis=1)-1)))
        require(inverse_error<1e-8 and energy_error<1e-8,'Full signed transform/isometry gate failed')
        for role,physical in (('train',fit_train),('checkpoint',fit_val)):
            arrays[role+'_'+domain]=(_forward(physical-mean,domain,options)/scale).astype(np.float32)
        geometry[domain]=dict(feature_dimension=2048,source_rank=2048,inverse_max_error=inverse_error,energy_relative_error=energy_error)
    np.savez_compressed(out/'compression_inputs.npz',**arrays)
    require(tuple(seeds)==(0,1) and updates==8000 and batch_size==128,'Frozen pilot requires2seeds/8000updates/batch128')
    u,s,vt=np.linalg.svd(fit_train-mean,full_matrices=False);pca=[]
    effective_rank=int(np.sum(s>np.finfo(float).eps*max(fit_train.shape)*s[0]))
    for rank in (4,8,16,32):
        used=min(rank,effective_rank);require(used>0,'Degenerate physical PCA bank')
        path=out/f'compression_pca{rank}.npz';basis=vt[:used].T
        np.savez(path,mean_source=mean,basis_source=basis,score_map=basis,training_scores=(fit_train-mean)@basis,singular_values=s[:used])
        pca.append(dict(method=f'pca{rank}',rank=rank,effective_rank=used,bank_training_rank=effective_rank,path=str(path.resolve()),sha256=sha(path),training_only=True))
    fits=[dict(method=f'{d}_beta{b}_d{k}_s{s}',domain=d,dimension=k,beta=b,seed=s) for d in DOMAINS for k in(4,8) for s in seeds for b in(0,1)]
    meta=dict(status='full physical compression choices/targets frozen before fits',sources=sources(),inputs_sha256=sha(out/'compression_inputs.npz'),metadata=metadata,
        identity_full_frame=True,transform_options=options,sign_augment=sign_augment,geometry=geometry,frame_dimension=2048,source_rank=2048,
        training_count=len(fit_train),checkpoint_count=len(fit_val),original_training_count=len(train),original_checkpoint_count=len(val),
        feature_scale=scale,updates=updates,batch_size=batch_size,seeds=list(seeds),fits=fits,pca=pca,
        objective='mean half summed signedfeatureSSE + beta totalKL; actual full transform isometry controls retain physical objective',
        target_scope='Declared banktarget reconstruction; no cleantruth recovery or prior/evidence/search validity')
    write(out/'compression_prepare.json',meta);return meta


def prepare_compression(out,train_frames,val_frames,*,images=None,frame_basis=None,loss_factor=None,
                        train_ids=None,val_ids=None,train_groups=None,val_groups=None,
                        metadata,mean_source=None,scale=None,seeds=(0,1),updates=8000,batch_size=128,
                        transform_options=None,sign_augment=True):
    """Freeze source/model choices without fitting or reading heldout arrays.

    frame_basis[N,D] is orthonormal; images[domain][F,D] maps source columns
    into actual signed feature coordinates. Targets must already lie in that
    common physical range. A dimensionless source loss_factor[D,K] defines
    ||delta_source@factor||²; identity defaults to complete physical energy.
    Caller-supplied mean/scale must equal training-only mean and centered RMS
    with denominator N, including when D differs from feature dimensions.
    ids/groups are required to enforce independent checkpoint membership.
    """
    if images is None:
        require(frame_basis is None and loss_factor is None and mean_source is None and scale is None,'Full isometric pilot defines identityloss/trainmean/scale')
        return _prepare_full(out,train_frames,val_frames,train_ids=train_ids,val_ids=val_ids,train_groups=train_groups,val_groups=val_groups,
            metadata=metadata,seeds=seeds,updates=updates,batch_size=batch_size,
            options=transform_options or dict(fs=4096,nt=64,nu=.5,support=16),sign_augment=sign_augment)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    require(not (out/'compression_prepare.json').exists(),'Prepared compression exists; preserve prior attempt')
    train=np.asarray(train_frames,dtype=float);val=np.asarray(val_frames,dtype=float)
    require(train.ndim==2 and val.ndim==2 and train.shape[1]==val.shape[1] and len(train)>32 and len(val)>0,
            'Need finite same-grid training/checkpoint frames and at least33 training targets')
    require(np.isfinite(train).all() and np.isfinite(val).all(),'Nonfinite bank targets')
    require(metadata.get('target_definition') and metadata.get('parent_freeze_sha256'),
            'Declare noisy/reference-denoised target definition and parent input freeze hash')
    ids={};groups={}
    for role,labels,group_labels,count in (('train',train_ids,train_groups,len(train)),('checkpoint',val_ids,val_groups,len(val))):
        require(labels is not None and group_labels is not None,'Provide explicit source and episode/group labels')
        ids[role]=np.asarray(labels).astype(str);groups[role]=np.asarray(group_labels).astype(str)
        require(len(ids[role])==count and len(groups[role])==count and len(set(ids[role]))==count,'Invalid role labels')
    require(not(set(ids['train'])&set(ids['checkpoint'])) and not(set(groups['train'])&set(groups['checkpoint'])),
            'Training/checkpoint source or episode groups overlap')
    n=train.shape[1];basis=np.eye(n) if frame_basis is None else np.asarray(frame_basis,dtype=float)
    require(basis.ndim==2 and basis.shape[0]==n and np.isfinite(basis).all(),'Invalid physical frame basis')
    d=basis.shape[1];require(d>=32 and np.max(abs(basis.T@basis-np.eye(d)))<1e-8,'Need orthonormal physical range of rank>=32')
    factor=np.eye(d) if loss_factor is None else np.asarray(loss_factor,dtype=float)
    require(factor.ndim==2 and factor.shape[0]==d and np.isfinite(factor).all() and np.trace(factor@factor.T)>0,'Invalid common loss factor')
    source={'train':train@basis,'checkpoint':val@basis}
    for role,physical in (('train',train),('checkpoint',val)):
        relative=np.sum((physical-source[role]@basis.T)**2)/max(np.sum(physical**2),1e-300)
        require(relative<1e-12,'Targets exceed the common physical range: '+role)
    center=source['train'].mean(0);s=float(np.sqrt(np.mean(np.sum((source['train']-center)**2,axis=1))/n))
    require(np.isfinite(s) and s>0,'Degenerate training targets')
    if mean_source is not None:require(np.linalg.norm(np.asarray(mean_source)-center)<=1e-10*max(np.linalg.norm(center),s),'Supplied mean is not training-only mean')
    if scale is not None:require(abs(float(scale)-s)<=1e-10*s,'Supplied scale changes common objective units')
    arrays=dict(frame_basis=basis,loss_factor=factor,mean_source=center,scale=np.asarray(s),
                train_source=source['train'],checkpoint_source=source['checkpoint'],train_ids=ids['train'],checkpoint_ids=ids['checkpoint'],
                train_groups=groups['train'],checkpoint_groups=groups['checkpoint'])
    geometry={}
    for domain in DOMAINS:
        image=np.asarray(images[domain],dtype=float)
        require(image.ndim==2 and image.shape[1]==d and np.isfinite(image).all(),'Invalid actual feature map: '+domain)
        reduction=np.linalg.solve(image.T@image,image.T).T
        require(np.max(abs(image.T@reduction-np.eye(d)))<1e-8,'Feature image rank/pseudoinverse failure')
        arrays['image_'+domain]=image;arrays['reduction_'+domain]=reduction
        for role in source:arrays[role+'_'+domain]=((source[role]-center)@image.T/s).astype(np.float32)
        geometry[domain]=dict(feature_dimension=image.shape[0],source_rank=d,
            image_sha256=digest(image),reduction_sha256=digest(reduction),optional_reduction_float32_bytes=image.shape[0]*d*4)
    for role in source:arrays[role+'_measure']=((source[role]-center)/s@factor).astype(np.float32)
    np.savez_compressed(out/'compression_inputs.npz',**arrays)
    require(updates>0 and updates%100==0 and batch_size>0 and tuple(seeds) in ((0,1),(0,1,2)),'Freeze100-step budget and2/3 paired seeds')
    fits=[dict(method=f'{domain}_beta{beta}_d{latent}_s{seed}',domain=domain,dimension=latent,beta=beta,seed=seed)
          for domain in DOMAINS for latent in (4,8) for seed in seeds for beta in (0,1)]
    # Exact rank optimum for the same physical objective; no validation rows used.
    centered=source['train']-center;u,singular,vt=np.linalg.svd(centered@factor,full_matrices=False)
    pca=[]
    for rank in (4,8,16,32):
        require(singular[rank-1]>np.finfo(float).eps*singular[0],'Requested PCA rank is numerically null')
        loading=centered.T@u[:,:rank]/singular[:rank];score_map=factor@vt[:rank].T
        path=out/f'compression_pca{rank}.npz'
        np.savez(path,mean_source=center,basis_source=loading,score_map=score_map,training_scores=centered@score_map,singular_values=singular[:rank])
        pca.append(dict(method=f'pca{rank}',rank=rank,path=str(path.resolve()),sha256=sha(path),training_only=True))
    record=dict(status='compression inputs/choices frozen before fitting',sources=sources(),inputs_sha256=sha(out/'compression_inputs.npz'),
        metadata=metadata,geometry=geometry,frame_dimension=n,source_rank=d,training_count=len(train),checkpoint_count=len(val),
        feature_scale=s,loss_factor_trace_per_source_coordinate=float(np.trace(factor@factor.T)/d),
        updates=updates,batch_size=batch_size,seeds=list(seeds),fits=fits,pca=pca,
        objective='mean half summed projected source quadratic in common standardized units + beta total KL',
        architecture='Dense encoderF->64tanh->32tanh->mu/logvar; decoderz->32tanh->64tanh->Flinear',
        target_scope='Reconstruction of declared bank target; no clean-truth denoising recovery, prior/evidence or search claim')
    write(out/'compression_prepare.json',record);return record


def _prepared(out):
    out=Path(out);meta=read(out/'compression_prepare.json')
    require(meta['sources']==sources() and meta['inputs_sha256']==sha(out/'compression_inputs.npz'),'Frozen compression code/input changed')
    with np.load(out/'compression_inputs.npz',allow_pickle=False) as a:arrays={k:np.asarray(a[k]) for k in a.files}
    return out,meta,arrays


def train_compression(out,*,worker=0,workers=1):
    """Fit only predeclared training/checkpoint rows; retain every seed/beta."""
    out,meta,a=_prepared(out);require(0<=worker<workers,'Invalid worker assignment')
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(optax.cosine_decay_schedule(1e-3,meta['updates'],alpha=.1)))
    identity=meta.get('identity_full_frame',False);batch=meta['batch_size']
    target=None if identity else jnp.asarray(a['train_measure']);vtarget=None if identity else jnp.asarray(a['checkpoint_measure'])
    @jax.jit
    def chunk(params,state,key,x,operator,beta):
        def step(carry,_):
            p,st,rng=carry;rng,ik,sk=jax.random.split(rng,3);indices=jax.random.randint(ik,(batch,),0,len(x));truth=x[indices] if identity else target[indices]
            def loss(q):
                mu,lv=models.encode(q,x[indices]);z=mu+jnp.exp(.5*lv)*jax.random.normal(sk,mu.shape,dtype=jnp.float32)
                prediction=models.decode(q,z) if identity else models.decode_operator(q,z,operator);rec=jnp.mean(.5*jnp.sum((prediction-truth)**2,axis=1))
                kl=jnp.mean(.5*jnp.sum(mu**2+jnp.exp(lv)-1-lv,axis=1));return rec+beta*kl,(rec,kl)
            (value,diag),grad=jax.value_and_grad(loss,has_aux=True)(p);change,st=optimizer.update(grad,st,p)
            return (optax.apply_updates(p,change),st,rng),jnp.asarray((value,*diag))
        carry,history=jax.lax.scan(step,(params,state,key),None,length=100);return (*carry,jnp.mean(history,axis=0))
    @jax.jit
    def validate(p,x,operator):
        mu,_=models.encode(p,x);prediction=models.decode(p,mu) if identity else models.decode_operator(p,mu,operator)
        return jnp.mean(jnp.sum((prediction-(x if identity else vtarget))**2,axis=1))
    for index,entry in enumerate(meta['fits']):
        if index%workers!=worker:continue
        stem=out/('compression_'+entry['method']);fit_path=Path(str(stem)+'_fit.json')
        if fit_path.exists():
            fit=read(fit_path);require(fit['updates']==meta['updates'] and fit['prepare_sha256']==sha(out/'compression_prepare.json') and sha(str(stem)+'_params.npz')==fit['params_sha256'],'Existing fit changed');continue
        started=time.perf_counter();domain=entry['domain'];x=jnp.asarray(a['train_'+domain]);val=jnp.asarray(a['checkpoint_'+domain])
        operator=jnp.zeros((1,1),dtype=jnp.float32) if identity else jnp.asarray(a['reduction_'+domain]@a['loss_factor'],dtype=jnp.float32)
        p=models.init(entry['seed'],entry['dimension'],'dense',x.shape[1]);initial=models.tree_hash(p);state=optimizer.init(p)
        stream=2026101310+entry['seed'];rng=jax.random.PRNGKey(stream);best=p;score=np.inf;selected=0;history=[]
        for step in range(100,meta['updates']+1,100):
            p,state,rng,diag=chunk(p,state,rng,x,operator,jnp.asarray(entry['beta'],dtype=jnp.float32));value=float(validate(p,val,operator))
            if not(np.isfinite(np.asarray(diag)).all() and np.isfinite(value)):
                write(str(stem)+'_failure.json',dict(**entry,update=step,reason='Nonfinite compression training/checkpoint objective'))
                raise FloatingPointError(entry['method'])
            if value<score:best,score,selected=p,value,step
            history.append(dict(update=step,loss=float(diag[0]),reconstruction_half_sse=float(diag[1]),kl_total=float(diag[2]),checkpoint_sse=value))
        params_path=Path(str(stem)+'_params.npz');np.savez(params_path,**models.flat_params(best))
        with Path(str(stem)+'_history.csv').open('w',newline='') as stream_file:
            writer=csv.DictWriter(stream_file,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
        replay=float(validate(models.read_params(params_path),val,operator));require(abs(replay-score)<1e-4+1e-6*abs(score),'Selected checkpoint replay differs')
        write(fit_path,dict(**entry,updates=meta['updates'],selected_update=selected,checkpoint_sse=score,replay_sse=replay,
            initial_sha256=initial,random_stream_seed=stream,prepare_sha256=sha(out/'compression_prepare.json'),params_sha256=sha(params_path),
            history_sha256=sha(str(stem)+'_history.csv'),training_seconds=time.perf_counter()-started,parameters=models.parameter_report(best)))
        print('COMPRESSION_FIT',entry['method'],selected,round(time.perf_counter()-started,2),flush=True)


def freeze_compression(out):
    out,meta,_=_prepared(out);fits=[];pairs={}
    for entry in meta['fits']:
        stem=out/('compression_'+entry['method']);path=Path(str(stem)+'_fit.json');fit=read(path)
        require(fit['updates']==meta['updates'] and fit['prepare_sha256']==sha(out/'compression_prepare.json') and fit['params_sha256']==sha(str(stem)+'_params.npz'),'Selected compression fit changed')
        require(fit['history_sha256']==sha(str(stem)+'_history.csv'),'Compression learning history changed')
        key=(entry['domain'],entry['dimension'],entry['seed']);pairs.setdefault(key,[]).append((fit['initial_sha256'],fit['random_stream_seed']))
        fits.append(dict(**entry,fit_sha256=sha(path),params_sha256=fit['params_sha256']))
    require(all(len(v)==2 and v[0]==v[1] for v in pairs.values()),'Beta pairs differ')
    for pca in meta['pca']:require(sha(pca['path'])==pca['sha256'],'PCA changed')
    frozen=dict(status='all compression fits/PCA frozen before new target assessment',prepare_sha256=sha(out/'compression_prepare.json'),fits=fits,pca=meta['pca'])
    write(out/'compression_frozen.json',frozen);return frozen


def assess_compression(out,*,additional_frames=None,additional_ids=None,additional_groups=None,role='development',draw_count=4096,
                       reference_operator=None,score_operator=None,score_observation=None):
    """Bank-target reconstruction/storage; fixed synthetic decoder scoring.

    Additional target arrays are supplied only after freeze; no file is opened
    on their behalf. Timings use common Normal draws, a fixed identity-noise
    observation in declared metric coordinates, and folded dense64-quadratic
    caches. They measure kernel cost/parity, not evidence/prior adequacy.
    """
    assessment_started=time.perf_counter();out,meta,a=_prepared(out);frozen=read(out/'compression_frozen.json')
    require(frozen['prepare_sha256']==sha(out/'compression_prepare.json') and len(frozen['fits'])==len(meta['fits']),'Freeze all compression fits before assessment')
    require({x['method'] for x in frozen['fits']}=={x['method'] for x in meta['fits']} and frozen['pca']==meta['pca'],'Incomplete or changed compression roster')
    require(draw_count>=256 and draw_count%256==0,'Scoring draw count must divide256')
    identity=meta.get('identity_full_frame',False)
    targets={name:a[name+'_source_original' if identity else name+'_source'] for name in ('train','checkpoint')}
    basis=None if identity else a['frame_basis'];factor=None if identity else a['loss_factor'];mean=a['mean_source'];scale=float(a['scale'])
    width=meta['frame_dimension'];source_width=meta['source_rank']
    metric=lambda x:x if identity else x@factor
    if additional_frames is not None:
        require(role not in ('final','evaluation','train','checkpoint'),'Reserved or duplicate assessment role')
        x=np.asarray(additional_frames,dtype=float);ids=np.asarray(additional_ids).astype(str);groups=np.asarray(additional_groups).astype(str)
        require(x.ndim==2 and x.shape[1]==width and len(ids)==len(x) and len(groups)==len(x) and np.isfinite(x).all(),'Invalid new target bank')
        require(not(set(ids)&set(np.r_[a['train_ids'],a['checkpoint_ids']])) and not(set(groups)&set(np.r_[a['train_groups'],a['checkpoint_groups']])),'New bank source/group leakage')
        targets[role]=x if identity else x@basis
        if not identity:require(np.sum((x-targets[role]@basis.T)**2)/max(np.sum(x*x),1e-300)<1e-12,'New targets exceed declared physical range')
    score_map=None if identity else factor.T
    if score_operator is not None:score_map=np.asarray(score_operator,dtype=float)
    require(score_map is None or(score_map.ndim==2 and score_map.shape[1]==source_width and np.isfinite(score_map).all()),'Invalid supported scoring map')
    score_dimension=source_width if score_map is None else score_map.shape[0]
    observation=np.random.default_rng(2026101319).normal(size=score_dimension) if score_observation is None else np.asarray(score_observation,dtype=float)
    require(observation.shape==(score_dimension,) and np.isfinite(observation).all(),'Invalid fixed scoring observation')
    scoring_map=lambda x:x if score_map is None else x@score_map.T
    reference=None if reference_operator is None else np.asarray(reference_operator,dtype=float)
    require(reference is None or(reference.ndim==2 and reference.shape[1]==source_width and np.isfinite(reference).all()),'Invalid reference residual map')
    summaries=[];deployments=[];all_predictions={}
    def record(method,predictions):
        for name,pred in predictions.items():
            truth=targets[name];delta=pred-truth;norm=np.sum(metric(truth)**2,axis=1)
            residual=np.sum(metric(delta)**2,axis=1)/np.maximum(norm,1e-300)
            physical=np.sum(delta*delta,axis=1)/np.maximum(np.sum(truth*truth,axis=1),1e-300)
            row=dict(method=method,role=name,count=len(pred),target_relative_residual_median=float(np.median(residual)),
                target_relative_residual_p90=float(np.quantile(residual,.9)),physical_residual_median=float(np.median(physical)),
                target_definition=meta['metadata']['target_definition'],clean_truth_recovery=False)
            if reference is not None:
                weighted=np.sum((delta@reference.T)**2,axis=1)/np.maximum(np.sum((truth@reference.T)**2,axis=1),1e-300)
                row['reference_noise_weighted_target_residual_median']=float(np.median(weighted));row['reference_noise_weighted_target_residual_p90']=float(np.quantile(weighted,.9))
            summaries.append(row);all_predictions[method+'__'+name]=np.asarray(pred,dtype=np.float32)
    for entry in frozen['fits']:
        setup_started=time.perf_counter();method=entry['method'];stem=out/('compression_'+method);require(sha(str(stem)+'_params.npz')==entry['params_sha256'],'Frozen fit changed')
        require(sha(str(stem)+'_fit.json')==entry['fit_sha256'],'Frozen fit record changed')
        params=models.read_params(str(stem)+'_params.npz');domain=entry['domain'];final=params['decoder'][-1]
        if identity:
            w=(scale*_inverse(np.asarray(final['w'],dtype=float),domain,meta['transform_options'])).astype(np.float32)
            b=(scale*_inverse(np.asarray(final['b'],dtype=float)[None,:],domain,meta['transform_options'])[0]+mean).astype(np.float32)
        else:
            reduction=a['reduction_'+domain];w=(scale*np.asarray(final['w'],dtype=float)@reduction).astype(np.float32);b=(scale*np.asarray(final['b'],dtype=float)@reduction+mean).astype(np.float32)
        deployed={'decoder':[params['decoder'][0],params['decoder'][1],dict(w=jnp.asarray(w),b=jnp.asarray(b))]}
        setup_seconds=time.perf_counter()-setup_started
        predictions={};latents={}
        for name,truth in targets.items():
            feature=_forward(truth-mean,domain,meta['transform_options']) if identity else (truth-mean)@a['image_'+domain].T
            inputs=(feature/scale).astype(np.float32);mu,lv=models.encode(params,jnp.asarray(inputs));latents[name]=np.asarray(mu,dtype=np.float32)
            predictions[name]=np.asarray(models.decode(deployed,mu),dtype=float)
        record(method,predictions)
        arrays=models.flat_params(deployed,True);arrays.update(train_latents=latents['train'],mean_source=mean.astype(np.float32),scale=np.asarray(scale,dtype=np.float32))
        path=out/('compression_'+method+'_deployment.npz');np.savez(path,**arrays)
        z=np.random.default_rng(2026101320+entry['dimension']).normal(size=(draw_count,entry['dimension'])).astype(np.float32)
        columns=scoring_map(np.asarray(w,dtype=float));offset=scoring_map(np.asarray(b,dtype=float))
        linear=(columns@(observation-offset)).astype(np.float32);gram=(columns@columns.T).astype(np.float32);constant=np.float32(offset@observation-.5*offset@offset)
        def score(latent):
            hidden=models.decoder_activations(deployed,latent);return constant+hidden@jnp.asarray(linear)-.5*jnp.sum((hidden@jnp.asarray(gram))*hidden,axis=1)
        kernel=jax.jit(lambda chunks:jax.lax.map(score,chunks));chunks=jnp.asarray(z.reshape((-1,256,entry['dimension'])))
        start=time.perf_counter();result=kernel(chunks);jax.block_until_ready(result);first=time.perf_counter()-start;warm=[]
        for _ in range(3):
            start=time.perf_counter();result=kernel(chunks);jax.block_until_ready(result);warm.append(time.perf_counter()-start)
        physical=scoring_map(np.asarray(models.decode(deployed,jnp.asarray(z[:512])),dtype=float))
        direct=physical@observation-.5*np.sum(physical**2,axis=1);cached=np.asarray(result).ravel()[:len(direct)]
        error=float(np.max(abs(direct-cached)));require(error<=.01,'Compression score parity failure')
        deployments.append(dict(method=method,payload_bytes=sum(x.nbytes for x in arrays.values()),archive_bytes=path.stat().st_size,
            path=str(path.resolve()),sha256=sha(path),decoder_setup_seconds=setup_seconds,
            training_bank_count=len(latents['train']),raw_parameters=models.parameter_report(params),deployed_source_dimension=source_width,
            shared_optional_frame_basis_float32_bytes=0 if identity else basis.size*4,optional_score_cache_bytes=linear.nbytes+gram.nbytes+constant.nbytes,
            decoder_score_draws=draw_count,score_compile_plus_first_seconds=first,score_warm_seconds=warm,score_warm_median_seconds=float(np.median(warm)),
            score_parity_max_absolute=error,score_scope='Synthetic fixed metric/observation; no evidence or search throughput'))
    for entry in frozen['pca']:
        require(sha(entry['path'])==entry['sha256'],'Frozen PCA changed')
        with np.load(entry['path'],allow_pickle=False) as saved:pc={k:np.asarray(saved[k]) for k in saved.files}
        scores={name:((truth-pc['mean_source'])@pc['score_map']).astype(np.float32) for name,truth in targets.items()}
        predictions={name:(pc['mean_source'].astype(np.float32)+coordinate@pc['basis_source'].astype(np.float32).T).astype(float) for name,coordinate in scores.items()};record(entry['method'],predictions)
        arrays=dict(mean_source=pc['mean_source'].astype(np.float32),basis_source=pc['basis_source'].astype(np.float32),train_coordinates=scores['train'])
        path=out/('compression_'+entry['method']+'_deployment.npz');np.savez(path,**arrays)
        dimension=pc['basis_source'].shape[1];coordinate_scale=pc['singular_values']/np.sqrt(meta['training_count']-1)
        weight=(pc['basis_source']*coordinate_scale[None,:]).T.astype(np.float32);bias=pc['mean_source'].astype(np.float32)
        columns=scoring_map(weight.astype(float));offset=scoring_map(bias.astype(float));linear=(columns@(observation-offset)).astype(np.float32);gram=(columns@columns.T).astype(np.float32);constant=np.float32(offset@observation-.5*offset@offset)
        z=np.random.default_rng(2026101320+dimension).normal(size=(draw_count,dimension)).astype(np.float32)
        fn=jax.jit(lambda chunks:jax.lax.map(lambda x:constant+x@jnp.asarray(linear)-.5*jnp.sum((x@jnp.asarray(gram))*x,axis=1),chunks))
        chunks=jnp.asarray(z.reshape((-1,256,dimension)));start=time.perf_counter();result=fn(chunks);jax.block_until_ready(result);first=time.perf_counter()-start;warm=[]
        for _ in range(3):
            start=time.perf_counter();result=fn(chunks);jax.block_until_ready(result);warm.append(time.perf_counter()-start)
        physical=scoring_map(z[:512].astype(float)@weight.astype(float)+bias.astype(float));direct=physical@observation-.5*np.sum(physical**2,axis=1)
        error=float(np.max(abs(direct-np.asarray(result).ravel()[:len(direct)])));require(error<=.01,'PCA score parity failure')
        deployments.append(dict(method=entry['method'],payload_bytes=sum(v.nbytes for v in arrays.values()),archive_bytes=path.stat().st_size,
            path=str(path.resolve()),sha256=sha(path),
            training_bank_count=len(scores['train']),training_only=True,requested_rank=entry['rank'],effective_rank=dimension,shared_optional_frame_basis_float32_bytes=0 if identity else basis.size*4,
            optional_score_cache_bytes=linear.nbytes+gram.nbytes+constant.nbytes,decoder_score_draws=draw_count,score_compile_plus_first_seconds=first,
            score_warm_seconds=warm,score_warm_median_seconds=float(np.median(warm)),score_parity_max_absolute=error,
            score_scope='EmpiricalGaussian coordinate scales for synthetic timing only; not prior validity/evidence'))
    report=dict(status='compression assessment complete',prepare_sha256=sha(out/'compression_prepare.json'),freeze_sha256=sha(out/'compression_frozen.json'),
        assessment_seconds=time.perf_counter()-assessment_started,
        summaries=summaries,deployments=deployments,target_definition=meta['metadata']['target_definition'],
        denoising_recovery_validated=False,prior_evidence_search_validated=False,all_predeclared_fits_and_PCA_retained=True)
    np.savez_compressed(out/'compression_predictions.npz',**all_predictions)
    report['predictions_sha256']=sha(out/'compression_predictions.npz');report['original_bank_index_count']=len(a['train_ids'])
    write(out/'compression_assessment.json',report);return report


def prepare(bank_train,bank_val,*,output_dir,banktag,train_ids,val_ids,train_groups,val_groups,metadata):
    """Parent-facing frozen two-bank API; each tag owns a compression directory."""
    require(banktag.replace('_','').isalnum(),'Use a simple bank tag')
    return prepare_compression(Path(output_dir)/('compression_'+banktag),bank_train,bank_val,
        train_ids=train_ids,val_ids=val_ids,train_groups=train_groups,val_groups=val_groups,metadata=metadata,images=None,sign_augment=True)


def run(output_dir,banktag,*,action='all',worker=0,workers=1,reference_operator=None,score_operator=None,score_observation=None):
    out=Path(output_dir)/('compression_'+banktag)
    if action in ('train','all'):train_compression(out,worker=worker,workers=workers)
    if action in ('freeze','all'):freeze_compression(out)
    if action in ('assess','all'):return assess_compression(out,reference_operator=reference_operator,score_operator=score_operator,score_observation=score_observation)
