"""Frozen-fit reconstruction and deployment assessment; development sources only.

The complete60-fit/12-PCA freeze is validated before opening194 development
waveforms. All seeds/objectives are retained. This reports compression and
fixed physical quadratic errors, not evidence, classification or sensitivity.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from geometry import TrainingGeometry, N, FS, NT, array_sha
import models
from run import OUT, HERE, FROZEN, sha, sources, load_source, eos, roster

ROLES=("train","checkpoint_validation","evidence_validation")
BATCH=128
METRIC_COLUMNS=("hybrid_relative_residual","physical_relative_residual",
    "reference_weighted_relative_residual","reference_absolute_mismatch","reference_signed_mismatch","reference_amplitude_optimized_residual",
    "secondary_weighted_relative_residual","secondary_absolute_mismatch","secondary_signed_mismatch","secondary_amplitude_optimized_residual",
    "delay003173_weighted_relative_residual","delay003173_absolute_mismatch","delay003173_signed_mismatch","delay003173_amplitude_optimized_residual",
    "delay020_weighted_relative_residual","delay020_absolute_mismatch","delay020_signed_mismatch","delay020_amplitude_optimized_residual",
    "unsupported_raw_feature_fraction","latent_kl","encoder_variance_mean","encoder_mu_squared_mean")


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify_freeze():
    """No heldout values are read in this gate; every frozen artifact is checked."""
    frozen_path=OUT/'models_frozen.json'
    if not frozen_path.exists():raise ValueError('All60 fits must be frozen before assessment')
    frozen=json.loads(frozen_path.read_text());prepare=json.loads((OUT/'prepare.json').read_text())
    if frozen['prepare_sha256']!=sha(OUT/'prepare.json'):raise ValueError('Preparation changed after freeze')
    if frozen['core_sources']!=sources() or prepare['core_sources']!=sources():raise ValueError('Frozen core source changed')
    if sha(OUT/'geometry.npz')!=prepare['geometry_sha256'] or sha(OUT/'features.npz')!=prepare['features_sha256']:
        raise ValueError('Frozen geometry/features changed')
    if sha(FROZEN/'manifest.json')!=prepare['source_manifest_sha256']:raise ValueError('Source manifest changed')
    for role,expected in prepare['targeted_sources'].items():
        if sha(FROZEN/f'waveforms_{role}.npz')!=expected:raise ValueError('Training/checkpoint archive changed')
    for path,expected in prepare['wdm_sources'].items():
        if sha(path)!=expected:raise ValueError('Frozen WDM implementation changed')
    expected={e['method'] for e in roster()}
    if len(frozen['fits'])!=60 or {e['method'] for e in frozen['fits']}!=expected or len(prepare['fits'])!=60:
        raise ValueError('Incomplete/duplicate selected-fit roster')
    if len(frozen['pca'])!=12 or frozen['pca']!=prepare['pca']:raise ValueError('PCA freeze changed')
    fits=[]
    for entry in frozen['fits']:
        folder=OUT/'models'/entry['method'];fit_path=folder/'fit.json'
        if sha(fit_path)!=entry['fit_sha256'] or sha(folder/'params.npz')!=entry['params_sha256']:
            raise ValueError('Selected fit/parameters changed: '+entry['method'])
        fit=json.loads(fit_path.read_text())
        if fit['params_sha256']!=entry['params_sha256'] or fit['prepare_sha256']!=frozen['prepare_sha256']:
            raise ValueError('Selected fit input identity differs')
        for name,key in [('history.csv','history_sha256'),('last_params.npz','last_params_sha256')]:
            if sha(folder/name)!=fit[key]:raise ValueError('Fit diagnostics changed')
        fits.append(fit)
    for pca in frozen['pca']:
        if sha(pca['path'])!=pca['artifact_sha256']:raise ValueError('Frozen PCA changed')
    with np.load(OUT/'features.npz',allow_pickle=False) as data:
        train_names=np.asarray(data['names_train']).astype(str)
        val_names=np.asarray(data['names_checkpoint_validation']).astype(str)
        if set(train_names)&set(val_names) or {eos(n) for n in train_names}&{eos(n) for n in val_names}:
            raise ValueError('Training/checkpoint source leakage')
    inputs=dict(status='All selected artifacts verified before development source values are opened',
        assessment_source_sha256=sha(__file__),models_frozen_sha256=sha(frozen_path),prepare_sha256=sha(OUT/'prepare.json'),
        core_sources=sources(),geometry_sha256=sha(OUT/'geometry.npz'),features_sha256=sha(OUT/'features.npz'),
        model_artifacts=frozen['fits'],pca=frozen['pca'],source_manifest_sha256=prepare['source_manifest_sha256'],
        no_final_source_or_noise_access=True,metric_columns=list(METRIC_COLUMNS),batch=BATCH,
        primary_fidelity='Deployed physical folded dense float32 decoder; local float32 optional source reduction; PCA float32 basis/coordinates',
        folded_float32_relative_hybrid_gate=1e-6)
    path=OUT/'assessment_inputs_frozen.json'
    if path.exists() and json.loads(path.read_text())!=inputs:raise ValueError('Assessment definition/inputs changed; preserve old attempt')
    if not path.exists():write(path,inputs)
    return prepare,fits,inputs


def _batched(function,values):
    parts=[]
    for first in range(0,len(values),BATCH):
        chunk=values[first:first+BATCH];count=len(chunk)
        chunk=np.pad(chunk,((0,BATCH-count),(0,0)))
        output=function(jnp.asarray(chunk))
        parts.append(tuple(np.asarray(a)[:count] for a in output))
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(len(parts[0])))


def _weighted_metrics(truth,prediction,operator,prefix):
    t=truth@operator.T;p=prediction@operator.T
    tt=np.sum(t*t,axis=1);pp=np.sum(p*p,axis=1);cross=np.sum(t*p,axis=1)
    if np.any(tt<=0):raise ValueError('Degenerate truth in physical measurement')
    denominator=np.sqrt(tt*np.maximum(pp,1e-300))
    overlap=np.clip(np.where(pp>0,cross/denominator,0.),-1.,1.)
    return {prefix+'weighted_relative_residual':np.sum((t-p)**2,axis=1)/tt,
        prefix+'absolute_mismatch':1-abs(overlap),prefix+'signed_mismatch':1-overlap,
        prefix+'amplitude_optimized_residual':np.maximum(0.,1-overlap*overlap)}


def row_metrics(truth,prediction,g,operators):
    delta=prediction-truth
    truth_h=np.sum((truth@g.factor_hybrid)**2,axis=1)
    result=dict(hybrid_relative_residual=np.sum((delta@g.factor_hybrid)**2,axis=1)/truth_h,
                physical_relative_residual=np.sum(delta*delta,axis=1)/np.sum(truth*truth,axis=1))
    for prefix,operator in operators.items():result.update(_weighted_metrics(truth,prediction,operator,prefix))
    return result


def _payload(path,arrays,identity,**extra):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,**arrays)
    return dict(**identity,path=str(path.resolve()),artifact_sha256=sha(path),archive_bytes=path.stat().st_size,
        payload_bytes=sum(a.nbytes for a in arrays.values()),array_payload_bytes={k:a.nbytes for k,a in arrays.items()},**extra)


def _spec(g):
    return dict(source_time=g.source_time.astype(np.float64),
        projection_spec=np.asarray([N,FS,NT,g.metadata['source_taper_alpha'],g.metadata['nu'],g.metadata['support']],dtype=np.float64))


def _summary(method,identity,role,metrics,fit=None):
    summary={}
    for name,values in metrics.items():
        if values is None:continue
        if not np.isfinite(values).all():raise FloatingPointError('Nonfinite assessment metric '+method+'/'+name)
        summary[name]=dict(median=float(np.median(values)),p90=float(np.quantile(values,.9)),
                           maximum=float(np.max(values)),minimum=float(np.min(values)))
    return dict(method=method,**identity,role=role,count=len(next(v for v in metrics.values() if v is not None)),
                metrics=summary,selected_update=fit['selected_update'] if fit else None)


def assess():
    start=time.perf_counter();prepare,fits,freeze=verify_freeze()
    g=TrainingGeometry.load(OUT/'geometry.npz')
    with np.load(OUT/'features.npz',allow_pickle=False) as data:
        train=np.asarray(data['train_source']);checkpoint=np.asarray(data['checkpoint_validation_source'])
        mean=np.asarray(data['mean_source']);scale=float(data['scale']);secondary=np.asarray(data['secondary_psd'])
        names={'train':np.asarray(data['names_train']).astype(str),'checkpoint_validation':np.asarray(data['names_checkpoint_validation']).astype(str)}
        cached={role:{domain:np.asarray(data[role+'_'+domain]) for domain in g.images}
                for role in ('train','checkpoint_validation')}
    # This is the first permitted development waveform-value read.
    held,grid,held_names=load_source('evidence_validation')
    names['evidence_validation']=np.asarray(held_names).astype(str)
    if not np.array_equal(grid,g.source_time):raise ValueError('Development grid differs')
    for role in ('train','checkpoint_validation'):
        if set(names[role])&set(names['evidence_validation']) or {eos(n) for n in names[role]}&{eos(n) for n in names['evidence_validation']}:
            raise ValueError('Development source/EOS leakage')
    truth={'train':train,'checkpoint_validation':checkpoint,'evidence_validation':g.native_to_source(held)}
    cached['evidence_validation']={d:(g.from_source(truth['evidence_validation']-mean,d)/scale).astype(np.float32) for d in g.images}
    operators={'reference_':g.measurement_operator(),'secondary_':g.measurement_operator(fullPSD=secondary),
               'delay003173_':g.measurement_operator(delay=.003173),'delay020_':g.measurement_operator(delay=.02)}
    predictions={};rows=[];deployments=[];latent=[];parity=[]
    optional_cache=OUT/'deployment'/'gaussian_projection_optional.npz'
    local_reduction=np.asarray(g.reductions['gaussian'],dtype=np.float32)
    optional_record=_payload(optional_cache,{'source_reduction':local_reduction},dict(method='common_gaussian_projection_optional'),
        mandatory=False,interpretation='Optional float32 runtime projection cache; analytic reconstruction from source/grid/window specification avoids mandatory dense matrix storage')
    csv_path=OUT/'metrics.csv';identity_columns=('method','variant','domain','architecture','dimension','beta','seed','role','waveform','eos')
    with csv_path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=identity_columns+METRIC_COLUMNS);writer.writeheader()
        def record(method,identity,role,prediction,metrics,fit=None):
            predictions[method+'__'+role]=np.asarray(prediction,dtype=np.float32)
            rows.append(_summary(method,identity,role,metrics,fit))
            for i,name in enumerate(names[role]):
                row=dict(method=method,**identity,role=role,waveform=name,eos=eos(name))
                for column in METRIC_COLUMNS:
                    value=metrics.get(column);row[column]=float(value[i]) if value is not None else None
                writer.writerow(row)
        for fit in fits:
            began=time.perf_counter();method=fit['method'];domain=fit['domain']
            identity={k:fit[k] for k in ('variant','domain','architecture','dimension','beta','seed')}
            params=models.read_params(OUT/'models'/method/'params.npz')
            def reconstruct(batch):
                mu,logvar=models.encode(params,batch)
                return mu,logvar,models.decode(params,mu)
            reconstruction=jax.jit(reconstruct)
            raw_decoder=models.flat_params(params,decoder_only=True)
            raw_all=models.flat_params(params)
            decoder=dict(raw_decoder)
            if isinstance(params['decoder'],list):
                final=params['decoder'][-1]
                decoder['decoder_2_w']=(scale*np.asarray(final['w'],dtype=float)@g.reductions[domain]).astype(np.float32)
                decoder['decoder_2_b']=(scale*np.asarray(final['b'],dtype=float)@g.reductions[domain]+mean).astype(np.float32)
                deployed_params={'decoder':[{k:jnp.asarray(decoder[f'decoder_{i}_{k}']) for k in ('w','b')} for i in range(3)]}
                decode_deployed=jax.jit(lambda z:models.decode(deployed_params,z))
                output_convention='Final affine folded into physical source405; generation directly returns physical source coordinates'
            else:
                decode_deployed=None
                output_convention='Signed Gaussian independent feature output, float32 source projection, then scale/mean; analytic source projection or explicitly optional dense cache'
            latents={}
            model_parity=[]
            for role in ROLES:
                mu,logvar,raw=_batched(reconstruction,cached[role][domain]);latents[role]=mu.astype(np.float32)
                uncontracted=scale*(np.asarray(raw,dtype=float)@g.reductions[domain])+mean
                if decode_deployed:
                    prediction=_batched(lambda z:(decode_deployed(z),),mu)[0].astype(float)
                else:
                    prediction=np.asarray(raw@local_reduction,dtype=np.float32)*np.float32(scale)+mean.astype(np.float32)
                    prediction=prediction.astype(float)
                difference=prediction-uncontracted
                relative=np.sum((difference@g.factor_hybrid)**2,axis=1)/np.maximum(np.sum((uncontracted@g.factor_hybrid)**2,axis=1),1e-30)
                check=dict(method=method,role=role,source_max_absolute_difference=float(np.max(abs(difference))),
                    hybrid_relative_difference_max=float(np.max(relative)),gate=1e-6,passed=bool(np.max(relative)<1e-6))
                model_parity.append(check);parity.append(check)
                metrics=row_metrics(truth[role],prediction,g,operators)
                metrics.update(unsupported_raw_feature_fraction=g.unsupported_fraction(raw,domain),
                    latent_kl=.5*np.sum(mu.astype(float)**2+np.exp(logvar.astype(float))-1-logvar.astype(float),axis=1),
                    encoder_variance_mean=np.mean(np.exp(logvar.astype(float)),axis=1),encoder_mu_squared_mean=np.mean(mu.astype(float)**2,axis=1))
                record(method,identity,role,prediction,metrics,fit)
                latent.append(dict(method=method,role=role,mean_kl_total=float(np.mean(metrics['latent_kl'])),
                    mean_mu_squared=float(np.mean(mu.astype(float)**2)),mean_mu_variance=float(np.mean(np.var(mu.astype(float),axis=0))),
                    mean_encoder_variance=float(np.mean(metrics['encoder_variance_mean']))))
            arrays=dict(decoder,train_latents=latents['train'],mean_source=mean.astype(np.float32),scale=np.asarray(scale,dtype=np.float32),**_spec(g))
            deployment=_payload(OUT/'deployment'/(method+'.npz'),arrays,dict(method=method,**identity),
                output_convention=output_convention,static_training_bank_count=len(train),
                raw_decoder_parameter_bytes=sum(v.nbytes for v in raw_decoder.values()),
                encoder_parameter_bytes=sum(v.nbytes for k,v in raw_all.items() if not k.startswith('decoder')),
                full_training_parameter_bytes=sum(v.nbytes for v in raw_all.values()),
                training_input_tensor_bytes=cached['train'][domain].nbytes,checkpoint_input_tensor_bytes=cached['checkpoint_validation'][domain].nbytes,
                optional_projection_cache_bytes=optional_record['payload_bytes'] if not isinstance(params['decoder'],list) else 0,
                optional_projection_cache_path=str(optional_cache.resolve()) if not isinstance(params['decoder'],list) else None,
                selected_fit_sha256=sha(OUT/'models'/method/'fit.json'),selected_params_sha256=fit['params_sha256'],
                folded_float32_parity=model_parity,reconstruction_seconds=time.perf_counter()-began)
            deployment['payload_with_optional_projection_cache_bytes']=deployment['payload_bytes']+deployment['optional_projection_cache_bytes']
            deployments.append(deployment)
            print('ASSESSED',method,'bytes',deployment['payload_bytes'],'seconds',round(time.perf_counter()-began,2),flush=True)
            del params;jax.clear_caches()
        for entry in prepare['pca']:
            method=entry['method'];rank=entry['rank']
            with np.load(entry['path'],allow_pickle=False) as data:
                pmean=np.asarray(data['mean_source']);basis=np.asarray(data['basis_source']);score_map=np.asarray(data['score_map'])
            identity=dict(variant='pca_'+entry['metric'],domain='source',architecture='pca',dimension=rank,beta=None,seed=None)
            coordinates={role:((truth[role]-pmean)@score_map).astype(np.float32) for role in ROLES}
            mean32=pmean.astype(np.float32);basis32=basis.astype(np.float32)
            for role in ROLES:
                prediction=(mean32+coordinates[role]@basis32.T).astype(float)
                metrics=row_metrics(truth[role],prediction,g,operators);metrics['unsupported_raw_feature_fraction']=np.zeros(len(prediction))
                record(method,identity,role,prediction,metrics)
            arrays=dict(mean_source=mean32,basis_source=basis32,train_coordinates=coordinates['train'],
                        scale=np.asarray(1.,dtype=np.float32),**_spec(g))
            deployments.append(_payload(OUT/'deployment'/(method+'.npz'),arrays,dict(method=method,**identity),
                static_training_bank_count=len(train),encoder_parameter_bytes=score_map.astype(np.float32).nbytes,
                decoder_basis_dtype='float32',artifact_fit_sha256=entry['artifact_sha256'],training_only=True,
                optional_projection_cache_bytes=0,payload_with_optional_projection_cache_bytes=sum(a.nbytes for a in arrays.values())))
    np.savez_compressed(OUT/'predictions_source.npz',**predictions)
    groups=[]
    group_keys=sorted({(r['variant'],r['dimension'],r['beta'],r['role']) for r in rows if r['seed'] is not None})
    for variant,dimension,beta,role in group_keys:
        selected=[r for r in rows if (r['variant'],r['dimension'],r['beta'],r['role'])==(variant,dimension,beta,role)]
        if len(selected)!=3:raise ValueError('Incomplete seed group')
        metrics={}
        for column in METRIC_COLUMNS:
            values=[r['metrics'][column]['median'] for r in selected if column in r['metrics']]
            if values:metrics[column]=dict(median_of_seed_medians=float(np.median(values)),seed_median_min=float(min(values)),seed_median_max=float(max(values)),number_of_seeds=len(values))
        groups.append(dict(variant=variant,dimension=dimension,beta=beta,role=role,methods=[r['method'] for r in selected],metrics=metrics))
    passed=all(p['passed'] for p in parity)
    summary=dict(rows=rows,seed_groups=groups,pca_rows=[r for r in rows if r['architecture']=='pca'],passed=passed,
        status='All frozen models assessed' if passed else 'Assessment completed with deployment parity failures retained',
        scope='Fixed-budget reconstruction/compression on historical development sources; no latent-prior, detector ELBO, evidence, classification, sensitivity or whole-search-speed claim',
        metric_definitions=dict(hybrid_relative_residual='Squared residual under common trace-normalized full-covariance band plus0.05physical quadratic divided by truth norm',
            physical_relative_residual='Complete405source squared residual divided by truth complete physical norm',
            unsupported_raw_feature_fraction='Fraction of centered standardized raw decoder feature energy outside source-image range before mandatory projection',
            reference_absolute_mismatch='1-absolute signed fixed-time overlap; signed mismatch retained separately',
            amplitude_optimized_residual='Minimum residual after one fitted signed amplitude divided by truth norm',
            latent_kl='Encoder diagonal Gaussian total KL to standard Normal; not evidence/prior validation'),
        assessment_inputs_frozen_sha256=sha(OUT/'assessment_inputs_frozen.json'),assessment_code_sha256=sha(__file__),
        development_source_sha256=sha(FROZEN/'waveforms_evidence_validation.npz'),development_eos=sorted({eos(n) for n in names['evidence_validation']}),
        n_train=len(train),n_checkpoint_validation=len(checkpoint),n_development=len(held),seconds=time.perf_counter()-start)
    write(OUT/'deployments.json',dict(records=deployments,optional_caches=[optional_record],
        minimal_payload_includes='Actual decoder/basis arrays,1065stored coordinates,mean/scale and physical source/window metadata',
        local_geometry_note='Analytic source projection is reproducible from metadata/package; a3.32MBdense projection cache is explicitly optional, reported with cached totals and archive bytes',
        geometry_training_cache_bytes=(OUT/'geometry.npz').stat().st_size,passed=passed))
    write(OUT/'reconstruction_summary.json',summary);write(OUT/'latent_diagnostics.json',latent);write(OUT/'deployment_parity.json',parity)
    outputs={name:sha(OUT/name) for name in ('metrics.csv','predictions_source.npz','deployments.json','reconstruction_summary.json','latent_diagnostics.json','deployment_parity.json')}
    write(OUT/'assessment_manifest.json',dict(inputs=freeze,outputs=outputs,deployments=[dict(method=d['method'],path=d['path'],sha256=d['artifact_sha256']) for d in deployments],
        optional_caches=[optional_record],passed=passed,all60_selected_fits_and12PCA_retained=True,no_final_sources_read=True))
    print('ASSESSMENT_COMPLETE',passed,'rows',len(rows),'seconds',round(time.perf_counter()-start,2),flush=True)
    return summary


if __name__=='__main__':
    try:assess()
    except Exception as error:
        write(OUT/'assessment_failure.json',dict(status='Assessment incomplete',error=repr(error),assessment_source_sha256=sha(__file__)))
        raise
