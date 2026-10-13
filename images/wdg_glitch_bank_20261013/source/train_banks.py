"""Run both predeclared physical glitch-bank compression matrices.

Only frozen97/25 bank targets, their identifiers and the first training PSD
are loaded. Scoring observations are synthetic; original-data finite-bank
Bayes factors belong to the parent workflow. All target losses are estimates,
not clean-waveform denoising recovery.
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import shutil

import numpy as np
import jax
import jax.numpy as jnp
import bank_compression as compression

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'out_wdg_glitch_bank_20261013'
EXPECTED_FREEZE='ee7d97b3f5dcfeaa8beb552d3681d10f7797dbcb1cba31d6a8ae47e8424f95f5'
BANKS=(('globalPCA8','time_pca8'),('localWDGPCA8','wdg_local8'))
N,FS=2048,4096


def operator(psd,lower,upper):
    """Untapered stationary real/imag rFFT map, including physical units."""
    frequency=np.fft.rfftfreq(N,1/FS);bins=np.flatnonzero((frequency>=lower)&(frequency<=upper))
    compression.require(np.all((bins>0)&(bins<N//2)) and np.isfinite(psd[bins]).all() and np.all(psd[bins]>0),'Invalid interior-bin PSD')
    angle=2*np.pi*bins[:,None]*np.arange(N)[None,:]/N
    weight=np.sqrt(4*(FS/N)/psd[bins])/FS
    return np.r_[np.cos(angle)*weight[:,None],-np.sin(angle)*weight[:,None]],bins


def band_metrics(tag,target_by_role,op_by_band):
    folder=OUT/('compression_'+tag);rows=[]
    with np.load(folder/'compression_predictions.npz',allow_pickle=False) as data:
        for key in data.files:
            method,role=key.rsplit('__',1);prediction=np.asarray(data[key],dtype=float);truth=target_by_role[role]
            for band,op in op_by_band.items():
                true=truth@op.T;pred=prediction@op.T;tt=np.sum(true*true,axis=1);pp=np.sum(pred*pred,axis=1);cross=np.sum(true*pred,axis=1)
                cosine=np.clip(cross/np.sqrt(tt*np.maximum(pp,1e-300)),-1,1)
                residual=np.sum((pred-true)**2,axis=1)/tt
                rows.append(dict(method=method,role=role,band=band,count=len(truth),weighted_target_residual_median=float(np.median(residual)),
                    weighted_target_residual_p90=float(np.quantile(residual,.9)),weighted_target_residual_max=float(np.max(residual)),
                    absolute_overlap_mismatch_median=float(np.median(1-abs(cosine))),signed_overlap_mismatch_median=float(np.median(1-cosine)),
                    clean_truth_recovery=False))
    compression.write(folder/'compression_band_metrics.json',dict(rows=rows,scope='Noisy/reference-denoised bank target fidelity, not clean truth or calibrated evidence'))
    return rows


def precise_assessment(tag,targets,primary,observation,draw_count=4096):
    """Isolated f64 final-affine/cache inference over published f32 tensors."""
    folder=OUT/('compression_'+tag);_,meta,a=compression._prepared(folder)
    frozen=compression.read(folder/'compression_frozen.json')
    compression.require(frozen['prepare_sha256']==compression.sha(folder/'compression_prepare.json') and len(frozen['fits'])==24,'Freeze all24 bank fits')
    mean=a['mean_source'];scale=float(a['scale']);summaries=[];deployments=[];predictions={};drifts=[]
    started=time.perf_counter()
    def score(source):
        h=np.asarray(source,dtype=float)@primary.T;return h@observation-.5*np.sum(h*h,axis=1)
    def metrics(method,values):
        for role,published in values.items():
            truth=targets[role];delta=published.astype(float)-truth;physical=np.sum(delta**2,axis=1)/np.maximum(np.sum(truth**2,axis=1),1e-300)
            t=truth@primary.T;p=published.astype(float)@primary.T;weighted=np.sum((p-t)**2,axis=1)/np.maximum(np.sum(t*t,axis=1),1e-300)
            summaries.append(dict(method=method,role=role,count=len(truth),target_relative_residual_median=float(np.median(physical)),
                target_relative_residual_p90=float(np.quantile(physical,.9)),physical_residual_median=float(np.median(physical)),
                reference_noise_weighted_target_residual_median=float(np.median(weighted)),reference_noise_weighted_target_residual_p90=float(np.quantile(weighted,.9)),
                target_definition=meta['metadata']['target_definition'],clean_truth_recovery=False))
            predictions[method+'__'+role]=published
    def timing(activation,weight,bias,dimension):
        began=time.perf_counter();columns=weight@primary.T;offset=bias@primary.T
        linear=columns@(observation-offset);gram=columns@columns.T;constant=np.float64(offset@observation-.5*offset@offset)
        cache_time=time.perf_counter()-began
        z=np.random.default_rng(2026101320+dimension).normal(size=(draw_count,dimension)).astype(np.float32)
        def kernel(values):
            h=activation(values).astype(jnp.float64)
            return constant+h@jnp.asarray(linear)-.5*jnp.sum((h@jnp.asarray(gram))*h,axis=1)
        function=jax.jit(lambda chunks:jax.lax.map(kernel,chunks));chunks=jnp.asarray(z.reshape((-1,256,dimension)))
        began=time.perf_counter();result=function(chunks);jax.block_until_ready(result);first=time.perf_counter()-began;warm=[]
        for _ in range(3):
            began=time.perf_counter();result=function(chunks);jax.block_until_ready(result);warm.append(time.perf_counter()-began)
        h=np.asarray(activation(jnp.asarray(z[:512])),dtype=float);physical=h@weight+bias;direct=score(physical)
        error=float(np.max(abs(direct-np.asarray(result).ravel()[:len(direct)])))
        compression.require(error<=.01,'Float64 inference arithmetic exceeds.01nat')
        return dict(decoder_score_draws=draw_count,score_compile_plus_first_seconds=first,score_warm_seconds=warm,
            score_warm_median_seconds=float(np.median(warm)),score_parity_max_absolute=error,score_parity_gate=.01,
            optional_score_cache_bytes=linear.nbytes+gram.nbytes+constant.nbytes,score_cache_setup_seconds=cache_time,
            arithmetic_mode='float32 hidden activation/parameters; float64 final affine/operator/cache/score',
            score_scope='FixedPSD synthetic observation and Normal timing probes; not a valid continuous latent prior or evidence estimate'),z
    for entry in frozen['fits']:
        method=entry['method'];stem=folder/('compression_'+method);compression.require(compression.sha(str(stem)+'_params.npz')==entry['params_sha256'],'Selected parameters changed')
        params=compression.models.read_params(str(stem)+'_params.npz');domain=entry['domain'];final=params['decoder'][-1]
        w=(scale*compression._inverse(np.asarray(final['w'],dtype=float),domain,meta['transform_options'])).astype(np.float32)
        b=(scale*compression._inverse(np.asarray(final['b'],dtype=float)[None,:],domain,meta['transform_options'])[0]+mean).astype(np.float32)
        deployed={'decoder':[params['decoder'][0],params['decoder'][1],dict(w=jnp.asarray(w),b=jnp.asarray(b))]}
        activation=lambda z:compression.models.decoder_activations(deployed,z)
        values={};latents={}
        for role,truth in targets.items():
            feature=compression._forward(truth-mean,domain,meta['transform_options'])/scale
            mu,_=compression.models.encode(params,jnp.asarray(feature,dtype=jnp.float32));latents[role]=np.asarray(mu,dtype=np.float32)
            h=np.asarray(activation(mu),dtype=float);physical=h@w.astype(float)+b.astype(float);published=physical.astype(np.float32);values[role]=published
            drifts.append(dict(method=method,role=role,published_float32_vs_float64_affine_max_score_change=float(np.max(abs(score(published)-score(physical)))),
                published_representation='float32 waveform, parent inference casts exact stored array to float64'))
        metrics(method,values)
        arrays=compression.models.flat_params(deployed,True);arrays.update(train_latents=latents['train'],mean_source=mean.astype(np.float32),scale=np.asarray(scale,dtype=np.float32))
        path=Path(str(stem)+'_deployment.npz')
        if method=='time_beta0_d4_s0' and tag=='globalPCA8' and path.exists() and not(folder/'compression_float32_failed_deployment.npz').exists():
            shutil.copyfile(path,folder/'compression_float32_failed_deployment.npz')
        np.savez(path,**arrays)
        costs,z=timing(activation,w.astype(float),b.astype(float),entry['dimension'])
        h=np.asarray(activation(jnp.asarray(z[:512])),dtype=float)
        raw_semantic_features=h@np.asarray(final['w'],dtype=float)+np.asarray(final['b'],dtype=float)
        raw_semantic=scale*compression._inverse(raw_semantic_features,domain,meta['transform_options'])+mean
        raw_float32=scale*compression._inverse(np.asarray(compression.models.decode(params,jnp.asarray(z[:512])),dtype=float),domain,meta['transform_options'])+mean
        folded=h@w.astype(float)+b.astype(float)
        drifts.append(dict(method=method,role='512_timing_probes',raw_float64_affine_to_folded_parameter_quantization_max_score_change=float(np.max(abs(score(raw_semantic)-score(folded)))),
            original_float32_decoder_to_folded_float64_max_score_change=float(np.max(abs(score(raw_float32)-score(folded)))),
            physical_relative_raw_to_folded_max=float(np.max(np.sum((raw_semantic-folded)**2,axis=1)/np.maximum(np.sum(raw_semantic**2,axis=1),1e-300))),
            interpretation='Separate deployment quantization/association drift; not the identical-representation arithmetic gate'))
        deployments.append(dict(method=method,path=str(path.resolve()),sha256=compression.sha(path),payload_bytes=sum(v.nbytes for v in arrays.values()),archive_bytes=path.stat().st_size,
            training_bank_count=97,raw_parameters=compression.models.parameter_report(params),deployed_source_dimension=2048,shared_optional_frame_basis_float32_bytes=0,**costs))
    for entry in frozen['pca']:
        compression.require(compression.sha(entry['path'])==entry['sha256'],'PCA changed')
        with np.load(entry['path'],allow_pickle=False) as data:pc={k:np.asarray(data[k]) for k in data.files}
        basis=pc['basis_source'].astype(np.float32);center=pc['mean_source'].astype(np.float32);coordinates={};values={}
        for role,truth in targets.items():
            coordinate=((truth-pc['mean_source'])@pc['score_map']).astype(np.float32);coordinates[role]=coordinate
            physical=coordinate.astype(float)@basis.astype(float).T+center.astype(float);values[role]=physical.astype(np.float32)
            drifts.append(dict(method=entry['method'],role=role,published_float32_vs_float64_affine_max_score_change=float(np.max(abs(score(values[role])-score(physical)))),
                published_representation='float32 waveform, parent inference casts exact stored array to float64'))
        metrics(entry['method'],values);arrays=dict(mean_source=center,basis_source=basis,train_coordinates=coordinates['train'])
        path=folder/('compression_'+entry['method']+'_deployment.npz');np.savez(path,**arrays)
        dimension=basis.shape[1];std=pc['singular_values']/np.sqrt(meta['training_count']-1)
        weight=(basis.astype(float)*std[None,:]).T
        costs,_=timing(lambda z:z,weight,center.astype(float),dimension)
        deployments.append(dict(method=entry['method'],path=str(path.resolve()),sha256=compression.sha(path),payload_bytes=sum(v.nbytes for v in arrays.values()),archive_bytes=path.stat().st_size,
            training_bank_count=97,requested_rank=entry['rank'],effective_rank=dimension,training_only=True,shared_optional_frame_basis_float32_bytes=0,**costs))
    np.savez_compressed(folder/'compression_predictions.npz',**predictions)
    compression.write(folder/'compression_precision_drift.json',dict(records=drifts,
        interpretation='Static published float32 templates define parent finite-bank model; arithmetic f64 applies to their exact stored values. Normal draw source drift is a separate diagnostic, not a latent-prior validity claim.'))
    report=dict(status='compression assessment complete',prepare_sha256=compression.sha(folder/'compression_prepare.json'),freeze_sha256=compression.sha(folder/'compression_frozen.json'),
        summaries=summaries,deployments=deployments,assessment_seconds=time.perf_counter()-started,target_definition=meta['metadata']['target_definition'],
        original_bank_index_count=97,predictions_sha256=compression.sha(folder/'compression_predictions.npz'),
        denoising_recovery_validated=False,prior_evidence_search_validated=False,all_predeclared_fits_and_PCA_retained=True,
        arithmetic_mode='mixed: published model tensors/waveforms float32, final-affine/cache/operator scoring float64',
        failed_float32_gate_attempt_preserved=True,assessment_orchestration_sha256=compression.sha(__file__),frozen_training_module_sha256=frozen.get('module_sha256',meta['sources']['compression']))
    compression.write(folder/'compression_assessment.json',report);return report


def main():
    started=time.perf_counter();freeze_path=OUT/'bank_freeze.json'
    compression.require(compression.sha(freeze_path)==EXPECTED_FREEZE,'Parent bank freeze differs')
    frozen=compression.read(freeze_path)
    for filename,expected in frozen['sources'].items():compression.require(compression.sha(HERE/filename)==expected,'Frozen study source differs: '+filename)
    for filename,key in (('bank_arrays.npz','bank_arrays_sha256'),('prepared.npz','prepared_sha256'),('data_manifest.json','data_manifest_sha256')):
        compression.require(compression.sha(OUT/filename)==frozen[key],'Frozen bank/prepared metadata differs: '+filename)
    with np.load(OUT/'bank_arrays.npz',allow_pickle=False) as data:
        roles=np.asarray(data['roles']).astype(str);ids=np.asarray(data['event_ids']).astype(str)
        compression.require(set(roles)=={'train','validation'} and sum(roles=='train')==97 and sum(roles=='validation')==25,'Unexpected physical-event cohort')
        banks={tag:np.asarray(data['physical_'+source],dtype=float) for tag,source in BANKS}
        tails={tag:np.asarray(data['tail_'+source],dtype=float) for tag,source in BANKS}
    training=roles=='train';validation=roles=='validation';first=int(np.flatnonzero(training)[0])
    with np.load(OUT/'prepared.npz',allow_pickle=False) as data:
        compression.require(np.array_equal(data['roles'],roles) and np.array_equal(data['event_ids'],ids),'Prepared/bank order differs')
        psd=np.asarray(data['psd_short'][first],dtype=float)
    primary,bins_primary=operator(psd,30,1024);secondary,bins_secondary=operator(psd,300,800)
    # Independently verify real/imag phases and the physical /FS normalization.
    probe=np.random.default_rng(2026101341).normal(size=(4,N))*1e-22
    transformed=np.fft.rfft(probe,axis=1)/FS
    for op,bins in ((primary,bins_primary),(secondary,bins_secondary)):
        expected=np.c_[transformed[:,bins].real,transformed[:,bins].imag]*np.r_[np.sqrt(4*(FS/N)/psd[bins]),np.sqrt(4*(FS/N)/psd[bins])]
        compression.require(np.max(abs(probe@op.T-expected))<1e-9,'Physical reference-operator parity failure')
    np.savez(OUT/'compression_reference_operators.npz',primary=primary,secondary=secondary,psd_short=psd,bins_primary=bins_primary,bins_secondary=bins_secondary)
    reference=dict(event_id=str(ids[first]),source_role='train',n=N,fs=FS,df=FS/N,bands={'primary':[30,1024],'secondary':[300,800]},
        operator_definition='sqrt(4df/PSD)/FS times cos and negative sin; untapered stationary interior real/imag Fourier observations',
        stationary_periodic_noise_assumption=True,real_noise_adequacy_validated=False,
        optional_primary_operator_float64_bytes=primary.nbytes,optional_primary_operator_float32_bytes=primary.size*4,
        optional_secondary_operator_float64_bytes=secondary.nbytes,optional_secondary_operator_float32_bytes=secondary.size*4,
        reference_archive_bytes=(OUT/'compression_reference_operators.npz').stat().st_size,
        reference_archive_sha256=compression.sha(OUT/'compression_reference_operators.npz'),physical_psd_sha256=compression.digest(psd),
        synthetic_noise_seed=2026101342,synthetic_observation='standardNormal white coordinates plus first original physical bank template at amplitude1',
        score_context_scope='Fixed synthetic conditional decoder arithmetic; no real-noise evidence/ranking claim')
    compression.write(OUT/'compression_reference.json',reference)
    runs=[]
    for tag,source in BANKS:
        frames=banks[tag];folder=OUT/('compression_'+tag)
        metadata=dict(target_definition=f'Reference-denoised {source} physical bank estimate, not clean glitch truth',parent_freeze_sha256=EXPECTED_FREEZE,
            bank_arrays_sha256=frozen['bank_arrays_sha256'],bank_array_key='physical_'+source,
            original_event_ids=ids[training].tolist(),roles_assigned_before_sign_augmentation=True,
            original_empirical_bank_count=97,symmetric_amplitude_prior_sign_duplicates_not_stored=True,
            full_synthesis_tail_energy_training_median=float(np.median(tails[tag][training])),full_synthesis_tail_energy_validation_median=float(np.median(tails[tag][validation])),
            parent_protocol_sha256=frozen['sources']['PROTOCOL.md'],reference_operator_sha256=reference['reference_archive_sha256'])
        if not(folder/'compression_prepare.json').exists():
            compression.prepare(frames[training],frames[validation],output_dir=OUT,banktag=tag,
                train_ids=ids[training],val_ids=ids[validation],train_groups=ids[training],val_groups=ids[validation],metadata=metadata)
        print('BANK_TRAIN_START',tag,flush=True)
        compression.run(OUT,tag,action='train');compression.run(OUT,tag,action='freeze')
        observation=np.random.default_rng(2026101342).normal(size=primary.shape[0])+primary@frames[first]
        report=precise_assessment(tag,{'train':frames[training],'checkpoint':frames[validation]},primary,observation)
        band_metrics(tag,{'train':frames[training],'checkpoint':frames[validation]},{'primary30_1024':primary,'secondary300_800':secondary})
        fits=[compression.read(folder/('compression_'+entry['method']+'_fit.json')) for entry in compression.read(folder/'compression_prepare.json')['fits']]
        convergence=[]
        for fit in fits:
            import csv
            with (folder/('compression_'+fit['method']+'_history.csv')).open() as f:history=list(csv.DictReader(f))
            convergence.append(dict(method=fit['method'],updates=fit['updates'],selected_update=fit['selected_update'],checkpoint_sse=fit['checkpoint_sse'],
                last_checkpoint_sse=float(history[-1]['checkpoint_sse']),validation_replay_difference=abs(fit['replay_sse']-fit['checkpoint_sse']),
                selected_at_budget=fit['selected_update']==8000,training_seconds=fit['training_seconds']))
        compression.write(folder/'compression_convergence.json',dict(fits=convergence,fit_count=len(fits),selected_at_budget_count=sum(x['selected_at_budget'] for x in convergence),
            interpretation='Fixed8000-update screen; budget-ending selection alone is not convergence validation',reference=reference))
        runs.append(dict(bank=tag,fit_count=len(fits),pca_count=4,assessment_sha256=compression.sha(folder/'compression_assessment.json'),
            convergence_sha256=compression.sha(folder/'compression_convergence.json'),weighted_metrics_sha256=compression.sha(folder/'compression_band_metrics.json'),
            maximum_score_parity_error=max(x['score_parity_max_absolute'] for x in report['deployments']),
            original_training_indices=97,original_validation_indices=25,augmented_training=194,augmented_checkpoint=50))
        print('BANK_COMPLETE',tag,runs[-1]['maximum_score_parity_error'],flush=True)
    compression.write(OUT/'compression_run.json',dict(status='both predetermined banks completed',runs=runs,total_VAE_fits=48,total_PCA_controls=8,
        bank_freeze_sha256=EXPECTED_FREEZE,orchestration_sha256=compression.sha(__file__),reference=reference,elapsed_seconds=time.perf_counter()-started,
        no_additional_or_evaluation_role_arrays_read=True,no_clean_glitch_truth_claim=True,original_data_Bayes_factors_validated=False))
    print('COMPRESSION_ALL_COMPLETE',48,'seconds',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()
