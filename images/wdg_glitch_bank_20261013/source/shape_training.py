"""Explicit amplitude-factored follow-up; original raw-bank fits unchanged."""
from __future__ import annotations
import inspect
import json
from pathlib import Path
import time

import numpy as np
import train_banks as baseline

c=baseline.compression
OUT=baseline.OUT
SIGMA_H=1e-21*np.sqrt(407/baseline.FS)
BANKS=(('globalPCA8_shape','time_pca8'),('localWDGPCA8_shape','wdg_local8'))


def precise_shape_assessment(tag,targets,operator,observation):
    """Reuse frozen raw follow-up scorer, adapting only its literal roster size.

    The precision arithmetic is unchanged. This avoids changing either frozen
    training module or raw-bank orchestration. The exact helper text hash and
    one roster-gate substitution remain explicit in each shape report.
    """
    text=inspect.getsource(baseline.precise_assessment)
    old="len(frozen['fits'])==24"
    c.require(text.count(old)==1,'Precision helper roster gate changed')
    adapted=text.replace(old,"len(frozen['fits'])==len(meta['fits'])").replace('Freeze all24 bank fits','Freeze complete reduced shape roster')
    namespace=dict(vars(baseline));exec(compile(adapted,str(Path(__file__).resolve()),'exec'),namespace)
    result=namespace['precise_assessment'](tag,targets,operator,observation)
    result.update(assessment_orchestration_sha256=c.sha(__file__),assessment_helper_source_sha256=c.sha(baseline.__file__),
        helper_adaptation='Only literal24-fit gate replaced with prepared frozen roster length',
        failed_float32_gate_attempt_preserved=False,precision_choice_from_raw_failure='compression_float32_score_failure.json',
        shape_teacher_normalization='Complete2048sample hRSS; event-local target norm, not clean-truth/noise recovery',
        predictions_renormalized_after_surrogate=False,fixed_physical_probe_hRSS=SIGMA_H)
    c.write(OUT/('compression_'+tag)/'compression_assessment.json',result);return result


def main():
    started=time.perf_counter();input_freeze=OUT/'bank_freeze.json'
    c.require(c.sha(input_freeze)==baseline.EXPECTED_FREEZE,'Parent input freeze changed')
    bank_freeze=c.read(input_freeze)
    c.require(c.sha(OUT/'bank_arrays.npz')==bank_freeze['bank_arrays_sha256'],'Bank targets changed')
    c.require(c.sha(Path(c.__file__))==bank_freeze['sources']['bank_compression.py'],'Frozen training module changed')
    with np.load(OUT/'bank_arrays.npz',allow_pickle=False) as data:
        roles=np.asarray(data['roles']).astype(str);ids=np.asarray(data['event_ids']).astype(str)
        raw={tag:np.asarray(data['physical_'+source],dtype=float) for tag,source in BANKS}
    c.require(set(roles)=={'train','validation'} and sum(roles=='train')==97 and sum(roles=='validation')==25,'Unexpected source roles')
    tr=roles=='train';va=roles=='validation';first=int(np.flatnonzero(tr)[0]);shapes={};norms={};prepared=[]
    for tag,source in BANKS:
        norm=np.sqrt(np.sum(raw[tag]**2,axis=1)/baseline.FS)
        c.require(np.isfinite(norm).all() and np.all(norm>0),'Nonpositive complete-frame teacher hRSS')
        norms[tag]=norm;shapes[tag]=raw[tag]/norm[:,None]
        c.require(np.max(abs(np.sum(shapes[tag]**2,axis=1)/baseline.FS-1))<1e-12,'Teacher shape normalization failed')
        folder=OUT/('compression_'+tag)
        if not(folder/'compression_prepare.json').exists():
            meta=c.prepare(shapes[tag][tr],shapes[tag][va],output_dir=OUT,banktag=tag,
                train_ids=ids[tr],val_ids=ids[va],train_groups=ids[tr],val_groups=ids[va],
                metadata=dict(target_definition=f'Unit-hRSS shape of noisy/reference-denoised {source} physical bank estimate',
                    parent_freeze_sha256=baseline.EXPECTED_FREEZE,bank_arrays_sha256=bank_freeze['bank_arrays_sha256'],
                    original_event_ids=ids[tr].tolist(),normalization='Each teacher frame divided by sqrt(sum full2048 h²/4096); no band truncation in norm',
                    amplitude_factored_follow_up=True,raw48fits_not_replaced=True,predictions_renormalized_after_surrogate=False,
                    fixed_physical_probe_hRSS=SIGMA_H,original_norms_retained=True))
            c.require(not list(folder.glob('compression_*_fit.json')),'Roster reduction must precede all neural fits')
            original=folder/'compression_prepare_original_zero_NN_fit.json'
            original.write_bytes((folder/'compression_prepare.json').read_bytes())
            original_hash=c.sha(original)
            meta['fits']=[entry for entry in meta['fits'] if entry['dimension']==8]
            c.require(len(meta['fits'])==12,'Expected reduced d8 roster')
            meta.update(status='Explicitd8 shape roster frozen before neural fits',
                original_zero_NN_fit_roster_sha256=original_hash,roster_amendment='Onlyd8,time/Meyer/Gaussian,beta0/1,seeds0/1; explicit shape follow-up beforeNN fitting')
            c.write(folder/'compression_prepare.json',meta)
        meta=c.read(folder/'compression_prepare.json')
        c.require(len(meta['fits'])==12 and all(e['dimension']==8 for e in meta['fits']),'Shape roster differs')
        prepared.append(dict(bank=tag,prepare_sha256=c.sha(folder/'compression_prepare.json'),original_zero_NN_fit_roster_sha256=meta['original_zero_NN_fit_roster_sha256'],
            neural_fits=12,PCA_controls=4,original_training_events=97,checkpoint_events=25,augmented_training=194,augmented_checkpoint=50))
    np.savez(OUT/'shape_compression_norms.npz',event_ids=ids,roles=roles,**norms)
    freeze=dict(status='Bothd8 shape follow-up rosters frozen before any neural fit',banks=prepared,neural_fit_count=24,PCA_count=8,
        bank_freeze_sha256=baseline.EXPECTED_FREEZE,shape_norms_sha256=c.sha(OUT/'shape_compression_norms.npz'),shape_orchestration_sha256=c.sha(__file__),
        precision_helper_sha256=c.sha(baseline.__file__),normalization='complete-frame teacher hRSS',fixed_probe_hRSS=SIGMA_H,
        no_after_surrogate_normalization=True,original_raw_fits_retained=True)
    freeze_path=OUT/'shape_compression_freeze.json'
    if freeze_path.exists():c.require(c.read(freeze_path)==freeze,'Shape follow-up freeze changed')
    else:c.write(freeze_path,freeze)
    print('SHAPE_ROSTERS_FROZEN',24,flush=True)
    # All choices for both banks are now fixed; fitting uses only original roles.
    for tag,_ in BANKS:
        c.run(OUT,tag,action='train');c.run(OUT,tag,action='freeze')
    with np.load(OUT/'compression_reference_operators.npz',allow_pickle=False) as data:
        primary=np.asarray(data['primary'],dtype=float)*SIGMA_H;secondary=np.asarray(data['secondary'],dtype=float)*SIGMA_H
    np.savez(OUT/'shape_compression_reference_operators.npz',primary=primary,secondary=secondary,fixed_probe_hRSS=np.asarray(SIGMA_H))
    runs=[]
    for tag,_ in BANKS:
        targets={'train':shapes[tag][tr],'checkpoint':shapes[tag][va]}
        observation=np.random.default_rng(2026101342).normal(size=len(primary))+primary@shapes[tag][first]
        report=precise_shape_assessment(tag,targets,primary,observation)
        baseline.band_metrics(tag,targets,{'primary30_1024':primary,'secondary300_800':secondary})
        folder=OUT/('compression_'+tag);norm_rows=[];raw_predictions={};raw_comparison=[]
        with np.load(folder/'compression_predictions.npz',allow_pickle=False) as data:
            for key in data.files:
                method,role=key.rsplit('__',1);pred=np.asarray(data[key],dtype=float);mask=tr if role=='train' else va
                prednorm=np.sqrt(np.sum(pred**2,axis=1)/baseline.FS)
                norm_rows.append(dict(method=method,role=role,predicted_hRSS_median=float(np.median(prednorm)),predicted_hRSS_min=float(np.min(prednorm)),
                    predicted_hRSS_max=float(np.max(prednorm)),teacher_hRSS=1.,surrogate_renormalized=False))
                reconstructed=pred*norms[tag][mask,None];raw_predictions[key]=reconstructed.astype(np.float32)
                truth=raw[tag][mask];relative=np.sum((reconstructed-truth)**2,axis=1)/np.sum(truth**2,axis=1)
                raw_comparison.append(dict(method=method,role=role,teacher_norm_times_prediction_raw_relative_residual_median=float(np.median(relative)),
                    source='Original event norm times new shape estimate; raw original fits remain separate'))
        np.savez_compressed(folder/'compression_original_norm_times_shape_predictions.npz',**raw_predictions)
        c.write(folder/'compression_shape_norm_diagnostics.json',dict(rows=norm_rows,raw_bank_comparison=raw_comparison))
        convergence=[]
        for entry in c.read(folder/'compression_frozen.json')['fits']:
            fit=c.read(folder/('compression_'+entry['method']+'_fit.json'))
            convergence.append(dict(method=entry['method'],updates=fit['updates'],selected_update=fit['selected_update'],checkpoint_sse=fit['checkpoint_sse'],
                replay_difference=abs(fit['replay_sse']-fit['checkpoint_sse']),training_seconds=fit['training_seconds']))
        c.write(folder/'compression_convergence.json',dict(fits=convergence,selected_at_budget_count=sum(x['selected_update']==8000 for x in convergence),
            convergence_not_established_by_fixed_budget=True))
        runs.append(dict(bank=tag,neural_fits=12,PCA_controls=4,assessment_sha256=c.sha(folder/'compression_assessment.json'),
            predictions_sha256=report['predictions_sha256'],maximum_score_parity_error=max(x['score_parity_max_absolute'] for x in report['deployments']),
            predicted_hRSS_is_estimate=True,empirical_original_indices=97,convergence_sha256=c.sha(folder/'compression_convergence.json')))
        print('SHAPE_BANK_COMPLETE',tag,runs[-1]['maximum_score_parity_error'],flush=True)
    c.write(OUT/'shape_compression_run.json',dict(status='explicit shape follow-up complete',banks=runs,neural_fits=24,PCA_controls=8,
        shape_freeze_sha256=c.sha(freeze_path),fixed_probe_hRSS=SIGMA_H,elapsed_seconds=time.perf_counter()-started,
        original_raw48fits_unchanged=True,no_after_surrogate_normalization=True,no_clean_glitch_truth_or_evidence_validity_claim=True))
    print('SHAPE_ALL_COMPLETE',24,'seconds',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()
