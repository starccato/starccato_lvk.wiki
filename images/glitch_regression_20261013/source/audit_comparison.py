"""Independent training-only template and scalar regression-comparison audit.

No detector strain is opened. Named training arrays and the already permitted
first checkpoint CCSN control supply templates; eight PSD arrays supply the
coverage metric. Real-observation conclusions are recomputed from saved scalar
scores. Existing outputs/models remain immutable.
"""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import toeplitz,solve_triangular
from scipy.signal.windows import tukey

HERE=Path(__file__).resolve().parent
LVK=HERE.parents[1];ROOT=LVK.parent
OUT=LVK/'out_glitch_regression_20261013';BASE=LVK/'out_wdg_glitch_bank_20261013'
N,FS,NL=2048,4096,16384
SHIFTS=tuple(range(-16,17));SIGMA=1e-21*np.sqrt(407/FS)
jax.config.update('jax_enable_x64',True)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(value,message):
    if not value:raise ValueError(message)
def rows(name):
    with (OUT/name).open() as stream:return list(csv.DictReader(stream))
def archive(p,names):
    with np.load(p,allow_pickle=False) as f:return {k:np.asarray(f[k]) for k in names}
def pad(x):
    result=np.zeros((len(x),N));result[:,768:1280]=np.asarray(x,dtype=float)*np.sqrt(FS/512);return result
def shift(x,j):
    result=np.zeros_like(x)
    if j>0:result[...,j:]=x[...,:-j]
    elif j<0:result[...,:j]=x[...,-j:]
    else:result=x.copy()
    return result


def run():
    began=time.perf_counter();plan=read(OUT/'comparison_plan.json');summary=read(OUT/'comparison_summary.json')
    preserved={str(OUT/name):sha(OUT/name) for name in ('comparison_plan.json','comparison_summary.json','comparison_training_shapes.npz',*summary['output_hashes'])}
    preserved[str(HERE/'compare.py')]=sha(HERE/'compare.py')
    require(summary['plan_sha256']==sha(OUT/'comparison_plan.json') and summary['source_sha256']==sha(HERE/'compare.py')==plan['source_sha256'],'Diagnostic freeze/source changed')
    require(all(sha(OUT/name)==value for name,value in summary['output_hashes'].items()),'Published scalar output changed')
    require(all(sha(path)==value for path,value in summary['input_hashes'].items()),'An existing diagnostic input changed')
    shapes=archive(OUT/'comparison_training_shapes.npz',['event_ids','old_vae_codes',*plan['models']])
    ids=shapes['event_ids'].astype(str);require(len(ids)==97 and len(set(ids))==97,'Invalid finite training index')
    source=ROOT/'blip_train_grouped/blip_o3a_grouped.npz'
    old=archive(source,['train','train_groups']);x=np.asarray(old['train'],dtype=np.float64);groups=old['train_groups'].astype(str)
    require(x.shape==(194,512) and np.array_equal(groups[::2],ids) and np.array_equal(groups[::2],groups[1::2]),'Old training roles/index differ')
    require(np.array_equal(x[::2],-x[1::2]),'Old sign pairs differ')
    full=((x-x.mean(axis=1,keepdims=True))/x.std(axis=1,keepdims=True)).astype(np.float32)
    from starccato_jax.vae import StarccatoVAE
    from starccato_jax.vae.core.io import array_sha256
    selection=read(ROOT/'blip_train_grouped/selection.json')['selected_vae'];model_path=Path(selection['model_dir'])/'model.h5'
    require(sha(model_path)==selection['model_sha256']==plan['selected_old_model_sha256'],'Selected old model changed')
    model=StarccatoVAE(str(model_path.parent));require(model.normalize_decoder_output,'Old intrinsic decoder normalization absent')
    input_hash=array_sha256(full);require(input_hash==model._data.artifact_metadata['training_data']['train_sha256'],'Exact standardized training input hash differs')
    inputs=full[::2];codes=np.asarray(model.encode_mean(jnp.asarray(inputs,dtype=jnp.float32)))
    prediction=np.asarray(model.generate(jnp.asarray(codes,dtype=jnp.float32)))
    require(np.array_equal(codes,shapes['old_vae_codes']),'Stored empirical old VAE codes differ')
    pc=archive(ROOT/'blip_train_grouped/pca8.npz',['mean','basis']);basis=pc['basis'];center=pc['mean']
    # QR gives the unscaled projection span independently of the saved
    # singular-value-scaled basis pseudoinverse used by the comparison.
    q,_=np.linalg.qr(basis,mode='reduced')
    pca=center+((inputs.astype(float)-center)@q)@q.T
    expected={'old_narrow_training_cores':pad(inputs),'old_grouped_vae5_reconstruction':pad(prediction),'old_grouped_pca8_reconstruction':pad(pca)}
    template_errors={k:float(np.max(abs(v-shapes[k]))) for k,v in expected.items()}
    require(max(template_errors.values())<1e-10,'Old standardized/padded reconstruction differs')
    require(all(np.array_equal(shapes[k][:,:768],np.zeros((97,768))) and np.array_equal(shapes[k][:,1280:],np.zeros((97,768))) for k in expected),'Old padding contains extra support')
    norms={k:dict(min=float(np.sqrt(np.sum(shapes[k]**2,axis=1)/FS).min()),max=float(np.sqrt(np.sum(shapes[k]**2,axis=1)/FS).max())) for k in expected}
    require(abs(norms['old_narrow_training_cores']['min']-1)<1e-7 and abs(norms['old_narrow_training_cores']['max']-1)<1e-7,'Old fixed amplitude scaling is wrong')
    for model_tag,bank in (('new_global_original','globalPCA8'),('new_local_original','localWDGPCA8')):
        teacher=archive(BASE/('compression_'+bank+'_shape')/'compression_inputs.npz',['train_source_original','train_ids'])
        require(np.array_equal(teacher['train_ids'],ids) and np.array_equal(teacher['train_source_original'],shapes[model_tag]),'New original teacher shapes differ')
    clean=archive(OUT/'lineclean_banks.npz',['physical_global','physical_local','event_ids']);require(np.array_equal(clean['event_ids'],ids),'Lineclean index differs')
    for tag in ('global','local'):
        a=clean['physical_'+tag];normalized=a/np.sqrt(np.sum(a*a,axis=1)/FS)[:,None]
        require(np.array_equal(normalized,shapes['new_'+tag+'_lineclean']),'Lineclean shape normalization differs')

    score_rows=rows('scores.csv');statistics=rows('statistics.csv');acceptance=rows('acceptance.csv')
    scores={(r['case'],r['model']):float(r['logBF']) for r in score_rows};require(len(scores)==len(score_rows)==20744,'Duplicate/missing evidence rows')
    cases={r['case']:{k:v for k,v in r.items() if k not in ('model','logBF')} for r in score_rows}
    require(len(cases)==summary['cases']==2593,'Case roster differs')
    expected_models=set(plan['models'])|{'signal__original'}
    require(all({m for c,m in scores if c==case}==expected_models for case in cases),'Models not paired on every observation')
    stats={}
    for model_tag in plan['models']:
        for case in cases:
            # Equal proper N/G mixture; normalized noise-relative evidence.
            stats[(case,model_tag)]=scores[(case,'signal__original')]-np.logaddexp(0.,scores[(case,model_tag)])+np.log(2.)
    stat_error=max(abs(stats[(r['case'],r['glitch_model'])]-float(r['statistic'])) for r in statistics)
    require(len(statistics)==len(stats)==18151 and stat_error<1e-9,'Saved statistics differ')
    accept_rows=[];threshold_errors=[]
    for r in acceptance:
        model_tag=r['glitch_model'];cal=[stats[(c,model_tag)] for c,m in cases.items() if m['kind']=='noise' and m['role']=='calibration']
        require(len(cal)==128,'Calibration count differs')
        threshold=float(np.quantile(cal,.9,method='higher'));threshold_errors.append(abs(threshold-float(r['threshold'])))
        selected=[c for c,m in cases.items() if m['kind']==r['kind'] and m['role']==r['role'] and float(m['nominal_snr'])==float(r['nominal_snr'])]
        count=sum(stats[(c,model_tag)]>threshold for c in selected);cal_accepts=sum(v>threshold for v in cal)
        require(len(selected)==int(r['trials']) and count==int(r['accepted_as_signal']) and cal_accepts==int(r['calibration_accepts'])<=12,'Acceptance aggregation or strict calibration gate differs')
        accept_rows.append(dict(model=model_tag,kind=r['kind'],role=r['role'],nominal_snr=float(r['nominal_snr']),accepted=count,trials=len(selected),threshold=threshold,calibration_accepts=cal_accepts))
    require(len(acceptance)==84 and max(threshold_errors)<1e-9,'Acceptance/threshold roster differs')
    baseline_rows={}
    with (BASE/'evidence_screen/scores.csv').open() as f:
        for r in csv.DictReader(f):baseline_rows[(r['case'],r['model'])]=float(r['logBF'])
    aliases={'new_global_original':'globalPCA8__original','new_local_original':'localWDGPCA8__original','signal__original':'signal__original'}
    baseline_error=max(abs(value-baseline_rows[(case,aliases[model_tag])]) for (case,model_tag),value in scores.items() if model_tag in aliases)
    require(baseline_error==summary['baseline_replay_max_error']==0.,'New baseline changed')

    # Geometry-only replay: no detector strain, no final/evaluation waveform.
    gm_path=LVK/'studies/wgd_training_20261013/geometry.py'
    spec=importlib.util.spec_from_file_location('comparison_audit_signal_geometry',gm_path);gm=importlib.util.module_from_spec(spec);sys.modules[spec.name]=gm;spec.loader.exec_module(gm)
    geom=gm.TrainingGeometry.load(LVK/'out_wgd_training_20261013/geometry.npz')
    train=archive(LVK/'out_faithful_pca_vae/waveforms_train.npz',['x'])['x']
    control=archive(LVK/'out_faithful_pca_vae/waveforms_checkpoint_validation.npz',['x'])['x'][:1]
    selection_indices=np.linspace(0,len(train)-1,32,dtype=int)
    signal=geom.native_to_source(train[selection_indices])@geom.source_basis.T;signal/=np.sqrt(np.sum(signal*signal,axis=1)/FS)[:,None]
    truth_s=geom.native_to_source(control)[0]@geom.source_basis.T;truth_s/=np.sqrt(np.sum(truth_s*truth_s)/FS)
    t=(np.arange(N)-N//2)/FS;truth_g=np.exp(-.5*(t/.008)**2)*np.cos(2*np.pi*450*t+np.pi/3);truth_g/=np.sqrt(np.sum(truth_g*truth_g)/FS)
    models={k:shapes[k] for k in plan['models']};models['signal__original']=signal
    spans={'old_grouped_pca8':pad(basis.T)}
    for bank in ('globalPCA8','localWDGPCA8'):
        for rank in (8,16,32):spans[f'new_{bank}_shape_pca{rank}']=archive(BASE/('compression_'+bank+'_shape')/f'compression_pca{rank}.npz',['basis_source'])['basis_source'].T
    bins=np.arange(150,401);phase=2*np.pi*bins[:,None]*np.arange(N)[None,:]/N
    a=np.r_[np.cos(phase),-np.sin(phase)]*tukey(N,.2);a=(a-a.mean(axis=1,keepdims=True))/FS
    feature={k:np.concatenate([shift(v*SIGMA,j)@a.T for j in SHIFTS]) for k,v in models.items()}
    spanfeature={k:[shift(v*SIGMA,j)@a.T for j in SHIFTS] for k,v in spans.items()}
    psd=archive(BASE/'calibration_noise.npz',['psd_short','psd_long'])
    cov_rows=rows('coverage.csv');span_rows=rows('span_bounds.csv');cov_lookup={(int(r['psd_group']),r['truth'],r['model']):r for r in cov_rows};span_lookup={(int(r['psd_group']),r['truth'],r['model']):r for r in span_rows}
    coverage_error=span_error=0.;coverage_summary=[];span_summary=[]
    for group in range(8):
        lag=np.fft.irfft(FS*psd['psd_long'][group]/2,n=NL)[:N];w=np.tile(np.sqrt(4*(FS/N)/psd['psd_short'][group,bins]),2)
        covariance=(a@toeplitz(lag)@a.T)*w[:,None]*w[None,:];l=np.linalg.cholesky((covariance+covariance.T)/2)
        whiten=lambda value:solve_triangular(l,(value*w).T,lower=True).T
        for label,truth,arrival in (('analytic_glitch',truth_g,-5),('CCSN',truth_s,7)):
            target=whiten(shift(truth*SIGMA,arrival)[None,:]@a.T)[0];target_norm=np.linalg.norm(target)
            for model_tag,f in feature.items():
                bank_white=whiten(f);overlap=float(np.max(abs(bank_white@target)/(np.linalg.norm(bank_white,axis=1)*target_norm)))
                saved=float(cov_lookup[(group,label,model_tag)]['best_absolute_overlap']);coverage_error=max(coverage_error,abs(overlap-saved))
                coverage_summary.append(dict(psd_group=group,truth=label,model=model_tag,best_absolute_overlap=overlap))
            for model_tag,ft in spanfeature.items():
                candidates=[]
                for f in ft:
                    b=whiten(f).T;coef,_,rank,_=np.linalg.lstsq(b,target,rcond=1e-10);candidates.append((float(np.linalg.norm(b@coef)/target_norm),rank))
                best=max(candidates);saved=span_lookup[(group,label,model_tag)]
                require(best[1]==int(saved['rank']),'Span rank differs')
                span_error=max(span_error,abs(best[0]-float(saved['best_span_overlap'])))
                span_summary.append(dict(psd_group=group,truth=label,model=model_tag,best_span_overlap=best[0],rank=int(best[1])))
    require(len(cov_rows)==128 and len(span_rows)==112 and coverage_error<1e-8 and span_error<1e-8,'Coverage/span replay differs')
    require(all(sha(path)==value for path,value in preserved.items()),'Existing comparison output changed during audit')
    report=dict(status='PASS',audit_source_sha256=sha(__file__),comparison_plan_sha256=sha(OUT/'comparison_plan.json'),preserved_inputs=preserved,
        old_inputs=dict(training_shape=[194,512],unique_training_events=97,sign_pairs_and_order_exact=True,standardized_float32_training_hash=input_hash,
            exact_embedded_input_hash_matches=True,empirical_encoder_codes_exact=True,model_sha256=sha(model_path),padding=[768,1280],fixed_unitRMS_to_hRSS_scale=float(np.sqrt(8)),
            template_replay_max_errors=template_errors,norms=norms,PCA_projection='Independent QR of singular-scaled saved basis; matches comparison pseudoinverse',decoder_intrinsic_normalization_retained=True,no_extra_output_normalization=True),
        scalar_replay=dict(score_rows=len(score_rows),statistic_rows=len(statistics),acceptance_rows=len(acceptance),statistic_max_absolute_error=stat_error,
            threshold_max_absolute_error=max(threshold_errors),baseline_score_replay_max_error=baseline_error,strict_calibration_accepts_max=max(r['calibration_accepts'] for r in accept_rows),acceptance=accept_rows),
        geometry_replay=dict(coverage_rows=len(cov_rows),span_rows=len(span_rows),coverage_max_absolute_error=coverage_error,span_max_absolute_error=span_error,
            covariance='Independent dense native Toeplitz and direct sinusoid/mean/Tukey observation matrix',coverage=coverage_summary,span_bounds=span_summary,
            waveform_roles_read=['train','first_checkpoint_validation_control'],detector_strain_read=False,final_or_evaluation_inputs_read=False),
        existing_artifacts_unchanged=True,elapsed_seconds=time.perf_counter()-began,
        limitations=['All real observations are reused development data; scalar-score replay does not rerun every evidence integration',
            'Old-model finite empirical prior is not continuous VAE evidence','Prior-free span overlap is an unbounded representation upper bound',
            'Line removal does not by itself establish morphology coverage or calibrated real-noise inference'])
    (OUT/'independent_comparison_audit.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False,
        default=lambda value:value.item() if isinstance(value,np.generic) else str(value))+'\n')
    print('INDEPENDENT_COMPARISON_AUDIT_PASS',report['elapsed_seconds'],coverage_error,span_error,flush=True)


if __name__=='__main__':run()
