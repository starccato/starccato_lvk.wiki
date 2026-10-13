"""Matched development diagnostics for old cores and new glitch-bank synthesis.

Finite-prior evidence is separate from continuous-model evidence and the
prior-free PCA span bound. Existing studies/parameters are read-only.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parent
LVK=HERE.parents[1]
ROOT=LVK.parent
OUT=LVK/'out_glitch_regression_20261013'
BASE=LVK/'out_wdg_glitch_bank_20261013'
sys.path.insert(0,str(LVK/'studies/wdg_glitch_bank_20261013'))
import bank_scoring as s

MODELS=('new_global_original','new_local_original','old_narrow_training_cores',
        'old_grouped_pca8_reconstruction','old_grouped_vae5_reconstruction',
        'new_global_lineclean','new_local_lineclean')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def csvwrite(path,rows):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def prepare():
    OUT.mkdir(exist_ok=True)
    source=ROOT/'blip_train_grouped/blip_o3a_grouped.npz'
    selection=json.loads((ROOT/'blip_train_grouped/selection.json').read_text())
    plan=dict(status='frozen diagnostic before matched score outcomes',source_sha256=sha(__file__),
              models=list(MODELS),data='Same97 training indices,25 historically exposed validation blips,8existing PSD/noise contexts',
              priors='Same SIGMA_H,97uniform event indices,33uniform native shifts; fixed original32signal numerator',
              calibration='Same128 Gaussian-noise calibration draws,strict10percent target; no threshold tuning',
              gaussian_cases='Identical prior screen:oneCCSN,one450Hzpulse,components6/10/20; paired original Gaussian draws',
              shape_policy='Old unitRMS row targets and outputs scaled bysqrt8 and center-padded; PCA prediction error retained. New originals/lineclean normalized by own complete-frame teacher hRSS. No surrogate renormalization added.',
              lineclean='No retraining:historical PSD-only line mask at inverse synthesis; recipe frozen independently before new evidence outcomes',
              geometry='Prior-free span upperbounds for oldPCA8 and newtraining-only shapePCA8/16/32,all33arrivals; not evidence or latent-prior validation',
              limitations=['Post-diagnostic follow-up on reused development data,not blind','No final/evaluation strain or waveform reads','No continuous latent integration','No network-coherence comparison'],
              old_source_sha256=sha(source),selected_old_model_sha256=selection['selected_vae']['model_sha256'])
    path=OUT/'comparison_plan.json'
    if path.exists():
        if json.loads(path.read_text())!=plan:raise ValueError('Frozen diagnostic differs; preserve attempt')
    else:write(path,plan)
    return plan


def old_arrays(ids):
    source=ROOT/'blip_train_grouped/blip_o3a_grouped.npz'
    with np.load(source,allow_pickle=False) as f:
        raw=np.asarray(f['train'],dtype=float);groups=np.asarray(f['train_groups'])
    if not np.array_equal(groups[::2],ids) or not np.array_equal(groups[::2],groups[1::2]) or not np.array_equal(raw[::2],-raw[1::2]):
        raise ValueError('Old/new original training index mismatch')
    full=((raw-raw.mean(axis=1,keepdims=True))/raw.std(axis=1,keepdims=True)).astype(np.float32)
    inputs=full[::2]
    selected=json.loads((ROOT/'blip_train_grouped/selection.json').read_text())['selected_vae']
    artifact=Path(selected['model_dir'])/'model.h5'
    if sha(artifact)!=selected['model_sha256']:raise ValueError('Old selected VAE changed')
    from starccato_jax.vae import StarccatoVAE
    model=StarccatoVAE(str(artifact.parent))
    codes=np.asarray(model.encode_mean(jnp.asarray(inputs)))
    prediction=np.asarray(model.generate(jnp.asarray(codes)))
    with np.load(ROOT/'blip_train_grouped/pca8.npz',allow_pickle=False) as f:
        mean=np.asarray(f['mean']);basis=np.asarray(f['basis'])
    pcacodes=(inputs.astype(float)-mean)@np.linalg.pinv(basis).T
    pcamean=mean+pcacodes@basis.T
    def pad(x):
        value=np.zeros((len(x),s.N));value[:,768:1280]=np.asarray(x)*np.sqrt(8.)
        return value
    metadata=dict(old_training_path=str(source),old_training_sha256=sha(source),
                  selected_model_path=str(artifact),selected_model_sha256=sha(artifact),
                  input_shape=list(inputs.shape),scale=float(np.sqrt(8.)),
                  prediction_hRSS_min=float(np.min(np.linalg.norm(prediction,axis=1)/np.sqrt(512))),
                  prediction_hRSS_max=float(np.max(np.linalg.norm(prediction,axis=1)/np.sqrt(512))),
                  full_standardized_training_hash=s.digest(full),no_additional_output_normalization=True)
    return {'old_narrow_training_cores':pad(inputs),'old_grouped_pca8_reconstruction':pad(pcamean),
            'old_grouped_vae5_reconstruction':pad(prediction)},pad(basis.T),metadata,codes


def max_overlap(templates,truth):
    return float(np.max(np.abs(templates@truth)/np.maximum(np.linalg.norm(templates,axis=1)*np.linalg.norm(truth),1e-100)))


def span_bound(vectors,truth):
    u,singular,_=np.linalg.svd(vectors.T,full_matrices=False)
    rank=int(np.sum(singular>singular[0]*1e-10))
    return float(np.linalg.norm(u[:,:rank].T@truth)/np.linalg.norm(truth)),rank


def main():
    began=time.perf_counter();plan=prepare()
    _,data,noise,banks,truth_signal,truth_glitch,hashes,_=s.load_inputs()
    originals={b.name:b for b in banks};ids=originals['globalPCA8__original'].event_ids
    shapes={'new_global_original':originals['globalPCA8__original'].units,
            'new_local_original':originals['localWDGPCA8__original'].units}
    older,oldbasis,oldmeta,codes=old_arrays(ids);shapes.update(older)
    clean_path=OUT/'lineclean_banks.npz'
    with np.load(clean_path,allow_pickle=False) as f:
        if not np.array_equal(f['event_ids'],ids):raise ValueError('Line-clean bank indices differ')
        for tag in ('global','local'):
            values=np.asarray(f['physical_'+tag],dtype=float)
            norm=np.sqrt(np.sum(values*values,axis=1)/s.FS)
            shapes['new_'+tag+'_lineclean']=values/norm[:,None]
    if set(shapes)!=set(MODELS):raise ValueError('Missing diagnostic models')
    shape_path=OUT/'comparison_training_shapes.npz'
    np.savez_compressed(shape_path,event_ids=ids,old_vae_codes=codes,**shapes)
    signal=originals['signal__original']
    features={name:np.concatenate([s.raw_features(s.zero_shift(value*s.SIGMA_H,shift)) for shift in s.SHIFTS],axis=0)
              for name,value in shapes.items()}
    features['signal__original']=s.template_features(signal)
    spans={'old_grouped_pca8':oldbasis}
    for bank in ('globalPCA8','localWDGPCA8'):
        for rank in (8,16,32):
            path=BASE/('compression_'+bank+'_shape')/f'compression_pca{rank}.npz'
            with np.load(path,allow_pickle=False) as f:spans[f'new_{bank}_shape_pca{rank}']=np.asarray(f['basis_source']).T
            hashes[str(path)]=sha(path)
    spanfeatures={name:[s.raw_features(s.zero_shift(v*s.SIGMA_H,shift)) for shift in s.SHIFTS] for name,v in spans.items()}
    records=[];coverage=[];spanrows=[]
    def score(chol,weights,raw,meta):
        obs=s.white(s.raw_features(raw),chol,weights)
        for name,feat in features.items():
            value,_=s.finite_evidence(s.white(feat,chol,weights),obs)
            for row,result in zip(meta,value):records.append(dict(**row,model=name,logBF=float(result)))
    for group in range(8):
        chol,weights,_=s.metric(noise['psd_short'][group],noise['psd_long'][group])
        raw,meta,_,_=s.synthetic_cases(group,noise['psd_long'][group],chol,weights,truth_signal,truth_glitch)
        score(chol,weights,raw,meta)
        for label,truth,shift in [('analytic_glitch',truth_glitch,s.GLITCH_SHIFT),('CCSN',truth_signal,s.SIG_SHIFT)]:
            t=s.white(s.raw_features(s.zero_shift(truth*s.SIGMA_H,shift)[None,:]),chol,weights)[0]
            for name,feat in features.items():coverage.append(dict(psd_group=group,truth=label,model=name,best_absolute_overlap=max_overlap(s.white(feat,chol,weights),t)))
            for name,ft in spanfeatures.items():
                candidates=[span_bound(s.white(f,chol,weights),t) for f in ft]
                best=max(candidates,key=lambda v:v[0]);spanrows.append(dict(psd_group=group,truth=label,model=name,best_span_overlap=best[0],rank=best[1],scope='Unbounded prior-free linear span upperbound; not model evidence'))
    for index in np.flatnonzero(data['roles']=='validation'):
        chol,weights,_=s.metric(data['psd_short'][index],data['psd_long'][index])
        meta=[dict(case='observed_'+data['event_ids'][index],kind='observed_blip',role='validation',psd_group=-1,
                   repeat=-1,nominal_snr=-1.,fixed_crop=False)]
        score(chol,weights,data['raw_frame'][index:index+1],meta)
    for group in range(8):
        chol,weights,_=s.metric(noise['psd_short'][group],noise['psd_long'][group])
        meta=[dict(case='real_noise_'+noise['ids'][group],kind='real_noise',role='original_calibration_development',
                   psd_group=group,repeat=-1,nominal_snr=-1.,fixed_crop=True)]
        score(chol,weights,noise['raw_frame'][group:group+1],meta)
    lookup={(r['case'],r['model']):r['logBF'] for r in records};accept=[]
    cases={r['case']:{k:v for k,v in r.items() if k not in ('model','logBF')} for r in records}
    stats=[]
    for model in MODELS:
        values={case:lookup[(case,'signal__original')]-np.logaddexp(np.log(.5),np.log(.5)+lookup[(case,model)]) for case in cases}
        cal=np.array([values[c] for c,m in cases.items() if m['kind']=='noise' and m['role']=='calibration'])
        if len(cal)!=128:raise ValueError('Calibration roster changed')
        threshold=float(np.sort(cal)[115])
        for kind,snr,role in [('noise',0.,'confirmation')]+[(k,n,'confirmation') for k in ('signal','glitch','overlap') for n in s.NOMINAL_SNRS]+[('observed_blip',-1.,'validation'),('real_noise',-1.,'original_calibration_development')]:
            selected=[c for c,m in cases.items() if m['kind']==kind and m['nominal_snr']==snr and m['role']==role]
            accept.append(dict(glitch_model=model,kind=kind,nominal_snr=snr,role=role,trials=len(selected),
                               accepted_as_signal=sum(values[c]>threshold for c in selected),threshold=threshold,
                               calibration_trials=128,calibration_accepts=int(np.sum(cal>threshold)),scope='Matched finite-bank development diagnostic; not continuous evidence or FAR'))
        stats.extend(dict(**cases[c],glitch_model=model,statistic=float(v)) for c,v in values.items())
    original={}
    with (BASE/'evidence_screen/scores.csv').open() as f:
        for r in csv.DictReader(f):original[(r['case'],r['model'])]=float(r['logBF'])
    aliases={'new_global_original':'globalPCA8__original','new_local_original':'localWDGPCA8__original','signal__original':'signal__original'}
    replay=max(abs(r['logBF']-original[(r['case'],aliases[r['model']])]) for r in records if r['model'] in aliases)
    if replay>.01:raise ValueError('Matched baseline does not reproduce')
    for name,rows in [('scores.csv',records),('acceptance.csv',accept),('coverage.csv',coverage),('span_bounds.csv',spanrows),('statistics.csv',stats)]:csvwrite(OUT/name,rows)
    hashes[str(clean_path)]=sha(clean_path)
    write(OUT/'comparison_summary.json',dict(status='complete',plan_sha256=sha(OUT/'comparison_plan.json'),source_sha256=sha(__file__),
          models=list(MODELS),cases=len(cases),evidence_rows=len(records),baseline_replay_max_error=replay,
          old_metadata=oldmeta,training_shape_archive_sha256=sha(shape_path),input_hashes=hashes,
          output_hashes={name:sha(OUT/name) for name in ('scores.csv','acceptance.csv','coverage.csv','span_bounds.csv','statistics.csv')},
          elapsed_seconds=time.perf_counter()-began,scope=plan['limitations']))
    print(json.dumps(dict(status='complete',cases=len(cases),rows=len(records),baseline_replay_max_error=replay,elapsed_seconds=time.perf_counter()-began)))


if __name__=='__main__':main()
