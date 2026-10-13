"""Exact local versioned blip weights under the existing finite-bank control.

This is not a replication of the historical continuous-latent evidence prior.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time

import numpy as np
from scipy.stats import chi2

HERE=Path(__file__).resolve().parent
LVK=HERE.parents[1]
BASE=LVK/'out_glitch_regression_20261013'
OUT=BASE/'released'
sys.path.insert(0,str(LVK/'studies/wdg_glitch_bank_20261013'))
import bank_scoring as s

NAMES=('released_o2_gengli','released_o3_pca8')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def csvwrite(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    started=time.perf_counter();OUT.mkdir(exist_ok=True)
    path=OUT/'released_training_shapes.npz'
    plan=dict(status='frozen before released finite score outcomes',source_sha256=sha(__file__),
              models=list(NAMES),inputs_sha256=sha(path),input_freeze_sha256=sha(OUT/'released_input_freeze.json'),
              reference_scores_sha256=sha(BASE/'scores.csv'),reference_plan_sha256=sha(BASE/'comparison_plan.json'),
              observation='Same25historicalvalidation blips,8real-noise crops and2560pairedGaussian cases',
              prior='97uniform encoded O3atraining indices;33uniform shifts;signedNormal physicalSIGMA_H amplitude;original32signal numerator',
              normalization='Released intrinsic512zeroMean/unitRMS generation;centerpadding and fixedsqrt8;noadded renormalization',
              calibration='128Gaussian noisecalibration,strict10percent rule;existingcasesreused',
              scope='Released decoder evaluated as a97point empirical bank,not continuousNormal latent prior;not historical amplitude/noise-scale/BCR replication or FAR')
    planpath=OUT/'released_score_plan.json'
    if planpath.exists():
        if json.loads(planpath.read_text())!=plan:raise ValueError('Preserve changed released-score plan')
    else:write(planpath,plan)
    _,data,noise,banks,signal_truth,glitch_truth,hashes,_=s.load_inputs()
    signal=next(b for b in banks if b.name=='signal__original')
    with np.load(path,allow_pickle=False) as f:
        if not np.array_equal(f['event_ids'],next(b for b in banks if b.name=='globalPCA8__original').event_ids):
            raise ValueError('Released finite prior indices differ')
        arrays={name:np.asarray(f[name],dtype=float) for name in NAMES}
        latent={name:np.asarray(f[name+'__latents'],dtype=float) for name in NAMES}
    features={name:np.concatenate([s.raw_features(s.zero_shift(x*s.SIGMA_H,shift)) for shift in s.SHIFTS],axis=0) for name,x in arrays.items()}
    features['signal__original']=s.template_features(signal)
    with (BASE/'scores.csv').open() as f:old=list(csv.DictReader(f))
    oldlookup={(r['case'],r['model']):float(r['logBF']) for r in old}
    records=[];coverage=[];replay=[]
    def score(raw,meta,chol,weights):
        observed=s.white(s.raw_features(raw),chol,weights)
        for name,feat in features.items():
            w=s.white(feat,chol,weights);values,_=s.finite_evidence(w,observed)
            for m,value in zip(meta,values):
                if name=='signal__original':replay.append(abs(value-oldlookup[(m['case'],name)]))
                else:records.append(dict(**m,model=name,logBF=float(value)))
    for group in range(8):
        chol,weights,_=s.metric(noise['psd_short'][group],noise['psd_long'][group])
        raw,meta,_,_=s.synthetic_cases(group,noise['psd_long'][group],chol,weights,signal_truth,glitch_truth)
        score(raw,meta,chol,weights)
        for truthname,truth,shift in [('analytic_glitch',glitch_truth,s.GLITCH_SHIFT),('CCSN',signal_truth,s.SIG_SHIFT)]:
            wt=s.white(s.raw_features(s.zero_shift(truth*s.SIGMA_H,shift)[None,:]),chol,weights)[0]
            for name,feat in features.items():
                wf=s.white(feat,chol,weights)
                overlap=np.max(abs(wf@wt)/np.maximum(np.linalg.norm(wf,axis=1)*np.linalg.norm(wt),1e-100))
                coverage.append(dict(psd_group=group,truth=truthname,model=name,best_absolute_overlap=float(overlap)))
    for index in np.flatnonzero(data['roles']=='validation'):
        chol,weights,_=s.metric(data['psd_short'][index],data['psd_long'][index])
        meta=[dict(case='observed_'+data['event_ids'][index],kind='observed_blip',role='validation',psd_group=-1,
                   repeat=-1,nominal_snr=-1.,fixed_crop=False)]
        score(data['raw_frame'][index:index+1],meta,chol,weights)
    for group in range(8):
        chol,weights,_=s.metric(noise['psd_short'][group],noise['psd_long'][group])
        meta=[dict(case='real_noise_'+noise['ids'][group],kind='real_noise',role='original_calibration_development',
                   psd_group=group,repeat=-1,nominal_snr=-1.,fixed_crop=True)]
        score(noise['raw_frame'][group:group+1],meta,chol,weights)
    if max(replay)>.01:raise ValueError('Released control signal/observation replay differs')
    lookup={(r['case'],r['model']):r['logBF'] for r in records}
    cases={r['case']:{k:v for k,v in r.items() if k not in ('model','logBF')} for r in records}
    accepted=[];statistics=[]
    for model in NAMES:
        stat={case:oldlookup[(case,'signal__original')]-np.logaddexp(np.log(.5),np.log(.5)+lookup[(case,model)]) for case in cases}
        cal=np.asarray([stat[c] for c,m in cases.items() if m['kind']=='noise' and m['role']=='calibration'])
        if len(cal)!=128:raise ValueError('Changed calibration cases')
        threshold=float(np.sort(cal)[115])
        for kind,snr,role in [('noise',0.,'confirmation')]+[(k,n,'confirmation') for k in ('signal','glitch','overlap') for n in s.NOMINAL_SNRS]+[('observed_blip',-1.,'validation'),('real_noise',-1.,'original_calibration_development')]:
            selected=[c for c,m in cases.items() if m['kind']==kind and m['nominal_snr']==snr and m['role']==role]
            accepted.append(dict(glitch_model=model,kind=kind,nominal_snr=snr,role=role,trials=len(selected),
                accepted_as_signal=sum(stat[c]>threshold for c in selected),threshold=threshold,calibration_trials=128,
                calibration_accepts=int(np.sum(cal>threshold)),scope=plan['scope']))
        statistics.extend(dict(**cases[c],glitch_model=model,statistic=float(v)) for c,v in stat.items())
    priors=[]
    for name,z in latent.items():
        squared=np.sum(z*z,axis=1)
        priors.append(dict(model=name,latent_count=len(z),normal_prior_dimension=5,
             norm_median=float(np.median(np.sqrt(squared))),norm_max=float(np.max(np.sqrt(squared))),
             fraction_above_Normal5_radial99percent=float(np.mean(squared>chi2.ppf(.99,5))),
             standard_Normal_logdensity_median=float(np.median(-.5*squared-2.5*np.log(2*np.pi))),
             scope='EncodedO3atraining coordinates; finiteuniformweights differ from releasedNormal latent prior'))
    for name,rows in [('released_scores.csv',records),('released_acceptance.csv',accepted),('released_statistics.csv',statistics),('released_coverage.csv',coverage),('released_encoded_prior_diagnostic.csv',priors)]:csvwrite(OUT/name,rows)
    hashes[str(path)]=sha(path)
    write(OUT/'released_score_summary.json',dict(status='complete',plan_sha256=sha(planpath),source_sha256=sha(__file__),
         cases=len(cases),score_rows=len(records),original_signal_replay_max_error=float(max(replay)),
         source_inputs=hashes,output_sha256={n:sha(OUT/n) for n in ('released_scores.csv','released_acceptance.csv','released_statistics.csv','released_coverage.csv','released_encoded_prior_diagnostic.csv')},
         elapsed_seconds=time.perf_counter()-started,scope=plan['scope']))
    print(json.dumps(dict(status='complete',cases=len(cases),score_rows=len(records),original_signal_replay_max_error=float(max(replay)),elapsed_seconds=time.perf_counter()-started)))


if __name__=='__main__':main()
