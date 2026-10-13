"""Exact-truth denoising controls in declared Gaussian and archived noise.

Analytic injections are not claimed to represent the complete real blip
population. Background/parameter choices are fixed before assessment;
confirmation backgrounds do not select extraction/compression settings.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

from denoising import (N,FS,OUT,HERE,RANKS,forward,inverse,quiet_variance,
                      load_model,apply_denoisers,synthesize,sha,save_json)

SNRS=(4.,8.,16.,32.)
SHAPES=(('morlet',150.,.003),('morlet',350.,.006),('morlet',650.,.012),
        ('dog',80.,1/(2*np.pi*80)),('dog',150.,1/(2*np.pi*150)),
        ('dog',300.,1/(2*np.pi*300)))


def condition(raw,gain,window):
    raw=np.asarray(raw)
    return np.fft.irfft(np.fft.rfft((raw-raw.mean(axis=-1,keepdims=True))*window,
                                   axis=-1)*gain,n=raw.shape[-1],axis=-1)


def colored_gaussian(psd,seed):
    rng=np.random.default_rng(seed);n=2*(len(psd)-1)
    eta=rng.standard_normal(n)
    return np.fft.irfft(np.fft.rfft(eta)*np.sqrt(FS*np.asarray(psd)/2),n=n)


def analytic_waveform(kind,frequency,width,sign,shift,n=16384):
    t=(np.arange(n)-n//2)/FS-shift
    envelope=np.exp(-.5*(t/width)**2)
    if kind=='morlet':h=envelope*np.cos(2*np.pi*frequency*t+.31)
    elif kind=='dog':h=(t/width)*envelope
    else:raise ValueError(kind)
    return sign*h


def cc_sources():
    """Three fixed already-exposed development CCSN sources; final role forbidden."""
    old=HERE.parent/'wgd_training_20261013'
    spec=importlib.util.spec_from_file_location('glitch_recovery_source_geometry',old/'geometry.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    g=module.TrainingGeometry.load(OUT.parent/'out_wgd_training_20261013/geometry.npz')
    path=OUT.parent/'out_faithful_pca_vae/waveforms_evidence_validation.npz'
    manifest=json.loads((path.parent/'manifest.json').read_text())
    if sha(path)!=manifest['artifacts'][path.name]:raise ValueError('Development waveform changed')
    with np.load(path,allow_pickle=False) as f:
        rows=np.array([0,64,128]);x=f['x'][rows];names=f['names'][rows].tolist()
    physical=g.from_source(g.native_to_source(x),'time')
    long=np.zeros((3,16384));start=16384//2-N//2;long[:,start:start+N]=physical
    return long,names,dict(path=str(path),sha256=sha(path),indices=rows.tolist())


def contexts(noise):
    output=[]
    def operator_row(name,index):
        value=noise[name]
        return value[index] if value.ndim==2 else value
    # Original order is first four per detector; calibrate first two/confirm last two.
    for i,identity in enumerate(noise['ids']):
        role='calibration' if i%4<2 else 'confirmation'
        for kind in ('real','gaussian'):
            raw=noise['raw_long'][i] if kind=='real' else colored_gaussian(noise['psd_long'][i],2026101330+i)
            gain=operator_row('primary_gain_long',i);mask=operator_row('primary_mask_long',i)
            window=operator_row('window_long',i)
            white=condition(raw,gain,window)
            v,_=quiet_variance(white[None,:],np.array([8192]))
            output.append(dict(index=i,identity=str(identity),kind=kind,role=role,raw=raw,white=white,
                variance=v[0],gain=gain,mask=mask,window=window,
                band_scale=float(np.sqrt(16384/(2*np.sum(mask[1:-1])))),
                start=int(noise['crop_start'][i])))
    return output


def metrics(rec,truth):
    denominator=max(float(np.sum(truth*truth)),1e-300)
    energy=float(np.sum(rec*rec));dot=float(rec@truth)
    return dict(relative_sqerr=float(np.sum((rec-truth)**2)/denominator),
        mismatch=1-abs(dot)/np.sqrt(max(energy*denominator,1e-300)),
        signed_gain=dot/denominator,energy_ratio=energy/denominator)


def run(outdir=OUT):
    outdir=Path(outdir);began=time.perf_counter();model=load_model(outdir/'denoiser.npz')
    with np.load(outdir/'calibration_noise.npz',allow_pickle=False) as f:noise={k:f[k].copy() for k in f.files}
    ctx=contexts(noise);cc,ccnames,ccmeta=cc_sources()
    records=[];floors=[];examples={};apply_time=0.
    for cnum,c in enumerate(ctx):
        rows=[];descriptors=[];truths=[];white_truths=[];original=[]
        for si,(family,freq,width) in enumerate(SHAPES):
            for sign,shift in ((1.,.001137),(-1.,-.002731)):
                rawshape=analytic_waveform(family,freq,width,sign,shift)
                white=condition(rawshape,c['gain'],c['window'])
                nominal=float(np.linalg.norm(white)/c['band_scale'])
                for snr in SNRS:
                    rawtruth=rawshape*(snr/nominal);wt=white*(snr/nominal)
                    bandtruth=np.fft.irfft(np.fft.rfft((rawtruth-rawtruth.mean())*c['window'])*c['mask'],n=16384)
                    start=c['start'];rows.append((c['white']+wt)[start:start+N])
                    truths.append(bandtruth[start:start+N]);white_truths.append(wt[start:start+N]);original.append(rawtruth)
                    descriptors.append(dict(context=c['identity'],background=c['kind'],role=c['role'],
                        shape=f'{family}_{freq:g}_{width:g}',polarity=int(sign),shift_seconds=shift,nominal_snr=snr))
        x=np.array(rows);target=np.array(truths);wt=np.array(white_truths)
        v=np.broadcast_to(c['variance'],x.shape)
        tick=time.perf_counter();outputs=apply_denoisers(model,x,v);apply_time+=time.perf_counter()-tick
        floor,_,_,_=synthesize(wt,c['gain'],c['mask'],c['start'])
        for desc,recovered,true in zip(descriptors,floor,target):
            floors.append(desc|{'source_floor_relative_sqerr':metrics(recovered,true)['relative_sqerr']})
        for method,white_est in outputs.items():
            physical,_,lost,tail=synthesize(white_est,c['gain'],c['mask'],c['start'])
            for j,desc in enumerate(descriptors):
                pm=metrics(physical[j],target[j]);wm=metrics(white_est[j],wt[j])
                records.append(desc|dict(method=method,physical_relative_sqerr=pm['relative_sqerr'],
                    physical_mismatch=pm['mismatch'],physical_signed_gain=pm['signed_gain'],
                    white_relative_sqerr=wm['relative_sqerr'],white_mismatch=wm['mismatch'],
                    white_signed_gain=wm['signed_gain'],support_loss=float(lost[j]),tail_energy=float(tail[j])))
            if c['role']=='confirmation' and c['kind']=='real' and cnum==4:
                # First confirmation donor, first prescribedMorlet andSNR8; no visual selection.
                j=1;examples[method]=physical[j];examples['truth']=target[j];examples['noisy_white']=x[j]
                examples['white_truth']=wt[j]
        noise_input=c['white'][c['start']:c['start']+N][None,:]
        noise_out=apply_denoisers(model,noise_input,c['variance'][None,:])
        for method,value in noise_out.items():
            physical,_,_,_=synthesize(value,c['gain'],c['mask'],c['start'])
            records.append(dict(context=c['identity'],background=c['kind'],role=c['role'],shape='noise_only',
                polarity=0,shift_seconds=0.,nominal_snr=0.,method=method,
                physical_relative_sqerr='',physical_mismatch='',physical_signed_gain='',white_relative_sqerr='',
                white_mismatch='',white_signed_gain='',support_loss='',tail_energy='',
                noise_white_energy_ratio=float(np.sum(value*value)/np.sum(noise_input*noise_input)),
                noise_physical_energy=float(np.sum(physical*physical))))
        print('RECOVERY',c['role'],c['kind'],c['identity'],flush=True)
    # Paired overlap tests: remove background variation by differencing the extraction.
    overlap=[]
    for c in [v for v in ctx if v['role']=='confirmation']:
        x=[];signal_whites=[];labels=[]
        for si,(family,freq,width) in enumerate(SHAPES):
            rawg=analytic_waveform(family,freq,width,1.,.001137)
            wg=condition(rawg,c['gain'],c['window']);wg*=16/(np.linalg.norm(wg)/c['band_scale'])
            for ci,s in enumerate(cc):
                ws=condition(s,c['gain'],c['window'])
                for ratio in (1.,.5):
                    ss=ws*(16*ratio/(np.linalg.norm(ws)/c['band_scale']))
                    start=c['start'];x.extend([(c['white']+wg)[start:start+N],(c['white']+wg+ss)[start:start+N]])
                    signal_whites.append(ss[start:start+N]);labels.append(dict(context=c['identity'],background=c['kind'],
                        shape=f'{family}_{freq:g}',ccsn=ccnames[ci],signal_to_glitch_norm=ratio))
        inputs=np.array(x);v=np.broadcast_to(c['variance'],inputs.shape)
        outputs=apply_denoisers(model,inputs,v)
        for method,value in outputs.items():
            for j,label in enumerate(labels):
                delta=value[2*j+1]-value[2*j];s=signal_whites[j]
                overlap.append(label|dict(method=method,signal_absorption=float(delta@s/max(s@s,1e-300)),
                    removed_signal_relative_energy=float(delta@delta/max(s@s,1e-300))))
    fields=sorted(set().union(*(v.keys() for v in records)))
    with (outdir/'recovery.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(records)
    for name,values in [('source_floors.csv',floors),('overlap.csv',overlap)]:
        with (outdir/name).open('w',newline='') as f:
            w=csv.DictWriter(f,list(values[0]));w.writeheader();w.writerows(values)
    np.savez_compressed(outdir/'recovery_examples.npz',**examples)
    summaries=[]
    for role in ('calibration','confirmation'):
        for background in ('real','gaussian'):
            for method in sorted({v['method'] for v in records}):
                for snr in SNRS:
                    subset=[r for r in records if r['role']==role and r['background']==background and r['method']==method and r['nominal_snr']==snr]
                    summaries.append(dict(role=role,background=background,method=method,nominal_snr=snr,n=len(subset),
                        median_physical_sqerr=float(np.median([v['physical_relative_sqerr'] for v in subset])),
                        median_white_sqerr=float(np.median([v['white_relative_sqerr'] for v in subset])),
                        median_white_mismatch=float(np.median([v['white_mismatch'] for v in subset]))))
    meta=dict(status='known-truth development denoising control complete',denoiser_sha256=sha(outdir/'denoiser.npz'),
        noise_archive_sha256=sha(outdir/'calibration_noise.npz'),sources={p.name:sha(p) for p in (HERE/'PROTOCOL.md',HERE/'denoising.py',HERE/'recovery.py')},
        analytic_shapes=[dict(family=f,frequency=freq,width=width) for f,freq,width in SHAPES],snrs=list(SNRS),
        background_split='firsttwo perdetector calibration; lasttwo confirmation; paired generatedGaussian controls',
        contexts=[{k:v for k,v in c.items() if k in ('identity','index','role','kind','band_scale','start')} for c in ctx],
        ccsn_provenance=ccmeta,ccsn_names=ccnames,rows=len(records),overlap_rows=len(overlap),
        apply_all_methods_seconds=apply_time,total_seconds=time.perf_counter()-began,summary=summaries,
        scope='Known analytic truth in archived and Gaussian noise; no clean realglitch or broadpopulation claim')
    save_json(outdir/'recovery.json',meta)
    print('RECOVERY COMPLETE',len(records),'overlap',len(overlap),'seconds',meta['total_seconds'],flush=True)
    return meta


if __name__=='__main__':run()
