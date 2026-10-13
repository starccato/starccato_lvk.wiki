"""Frozen existing-model development inference, independently paired domains."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
from scipy.signal.windows import tukey
from scipy.special import ndtri, logsumexp
from wdm_transform import TimeSeries

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO))
from studies.faithful_pilot.likelihood import response
from geometry import Geometry, fractional_delay, independent_pack, affine_gaussian_log_bayes_factor
from model_adapters import load_models, sha
from targets import Target, source_columns, physical_raw, FS, N, SIGMA_H

OUT=REPO/'out_wgd_inference_20261012'
DOMAINS=('fourier','gaussian')
DETECTORS=('H1','L1')

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def seed(label):return int.from_bytes(hashlib.sha256(label.encode()).digest()[:4],'little')

def antenna(gps,kind,label):
    rng=np.random.default_rng(seed(label))
    for attempt in range(20000):
        sky=dict(ra=float(rng.uniform(0,2*np.pi)),dec=float(np.arcsin(rng.uniform(-1,1))),psi=float(rng.uniform(0,np.pi)),arrival=.003173)
        r=response(gps,sky)
        for v in r.values():v['factor']=v['plus_zero']*np.cos(2*sky['psi'])+v['plus_quarter']*np.sin(2*sky['psi'])
        p=np.array([r[d]['factor']**2 for d in DETECTORS]);fraction=float(p.min()/p.sum())
        if p.sum()>.08 and ((kind=='balanced' and fraction>=.2) or (kind=='weak' and fraction<=.01)):
            return dict(sky=sky,response=r,geometry_power_fraction_min=fraction,selection_attempt=attempt,selection='Antenna factors only; no observed strain or model scoring')
    raise RuntimeError('Geometry-only sky selection cap exceeded')

def observe(geom,data):
    spectrum=np.fft.rfft((data-data.mean())*geom.window)/FS
    y=np.r_[spectrum[geom.bins].real*np.sqrt(geom.weight),spectrum[geom.bins].imag*np.sqrt(geom.weight)]
    white=solve_triangular(geom.chol_fourier,y,lower=True)
    w=TimeSeries(geom.embed_independent@white,dt=1/FS,backend='jax').to_wdm(nt=geom.nt,window='gaussian',nu=geom.nu,support=geom.support)
    raw=np.asarray(independent_pack(w.coeffs,jnp))[0]/np.sqrt(N)
    return white,geom.gaussian_reduction@raw

def prepare():
    """Freeze all cases before calling any waveform-model likelihood."""
    OUT.mkdir(exist_ok=True)
    inventory=json.loads((OUT/'input_inventory.json').read_text())
    src=inventory['waveform_sources']['evidence_validation']
    if sha(src['path'])!=src['sha256']:raise ValueError('Development source hash changed')
    with np.load(src['path'],allow_pickle=False) as z:
        keys=list(z);print('Source keys',keys,flush=True)
        waves=np.asarray(z['x']);grid=np.asarray(z['time'])
    arrays={};cases=[];geometry_audits=[];normalization_checks=[]
    bins=np.arange(150,401) # 300--800 Hz inclusive, df=2Hz
    for episode in inventory['episodes']:
        if sha(episode['path'])!=episode['sha256']:raise ValueError('Episode hash changed')
        skies={k:antenna(episode['virtual_gps'],k,episode['id']+'/'+k) for k in ('balanced','weak')}
        truth=np.asarray(physical_raw(jnp.asarray(waves[episode['waveform']['row']][None,:])))[0]
        with np.load(episode['path'],allow_pickle=False) as archive:
            for category in ('noise','glitch'):
                geoms={};frames={};cols={};gcoords={};scoords={k:{} for k in skies}
                for det in DETECTORS:
                    donor=next(d for d in episode['donors'] if d['category']==category and d['detector']==det)
                    center=int(round((donor['source_gps']-donor['t0'])*FS));start=center-N//2
                    frames[det]=np.asarray(archive[donor['full_strain_key']][start:start+N],dtype=float)
                    psd0=np.asarray(archive[donor['psd_key']],dtype=float)
                    psd=np.interp(np.fft.rfftfreq(N,1/FS),np.fft.rfftfreq(2*(len(psd0)-1),1/FS),psd0)
                    origin=(donor['t0']-donor['source_gps'])+start/FS
                    geom=Geometry.from_time_data(frames[det],psd,bins,fs=FS,nt=64,frame_start_seconds=origin)
                    geoms[det]=geom;cols[det]=source_columns(geom,grid)
                    gc=source_columns(geom,(np.arange(512)-256)/FS)
                    gcoords[det]={dom:geom.coordinates(gc,0,domain=dom)*SIGMA_H for dom in DOMAINS}
                    geometry_audits.append(dict(episode=episode['id'],category=category,detector=det,donor=donor,frame_start_seconds=origin,**geom.audit))
                    norm=float(np.sum((cols[det].columns@truth)**2)/FS)
                    normalization_checks.append(dict(episode=episode['id'],category=category,detector=det,complete_source_hrss_squared=norm))
                    for sky_kind,skyrecord in skies.items():
                        r=skyrecord['response'][det];delay=skyrecord['sky']['arrival']+r['delay']
                        scoords[sky_kind][det]={dom:geom.coordinates(cols[det],delay,domain=dom)*SIGMA_H*r['factor'] for dom in DOMAINS}
                specs=[('noise',0,'balanced'),('signal4',4,'balanced'),('signal8',8,'balanced'),('signal16',16,'weak')] if category=='noise' else [('blip',0,'balanced'),('signal8_blip',8,'balanced')]
                for kind,snr,sky_kind in specs:
                    name=episode['id']+'__'+kind;skyrecord=skies[sky_kind]
                    unit_snr_squared=sum(np.sum((scoords[sky_kind][d]['fourier']@truth)**2) for d in DETECTORS)
                    amplitude=float(snr/np.sqrt(unit_snr_squared)) if snr else 0.
                    dd={};parity={};injection_checks={}
                    for det in DETECTORS:
                        geom=geoms[det];r=skyrecord['response'][det]
                        # Full column matrix times native truth, then the common physical amplitude.
                        injection=fractional_delay(cols[det].columns@truth,skyrecord['sky']['arrival']+r['delay']+cols[det].offset_seconds,FS)[:,0]*SIGMA_H*r['factor']*amplitude
                        frame=frames[det]+injection
                        f,g=observe(geom,frame)
                        key=name+'__'+det
                        arrays[key+'__data_fourier']=f;arrays[key+'__data_gaussian']=g
                        arrays[key+'__truth_observed']=scoords[sky_kind][det]['fourier']@truth*amplitude
                        for dom in DOMAINS:
                            arrays[key+'__signal_'+dom]=scoords[sky_kind][det][dom]
                            arrays[key+'__glitch_'+dom]=gcoords[det][dom]
                        dd[det]=float(f@f);parity[det]=float(np.max(abs(f-g)))
                        injection_checks[det]=float(np.max(abs((f-geom.observed_fourier)-arrays[key+'__truth_observed'])))
                    arrays[name+'__truth_native']=truth*SIGMA_H*amplitude
                    cases.append(dict(name=name,episode=episode['id'],kind=kind,host=episode['host'],category=category,nominal_network_snr=snr,
                        injected_dimensionless_amplitude=amplitude,injected_hrss=SIGMA_H*amplitude,waveform=episode['waveform'],geometry=skyrecord,
                        data_dd=dd,data_dd_over_rank={d:dd[d]/502 for d in DETECTORS},supported_domain_data_max_error=parity,
                        injection_coordinate_max_error=injection_checks,virtual_gps=episode['virtual_gps'],donors=[d for d in episode['donors'] if d['category']==category]))
                    print('PREPARED',name,'dd',dd,flush=True)
    np.savez_compressed(OUT/'prepared.npz',**arrays)
    write(OUT/'cases.json',dict(cases=cases,geometry_audits=geometry_audits,physical_normalization_checks=normalization_checks,
        no_final_or_evaluation_data_access=True,protocol_sha256=sha(HERE/'PROTOCOL.md'),prepared_sha256=sha(OUT/'prepared.npz'),
        inventory_sha256=sha(OUT/'input_inventory.json'),source_sha256=src['sha256']))

def target_arrays(case,arrays,role,host=None):
    name=case['name'];coords={d:[] for d in DOMAINS};data={d:[] for d in DOMAINS}
    for det in DETECTORS:
        key=name+'__'+det
        for dom in DOMAINS:
            s=arrays[key+'__signal_'+dom];g=arrays[key+'__glitch_'+dom]
            if role=='signal':c=s
            elif role=='glitch':c=g if det==host else np.zeros_like(g)
            elif role=='signal_glitch':c=np.concatenate([s,g if det==host else np.zeros_like(g)],axis=1)
            else:raise ValueError(role)
            coords[dom].append(c);data[dom].append(arrays[key+'__data_'+dom])
    return coords,data

def make_target(case,models,arrays,role,host=None):
    coords,data=target_arrays(case,arrays,role,host)
    return Target(models,coords,data,name=case['name'],role=role)

def target_specs(case,models):
    signal=[m for m in models if m.role=='signal'];glitch=[m for m in models if m.role=='glitch']
    for m in signal:yield m.name,'signal',None,[m]
    for host in DETECTORS:
        for m in glitch:yield m.name+'__'+host,'glitch',host,[m]
    if case['kind']=='signal8_blip':
        g=next(m for m in glitch if m.name=='grouped_o3a_pca8')
        for m in signal:yield m.name+'__plus_glitch_pca8','signal_glitch',case['host'],[m,g]

def posterior_summary(target,case,z_by_domain,directory):
    records={};arrays={}
    for domain,z in z_by_domain.items():
        amp,waves=target.posterior(z,domain,seed=seed(case['name']+'/'+target.models[0].name+'/amplitude'))
        arrays[domain+'_amplitudes']=amp
        record=dict(dimensionless_amplitude_quantiles=np.quantile(amp,[.05,.5,.95],axis=0).T.tolist(),
            abs_hrss_quantiles=np.quantile(abs(amp)*SIGMA_H,[.05,.5,.95],axis=0).T.tolist())
        for k,wave in enumerate(waves):
            window=tukey(wave.shape[-1],.2);p=wave*window
            arrays[domain+f'_wave_component{k}_quantiles']=np.quantile(p,[.05,.5,.95],axis=0)
            median=np.median(p,axis=0)
            record[f'component{k}_median_wave_hrss']=float(np.sqrt((np.sum(median**2)-(median@((-1.)**np.arange(len(median))))**2/N)/FS))
        record['waveform_quantile_convention']='Local-tapered native sample quantiles before full-frame Nyquist projection and delay; median h_rss includes exact global Nyquist energy correction.'
        records[domain]=record
    np.savez_compressed(directory/'posterior_physical.npz',**arrays)
    write(directory/'posterior_summary.json',records)
    return records

def infer(case_filter=None,model_filter=None):
    from importance import run_importance
    cases=json.loads((OUT/'cases.json').read_text())['cases'];models=list(load_models().values())
    with np.load(OUT/'prepared.npz',allow_pickle=False) as arrays:
        for case in cases:
            if case_filter and case_filter not in case['name']:continue
            for label,role,host,selected in target_specs(case,models):
                if model_filter and model_filter not in label:continue
                directory=OUT/'inference'/case['name']/label
                started=time.perf_counter();print('START',case['name'],label,flush=True)
                try:
                    target=make_target(case,selected,arrays,role,host)
                    if (directory/'complete.json').exists():
                        previous=json.loads((directory/'result.json').read_text())
                        identity=previous['identity']
                        from importance import _identity, Config
                        if identity!=_identity(target,case['name'],label,Config()):
                            raise ValueError('Completed result no longer matches current source, protocol or inputs; preserve it in an attempt directory')
                        del target;jax.clear_caches();continue
                    write(directory/'target.json',target.metadata())
                    result,z=run_importance(target,case['name'],label,directory)
                    posterior=posterior_summary(target,case,z,directory) if all(len(v) for v in z.values()) else None
                    write(directory/'complete.json',dict(case=case['name'],model=label,role=role,host=host,
                        seconds_total=time.perf_counter()-started,result=result,posterior=posterior,status=result['status']))
                    print('DONE',case['name'],label,'seconds',round(time.perf_counter()-started,2),flush=True)
                    del target;jax.clear_caches()
                except Exception as exc:
                    write(directory/'error.json',dict(case=case['name'],model=label,error=repr(exc),seconds=time.perf_counter()-started))
                    raise

def references(case_filter,model_filter,nlive=1500,maxcall=250000):
    """Independent nested sampling of exactly the same main target."""
    import dynesty
    cases=json.loads((OUT/'cases.json').read_text())['cases'];models=list(load_models().values())
    with np.load(OUT/'prepared.npz',allow_pickle=False) as arrays:
        for case in cases:
            if case_filter not in case['name']:continue
            for label,role,host,selected in target_specs(case,models):
                if label!=model_filter:continue
                target=make_target(case,selected,arrays,role,host)
                for repeat in (0,1):
                    path=OUT/'references'/case['name']/(label+f'__n{nlive}_r{repeat}.json')
                    if path.exists():continue
                    print('REFERENCE',case['name'],label,repeat,flush=True);start=time.perf_counter()
                    target.scalar_loglike(np.zeros(target.dimension))
                    sampler=dynesty.NestedSampler(target.scalar_loglike,lambda u:ndtri(np.clip(u,1e-14,1-1e-14)),target.dimension,
                        nlive=nlive,bound='multi',sample='rwalk',rstate=np.random.default_rng(seed(case['name']+label+'/reference/'+str(repeat))))
                    sampler.run_nested(dlogz=.02,maxcall=maxcall,print_progress=False)
                    r=sampler.results
                    write(path,dict(case=case['name'],model=label,domain='fourier',same_target=True,repeat=repeat,nlive=nlive,maxcall=maxcall,
                        log_bayes_factor=float(r.logz[-1]),logz_error=float(r.logzerr[-1]),calls=int(np.sum(r.ncall)),
                        seconds=time.perf_counter()-start,budget_limited=bool(np.sum(r.ncall)>=maxcall),
                        information=float(r.information[-1]),reference_precision_gate=bool(r.logzerr[-1]<.05 and np.sum(r.ncall)<maxcall)))
                    print('REFERENCE_DONE',path.name,float(r.logz[-1]),float(r.logzerr[-1]),flush=True)

def analytic_controls():
    cases=json.loads((OUT/'cases.json').read_text())['cases'];models=list(load_models().values());records=[]
    with np.load(OUT/'prepared.npz',allow_pickle=False) as arrays:
        for case in cases:
            for m in models:
                if m.family!='pca_gaussian' or m.role!='signal':continue
                z=np.r_[np.zeros((1,m.latent_dimension)),np.eye(m.latent_dimension)]
                raw=np.asarray(m.generate(jnp.asarray(z)));native=np.c_[raw[0],(raw[1:]-raw[0]).T]
                values={}
                for dom in DOMAINS:
                    columns=np.concatenate([arrays[case['name']+'__'+det+'__signal_'+dom]@native for det in DETECTORS])
                    data=np.concatenate([arrays[case['name']+'__'+det+'__data_'+dom] for det in DETECTORS])
                    b=columns.T@data;g=columns.T@columns
                    fast=float(affine_gaussian_log_bayes_factor(b,g))
                    residual=data-columns[:,0];basis=columns[:,1:]
                    precision=np.eye(m.latent_dimension)+basis.T@basis;chol=np.linalg.cholesky(precision)
                    proj=solve_triangular(chol,basis.T@residual,lower=True)
                    independent=-.5*(residual@residual-data@data)+.5*proj@proj-np.log(chol.diagonal()).sum()
                    values[dom]=fast
                    records.append(dict(case=case['name'],model=m.name,domain=dom,log_bayes_factor=fast,independent_reference_error=abs(fast-independent),
                        target='Separate native-linear Gaussian coefficient integral at fixed amplitude, no per-draw normalization; not the main inference target'))
                records.append(dict(case=case['name'],model=m.name,domain_parity_error=abs(values['fourier']-values['gaussian'])))
    write(OUT/'native_pca_controls.json',dict(records=records,passed=bool(max(r.get('independent_reference_error',r.get('domain_parity_error',0)) for r in records)<1e-8)))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','infer','reference','controls']);parser.add_argument('--case');parser.add_argument('--model');parser.add_argument('--nlive',type=int,default=1500);parser.add_argument('--maxcall',type=int,default=250000);args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='infer':infer(args.case,args.model)
    elif args.action=='reference':references(args.case,args.model,args.nlive,args.maxcall)
    else:analytic_controls()
if __name__=='__main__':main()
