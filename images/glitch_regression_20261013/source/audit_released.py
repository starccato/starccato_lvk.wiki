"""Independent released empirical-bank and selected prior-free profile audit.

Only the frozen training/checkpoint control roles and historically exposed
development observations are permitted. No fit, output, prior or production
source is altered. All synthetic finite scores are numerically replayed;
saved real finite scores are independently aggregated into acceptance tables.
"""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import jax.numpy as jnp
import numpy as np
from scipy.linalg import toeplitz,solve_triangular
from scipy.signal.windows import tukey
from scipy.special import logsumexp
from scipy.stats import chi2

import audit_comparison as ref
from starccato_jax.vae import StarccatoVAE
from starccato_jax.vae.core.io import array_sha256

HERE=Path(__file__).resolve().parent;LVK=HERE.parents[1];ROOT=LVK.parent
OUT=LVK/'out_glitch_regression_20261013/released';BASE=LVK/'out_wdg_glitch_bank_20261013'
N,FS,NL=2048,4096,16384
SIGMA=1e-21*np.sqrt(407/FS);BINS=np.arange(150,401);SHIFTS=tuple(range(-16,17))
NAMES=('released_o2_gengli','released_o3_pca8')
EXACT={'released_o2_gengli':'4f7d590bfe5f23f07785fa6b16b68ed8115a8ad1e8333c87341b7731c27c9879',
       'released_o3_pca8':'b8b70912267e4853eea5dbda974bbdcb70b89474d6b87d651d8ecf872ddb75f5'}
sha,read,require,archive=ref.sha,ref.read,ref.require,ref.archive


def csvrows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def write(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')


def geometry():
    path=LVK/'studies/wgd_training_20261013/geometry.py'
    spec=importlib.util.spec_from_file_location('released_audit_geometry',path);gm=importlib.util.module_from_spec(spec);sys.modules[spec.name]=gm;spec.loader.exec_module(gm)
    geom=gm.TrainingGeometry.load(LVK/'out_wgd_training_20261013/geometry.npz')
    training=archive(LVK/'out_faithful_pca_vae/waveforms_train.npz',['x'])['x']
    checkpoint=archive(LVK/'out_faithful_pca_vae/waveforms_checkpoint_validation.npz',['x'])['x'][:1]
    selection=np.linspace(0,len(training)-1,32,dtype=int)
    signal=geom.native_to_source(training[selection])@geom.source_basis.T;signal/=np.sqrt(np.sum(signal*signal,axis=1)/FS)[:,None]
    truth_s=geom.native_to_source(checkpoint)[0]@geom.source_basis.T;truth_s/=np.sqrt(np.sum(truth_s*truth_s)/FS)
    t=(np.arange(N)-N//2)/FS;truth_g=np.exp(-.5*(t/.008)**2)*np.cos(2*np.pi*450*t+np.pi/3);truth_g/=np.sqrt(np.sum(truth_g*truth_g)/FS)
    phase=2*np.pi*BINS[:,None]*np.arange(N)[None,:]/N
    rows=np.r_[np.cos(phase),-np.sin(phase)]*tukey(N,.2);rows=(rows-rows.mean(axis=1,keepdims=True))/FS
    return signal,truth_s,truth_g,rows


def metric(long,short,rows):
    lag=np.fft.irfft(FS*long/2,n=NL)[:N];weights=np.tile(np.sqrt(4*(FS/N)/short[BINS]),2)
    cov=(rows@toeplitz(lag)@rows.T)*weights[:,None]*weights[None,:]
    return np.linalg.cholesky((cov+cov.T)/2),weights


def white(raw,rows,l,w):return solve_triangular(l,(np.atleast_2d(raw)@rows.T*w).T,lower=True).T
def feature(values,rows):return np.concatenate([ref.shift(values*SIGMA,j)@rows.T for j in SHIFTS])
def white_features(f,l,w):return solve_triangular(l,(f*w).T,lower=True).T
def evidence(t,d):
    q=np.einsum('ij,ij->i',t,t);b=t@d.T
    return logsumexp(.5*b*b/(1+q[:,None])-.5*np.log1p(q[:,None]),axis=0)-np.log(len(t))


def gaussian(psd,group,repeat):
    seed=int.from_bytes(hashlib.sha256(f'wdg_finite_bank_20261013/noise_group{group}_repeat{repeat}'.encode()).digest()[:4],'little')
    rng=np.random.default_rng(seed);f=np.zeros(NL//2+1,dtype=complex)
    f[1:-1]=np.sqrt(NL*FS*psd[1:-1]/4)*(rng.normal(size=NL//2-1)+1j*rng.normal(size=NL//2-1))
    f[0]=np.sqrt(NL*FS*psd[0]/2)*rng.normal();f[-1]=np.sqrt(NL*FS*psd[-1]/2)*rng.normal()
    return np.fft.irfft(f,n=NL)[NL//2-N//2:NL//2+N//2]


def run():
    began=time.perf_counter();plan=read(OUT/'released_score_plan.json');summary=read(OUT/'released_score_summary.json')
    provenance=read(OUT/'released_input_provenance.json');freeze=read(OUT/'released_input_freeze.json')
    paths=['released_score_plan.json','released_score_summary.json','released_input_freeze.json','released_input_provenance.json','released_training_shapes.npz',*summary['output_sha256']]
    preserved={str(OUT/p):sha(OUT/p) for p in paths};preserved[str(HERE/'released_compare.py')]=sha(HERE/'released_compare.py')
    require(summary['source_sha256']==sha(HERE/'released_compare.py')==plan['source_sha256'] and summary['plan_sha256']==sha(OUT/'released_score_plan.json'),'Released score source/plan changed')
    require(provenance['freeze_sha256']==sha(OUT/'released_input_freeze.json') and provenance['archive_sha256']==sha(OUT/'released_training_shapes.npz'),'Released generation input freeze changed')
    require(all(sha(OUT/name)==h for name,h in summary['output_sha256'].items()),'Released scalar output changed')
    require(all(sha(p)==h for p,h in freeze['decoder_sources'].items()),'Released callable source changed')
    require(all(sha(p)==h for p,h in summary['source_inputs'].items()),'Released score input changed')
    require(sha(LVK/'out_glitch_regression_20261013/scores.csv')==plan['reference_scores_sha256'],'Original signal score reference changed')
    a=archive(OUT/'released_training_shapes.npz',['event_ids','uniform_weights','old_standardized_training_cores',*NAMES,*[n+'__latents' for n in NAMES]])
    old=archive(Path(freeze['source_path']),['train','train_groups']);x=np.asarray(old['train'],dtype=float);g=old['train_groups'].astype(str)
    full=((x-x.mean(axis=1,keepdims=True))/x.std(axis=1,keepdims=True)).astype(np.float32)
    require(array_sha256(full)==freeze['full_standardized_training_hash']=='268472520dcc0fab872ea755b4ee2e5798c02ed5c60134e1a5d92bf988e73db9','Old standardized teacher differs')
    require(np.array_equal(g[::2],a['event_ids']) and np.array_equal(g[::2],g[1::2]) and np.array_equal(x[::2],-x[1::2]),'Released finite IDs/sign groups differ')
    require(np.array_equal(full[::2],a['old_standardized_training_cores']) and np.array_equal(a['uniform_weights'],np.full(97,1/97)),'Released finite inputs/weights differ')
    models={};input_checks=[]
    for entry in freeze['models']:
        tag=entry['tag'];require(sha(entry['model_path'])==entry['model_sha256']==EXACT[tag],'Exact released HDF5 identity differs')
        model=StarccatoVAE(str(Path(entry['model_path']).parent));models[tag]=model
        codes=np.asarray(model.encode_mean(jnp.asarray(full[::2],dtype=jnp.float32)));native=np.asarray(model.generate(jnp.asarray(codes,dtype=jnp.float32)))
        padded=ref.pad(native);require(np.array_equal(codes,a[tag+'__latents']) and np.array_equal(padded,a[tag]),'Released empirical generator replay differs')
        input_checks.append(dict(model=tag,model_sha256=EXACT[tag],codes_exact=True,padded_reconstruction_exact=True,finite_indices=97,
            saved_training_rows=entry['artifact_metadata']['training_data']['train_shape'][0],saved_validation_rows=entry['artifact_metadata']['training_data']['validation_shape'][0]))
    score_rows=csvrows('released_scores.csv');stat_rows=csvrows('released_statistics.csv');accept_rows=csvrows('released_acceptance.csv')
    scores={(r['case'],r['model']):float(r['logBF']) for r in score_rows}
    require(len(scores)==len(score_rows)==5186,'Released score roster differs')
    cases={r['case']:{k:v for k,v in r.items() if k not in ('model','logBF')} for r in score_rows}
    with (LVK/'out_glitch_regression_20261013/scores.csv').open() as f:original={(r['case'],r['model']):float(r['logBF']) for r in csv.DictReader(f)}
    require(len(cases)==2593 and all((case,n) in scores for case in cases for n in NAMES),'Released paired cases differ')
    stats={(case,n):original[(case,'signal__original')]-np.logaddexp(0.,scores[(case,n)])+np.log(2.) for case in cases for n in NAMES}
    stat_error=max(abs(stats[(r['case'],r['glitch_model'])]-float(r['statistic'])) for r in stat_rows)
    require(len(stat_rows)==5186 and stat_error<1e-9,'Released statistics differ')
    accepts=[];threshold_error=0.
    for r in accept_rows:
        n=r['glitch_model'];cal=[stats[(c,n)] for c,m in cases.items() if m['kind']=='noise' and m['role']=='calibration'];require(len(cal)==128,'Released calibration count differs')
        threshold=np.quantile(cal,.9,method='higher');threshold_error=max(threshold_error,abs(threshold-float(r['threshold'])))
        selected=[c for c,m in cases.items() if m['kind']==r['kind'] and m['role']==r['role'] and float(m['nominal_snr'])==float(r['nominal_snr'])]
        count=sum(stats[(c,n)]>threshold for c in selected);cal_count=sum(v>threshold for v in cal)
        require(count==int(r['accepted_as_signal']) and len(selected)==int(r['trials']) and cal_count==int(r['calibration_accepts'])<=12,'Released acceptance differs')
        accepts.append(dict(model=n,kind=r['kind'],role=r['role'],nominal_snr=float(r['nominal_snr']),accepted=int(count),trials=len(selected),calibration_accepts=int(cal_count)))
    require(len(accept_rows)==24 and threshold_error<1e-9 and summary['original_signal_replay_max_error']==0.,'Threshold or reported signal replay differs')
    prior_rows=csvrows('released_encoded_prior_diagnostic.csv');prior_error=0.;priors=[]
    for r in prior_rows:
        z=a[r['model']+'__latents'].astype(float);r2=np.einsum('ij,ij->i',z,z)
        values=dict(norm_median=float(np.median(np.sqrt(r2))),norm_max=float(np.sqrt(r2).max()),
            fraction_above_Normal5_radial99percent=float(np.mean(chi2.sf(r2,5)<.01)),standard_Normal_logdensity_median=float(np.median(-r2/2-2.5*np.log(2*np.pi))))
        prior_error=max(prior_error,max(abs(v-float(r[k])) for k,v in values.items()));require(int(r['latent_count'])==97 and int(r['normal_prior_dimension'])==5,'Encoded prior roster differs')
        priors.append(dict(model=r['model'],**values))
    require(len(prior_rows)==2 and prior_error<1e-10,'Encoded-prior diagnostic differs')

    signal,truth_s,truth_g,rows=geometry();features={n:feature(a[n],rows) for n in NAMES};features['signal__original']=feature(signal,rows)
    psd=archive(BASE/'calibration_noise.npz',['psd_short','psd_long'])
    coverage=csvrows('released_coverage.csv');coverage_lookup={(int(r['psd_group']),r['truth'],r['model']):float(r['best_absolute_overlap']) for r in coverage}
    coverage_error=synthetic_error=signal_error=0.;geometry_rows=[];synthetic_count=0
    for group in range(8):
        l,w=metric(psd['psd_long'][group],psd['psd_short'][group],rows)
        fwhite={n:white_features(f,l,w) for n,f in features.items()}
        shifted_s=ref.shift(truth_s,7);shifted_g=ref.shift(truth_g,-5)
        ns=np.linalg.norm(white(shifted_s,rows,l,w)[0]);ng=np.linalg.norm(white(shifted_g,rows,l,w)[0])
        observations=[];labels=[]
        for repeat in range(32):
            noise=gaussian(psd['psd_long'][group],group,repeat);observations.append(noise);labels.append(f'gaussian_p{group}_r{repeat}_noise')
            for snr in (6,10,20):
                sig=shifted_s*((-1 if repeat%2 else 1)*snr/ns);glitch=shifted_g*((-1 if (repeat//2)%2 else 1)*snr/ng)
                for kind,added in (('signal',sig),('glitch',glitch),('overlap',sig+glitch)):
                    observations.append(noise+added);labels.append(f'gaussian_p{group}_r{repeat}_{kind}{snr}')
        observed=white(np.asarray(observations),rows,l,w)
        for n in (*NAMES,'signal__original'):
            actual=evidence(fwhite[n],observed)
            expected=np.array([original[(c,n)] if n=='signal__original' else scores[(c,n)] for c in labels])
            error=float(np.max(abs(actual-expected)))
            if n=='signal__original':signal_error=max(signal_error,error)
            else:synthetic_error=max(synthetic_error,error);synthetic_count+=len(actual)
        for label,truth,arrival in (('analytic_glitch',truth_g,-5),('CCSN',truth_s,7)):
            target=white(ref.shift(truth*SIGMA,arrival),rows,l,w)[0]
            for n,t in fwhite.items():
                overlap=float(np.max(abs(t@target)/(np.linalg.norm(t,axis=1)*np.linalg.norm(target))))
                coverage_error=max(coverage_error,abs(overlap-coverage_lookup[(group,label,n)]))
                geometry_rows.append(dict(psd_group=group,truth=label,model=n,best_absolute_overlap=overlap))
        print('RELEASED_AUDIT_GROUP',group,flush=True)
    require(len(coverage)==48 and coverage_error<1e-8 and synthetic_count==5120 and max(synthetic_error,signal_error)<.01,'Independent released geometry/synthetic finite evidence differs')

    profile_report=None
    if (OUT/'continuous_fit_summary.json').exists():
        profile_summary=read(OUT/'continuous_fit_summary.json');profile_plan=read(OUT/'continuous_fit_plan.json')
        fit_rows=csvrows('continuous_fits.csv');starts=csvrows('continuous_fit_starts.csv')
        require(profile_summary['completed']==52 and len(fit_rows)==52 and len(starts)==416,'Continuous profile roster differs')
        require(all(sha(p)==h for p,h in profile_summary['source_and_input_hashes'].items()) and all(sha(OUT/p)==h for p,h in profile_summary['output_hashes'].items()),'Prior-free fit frozen artifacts changed')
        first_real=next(r['case'] for r in fit_rows if r['case']!='clean_450Hz_pulse');selected_cases={'clean_450Hz_pulse',first_real}
        pred_path=OUT/'continuous_fit_predictions.npz';selected=[r for r in fit_rows if r['case'] in selected_cases]
        keys=[r['model']+'__'+r['case']+'__'+suffix for r in selected for suffix in ('latent','native512')]
        preds=archive(pred_path,keys);real=archive(BASE/'prepared.npz',['event_ids','roles','raw_frame','psd_short','psd_long'])
        residual_checks=[];max_profile_error=0.
        for r in selected:
            case,n=r['case'],r['model'];z=preds[n+'__'+case+'__latent'];generated=np.asarray(models[n].generate(jnp.asarray(z,dtype=jnp.float32)[None,:]))[0].astype(float)
            require(np.array_equal(generated,preds[n+'__'+case+'__native512']),'Selected prior-free generated waveform differs')
            if case=='clean_450Hz_pulse':raw=ref.shift(truth_g*SIGMA,-5);short,long=psd['psd_short'][0],psd['psd_long'][0]
            else:
                ix=np.flatnonzero(real['event_ids']==case.removeprefix('observed_'));require(len(ix)==1 and real['roles'][ix[0]]=='validation','Representative real role differs');ix=int(ix[0])
                raw=real['raw_frame'][ix];short,long=real['psd_short'][ix],real['psd_long'][ix]
            l,w=metric(long,short,rows);d=white(raw,rows,l,w)[0];template=ref.shift(ref.pad(generated[None,:])[0]*SIGMA,int(r['selected_shift_samples']));y=white(template,rows,l,w)[0]
            q=float(y@y);b=float(y@d);amplitude=b/q;residual=d-amplitude*y
            profile=float(.5*(d@d-residual@residual));formula=float(b*b/(2*q));cached=float(r['profile_loglikelihood_ratio'])
            error=max(abs(profile-formula),abs(profile-cached));max_profile_error=max(max_profile_error,error)
            residual_checks.append(dict(case=case,model=n,profile_delta_lnL_by_residual=profile,profile_formula=formula,published_profile=cached,
                max_absolute_profile_error=error,signed_amplitude_mle_sigma=amplitude,amplitude_sigma_replay_error=abs(amplitude-float(r['signed_amplitude_mle_sigma']))))
        require(max_profile_error<.01,'Independent residual/profile likelihood gate failed')
        gradient_warnings=[dict(model=c['model'],finite_difference=c['fixed_arrival_native_jax_gradient_finite_difference']) for c in profile_summary['controls'] if 'fixed_arrival_native_jax_gradient_finite_difference' in c]
        profile_report=dict(selected_residual_checks=residual_checks,max_profile_loglikelihood_error=max_profile_error,
            full_completed_roster=52,all_starts_retained=416,original_gradient_diagnostics=gradient_warnings,
            gradient_pass_claim=False,O2_float32_gradient_mismatch_warning_preserved=True,
            interpretation='Unrestricted signed amplitude profile and bounded nonconvex latent optimization; not amplitude-marginal or continuous-prior evidence',
            source_sha256=sha(HERE/'released_fits.py'),summary_sha256=sha(OUT/'continuous_fit_summary.json'),plan_sha256=sha(OUT/'continuous_fit_plan.json'))
    require(all(sha(p)==h for p,h in preserved.items()),'Existing released finite outputs changed during audit')
    report=dict(status='PASS',audit_source_sha256=sha(__file__),preserved_inputs=preserved,exact_released_input_checks=input_checks,
        scalar_replay=dict(score_rows=5186,statistic_rows=5186,acceptance_rows=24,statistic_max_absolute_error=stat_error,
            threshold_max_absolute_error=threshold_error,original_signal_recorded_exact_replay=0.,acceptance=accepts,
            encoded_prior_max_absolute_error=prior_error,encoded_prior_diagnostics=priors),
        independent_geometry_and_synthetic_replay=dict(covariance='Dense native4s Toeplitz, independent direct sinusoid/mean/Tukey map',coverage_rows=48,
            coverage_max_absolute_error=coverage_error,coverage=geometry_rows,synthetic_released_score_rows=synthetic_count,
            synthetic_released_logBF_max_absolute_error=synthetic_error,synthetic_signal_logBF_max_absolute_error=signal_error,required_logBF_gate=.01),
        selected_prior_free_profile_audit=profile_report,existing_outputs_and_models_unchanged=True,no_final_or_evaluation_reads=True,
        real_observation_scope='Historically exposed25 validation scores aggregated; representative first validation event replayed for profile residual only',
        limitations=['97 empirical codes are a different prior from released continuous Normal latent distribution',
            'The Gaussian amplitude and33 arrivals are the current diagnostic priors,not restored historical LogNormal/BCR priors',
            'Real finite evidences were not all numerically rerun; synthetic evidences and acceptance aggregation are independently replayed',
            'Profile optimization remains a best-found lower bound with the recorded float32 gradient warning'],elapsed_seconds=time.perf_counter()-began)
    write('independent_released_audit.json',report)
    print('INDEPENDENT_RELEASED_AUDIT_PASS',synthetic_error,coverage_error,flush=True)


if __name__=='__main__':run()
