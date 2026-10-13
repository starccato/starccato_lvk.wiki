"""Independent fixed shared-Gaussian amplitude-width diagnostic audit."""
from __future__ import annotations
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp

import audit_released as r

OUT,BASE,LVK=r.OUT,r.BASE,r.LVK
WIDTHS=(1.,10.,100.,1000.)
NAMES=('released_o2_gengli','released_o3_pca8','new_global_original','new_local_original',
       'old_grouped_pca8_reconstruction','old_grouped_vae5_reconstruction')
SIGNAL='signal__original'


def rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))


def quadrature(b,g,c):
    precision=g+1/(c*c);mu=b/precision;sd=1/np.sqrt(precision);peak=b*b/(2*precision)
    # Integrate the original likelihood and normalized Normal prior in a
    # posterior-centered variable. Its Jacobian sd/c remains explicit.
    def value(u):
        a=mu+sd*u
        return np.exp(a*b-.5*g*a*a-.5*(a/c)**2-peak)/np.sqrt(2*np.pi)
    integral,error=quad(value,-12,12,epsabs=1e-11,epsrel=1e-11)
    actual=peak+np.log(sd/c)+np.log(integral)
    formula=.5*b*b/(g+1/(c*c))-.5*np.log1p(c*c*g)
    return abs(actual-formula),error


def run():
    started=time.perf_counter();plan=r.read(OUT/'amplitude_width_plan.json');summary=r.read(OUT/'amplitude_width_summary.json')
    r.require(tuple(plan['widths'])==WIDTHS and tuple(plan['glitch_models'])==NAMES and plan['signal_model']==SIGNAL,'Fixed shared width/model roster differs')
    r.require(summary['plan_sha256']==r.sha(OUT/'amplitude_width_plan.json') and summary['source_sha256']==r.sha(r.HERE/'released_widths.py')==plan['source_sha256'],'Width source/freeze changed')
    r.require(all(r.sha(p)==h for p,h in plan['inputs'].items()) and all(r.sha(p)==h for p,h in plan['reference_scores'].items()),'Frozen model/reference input changed')
    r.require(all(r.sha(OUT/name)==h for name,h in summary['output_sha256'].items()) and all(r.sha(p)==h for p,h in summary['source_inputs'].items()),'Declared width inputs/outputs changed')
    preserved={str(OUT/name):r.sha(OUT/name) for name in ('amplitude_width_plan.json','amplitude_width_summary.json',*summary['output_sha256'])}
    preserved[str(r.HERE/'released_widths.py')]=r.sha(r.HERE/'released_widths.py')
    score_rows=rows('amplitude_width_scores.csv');statistics=rows('amplitude_width_statistics.csv');acceptance=rows('amplitude_width_acceptance.csv')
    scores={(x['case'],x['model'],float(x['width_multiplier'])):float(x['logBF']) for x in score_rows}
    r.require(len(scores)==len(score_rows)==72604 and np.isfinite(list(scores.values())).all(),'Width score rows missing/duplicate/nonfinite')
    cases={x['case']:{k:v for k,v in x.items() if k not in ('model','width_multiplier','logBF')} for x in score_rows}
    r.require(len(cases)==2593 and all((case,model,c) in scores for case in cases for model in (*NAMES,SIGNAL) for c in WIDTHS),'Paired width-case roster differs')
    reference={}
    for path in plan['reference_scores']:
        with Path(path).open() as f:reference.update({(x['case'],x['model']):float(x['logBF']) for x in csv.DictReader(f)})
    width1_error=max(abs(scores[(case,model,1.)]-reference[(case,model)]) for case in cases for model in (*NAMES,SIGNAL))
    r.require(width1_error==summary['width1_replay_max_error']==0. and summary['width1_replay_rows']==18151,'Width1 reference differs')
    stats={(case,model,c):scores[(case,SIGNAL,c)]-np.logaddexp(0.,scores[(case,model,c)])+np.log(2.) for case in cases for model in NAMES for c in WIDTHS}
    stat_error=max(abs(stats[(x['case'],x['glitch_model'],float(x['width_multiplier']))]-float(x['statistic'])) for x in statistics)
    r.require(len(statistics)==62232 and stat_error<1e-9,'Width scalar statistics differ')
    accepted=[];threshold_error=0.
    for x in acceptance:
        model=x['glitch_model'];width=float(x['width_multiplier'])
        calibration=[stats[(case,model,width)] for case,m in cases.items() if m['kind']=='noise' and m['role']=='calibration']
        r.require(len(calibration)==128,'Width calibration roster differs')
        threshold=float(np.quantile(calibration,.9,method='higher'));threshold_error=max(threshold_error,abs(threshold-float(x['threshold'])))
        selection=[case for case,m in cases.items() if m['kind']==x['kind'] and m['role']==x['role'] and float(m['nominal_snr'])==float(x['nominal_snr'])]
        count=sum(stats[(case,model,width)]>threshold for case in selection);cal=sum(v>threshold for v in calibration)
        r.require(count==int(x['accepted_as_signal']) and len(selection)==int(x['trials']) and cal==int(x['calibration_accepts'])<=12,'Width acceptance/strict threshold differs')
        accepted.append(dict(model=model,width_multiplier=width,kind=x['kind'],nominal_snr=float(x['nominal_snr']),role=x['role'],accepted=int(count),trials=len(selection),calibration_accepts=int(cal)))
    r.require(len(acceptance)==288 and threshold_error<1e-9,'Width acceptance roster differs')
    profiles=rows('amplitude_width_profiles.csv');profile_summary=rows('amplitude_width_profile_summary.csv')
    r.require(len(profiles)==175 and len(profile_summary)==7,'Finite amplitude-profile summaries incomplete')
    profile_summary_error=0.
    for x in profile_summary:
        sub=[v for v in profiles if v['model']==x['model']];r.require(len(sub)==int(x['count'])==25,'Finite profile model count differs')
        actual=[np.median([abs(float(v['best_profile_amplitude_sigma'])) for v in sub]),np.median([float(v['best_absolute_overlap']) for v in sub])]
        expected=[float(x['absolute_amplitude_sigma_median']),float(x['best_absolute_overlap_median'])]
        profile_summary_error=max(profile_summary_error,float(np.max(abs(np.asarray(actual)-expected))))
    r.require(profile_summary_error<1e-12,'Finite profile scalar aggregation differs')
    toy=[quadrature(b,g,c)[0] for b,g in ((0.,0.),(.3,.7),(8.,12.),(40.,1000.)) for c in WIDTHS]
    actual_quad=[]
    for x in profiles:
        g=float(x['template_squared_snr_at_sigma']);b=g*float(x['best_profile_amplitude_sigma'])
        actual_quad.extend(quadrature(b,g,c)[0] for c in WIDTHS)
    r.require(max(toy+actual_quad)<.01,'Proper normalized Gaussian amplitude quadrature failed')

    # Replay every score with independent dense native covariance and normalized
    # posterior-width formula. No scoring helper or width_terms is called.
    released=r.archive(OUT/'released_training_shapes.npz',list(r.NAMES))
    comparative=r.archive(LVK/'out_glitch_regression_20261013/comparison_training_shapes.npz',[n for n in NAMES if n not in r.NAMES])
    shapes={**released,**comparative};signal,truth_s,truth_g,operator=r.geometry();shapes[SIGNAL]=signal
    features={n:r.feature(v,operator) for n,v in shapes.items()}
    noise=r.archive(BASE/'calibration_noise.npz',['psd_short','psd_long','raw_frame','ids'])
    data=r.archive(BASE/'prepared.npz',['roles','event_ids','raw_frame','psd_short','psd_long'])
    count=0;score_error=0.;context_errors=[]
    def check(raw,labels,long,short,context):
        nonlocal count,score_error
        l,w=r.metric(long,short,operator);observed=r.white(raw,operator,l,w)
        worst=0.
        for n,f in features.items():
            t=r.white_features(f,l,w);g=np.einsum('ij,ij->i',t,t);b=t@observed.T
            for c in WIDTHS:
                # Precision is1/c²+g, and Normal prior normalization is retained.
                terms=b*b/(2*(g[:,None]+1/(c*c)))-.5*np.log1p(c*c*g[:,None])
                values=logsumexp(terms,axis=0)-np.log(len(t))
                expected=np.array([scores[(case,n,c)] for case in labels]);error=float(np.max(abs(values-expected)))
                worst=max(worst,error);count+=len(values)
        score_error=max(score_error,worst);context_errors.append(dict(context=context,max_logBF_error_nats=worst))
    for group in range(8):
        long,short=noise['psd_long'][group],noise['psd_short'][group];l,w=r.metric(long,short,operator)
        ss=r.ref.shift(truth_s,7);gg=r.ref.shift(truth_g,-5);ns=np.linalg.norm(r.white(ss,operator,l,w)[0]);ng=np.linalg.norm(r.white(gg,operator,l,w)[0])
        raw=[];labels=[]
        for repeat in range(32):
            realization=r.gaussian(long,group,repeat);raw.append(realization);labels.append(f'gaussian_p{group}_r{repeat}_noise')
            for snr in (6,10,20):
                sig=ss*((-1 if repeat%2 else 1)*snr/ns);glitch=gg*((-1 if (repeat//2)%2 else 1)*snr/ng)
                for kind,v in (('signal',sig),('glitch',glitch),('overlap',sig+glitch)):
                    raw.append(realization+v);labels.append(f'gaussian_p{group}_r{repeat}_{kind}{snr}')
        check(np.asarray(raw),labels,long,short,'gaussian_group'+str(group))
    validation=np.flatnonzero(data['roles']=='validation');r.require(len(validation)==25,'Permitted real validation roster differs')
    for ix in validation:
        case='observed_'+str(data['event_ids'][ix]);check(data['raw_frame'][ix:ix+1],[case],data['psd_long'][ix],data['psd_short'][ix],case)
    for group in range(8):
        case='real_noise_'+str(noise['ids'][group]);check(noise['raw_frame'][group:group+1],[case],noise['psd_long'][group],noise['psd_short'][group],case)
    r.require(count==72604 and score_error<.01,'Independent width score replay failed')
    r.require(all(r.sha(p)==h for p,h in preserved.items()),'Existing width outputs changed during audit')
    report=dict(status='PASS',audit_source_sha256=r.sha(__file__),preserved_inputs=preserved,
        score_rows=count,statistic_rows=62232,acceptance_rows=288,width1_exact_replay_rows=18151,width1_max_error=width1_error,
        statistic_max_absolute_error=stat_error,threshold_max_absolute_error=threshold_error,strict_calibration_accepts_max=max(v['calibration_accepts'] for v in accepted),
        acceptance=accepted,independent_all_score_replay=dict(max_logBF_error_nats=score_error,required_gate_nats=.01,covariance='Dense native4s Toeplitz with direct sinusoid/mean/Tukey observation map',contexts=context_errors),
        amplitude_quadrature=dict(toy_points=16,toy_max_log_integral_error=max(toy),actual_finite_profile_points=700,actual_max_log_integral_error=max(actual_quad),
            normalized_prior='a~Normal(0,c²), including1/c normalization; posterior-centered original integrand over12sigma',finite_model_evidence_integrated=False),
        finite_profile_summary_rows=7,finite_profile_rows=175,finite_profile_summary_max_error=profile_summary_error,
        all_declared_widths_retained=True,shared_signal_and_glitch_amplitude_width=True,existing_artifacts_unchanged=True,no_final_or_evaluation_inputs_read=True,
        scope='Fixed reused-development Gaussian-width ablation. It does not restore historical LogNormal, continuous latent, noise-scale or network/BCR priors; no tuned search/FAR claim.',elapsed_seconds=time.perf_counter()-started)
    r.write('independent_width_audit.json',report)
    print('INDEPENDENT_WIDTH_AUDIT_PASS',score_error,max(actual_quad),report['elapsed_seconds'],flush=True)


if __name__=='__main__':run()
