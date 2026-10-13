"""Independent covariance, actual-template WDG and evidence-screen replay.

Input loading reuses the frozen roster/hash validator. All observation,
covariance, Gaussian generation, transforms, amplitude sums and joint
integrals below are independent of the scoring implementations. Only
development observations and the explicitly permitted calibration inputs
are accessed. The completed evidence screen is never modified.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
from scipy.integrate import quad, dblquad
from scipy.linalg import toeplitz, solve_triangular
from scipy.signal.windows import tukey
from scipy.special import logsumexp
import wdm_transform

import audit as transform_reference
import bank_scoring as roster

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'out_wdg_glitch_bank_20261013'
SCREEN=OUT/'evidence_screen'
N,NL,FS=2048,16384,4096
BINS=np.arange(150,401)
SHIFTS=np.arange(-16,17)
SIGMA=1e-21*np.sqrt(407/FS)
NAT_GATE=.01


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    temporary=Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temporary.replace(path)


def analysis_rows():
    phase=2*np.pi*BINS[:,None]*np.arange(N)[None,:]/N
    rows=np.r_[np.cos(phase),-np.sin(phase)]*tukey(N,.2)
    return (rows-rows.mean(axis=1,keepdims=True))/FS


def independent_metric(psd_long,psd_short,rows):
    # Dense native cropped covariance; scoring uses FFT Toeplitz multiplication.
    lag=np.fft.irfft(FS*psd_long/2,n=NL)[:N]
    weights=np.tile(np.sqrt(4*(FS/N)/psd_short[BINS]),2)
    covariance=(rows@toeplitz(lag)@rows.T)*weights[:,None]*weights[None,:]
    covariance=(covariance+covariance.T)/2
    chol=np.linalg.cholesky(covariance)
    # Independently check Fourier eigenvalue/end-point normalization by cosine sums.
    points=np.array([0,1,7,19,64,137,1023,2047])
    source=np.arange(1,NL//2)
    direct=(FS/(2*NL))*(psd_long[0]+psd_long[-1]*(-1.)**points+
        2*np.cos(2*np.pi*points[:,None]*source[None,:]/NL)@psd_long[1:-1])
    lag_error=float(np.max(abs(direct-lag[points]))/max(float(np.max(abs(lag))),1e-300))
    return chol,weights,dict(lag_cosine_relative_max_error=lag_error,
        dense_cholesky_relative_residual=float(np.linalg.norm(chol@chol.T-covariance)/np.linalg.norm(covariance)),
        rank=502,scope='Native4s periodic spectral eigenvariance fs*S/2; exact contiguous short crop and mean/window observation map.')


def whiten(raw,rows,chol,weights):
    return solve_triangular(chol,(np.atleast_2d(raw)@rows.T*weights).T,lower=True).T


def shift(x,j):
    x=np.asarray(x);result=np.zeros_like(x)
    if j>=0:result[...,j:]=x[...,:N-j] if j else x
    else:result[...,:j]=x[...,-j:]
    return result


def gaussian(psd,group,repeat):
    name=f'wdg_finite_bank_20261013/noise_group{group}_repeat{repeat}'
    seed=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
    rng=np.random.default_rng(seed)
    spectrum=np.zeros(NL//2+1,dtype=complex)
    spectrum[1:-1]=np.sqrt(NL*FS*psd[1:-1]/4)*(rng.normal(size=NL//2-1)+1j*rng.normal(size=NL//2-1))
    spectrum[0]=np.sqrt(NL*FS*psd[0]/2)*rng.normal()
    spectrum[-1]=np.sqrt(NL*FS*psd[-1]/2)*rng.normal()
    return np.fft.irfft(spectrum,n=NL)[NL//2-N//2:NL//2+N//2]


def finite(templates,observed):
    q=np.einsum('ij,ij->i',templates,templates)
    b=templates@observed.T
    terms=b*b/(2*(1+q[:,None]))-.5*np.log(1+q[:,None])
    return logsumexp(terms,axis=0)-np.log(len(templates)),q,b


def joint(signal,glitch,observed):
    qs=np.einsum('ij,ij->i',signal,signal)[:,None]
    qg=np.einsum('ij,ij->i',glitch,glitch)[None,:]
    cross=signal@glitch.T
    det=(1+qs)*(1+qg)-cross*cross
    if np.any(det<=0):raise ValueError('Joint precision not positive')
    values=[]
    for d in observed:
        bs=(signal@d)[:,None];bg=(glitch@d)[None,:]
        term=.5*((1+qg)*bs*bs+(1+qs)*bg*bg-2*cross*bs*bg)/det-.5*np.log(det)
        values.append(logsumexp(term)-np.log(term.size))
    return np.array(values)


def actual_wdg(values,embed,reduction):
    # Every template and observation is genuinely transformed, using NumPy.
    parts=[]
    for first in range(0,len(values),32):
        q=transform_reference.forward(values[first:first+32]@embed.T)
        parts.append(q@reduction.T)
    return np.concatenate(parts)


def amplitude_quadrature(b,q):
    precision=1+q;mu=b/precision;sd=1/np.sqrt(precision);peak=.5*b*b/precision
    value,err=quad(lambda a:np.exp(b*a-.5*precision*a*a-peak)/np.sqrt(2*np.pi),
        mu-10*sd,mu+10*sd,epsabs=1e-11,epsrel=1e-11)
    actual=np.log(value)+peak;reference=peak-.5*np.log(precision)
    return dict(logBF=float(reference),quadrature_absolute_error=float(abs(actual-reference)),
                integration_error=float(err),bound='Posterior10sigma; excluded normal mass~1.5e-23')


def joint_quadrature(one,two,d):
    h=np.array([one,two]);q=h@h.T;b=h@d;p=np.eye(2)+q
    l=np.linalg.cholesky(p);mu=np.linalg.solve(p,b)
    transform=np.linalg.inv(l.T);peak=.5*b@mu
    determinant=np.linalg.det(transform)
    def integrand(v,u):
        a=mu+transform@np.array([u,v])
        return np.exp(b@a-.5*a@p@a-peak)*determinant/(2*np.pi)
    value,err=dblquad(integrand,-10,10,lambda u:-10,lambda u:10,epsabs=1e-10,epsrel=1e-10)
    actual=np.log(value)+peak;reference=peak-.5*np.linalg.slogdet(p)[1]
    omit=.5*(b[0]*b[0]/p[0,0]+b[1]*b[1]/p[1,1])-.5*np.log(p[0,0]*p[1,1])
    return dict(quadrature_absolute_error=float(abs(actual-reference)),integration_error=float(err),
        absolute_cross_gram=float(abs(q[0,1])),dropping_cross_term_changes_logBF_by=float(abs(reference-omit)))


def run():
    began=time.perf_counter();plan=json.loads((SCREEN/'plan.json').read_text());completion=json.loads((SCREEN/'completion.json').read_text())
    gm,data,noise,banks,truth_s,truth_g,loaded_hashes,_=roster.load_inputs()
    preserved={str(SCREEN/k):sha(SCREEN/k) for k in completion['outputs']}
    files={str(HERE/'bank_scoring.py'):sha(HERE/'bank_scoring.py'),str(HERE/'SCORING.md'):sha(HERE/'SCORING.md'),
           str(Path(__file__)):sha(__file__),str(SCREEN/'completion.json'):sha(SCREEN/'completion.json')}
    report=dict(status='started',absolute_logBF_gate=NAT_GATE,reference='Dense native crop covariance, independent normalized sums and actual NumPy WDG transforms.',
        input_hashes=files,metadata_loader_reused='Only frozen permitted roster/hash loader; no scoring/metric/evidence helper used.',
        no_final_or_evaluation_data_reads=True)
    write(OUT/'evidence_audit_inputs.json',report)
    try:
        report['integrity']=dict(scoring_source_matches_plan=files[str(HERE/'bank_scoring.py')]==plan['scoring_source_sha256'],
            scoring_document_matches_plan=files[str(HERE/'SCORING.md')]==plan['scoring_document_sha256'],
            all_declared_input_hashes_match=all(sha(p)==h for p,h in plan['input_sha256'].items()),
            all_declared_output_hashes_match=all(sha(SCREEN/k)==h for k,h in completion['outputs'].items()),
            metadata_loader_inputs_equal_plan=loaded_hashes==plan['input_sha256'])
        with (SCREEN/'scores.csv').open() as f:score_rows=list(csv.DictReader(f))
        scores={(r['case'],r['model']):r for r in score_rows}
        with (SCREEN/'joint_reference.csv').open() as f:joint_rows=list(csv.DictReader(f))
        joint_lookup={(r['case'],r['glitch_model']):r for r in joint_rows}
        with (SCREEN/'noise_audit.csv').open() as f:noise_rows=list(csv.DictReader(f))
        noise_lookup={r['case']:r for r in noise_rows}
        names=('globalPCA8__original','localWDGPCA8__original','globalPCA8__pca32','localWDGPCA8__pca32',
               'globalPCA8__gaussian_beta1_d8_s0','localWDGPCA8__gaussian_beta1_d8_s0',
               'signal__original','signal__pca_hybrid16','signal__gaussian_dense_beta1_d8_s0')
        chosen=[b for b in banks if b.name in names]
        if len(chosen)!=len(names):raise ValueError('Selected frozen bank absent')
        report['priors']=dict(amplitude_sigma_physical=SIGMA,amplitude_parameter_prior='Independent normalized standardNormal multiplying templates*physicalSIGMA',
            glitch_indices=97,signal_indices=32,discrete_arrivals=SHIFTS.tolist(),joint_arrivals=[7,-5],
            frame_normalization='Original complete-frame hRSS normalizers; shape estimates used directly; no shift or decoder renormalization.',
            shifted_index_weights_sum=1.,joint_index_weights_sum=1.,zero_filled_finite_support=True)
        rows=analysis_rows()
        phase=2*np.pi*np.arange(N)[:,None]*BINS[None,:]/N
        embed=np.sqrt(2/N)*np.c_[np.cos(phase),-np.sin(phase)]
        operator=transform_reference.forward(embed.T).T
        reduction=np.linalg.solve(operator.T@operator,operator.T)
        report['wdg']=dict(independent_full_coordinates=2048,supported_rank=502,
            independent_left_inverse_error=float(np.max(abs(reduction@operator-np.eye(502)))),
            measured_full_support_gram_error=float(np.max(abs(operator.T@operator-np.eye(502)))),
            actual_template_transform=True,
            internal_screen_limitation='Internal templates used B+ B rather than separate forward calls; this audit independently forward-transforms templates.')
        validations=np.flatnonzero(data['roles']=='validation')
        selection=[dict(group=0,cases=['gaussian_p0_r0_noise','gaussian_p0_r0_glitch20','gaussian_p0_r0_overlap10']),
                   dict(group=7,cases=['gaussian_p7_r3_glitch20']),
                   dict(validation_index=int(validations[0]),cases=['observed_'+str(data['event_ids'][validations[0]])])]
        replays=[];metrics=[];amplitudes=[];joints=[];max_record=max_domain=max_dd=0.
        for cohort in selection:
            if 'group' in cohort:
                i=cohort['group'];long_psd,short_psd=noise['psd_long'][i],noise['psd_short'][i]
            else:
                i=cohort['validation_index'];long_psd,short_psd=data['psd_long'][i],data['psd_short'][i]
            chol,weights,meta=independent_metric(long_psd,short_psd,rows)
            meta['selection']=cohort;metrics.append(meta)
            raw=[]
            for case in cohort['cases']:
                descriptor=scores[(case,'signal__original')]
                if case.startswith('observed_'):
                    value=data['raw_frame'][i]
                else:
                    repeat=int(descriptor['repeat']);value=gaussian(long_psd,i,repeat)
                    value=value+shift(truth_s,7)*float(descriptor['signal_amplitude_sigma'])*SIGMA+shift(truth_g,-5)*float(descriptor['glitch_amplitude_sigma'])*SIGMA
                raw.append(value)
            observed=whiten(np.array(raw),rows,chol,weights)
            wdg_observed=actual_wdg(observed,embed,reduction)
            max_domain=max(max_domain,float(np.max(abs(observed-wdg_observed))))
            for case,d in zip(cohort['cases'],observed):
                dd=float(d@d);stored=float(noise_lookup[case]['dd'])
                max_dd=max(max_dd,abs(dd-stored)/max(1.,stored))
            point={}
            for bank in chosen:
                unit=bank.templates if bank.metadata.get('unit_hrss_shape_estimate') else bank.templates/bank.original_norm[:,None]
                physical=np.concatenate([shift(unit*SIGMA,j) for j in SHIFTS])
                t=whiten(physical,rows,chol,weights)
                gt=actual_wdg(t,embed,reduction)
                ln,q,b=finite(t,observed);gln,_,_=finite(gt,wdg_observed)
                for case,value,gvalue in zip(cohort['cases'],ln,gln):
                    difference=abs(float(value)-float(scores[(case,bank.name)]['logBF']))
                    parity=abs(float(value-gvalue));max_record=max(max_record,difference);max_domain=max(max_domain,parity)
                    replays.append(dict(case=case,model=bank.name,logBF=float(value),recorded_difference=difference,actual_wdg_difference=parity))
                phase_index=int(np.flatnonzero(SHIFTS==(7 if bank.family=='signal' else -5))[0])
                point[bank.name]=t.reshape((33,len(bank.event_ids),502))[phase_index]
                if bank.version=='original' and 'group' in cohort:
                    amplitudes.append(amplitude_quadrature(float(b[0,0]),float(q[0])))
                    duplicate,_,_=finite(np.r_[t,-t],observed)
                    max_domain=max(max_domain,float(np.max(abs(duplicate-ln))))
            if 'group' in cohort:
                for tag in ('globalPCA8','localWDGPCA8'):
                    name=tag+'__original'
                    js=joint(point['signal__original'],point[name],observed)
                    for case,value in zip(cohort['cases'],js):
                        difference=abs(float(value)-float(joint_lookup[(case,name)]['logBF_joint']))
                        max_record=max(max_record,difference)
                        joints.append(dict(case=case,glitch_model=name,recorded_difference=difference,logBF=float(value)))
                    cross=point['signal__original']@point[name].T
                    pair=np.unravel_index(np.argmax(abs(cross)),cross.shape)
                    amplitudes.append(joint_quadrature(point['signal__original'][pair[0]],point[name][pair[1]],observed[0]))
        report.update(covariance_references=metrics,scalar_and_joint_quadratures=amplitudes,selected_evidence_replays=replays,
            selected_joint_replays=joints,maximum_recorded_logBF_difference=max_record,
            maximum_actual_wdg_coordinate_or_logBF_difference=max_domain,maximum_noise_quadratic_relative_difference=max_dd,
            numerical_passed=max_record<NAT_GATE and max_domain<NAT_GATE and max_dd<1e-6 and
                all(r['quadrature_absolute_error']<1e-8 for r in amplitudes),
            material_limitations=[
                'Original-data glitch crops were chosen around observed peaks; selection likelihood is absent, so scores remain conditional diagnostics.',
                'Real97training observations are reused for bank construction and cannot establish heldout performance.',
                'One analytic glitch shape is poorly covered; high false signal acceptance persists in original banks and is not fixed by compression.',
                'Joint evidence fixes known arrivals; individual evidence mixes33 discrete shifts. These are distinct conditional models.',
                'Only256Gaussian draws over8fixed PSDs and8realnoise crops; no stationarity, real-background FAR or population validation.',
                'Finite empirical banks are used; VAE continuous-prior validity remains untested.'],
            package_source_hashes={str(p):sha(p) for p in Path(wdm_transform.__file__).resolve().parent.rglob('*.py')},
            versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','jax')},
            preserved_evidence_outputs_unchanged=all(sha(p)==h for p,h in preserved.items()))
        table=OUT/'evidence_table_audit.json'
        if table.exists():
            tab=json.loads(table.read_text());report['table_audit']=dict(path=str(table),sha256=sha(table),report=tab)
        else:report['table_audit']=dict(status='pending independent CSV reporting audit')
        report['status']='PASS' if report['numerical_passed'] and all(report['integrity'].values()) and report['preserved_evidence_outputs_unchanged'] else 'FAIL'
    except Exception as exc:
        report['status']='FAIL';report['exception']=repr(exc);raise
    finally:
        report['wall_seconds']=time.perf_counter()-began
        write(OUT/'evidence_independent_audit.json',report)
        (OUT/'evidence_independent_audit.md').write_text('\n'.join([
            '# Independent finite-bank evidence audit','',
            '- **Status:** '+report['status']+'. Original evidence outputs preserved.',
            '- **Reference:** dense native4s crop covariance; explicit prior-normalized amplitude/bank sums; actual NumPy WDG transforms of template and observation embeddings.',
            '- **Maximum recorded logBF difference:** '+str(report.get('maximum_recorded_logBF_difference','unavailable'))+' nat.',
            '- **Maximum actual WDG coordinate/logBF difference:** '+str(report.get('maximum_actual_wdg_coordinate_or_logBF_difference','unavailable'))+'.',
            '- **Scope:** selected numerical cases; separate CSV audit checks all reported acceptance/delta tables.',
            '- **Material limitations:** observed-peak selection unmodelled; reused training data; poor analytic-glitch coverage; joint point-arrival reference differs from discrete-arrival mixture; no real search/FAR claim.',
            '- **Provenance:** full sources/input/package hashes and numerical rows in `evidence_independent_audit.json`.','']))
    print(json.dumps({k:report[k] for k in ('status','maximum_recorded_logBF_difference','maximum_actual_wdg_coordinate_or_logBF_difference','wall_seconds')},indent=2))
    return report


if __name__=='__main__':
    result=run()
    if result['status']!='PASS':raise SystemExit(1)
