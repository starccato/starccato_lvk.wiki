"""Small matched Meyer/modified-Gaussian Wilson correctness/localization probe.

Uses the updated source read-only through PYTHONPATH, with bytecode disabled.
Synthetic stationary-periodic controls only; no training or detector data.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import logsumexp
import wdm_transform
from wdm_transform import TimeSeries, WDM
from wdm_transform.transforms import from_freq_to_wdm_subband, from_wdm_to_freq_subband

REPO=Path(__file__).resolve().parents[2]
SOURCE=Path('/Users/avi/Documents/projects/wdm/wdm_transform')
OUT=REPO/'out_wgd_feasibility_20261012'
sys.path.insert(0,str(REPO/'studies/wdm_bank_20261010'))
sys.path.insert(0,str(REPO/'studies/wdm_bayesian_20261010'))
sys.path.insert(0,str(REPO/'studies/compressed_bank_20261010'))
from parity_probe import pack
from likelihood_probe import eigenvalues,full_eigenvalues,fourier_inner,shifted
from bank_math import gaussian_amplitude_log_bayes_factor

DT,SEED=1/4096,2026101201
OPTIONS={'meyer':dict(window='meyer'),'gaussian':dict(window='gaussian',nu=.5,support=16)}
jax.config.update('jax_enable_x64',True)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def git(*args):return subprocess.check_output(['git','-C',str(SOURCE),*args],text=True).strip()


def transform(x,nt,options,backend='jax'):
    return TimeSeries(x,dt=DT,backend=backend).to_wdm(nt=nt,**options)


def qtransform(x,nt,options):
    return pack(transform(x,nt,options).coeffs,xp=jnp)/np.sqrt(x.shape[-1])


def freeze():
    if SOURCE/'src' not in Path(wdm_transform.__file__).resolve().parents:
        raise ValueError('PYTHONPATH must select the updated package source')
    if not sys.dont_write_bytecode:
        raise ValueError('Set PYTHONDONTWRITEBYTECODE=1 for read-only package use')
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED)
    n=512;nt=16;t=np.arange(n)*DT;center=n*DT/2
    bank=[]
    for k in range(6):
        tau=t-center
        h=np.exp(-.5*(tau/(.004+.001*k))**2)*np.cos(2*np.pi*((350+55*k)*tau+(2500+900*k)*tau**2))
        bank.append(shifted(h[None,:],0)[0])
    bank=np.asarray(bank)
    arrays=dict(bank=bank,white_draw=rng.normal(size=n))
    for family in ('smooth','sharp_feature'):
        variance=eigenvalues(n,family);full=full_eigenvalues(variance)
        templates=bank.copy()
        templates*= (4/np.sqrt(fourier_inner(templates,templates,variance)))[:,None]
        noise=np.fft.ifft(np.fft.fft(arrays['white_draw'])*np.sqrt(full)).real
        arrays[family+'_variance']=variance
        arrays[family+'_bank']=templates
        arrays[family+'_data']=noise+1.7*shifted(templates[2:3],.371)[0]
    np.savez(OUT/'inputs.npz',**arrays)
    source_hashes={str(p.relative_to(SOURCE)):sha(p) for p in sorted((SOURCE/'src/wdm_transform').rglob('*.py'))}
    meta=dict(
        scope='Synthetic source/API feasibility, normalized full-rank Gaussian likelihood/evidence/gradient parity and matched localization; no detector data, training or search gain',
        source_commit=git('rev-parse','HEAD'),source_describe=git('describe','--tags','--always','--dirty'),source_status_before=git('status','--short'),source_pyproject_sha256=sha(SOURCE/'pyproject.toml'),source_python_sha256=source_hashes,
        imported_package_file=str(Path(wdm_transform.__file__).resolve()),
        installed_distribution_metadata_version=importlib.metadata.version('wdm-transform'),
        version_note='Installed distribution metadata is the existing runtime; the tested source is identified by its current checkout commit and file hashes, not that installed version.',
        runtime={p:importlib.metadata.version(p) for p in ('jax','numpy','scipy')},python=sys.version.split()[0],jax_x64=bool(jax.config.jax_enable_x64),dont_write_bytecode=sys.dont_write_bytecode,
        seed=SEED,options=OPTIONS,likelihood_grid=dict(n=n,nt=nt,nf=n//nt,dt=DT),localization_grid=dict(n=2048,nt=64,nf=32,dt=DT),
        colored_covariance='Positive discrete Fourier eigenvariances; full-rank stationary periodic model. No taper, mean subtraction or band truncation in full likelihood.',
        independent_coordinates='All interior entries plus sqrt(2) times firstnt/2 of each duplicated DC/Nyquist column, divided bysqrt(N).',
        finite_support_density='Use actual Q C Q.T and restore logabsdet(Q) when comparing likelihood densities in original data coordinates; do not presume finite-support Gaussian is exactly isometric.',
        amplitude_prior='Signed Normal(0,1), same normalized uniform six-template bank; fixed fractional arrival for bank evidence.',
        code_sha256=sha(__file__),input_sha256=sha(OUT/'inputs.npz'),helper_hashes={p.name:sha(p) for p in (REPO/'studies/wdm_bank_20261010/parity_probe.py',REPO/'studies/wdm_bayesian_20261010/likelihood_probe.py',REPO/'studies/compressed_bank_20261010/bank_math.py')},
    )
    write(OUT/'input_manifest.json',meta)
    return meta


def full_control(options,saved,n=512,nt=16):
    start=time.monotonic()
    q=np.asarray(qtransform(np.eye(n),nt,options)).T
    gram=q@q.T;sv=np.linalg.svd(q,compute_uv=False)
    logvolume=float(np.log(sv).sum())
    rng=np.random.default_rng(SEED+1)
    signals=np.stack([rng.normal(size=n),np.ones(n)*.2,(-1.)**np.arange(n)*.3])
    obj=transform(signals,nt,options)
    numpy=np.asarray(transform(signals,nt,options,'numpy').coeffs)
    coefficients=np.asarray(obj.coeffs)
    recovered=np.asarray(obj.to_time_series().data)
    base=dict(
        options=options,n=n,nt=nt,nf=n//nt,independent_coordinate_count=len(q),redundant_coordinate_count=nt*(n//nt+1),rank=int(np.sum(sv>sv.max()*n*np.finfo(float).eps)),
        orthogonality_max_error=float(np.max(abs(gram-np.eye(n)))),singular_value_range=[float(sv.min()),float(sv.max())],log_absdet_actual_operator=logvolume,
        inverse_roundtrip_relative_error=float(np.linalg.norm(recovered-signals)/np.linalg.norm(signals)),numpy_jax_forward_relative_error=float(np.linalg.norm(coefficients-numpy)/np.linalg.norm(numpy)),
        inverse_metadata=dict(window=obj.window,nu=obj.nu,support=obj.support),
        edge_duplicate_max_error=float(max(np.max(abs(coefficients[:,:nt//2,0]-coefficients[:,nt//2:,0])),np.max(abs(coefficients[:,:nt//2,-1]-coefficients[:,nt//2:,-1])))),
        covariance_cases=[],
    )
    for family in ('smooth','sharp_feature'):
        variance=np.asarray(saved[family+'_variance']);full=full_eigenvalues(variance)
        data=np.asarray(saved[family+'_data']);bank=shifted(np.asarray(saved[family+'_bank']),.371)
        row=np.fft.irfft(variance,n=n);i=np.arange(n)
        ct=row[(i[:,None]-i[None,:])%n]
        cw=q@ct@q.T;chol=cholesky(cw,lower=True)
        logdet_t=float(np.log(variance[[0,-1]]).sum()+2*np.log(variance[1:-1]).sum())
        logdet_w=float(2*np.log(chol.diagonal()).sum())
        wd=np.asarray(qtransform(data,nt,options))[0]
        wh=np.asarray(qtransform(bank,nt,options))
        dd=float(wd@cho_solve((chol,True),wd));dd_ref=float(fourier_inner(data,data,variance))
        normal=n*np.log(2*np.pi)
        loglike_transformed=-.5*(normal+logdet_w+dd)
        loglike_original=loglike_transformed+logvolume
        loglike_reference=-.5*(normal+logdet_t+dd_ref)
        b=wh@cho_solve((chol,True),wd)
        hq=np.sum(wh*cho_solve((chol,True),wh.T).T,axis=1)
        bref=fourier_inner(bank,data[None,:],variance);qref=fourier_inner(bank,bank,variance)
        logbf=float(logsumexp(gaussian_amplitude_log_bayes_factor(b,hq,1.))-np.log(len(bank)))
        logbf_ref=float(logsumexp(gaussian_amplitude_log_bayes_factor(bref,qref,1.))-np.log(len(bank)))
        diagonal=np.diag(cw);corr=cw/np.sqrt(diagonal[:,None]*diagonal[None,:])
        diag_loglike=float(-.5*(normal+np.log(diagonal).sum()+np.sum(wd**2/diagonal))+logvolume)
        bd=np.sum(wh*wd/diagonal,axis=1);qd=np.sum(wh**2/diagonal,axis=1)
        diag_bf=float(logsumexp(gaussian_amplitude_log_bayes_factor(bd,qd,1.))-np.log(len(bank)))
        jchol=jnp.asarray(chol)
        def target(residual):
            w=qtransform(residual,nt,options)[0]
            white=jax.scipy.linalg.solve_triangular(jchol,w,lower=True)
            return -.5*(normal+logdet_w+jnp.sum(white**2))+logvolume
        gradient=np.asarray(jax.grad(target)(jnp.asarray(data)))
        grad_ref=-np.fft.ifft(np.fft.fft(data)/full).real
        template=np.asarray(saved[family+'_bank'])[2]
        hf=np.fft.fft(template);hf[n//2]=0
        frequencies=np.fft.fftfreq(n,DT);theta=np.array([.9,.713*DT])
        delayed=np.fft.ifft(hf*np.exp(-2j*np.pi*frequencies*theta[1])).real
        derivative=np.fft.ifft(hf*np.exp(-2j*np.pi*frequencies*theta[1])*(-2j*np.pi*frequencies)).real
        residual=data-theta[0]*delayed
        theta_ref=np.array([fourier_inner(delayed,residual,variance),theta[0]*fourier_inner(derivative,residual,variance)])
        def parameter_target(p):
            h=jnp.fft.ifft(jnp.asarray(hf)*jnp.exp(-2j*jnp.pi*jnp.asarray(frequencies)*p[1])).real
            return target(jnp.asarray(data)-p[0]*h)
        theta_gradient=np.asarray(jax.grad(parameter_target)(jnp.asarray(theta)))
        case=dict(
            spectrum=family,logdet_transformed_relation_error=logdet_w-logdet_t-2*logvolume,
            normalized_loglike_original_measure=loglike_original,fourier_loglike=loglike_reference,normalized_loglike_error=loglike_original-loglike_reference,
            bank_log_bayes_factor=logbf,fourier_bank_log_bayes_factor=logbf_ref,bank_log_bayes_factor_error=logbf-logbf_ref,
            conditional_amplitude_posterior_mean_max_error=float(np.max(abs(b/(1+hq)-bref/(1+qref)))),conditional_amplitude_posterior_variance_max_error=float(np.max(abs(1/(1+hq)-1/(1+qref)))),
            data_gradient_max_error=float(np.max(abs(gradient-grad_ref))),amplitude_delay_gradient_max_error=float(np.max(abs(theta_gradient-theta_ref))),
            maximum_absolute_offdiagonal_correlation=float(np.max(abs(corr-np.eye(n)))),
            diagonal_exact_marginal_loglike_error=diag_loglike-loglike_reference,diagonal_exact_marginal_bank_logbf_error=diag_bf-logbf_ref,
        )
        case['full_covariance_passed']=bool(abs(case['normalized_loglike_error'])<1e-8 and abs(case['bank_log_bayes_factor_error'])<1e-8 and case['data_gradient_max_error']<1e-8 and case['amplitude_delay_gradient_max_error']<1e-7)
        base['covariance_cases'].append(case)
    base['passed']=bool(base['rank']==n and base['inverse_roundtrip_relative_error']<1e-10 and base['orthogonality_max_error']<1e-10 and all(c['full_covariance_passed'] for c in base['covariance_cases']))
    base['seconds']=time.monotonic()-start
    return base


def localization(options,n=2048,nt=64):
    nf=n//nt;time=np.arange(n)*DT;period=n*DT
    raw=np.zeros((1,nt,nf+1));raw[0,nt//2,8]=np.sqrt(n)
    atom=np.asarray(WDM(raw,dt=DT,backend='jax',**options).to_time_series().data)[0]
    displacement=(time-period/2+period/2)%period-period/2
    energy=atom**2
    spectrum=np.fft.rfft(atom);power=abs(spectrum)**2
    weights=np.full(len(power),2.);weights[[0,-1]]=1.;power*=weights
    frequency=np.fft.rfftfreq(n,DT);carrier=8/(2*nf*DT)
    sigma_t=float(np.sqrt(np.sum(displacement**2*energy)/energy.sum()))
    sigma_f=float(np.sqrt(np.sum((frequency-carrier)**2*power)/power.sum()))
    impulse=np.zeros(n);impulse[n//2]=1
    tone=np.cos(2*np.pi*520*time)
    impulse_coeff=np.asarray(transform(impulse,nt,options).coeffs)[0]
    tone_coeff=np.asarray(transform(tone,nt,options).coeffs)[0]
    # Interior localization ignores ambiguous doubled edge time labels only
    # here; all independent edges remain in every likelihood/rank control.
    time_energy=np.sum(impulse_coeff[:,1:-1]**2,axis=1)
    bin_time=np.arange(nt)*nf*DT
    bin_displacement=(bin_time-period/2+period/2)%period-period/2
    impulse_sigma=float(np.sqrt(np.sum(bin_displacement**2*time_energy)/time_energy.sum()))
    channel_energy=np.sum(tone_coeff**2,axis=0)
    channel_frequency=np.arange(nf+1)/(2*nf*DT)
    tone_sigma=float(np.sqrt(np.sum((channel_frequency-520)**2*channel_energy)/channel_energy.sum()))
    return dict(options=options,n=n,nt=nt,nf=nf,lattice_delta_t_seconds=nf*DT,lattice_delta_f_hz=1/(2*nf*DT),atom_time_sigma_seconds=sigma_t,atom_frequency_sigma_hz=sigma_f,descriptive_positive_lobe_localization_product_4pi=4*np.pi*sigma_t*sigma_f,
                impulse_interior_time_sigma_seconds=impulse_sigma,tone_channel_frequency_sigma_hz=tone_sigma,impulse_excluded_edge_energy_fraction=float(np.sum(impulse_coeff[:,[0,-1]]**2)/np.sum(impulse_coeff**2)),tone_edge_energy_fraction=float(np.sum(tone_coeff[:,[0,-1]]**2)/np.sum(tone_coeff**2)),localization_note='Matched lattice; centered interior real oscillatory Wilson atom, periodic-distance time moment and positive-frequency-lobe moment aroundcarrier. Their4pi product is a descriptive localization proxy, not the full-real-atom Heisenberg ratio. The one grid-aligned impulse time moment uses interiors only to avoid doubled edge labels; excluded edge energy is reported and all independent edges remain in likelihood controls.'),atom


def subband(options,n=512,nt=16):
    nf=n//nt;frequency=np.fft.rfftfreq(n,DT);bins=np.flatnonzero((frequency>=300)&(frequency<=800))
    kmin=int(bins[0]);rng=np.random.default_rng(SEED+3)
    crop=rng.normal(size=len(bins))+1j*rng.normal(size=len(bins))
    spectrum=np.zeros(n//2+1,dtype=complex);spectrum[bins]=crop
    signal=np.fft.irfft(spectrum,n=n)
    full=np.asarray(transform(signal,nt,options).coeffs)[0]
    metadata=dict(df=1/(n*DT),nfreqs_fourier=n//2+1,nfreqs_wdm=nf,ntimes_wdm=nt,**options)
    compact,mmin=from_freq_to_wdm_subband(crop,kmin=kmin,backend='jax',**metadata)
    compact=np.asarray(compact);stop=mmin+compact.shape[1]
    recovered,kout=from_wdm_to_freq_subband(compact,mmin=mmin,backend='jax',**metadata)
    recovered=np.asarray(recovered)
    padded=np.zeros(n//2+1,dtype=complex);padded[kout:kout+len(recovered)]=recovered
    # Exact white-band covariance from independent orthonormal cosine/sine
    # coordinates: more touched pixels do not add independent noise samples.
    phases=2*np.pi*bins[:,None]*np.arange(n)[None,:]/n
    basis=np.sqrt(2/n)*np.concatenate([np.cos(phases),np.sin(phases)])
    qband=np.asarray(qtransform(basis,nt,options))
    channels=np.r_[np.tile(np.arange(1,nf),nt),np.zeros(nt//2,dtype=int),np.full(nt//2,nf)]
    active=(channels>=mmin)&(channels<stop)
    operator=qband[:,active];sv=np.linalg.svd(operator,compute_uv=False)
    rank=int(np.sum(sv>sv.max()*max(operator.shape)*np.finfo(float).eps))
    result=dict(options=options,n=n,nt=nt,nf=nf,band_hz=[300,800],retained_positive_bins=len(bins),independent_real_band_dimension=2*len(bins),touched_channel_start=int(mmin),touched_channel_count=int(compact.shape[1]),raw_touched_pixel_count=int(compact.size),independent_edge_packed_touched_coordinate_count=int(active.sum()),white_band_operator_rank=rank,
                compact_full_forward_max_error=float(np.max(abs(compact-full[:,mmin:stop]))),compact_inverse_relative_error=float(np.linalg.norm(padded-spectrum)/np.linalg.norm(spectrum)),synthesis_output_fourier_span=dict(kmin=int(kout),count=len(recovered)),
                note='Fourier crop is zero elsewhere; Gaussian finite tails enlarge touched channels. Cropping the inputs induces singular/correlated coefficient covariance. Returning a subband does not establish an independent pixel likelihood.')
    result['passed']=bool(result['compact_full_forward_max_error']<1e-10 and result['compact_inverse_relative_error']<1e-10 and rank==2*len(bins))
    return result


def main():
    start=time.monotonic();manifest=freeze()
    report=dict(scope=manifest['scope'],input_manifest_sha256=sha(OUT/'input_manifest.json'),full_controls=[],localization=[],subbands=[],status='running')
    atoms={}
    with np.load(OUT/'inputs.npz') as saved:
        for name,options in OPTIONS.items():
            control=full_control(options,saved);report['full_controls'].append(dict(name=name,**control))
            loc,atom=localization(options);report['localization'].append(dict(name=name,**loc));atoms[name]=atom
            report['subbands'].append(dict(name=name,**subband(options)))
            write(OUT/'probe.json',report)
            print(json.dumps(dict(name=name,full_passed=control['passed'],localization=loc,subband=report['subbands'][-1])),flush=True)
    np.savez(OUT/'localization_atoms.npz',**atoms)
    source_hashes={str(p.relative_to(SOURCE)):sha(p) for p in sorted((SOURCE/'src/wdm_transform').rglob('*.py'))}
    report['source_python_hashes_unchanged']=source_hashes==manifest['source_python_sha256']
    report['source_status_after']=git('status','--short')
    report['source_status_unchanged']=report['source_status_after']==manifest['source_status_before']
    report['status']='completed'
    report['numerical_passed']=bool(all(c['passed'] for c in report['full_controls']) and all(s['passed'] for s in report['subbands']) and report['source_python_hashes_unchanged'] and report['source_status_unchanged'])
    report['interpretation']='Modified Gaussian changes localization/frequency spread and computational support, not the underlying exact Gaussian statistical model. Colored noise requires actual transformed covariance (or controlled whitening); a Gaussian window does not make arbitrary coefficients independent.'
    report['next_gate']='Declare a fixed Gaussian shape/support, rebuild training-only masks and exact PCA controls in the new coordinates, and validate projected covariance/rank and heldout PSD dependence before any VAE retraining or signal/glitch evidence comparison.'
    report['wall_seconds']=time.monotonic()-start
    write(OUT/'probe.json',report)
    print(json.dumps(dict(status=report['status'],numerical_passed=report['numerical_passed'],wall_seconds=report['wall_seconds'])),flush=True)


if __name__=='__main__':main()
