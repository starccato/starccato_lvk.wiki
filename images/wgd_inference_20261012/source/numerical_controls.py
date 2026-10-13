"""Independent synthetic checks before real existing-model inference.

No real data, model training or sealed source is loaded. The NumPy reference
uses full FFT interpolation and physical measured Fourier coordinates; the
Gaussian adapter computes actual Wilson observations/templates independently.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
from scipy.linalg import cholesky, cho_solve
from scipy.signal.windows import tukey

from geometry import Geometry, affine_gaussian_log_bayes_factor

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'out_wgd_inference_20261012'
SEED=2026101211


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def reference_covariance():
    # Execute only the inspected pure NumPy reference function, avoiding the
    # unrelated production/acquisition imports in its parent study module.
    path=REPO/'studies/faithful_pilot/full_window_reference.py'
    tree=ast.parse(path.read_text())
    fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='covariance')
    namespace={'np':np}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
    return namespace['covariance'],path


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED)
    n,fs,nt=2048,4096,64
    frequencies=np.fft.rfftfreq(n,1/fs)
    eigen=.4+1.1/(1+(frequencies/220)**2)+3*np.exp(-.5*((frequencies-490)/15)**2)
    psd=2*eigen/fs
    full_eigen=np.r_[eigen,eigen[-2:0:-1]]
    raw_noise=np.fft.ifft(np.fft.fft(rng.normal(size=n))*np.sqrt(full_eigen)).real
    bins=np.flatnonzero((frequencies>=300)&(frequencies<=800))
    source_time=-.049566906+np.arange(407)/fs
    source=np.exp(-.5*(source_time/.012)**2)*np.cos(2*np.pi*(470*source_time+2200*source_time**2))
    frame_start=-n/(2*fs)+8.77e-6
    np.savez(OUT/'geometry_control_inputs.npz',noise=raw_noise,psd=psd,bins=bins,source_time=source_time,source=source)
    covariance_function,covariance_path=reference_covariance()
    manifest=dict(scope='Synthetic numerical controls only; not real-noise adequacy or model comparison',seed=SEED,n=n,fs=fs,nt=nt,nf=n//nt,band_hz=[300,800],window_alpha=.2,source_frame_start_seconds=frame_start,
                  input_sha256=sha(OUT/'geometry_control_inputs.npz'),control_code_sha256=sha(__file__),geometry_code_sha256=sha(Path(__file__).with_name('geometry.py')),reference_covariance_source_sha256=sha(covariance_path),
                  versions={p:importlib.metadata.version(p) for p in ('wdm-transform','jax','numpy','scipy')})
    write(OUT/'geometry_control_manifest.json',manifest)
    geometry=Geometry.from_time_data(raw_noise,psd,bins,fs=fs,nt=nt,frame_start_seconds=frame_start)
    window=tukey(n,.2)
    cov_ref=covariance_function(psd,window,bins)
    cov_error=float(np.max(abs(cov_ref-geometry.covariance_fourier)))
    chol=cholesky(cov_ref,lower=True)
    weight=4*(fs/n)/psd[bins]
    def measure(full,delay):
        if full.ndim==1:full=full[:,None]
        phased=np.fft.fft(full,axis=0)*np.exp(-2j*np.pi*np.fft.fftfreq(n,1/fs)[:,None]*delay)
        shifted=np.fft.ifft(phased,axis=0).real
        measured=np.fft.rfft((shifted-shifted.mean(axis=0))*window[:,None],axis=0)/fs
        selected=measured[bins]*np.sqrt(weight)[:,None]
        y=np.concatenate([selected.real,selected.imag])
        return y
    observed=np.fft.rfft((raw_noise-raw_noise.mean())*window)/fs
    ydata=np.r_[observed[bins].real*np.sqrt(weight),observed[bins].imag*np.sqrt(weight)]
    inverse_data=cho_solve((chol,True),ydata)
    normalization=-.5*(2*len(bins)*np.log(2*np.pi)+2*np.log(chol.diagonal()).sum())+np.log(weight).sum()
    embedded=geometry.embed_source_columns(source,source_time,source_taper_alpha=.2)
    nuisance_delay=.003173
    ytemplate=measure(embedded.columns,nuisance_delay+embedded.offset_seconds)[:,0]
    q=float(ytemplate@cho_solve((chol,True),ytemplate))
    embedded=geometry.embed_source_columns(source*(4/np.sqrt(q)),source_time,source_taper_alpha=.2)
    maximum_like_error=maximum_products_error=maximum_amplitude_error=0.
    likelihood_rows=[]
    for delay in (-.007913,.003173,.009217):
        y=measure(embedded.columns,delay+embedded.offset_seconds)[:,0]
        b=float(y@inverse_data);q=float(y@cho_solve((chol,True),y))
        for amplitude in (-1.4,0.,.9,1.7):
            residual=ydata-amplitude*y
            direct=float(normalization-.5*residual@cho_solve((chol,True),residual))
            values={d:float(geometry.loglike(embedded.columns[:,0]*amplitude,delay+embedded.offset_seconds,domain=d)) for d in ('fourier','gaussian')}
            error=max(abs(v-direct) for v in values.values());maximum_like_error=max(maximum_like_error,error)
            likelihood_rows.append(dict(delay=delay,amplitude=amplitude,reference_loglike=direct,domain_loglike=values,maximum_error=error))
        for domain in ('fourier','gaussian'):
            actual_b,actual_g=geometry.products(embedded,delay,domain=domain)
            maximum_products_error=max(maximum_products_error,float(max(abs(actual_b[0]-b),abs(actual_g[0,0]-q))))
            analytic=-.5*np.log1p(actual_g[0,0])+.5*actual_b[0]**2/(1+actual_g[0,0])
            integral,_=quad(lambda a:np.exp(a*b-.5*a*a*q-.5*a*a)/np.sqrt(2*np.pi),-np.inf,np.inf,epsabs=1e-10,epsrel=1e-10)
            maximum_amplitude_error=max(maximum_amplitude_error,abs(float(analytic)-np.log(integral)))
    # Native JAX amplitude/time/polarization derivatives; independent reference
    # finite differences use a separately coded full-FFT measurement function.
    theta=np.array([.9,.003173,.43])
    def reference_target(p):
        response=.7*np.cos(2*p[2])+.2*np.sin(2*p[2])
        y=measure(embedded.columns,p[1]+embedded.offset_seconds)[:,0]*p[0]*response
        residual=ydata-y
        return float(normalization-.5*residual@cho_solve((chol,True),residual))
    steps=np.array([1e-5,1e-7,1e-5])
    finite=np.array([(reference_target(theta+np.eye(3)[k]*steps[k])-reference_target(theta-np.eye(3)[k]*steps[k]))/(2*steps[k]) for k in range(3)])
    phase=np.exp(-2j*np.pi*np.fft.fftfreq(n,1/fs)*(theta[1]+embedded.offset_seconds))
    source_fft=np.fft.fft(embedded.columns[:,0])
    derivative_time=np.fft.ifft(source_fft*phase*(-2j*np.pi*np.fft.fftfreq(n,1/fs))).real
    derivative_measured=np.fft.rfft((derivative_time-derivative_time.mean())*window)/fs
    derivative_vector=np.r_[derivative_measured[bins].real*np.sqrt(weight),derivative_measured[bins].imag*np.sqrt(weight)]
    template_vector=measure(embedded.columns,theta[1]+embedded.offset_seconds)[:,0]
    response=.7*np.cos(2*theta[2])+.2*np.sin(2*theta[2])
    response_derivative=-1.4*np.sin(2*theta[2])+.4*np.cos(2*theta[2])
    inverse_residual=cho_solve((chol,True),ydata-theta[0]*response*template_vector)
    analytic=np.array([response*template_vector@inverse_residual,theta[0]*response*derivative_vector@inverse_residual,theta[0]*response_derivative*template_vector@inverse_residual])
    gradients={}
    for domain in ('fourier','gaussian'):
        def target(p):
            response=.7*jnp.cos(2*p[2])+.2*jnp.sin(2*p[2])
            waveform=jnp.asarray(embedded.columns[:,0])*p[0]*response
            return geometry.loglike(waveform,p[1]+embedded.offset_seconds,domain=domain,xp=jnp)
        actual=np.asarray(jax.jit(jax.grad(target))(jnp.asarray(theta)))
        gradients[domain]=dict(gradient=actual.tolist(),finite_difference_max_absolute_error=float(np.max(abs(actual-finite))),independent_analytic_gradient_max_absolute_error=float(np.max(abs(actual-analytic))))
    domain_gradient_error=float(np.max(abs(np.array(gradients['gaussian']['gradient'])-gradients['fourier']['gradient'])))
    # Exact training-only synthetic PCA32 source basis, with stronger ranks.
    # This is a native linear coefficient control, not normalized-shape PCA PE.
    train=[]
    carrier=np.linspace(310,790,48)
    modes=np.exp(-.5*(source_time[:,None]/.02)**2)*np.cos(2*np.pi*source_time[:,None]*carrier)
    for _ in range(96):train.append(modes@rng.normal(scale=.015,size=len(carrier)))
    train=np.asarray(train);mean=train.mean(axis=0)
    _,_,vt=np.linalg.svd(train-mean,full_matrices=False)
    pca_rows=[];maximum_pca_error=0.
    for rank in (4,8,16,32):
        cols=np.column_stack([mean,vt[:rank].T*.05])
        src=geometry.embed_source_columns(cols,source_time,source_taper_alpha=.2)
        y=measure(src.columns,nuisance_delay+src.offset_seconds)
        for amplitude in (.7,1.4):
            marginalized_cov=cov_ref+amplitude**2*y[:,1:]@y[:,1:].T
            marginalized_chol=cholesky(marginalized_cov,lower=True)
            residual=ydata-amplitude*y[:,0]
            direct=-.5*(2*len(bins)*np.log(2*np.pi)+2*np.log(marginalized_chol.diagonal()).sum()+residual@cho_solve((marginalized_chol,True),residual))+np.log(weight).sum()
            noise=normalization-.5*ydata@inverse_data
            reference_bf=float(direct-noise)
            domains={}
            for domain in ('fourier','gaussian'):
                products,gram=geometry.products(src,nuisance_delay,domain=domain)
                domains[domain]=float(affine_gaussian_log_bayes_factor(products,gram,amplitude))
            error=max(abs(v-reference_bf) for v in domains.values());maximum_pca_error=max(maximum_pca_error,error)
            pca_rows.append(dict(rank=rank,amplitude=amplitude,reference_logbf=reference_bf,domain_logbf=domains,maximum_error=error))
    # Gaussian simulation uses raw time noise through the actual conditioning.
    simulated=[]
    for _ in range(32):
        raw=np.fft.ifft(np.fft.fft(rng.normal(size=n))*np.sqrt(full_eigen)).real
        spectrum=np.fft.rfft((raw-raw.mean())*window)/fs
        y=np.r_[spectrum[bins].real*np.sqrt(weight),spectrum[bins].imag*np.sqrt(weight)]
        simulated.append(float(y@cho_solve((chol,True),y)))
    result=dict(scope=manifest['scope'],geometry_audit=geometry.audit,reference_covariance_max_error=cov_error,
                likelihood_rows=likelihood_rows,maximum_normalized_likelihood_error=maximum_like_error,
                maximum_products_error=maximum_products_error,maximum_signed_amplitude_quadrature_error=maximum_amplitude_error,
                gradients=gradients,independent_finite_difference_gradient=finite.tolist(),independent_analytic_gradient=analytic.tolist(),domain_gradient_max_error=domain_gradient_error,
                pca_native_linear_reference_rows=pca_rows,maximum_pca_analytic_reference_error=maximum_pca_error,
                simulated_noise=dict(draws=32,mean_dd=float(np.mean(simulated)),expected_dd=2*len(bins),mean_standard_error=float(np.sqrt(4*len(bins)/32))),
                source_offset_seconds=embedded.offset_seconds,
                controls_passed=bool(cov_error<1e-12 and maximum_like_error<1e-8 and maximum_products_error<1e-8 and maximum_amplitude_error<1e-8 and domain_gradient_error<1e-7 and maximum_pca_error<1e-8 and max(g['independent_analytic_gradient_max_absolute_error'] for g in gradients.values())<1e-7),
                wall_seconds=time.monotonic()-start)
    write(OUT/'geometry_controls.json',result)
    print(json.dumps({k:result[k] for k in ('controls_passed','maximum_normalized_likelihood_error','maximum_products_error','maximum_signed_amplitude_quadrature_error','domain_gradient_max_error','maximum_pca_analytic_reference_error','wall_seconds')}),flush=True)


if __name__=='__main__':main()
