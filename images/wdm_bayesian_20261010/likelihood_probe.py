"""Colored-Gaussian Bayesian likelihood parity and diagonal-WDM preflight.

All tests are synthetic and full rank. No data taper, mean subtraction,
analysis band, source selection, training, or detector-data likelihood is
introduced. The stationary periodic covariance is an explicit assumption.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import logsumexp
import wdm_transform
from wdm_transform import TimeSeries

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'studies/wdm_bank_20261010'))
sys.path.insert(0, str(REPO / 'studies/compressed_bank_20261010'))
from parity_probe import pack
from bank_math import gaussian_amplitude_log_bayes_factor

OUT = REPO / 'out_wdm_bayesian_20261010'
DT, SEED = 1 / 4096, 2026101051
jax.config.update('jax_enable_x64', True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def forward(x, nt, backend='jax'):
    return pack(TimeSeries(x, dt=DT, backend=backend).to_wdm(nt=nt).coeffs, xp=jnp if backend == 'jax' else np) / np.sqrt(x.shape[-1])


def eigenvalues(n, family):
    frequency = np.fft.rfftfreq(n, DT)
    base = .2 + 1.5 / (1 + (frequency / 180)**2) + .35 * (frequency / frequency[-1])**2
    if family == 'smooth': return base
    if family == 'sharp_feature': return base + 18 * np.exp(-.5 * ((frequency - 480) / 18)**2)
    raise ValueError('Unknown frozen spectrum')


def full_eigenvalues(values):
    return np.r_[values, values[-2:0:-1]]


def fourier_inner(a, b, variance):
    n = a.shape[-1]
    fa, fb = np.fft.rfft(a, axis=-1), np.fft.rfft(b, axis=-1)
    weights = np.full(len(variance), 2.0); weights[[0, -1]] = 1.0
    return np.real(np.sum(fa.conj() * fb * weights / variance, axis=-1)) / n


def shifted(x, samples):
    n = x.shape[-1]
    spectrum = np.fft.fft(x, axis=-1)
    spectrum[..., n // 2] = 0
    phase = np.exp(-2j * np.pi * np.fft.fftfreq(n) * samples)
    return np.fft.ifft(spectrum * phase, axis=-1).real


def inputs():
    arrays, cases = {}, []
    for n, nt in ((256, 16), (512, 32)):
        for family in ('smooth', 'sharp_feature'):
            label = f'n{n}_nt{nt}_{family}'
            variance = eigenvalues(n, family)
            full = full_eigenvalues(variance)
            t = np.arange(n) * DT
            centre = n * DT / 2
            banks = {}
            for kind in ('chirplet', 'blip_like'):
                waves = []
                for k in range(6):
                    tau = t - centre
                    width = .004 + .001 * k
                    envelope = np.exp(-.5 * (tau / width)**2)
                    if kind == 'chirplet':
                        wave = envelope * np.cos(2 * np.pi * ((350 + 55 * k) * tau + (2500 + 900 * k) * tau**2))
                    else:
                        wave = envelope * ((tau / width) * np.cos(2 * np.pi * (390 + 45 * k) * tau) + .4 * np.sin(2 * np.pi * (390 + 45 * k) * tau))
                    wave = shifted(wave[None, :], 0)[0]
                    wave *= 4 / np.sqrt(fourier_inner(wave, wave, variance))
                    waves.append(wave)
                banks[kind] = np.asarray(waves)
            rng = np.random.default_rng(SEED + n + (0 if family == 'smooth' else 1))
            noise = np.fft.ifft(np.fft.fft(rng.normal(size=n)) * np.sqrt(full)).real
            injection = 1.7 * shifted(banks['chirplet'][2:3], .371)[0]
            data = noise + injection
            for key, value in dict(variance=variance, noise=noise, data=data, chirplet=banks['chirplet'], blip_like=banks['blip_like']).items():
                arrays[label + '_' + key] = value
            cases.append(dict(label=label, n=n, nt=nt, spectrum=family, injection_bank='chirplet', injection_index=2, injected_amplitude=1.7, injection_shift_samples=.371, model_shift_fixed_samples=.371, seed=SEED+n+(family != 'smooth')))
    OUT.mkdir(exist_ok=True)
    input_path = OUT / 'inputs.npz'
    np.savez(input_path, **arrays)
    source_root = Path(wdm_transform.__file__).parent
    files = ('windows.py', 'datatypes/series.py', 'datatypes/wdm.py', 'backends/jax_backend.py', 'transforms/__init__.py', 'transforms/xp_backend.py', 'transforms/jax_backend.py')
    frozen = dict(
        status='Frozen synthetic arrays and all cases before calculation', seed=SEED, cases=cases,
        scope='Synthetic full-rank stationary-periodic Gaussian correctness only; no taper/band/rank reduction, real data, training or search claim',
        covariance='Positive discrete Fourier covariance eigenvariances lambda_k; Ct=unitary_Fourier^* diag(lambda) unitary_Fourier. White time variance1 gives all lambda1. Interior physical one-sided PSD would be2*dt*lambda; endpoint variances are explicitly retained.',
        coordinates='Q=independent signed packedWDM/sqrt(N); all interiors and sqrt(2) times firstnt/2 DC/Nyquist coefficients; exactlyN independent coordinates',
        likelihood='Normalized N-dimensional Gaussian including logdet and Nlog(2pi); full covariance and fixed covariance whitening compared to declared diagonal approximations',
        amplitude_prior='signed Normal(0,1)', bank_weights='Uniform1/6 over each of two declared synthetic banks; arbitrary toy populations, not astrophysical/glitch priors',
        diagonal_variants=['Exact marginal variances of Q Ct Q.T, ignoring correlations', 'Center-channel interpolation of native covariance eigenvariance, ignoring averaging and correlations'],
        input_sha256=sha(input_path), code_sha256=sha(__file__), packing_helper_sha256=sha(REPO/'studies/wdm_bank_20261010/parity_probe.py'), amplitude_helper_sha256=sha(REPO/'studies/compressed_bank_20261010/bank_math.py'),
        package_source_sha256={p:sha(source_root/p) for p in files},
        runtime={p:importlib.metadata.version(p) for p in ('wdm-transform', 'jax', 'numpy', 'scipy')}, python=sys.version.split()[0], jax_x64=bool(jax.config.jax_enable_x64), devices=[str(x) for x in jax.devices()],
    )
    write_json(OUT/'input_manifest.json', frozen)
    return frozen


def run_case(case, saved):
    started = time.monotonic()
    label, n, nt = case['label'], case['n'], case['nt']
    variance = np.asarray(saved[label+'_variance'])
    noise, data = np.asarray(saved[label+'_noise']), np.asarray(saved[label+'_data'])
    full = full_eigenvalues(variance)
    row = np.fft.irfft(variance, n=n)
    indices = np.arange(n)
    ct = row[(indices[:,None]-indices[None,:]) % n]
    basis_start = time.monotonic()
    q = np.asarray(forward(np.eye(n), nt)).T
    gram = q @ q.T
    eigen_gram = np.linalg.eigvalsh(gram)
    cw = q @ ct @ q.T
    chol_t, chol_w = cholesky(ct, lower=True), cholesky(cw, lower=True)
    normalization = n * np.log(2*np.pi)
    determinant_frequency = float(np.log(variance[[0,-1]]).sum() + 2*np.log(variance[1:-1]).sum())
    determinant_time = float(2*np.log(chol_t.diagonal()).sum())
    determinant_wdm = float(2*np.log(chol_w.diagonal()).sum())
    # The SPD Gram spectrum independently audits rank/isometry and avoids a
    # NumPy2.4.6 slogdet(Q) warning on this sparse-looking orthogonal matrix.
    determinant_q = float(.5 * np.log(eigen_gram).sum())
    basis_seconds = time.monotonic()-basis_start
    wdata = np.asarray(forward(data, nt))[0]
    diagonal_exact = np.diag(cw)
    channels = np.arange(n//nt+1) / (2*(n//nt)*DT)
    native = np.fft.rfftfreq(n, DT)
    centres = np.interp(channels, native, variance)
    diagonal_centres = np.r_[np.tile(centres[1:-1], nt), np.full(nt//2, centres[0]), np.full(nt//2, centres[-1])]
    cov_std = np.sqrt(diagonal_exact)
    corr = cw / cov_std[:,None] / cov_std[None,:]
    off_correlation = corr - np.eye(n)
    basis_audit = dict(
        independent_dimension=n, stored_redundant_coordinates=nt*(n//nt+1), rank=int(np.sum(eigen_gram>1e-10)),
        orthogonality_max_error=float(np.max(abs(gram-np.eye(n)))), gram_eigenvalue_range=[float(eigen_gram.min()),float(eigen_gram.max())],
        transform_log_abs_determinant=determinant_q,
        transform_log_abs_determinant_method='0.5*sum(log(eigenvalues(Q Q.T))); all eigenvalues positively audited',
        logdet_time=determinant_time, logdet_frequency=determinant_frequency, logdet_wdm=determinant_wdm,
        logdet_exact_max_difference=float(max(abs(determinant_time-determinant_frequency),abs(determinant_wdm-determinant_frequency))),
        maximum_absolute_offdiagonal_correlation=float(np.max(abs(off_correlation))),
        mean_squared_offdiagonal_correlation=float(np.sum(off_correlation**2)/(n*(n-1))),
        covariance_diagonal_variance_range=[float(diagonal_exact.min()),float(diagonal_exact.max())],
        covariance_condition_number=float(full.max()/full.min()), basis_and_covariance_setup_seconds=basis_seconds,
        diagonal_logdet_exact_marginals=float(np.log(diagonal_exact).sum()), diagonal_logdet_channel_centres=float(np.log(diagonal_centres).sum()),
    )
    def exact_stats(x):
        wx = np.asarray(forward(x, nt))[0]
        time_dd = float(x @ cho_solve((chol_t,True),x))
        frequency_dd = float(fourier_inner(x,x,variance))
        wdm_dd = float(wx @ cho_solve((chol_w,True),wx))
        whitened_time = np.fft.ifft(np.fft.fft(x)/np.sqrt(full)).real
        whitened_wdm = np.asarray(forward(whitened_time, nt))[0]
        whitened_dd = float(whitened_wdm @ whitened_wdm)
        return dict(
            time=dict(dd=time_dd,log_likelihood=-.5*(normalization+determinant_time+time_dd)),
            fourier=dict(dd=frequency_dd,log_likelihood=-.5*(normalization+determinant_frequency+frequency_dd)),
            exact_wdm=dict(dd=wdm_dd,log_likelihood=-.5*(normalization+determinant_wdm+wdm_dd)),
            whiten_first_wdm=dict(dd=whitened_dd,log_likelihood=-.5*(normalization+determinant_frequency+whitened_dd),whitening_log_jacobian=-.5*determinant_frequency),
            diagonal_exact_marginals=dict(dd=float(np.sum(wx**2/diagonal_exact)),log_likelihood=float(-.5*(normalization+np.log(diagonal_exact).sum()+np.sum(wx**2/diagonal_exact)))),
            diagonal_channel_centres=dict(dd=float(np.sum(wx**2/diagonal_centres)),log_likelihood=float(-.5*(normalization+np.log(diagonal_centres).sum()+np.sum(wx**2/diagonal_centres)))),
        )
    likelihood = dict(noise_only=exact_stats(noise),signal_plus_noise=exact_stats(data))
    for scenario, values in likelihood.items():
        reference = values['fourier']['log_likelihood']
        for value in values.values(): value['log_likelihood_difference_from_fourier']=value['log_likelihood']-reference
    # Evaluate normalized amplitude-marginal bank evidence in every metric.
    priors = np.full(6,1/6)
    comparisons = {}
    for kind in ('chirplet','blip_like'):
        bank = shifted(np.asarray(saved[label+'_'+kind]),case['model_shift_fixed_samples'])
        wbank = np.asarray(forward(bank,nt))
        whiten_bank = np.fft.ifft(np.fft.fft(bank,axis=1)/np.sqrt(full)[None,:],axis=1).real
        whiten_data = np.fft.ifft(np.fft.fft(data)/np.sqrt(full)).real
        wwhite_bank = np.asarray(forward(whiten_bank,nt))
        wwhite_data = np.asarray(forward(whiten_data,nt))[0]
        stats = dict(
            time=(bank @ cho_solve((chol_t,True),data),np.sum(bank*cho_solve((chol_t,True),bank.T).T,axis=1)),
            fourier=(fourier_inner(bank,data[None,:],variance),fourier_inner(bank,bank,variance)),
            exact_wdm=(wbank @ cho_solve((chol_w,True),wdata),np.sum(wbank*cho_solve((chol_w,True),wbank.T).T,axis=1)),
            whiten_first_wdm=(wwhite_bank @ wwhite_data,np.sum(wwhite_bank**2,axis=1)),
            diagonal_exact_marginals=(np.sum(wbank*wdata/diagonal_exact,axis=1),np.sum(wbank**2/diagonal_exact,axis=1)),
            diagonal_channel_centres=(np.sum(wbank*wdata/diagonal_centres,axis=1),np.sum(wbank**2/diagonal_centres,axis=1)),
        )
        comparisons[kind]={}
        b_ref,q_ref=stats['fourier']
        for method,(b,hq) in stats.items():
            bank_bf=float(logsumexp(np.log(priors)+gaussian_amplitude_log_bayes_factor(b,hq,1.0)))
            posterior_var=1/(1+hq)
            posterior_mean=b/(1+hq)
            comparisons[kind][method]=dict(
                log_bayes_factor_vs_noise=bank_bf,
                absolute_log_evidence=likelihood['signal_plus_noise'][method]['log_likelihood']+bank_bf,
                b_max_error_vs_fourier=float(np.max(abs(b-b_ref))),q_max_error_vs_fourier=float(np.max(abs(hq-q_ref))),
                amplitude_posterior_mean_per_template=posterior_mean.tolist(),amplitude_posterior_variance_per_template=posterior_var.tolist(),
            )
        bf_reference=comparisons[kind]['fourier']['log_bayes_factor_vs_noise']
        z_reference=comparisons[kind]['fourier']['absolute_log_evidence']
        for value in comparisons[kind].values():
            value['log_bayes_factor_difference_from_fourier']=value['log_bayes_factor_vs_noise']-bf_reference
            value['absolute_log_evidence_difference_from_fourier']=value['absolute_log_evidence']-z_reference
    model_odds={method:comparisons['chirplet'][method]['absolute_log_evidence']-comparisons['blip_like'][method]['absolute_log_evidence'] for method in comparisons['chirplet']}
    # Native JAX gradients of full-covariance WDM and whiten-first WDM targets.
    jchol=jnp.asarray(chol_w);jfull=jnp.asarray(full);jdiag=jnp.asarray(diagonal_exact)
    def wdm_loglike(x):
        w=forward(x,nt)[0]
        solved=jax.scipy.linalg.solve_triangular(jchol,w,lower=True)
        return -.5*(normalization+determinant_wdm+jnp.sum(solved**2))
    def white_loglike(x):
        white=jnp.fft.ifft(jnp.fft.fft(x)/jnp.sqrt(jfull)).real
        w=forward(white,nt)[0]
        return -.5*(normalization+determinant_frequency+jnp.sum(w**2))
    def diagonal_loglike(x):
        w=forward(x,nt)[0]
        return -.5*(normalization+jnp.sum(jnp.log(jdiag))+jnp.sum(w**2/jdiag))
    reference_data_gradient=-np.fft.ifft(np.fft.fft(data)/full).real
    gradients={}
    for method, target in [('exact_wdm',wdm_loglike),('whiten_first_wdm',white_loglike),('diagonal_exact_marginals',diagonal_loglike)]:
        grad=np.asarray(jax.grad(target)(jnp.asarray(data)))
        gradients[method]=dict(data_gradient_max_absolute_error_from_fourier=float(np.max(abs(grad-reference_data_gradient))),data_gradient_relative_error_from_fourier=float(np.linalg.norm(grad-reference_data_gradient)/np.linalg.norm(reference_data_gradient)))
    template=np.asarray(saved[label+'_chirplet'])[2]
    hf=np.fft.fft(template);hf[n//2]=0
    freq=np.fft.fftfreq(n,DT)
    theta=np.array([.9,.713*DT])
    shifted_template=np.fft.ifft(hf*np.exp(-2j*np.pi*freq*theta[1])).real
    template_derivative=np.fft.ifft(hf*np.exp(-2j*np.pi*freq*theta[1])*(-2j*np.pi*freq)).real
    residual=data-theta[0]*shifted_template
    reference_theta=np.array([fourier_inner(shifted_template,residual,variance),theta[0]*fourier_inner(template_derivative,residual,variance)])
    def residual_jax(parameters):
        h=jnp.fft.ifft(jnp.asarray(hf)*jnp.exp(-2j*jnp.pi*jnp.asarray(freq)*parameters[1])).real
        return jnp.asarray(data)-parameters[0]*h
    for method,target in [('exact_wdm',wdm_loglike),('whiten_first_wdm',white_loglike),('diagonal_exact_marginals',diagonal_loglike)]:
        value=np.asarray(jax.grad(lambda p:target(residual_jax(p)))(jnp.asarray(theta)))
        gradients[method]['amplitude_time_gradient']=value.tolist()
        gradients[method]['amplitude_time_gradient_max_absolute_error_from_fourier']=float(np.max(abs(value-reference_theta)))
    gradients['reference_amplitude_time_gradient']=reference_theta.tolist()
    exact=('time','fourier','exact_wdm','whiten_first_wdm')
    likelihood_error=max(abs(values[m]['log_likelihood_difference_from_fourier']) for values in likelihood.values() for m in exact)
    evidence_error=max(abs(values[m]['absolute_log_evidence_difference_from_fourier']) for values in comparisons.values() for m in exact)
    gradient_error=max(gradients[m]['data_gradient_max_absolute_error_from_fourier'] for m in ('exact_wdm','whiten_first_wdm'))
    parameter_error=max(gradients[m]['amplitude_time_gradient_max_absolute_error_from_fourier'] for m in ('exact_wdm','whiten_first_wdm'))
    return dict(
        case=case,basis_covariance_audit=basis_audit,normalized_likelihood=likelihood,finite_bank_evidence=comparisons,
        toy_chirplet_vs_blip_like_log_odds_equal_model_priors=model_odds,
        toy_model_warning='These declared synthetic banks illustrate evidence parity only; they do not define astrophysical CCSN/glitch populations or demonstrate classification performance',
        gradients=gradients,maximum_exact_likelihood_error=likelihood_error,maximum_exact_absolute_evidence_error=evidence_error,
        exact_data_gradient_max_error=gradient_error,exact_parameter_gradient_max_error=parameter_error,
        numerical_passed=bool(basis_audit['rank']==n and abs(determinant_q)<1e-9 and basis_audit['orthogonality_max_error']<1e-10 and basis_audit['logdet_exact_max_difference']<1e-9 and likelihood_error<1e-8 and evidence_error<1e-8 and gradient_error<1e-8 and parameter_error<1e-7),
        seconds=time.monotonic()-started,
    )


def main():
    start=time.monotonic();frozen=inputs()
    report=dict(scope=frozen['scope'],input_manifest_sha256=sha(OUT/'input_manifest.json'),cases=[],status='running')
    write_json(OUT/'likelihood_probe.json',report)
    with np.load(OUT/'inputs.npz') as saved:
        for case in frozen['cases']:
            result=run_case(case,saved);report['cases'].append(result)
            report['wall_seconds']=time.monotonic()-start
            write_json(OUT/'likelihood_probe.json',report)
            print(json.dumps(dict(label=case['label'],numerical_passed=result['numerical_passed'],maximum_exact_likelihood_error=result['maximum_exact_likelihood_error'],maximum_exact_absolute_evidence_error=result['maximum_exact_absolute_evidence_error'],maximum_offdiagonal_correlation=result['basis_covariance_audit']['maximum_absolute_offdiagonal_correlation'],diagonal_loglike_errors={m:result['normalized_likelihood']['signal_plus_noise'][m]['log_likelihood_difference_from_fourier'] for m in ('diagonal_exact_marginals','diagonal_channel_centres')},seconds=result['seconds'])),flush=True)
    report['status']='completed';report['numerical_passed']=all(c['numerical_passed'] for c in report['cases'])
    report['exactness']='With allN independent normalized coordinates, fullCw=Q Ct Q.T has the same normalized Gaussian density, evidence and gradient as time/Fourier; fixed-covariance whitening beforeQ also has identical density when its log-Jacobian is included.'
    report['approximation']='Diagonal WDM covariance discards transformed correlations; channel-center variances additionally approximate window-averaged variance. Both define different normalized Gaussian targets, even for stationary colored noise.'
    report['next_gate']='Validate retained covariance/normalization and local dependence for actual tapered/banded detector segments and declared PSD estimation; then matched finite signal/glitch banks with normalized nuisance priors and disjoint calibration/evaluation. No search gain follows from synthetic coordinate parity.'
    report['wall_seconds']=time.monotonic()-start
    write_json(OUT/'likelihood_probe.json',report)
    print(json.dumps(dict(status=report['status'],numerical_passed=report['numerical_passed'],wall_seconds=report['wall_seconds'])),flush=True)


if __name__=='__main__':main()
