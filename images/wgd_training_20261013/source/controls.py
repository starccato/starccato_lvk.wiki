"""Small synthetic controls of matched training geometry; no model fitting.

Only the frozen training grid and one original calibration PSD are read.
Synthetic rows test exact PCA, physical range, transform/edge normalization,
fractional shifts, covariance and common losses before the runner freezes.
"""
from __future__ import annotations

import hashlib
import ast
import json
from pathlib import Path
import time

import jax
import numpy as np
from scipy.linalg import solve_triangular
from scipy.signal.windows import tukey
from wdm_transform import TimeSeries

from geometry import TrainingGeometry,DOMAINS,N,FS,NT,independent_pack,independent_unpack,packed_to_grid,grid_to_packed,array_sha

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'out_wgd_training_20261013'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_controls():
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    inventory_path=REPO/'out_wgd_inference_20261012/input_inventory.json'
    inventory=json.loads(inventory_path.read_text())
    train_record=inventory['waveform_sources']['train']
    if sha(train_record['path'])!=train_record['sha256']:raise ValueError('Frozen training source changed')
    with np.load(train_record['path'],allow_pickle=False) as saved:grid=np.asarray(saved['time'])
    episode=next(e for e in inventory['episodes'] if e['id']=='H1_1258965492')
    if sha(episode['path'])!=episode['sha256']:raise ValueError('Calibration archive changed')
    with np.load(episode['path'],allow_pickle=False) as saved:
        original_psd=np.asarray(saved['noise_H1_psd'])
    psd=np.interp(np.fft.rfftfreq(N,1/FS),np.fft.rfftfreq(2*(len(original_psd)-1),1/FS),original_psd)
    geom=TrainingGeometry.build(grid,psd)
    rng=np.random.default_rng(2026101301)
    native=rng.normal(size=(288,407))
    source=geom.native_to_source(native)
    physical=geom.physical(native)
    errors=dict(complete_source_norm=float(np.max(abs(np.sum(physical*physical,axis=1)-407))),
                physical_basis_orthogonality=geom.metadata['physical_source_basis_orthogonality_max_error'])
    # Direct raw-native embedding and Fourier phase, independent of cached basis.
    insertion=N//2+int(np.floor(grid[0]*FS));offset=grid[0]-(insertion-N//2)/FS
    manual=np.zeros((len(native),N));manual[:,insertion:insertion+407]=native*tukey(407,.2)
    nyq=(-1.)**np.arange(N);manual-=(manual@nyq)[:,None]*nyq[None,:]/N
    manual=np.fft.irfft(np.fft.rfft(manual,axis=1)*np.exp(-2j*np.pi*np.fft.rfftfreq(N,1/FS)*offset),n=N,axis=1)
    manual*=np.sqrt(407/np.sum(manual*manual,axis=1))[:,None]
    errors['independent_native_embedding']=float(np.max(abs(manual-physical)))
    domains={}
    for domain in DOMAINS:
        features=geom.features(native,domain)
        expected=source if domain=='compact' else physical
        if domain in ('meyer','gaussian'):
            options=dict(window=domain)
            if domain=='gaussian':options.update(nu=.5,support=16)
            w=TimeSeries(physical,dt=1/FS,backend='jax').to_wdm(nt=NT,**options)
            expected=independent_pack(np.asarray(w.coeffs))/np.sqrt(N)
        arbitrary=rng.normal(size=(16,features.shape[1]))
        projected=geom.project(arbitrary,domain)
        delta=features[1:]-features[:-1]
        source_delta=source[1:]-source[:-1]
        loss=geom.reconstruction_loss(features[1:],features[:-1],domain)
        reference=.5*np.einsum('bi,ij,bj->b',source_delta,geom.Ghybrid,source_delta)
        domains[domain]=dict(direct_transform_max_error=float(np.max(abs(features-expected))),
            source_roundtrip_max_error=float(np.max(abs(geom.to_source(features,domain)-source))),
            source_norm_max_error=float(np.max(abs(np.sum(features*features,axis=1)-407))),
            projector_idempotence_max_error=float(np.max(abs(geom.project(projected,domain)-projected))),
            common_hybrid_loss_max_error=float(np.max(abs(loss-reference))),
            arbitrary_output_unsupported_fraction_mean=float(np.mean(geom.unsupported_fraction(arbitrary,domain))),
            projected_unsupported_fraction_max=float(np.max(geom.unsupported_fraction(projected,domain))))
        for key in ('direct_transform_max_error','source_roundtrip_max_error','projector_idempotence_max_error','common_hybrid_loss_max_error'):
            errors[domain+'_'+key]=domains[domain][key]
    packed=rng.normal(size=(4,N))
    errors['unique_edge_pack_roundtrip']=float(np.max(abs(independent_pack(independent_unpack(packed))-packed)))
    errors['physical_grid_roundtrip']=float(np.max(abs(grid_to_packed(packed_to_grid(packed))-packed)))
    # Independent existing all-source covariance reference, never imported into geometry.
    reference_path=REPO/'studies/faithful_pilot/full_window_reference.py'
    reference_tree=ast.parse(reference_path.read_text())
    definition=next(n for n in reference_tree.body if isinstance(n,ast.FunctionDef) and n.name=='covariance')
    namespace={'np':np}
    exec(compile(ast.Module(body=[definition],type_ignores=[]),str(reference_path),'exec'),namespace)
    bins=np.arange(150,401);data_window=tukey(N,.2)
    covariance=namespace['covariance'](psd,data_window,bins)
    errors['independent_covariance_max_error']=float(np.max(abs(covariance-geom.covariance_band)))
    delays=[]
    for delay in (0.,.003173,.02):
        delayed=np.fft.irfft(np.fft.rfft(physical,axis=1)*np.exp(-2j*np.pi*np.fft.rfftfreq(N,1/FS)*delay),n=N,axis=1)
        spectrum=np.fft.rfft((delayed-delayed.mean(axis=1)[:,None])*data_window,axis=1)*1e-22/FS
        weighted=np.c_[spectrum[:,bins].real*np.sqrt(4*(FS/N)/psd[bins]),spectrum[:,bins].imag*np.sqrt(4*(FS/N)/psd[bins])]
        expected=solve_triangular(np.linalg.cholesky(covariance),weighted.T,lower=True).T
        error=float(np.max(abs(source@geom.measurement_operator(delay=delay).T-expected)))
        delays.append(dict(delay=delay,direct_measurement_max_error=error,complete_source_norm_max_error=float(np.max(abs(np.sum(delayed*delayed,axis=1)-407)))))
        errors['fractional_delay_'+str(delay)]=error
    pca=[]
    for metric in ('hybrid','band','physical'):
        fits=geom.fit_pca(source[:256],metric=metric)
        factor={'hybrid':geom.factor_hybrid,'band':geom.band_factor,'physical':np.eye(geom.source_rank)}[metric]
        mean=source[:256].mean(axis=0)
        singular=np.linalg.svd((source[:256]-mean)@factor,compute_uv=False)
        for rank,fit in fits.items():
            scores=(source-mean)@fit['score_map'];prediction=mean+scores@fit['basis_source'].T
            residual=(source[:256]-prediction[:256])@factor
            optimum_error=abs(np.sum(residual*residual)-np.sum(singular[rank:]**2))
            domain_error=0.
            for domain in DOMAINS:
                actual=geom.features(native,domain)
                # Independently fit PCA to the domain's actual weighted observations.
                _,_,v=np.linalg.svd((actual[:256]-actual[:256].mean(axis=0))@geom.loss_operator(domain,metric),full_matrices=False)
                retained=(actual-actual[:256].mean(axis=0))@geom.loss_operator(domain,metric)@v[:rank].T
                reference=(source-mean)@factor
                best_error=np.sum(reference*reference,axis=1)-np.sum(retained*retained,axis=1)
                physical_error=np.sum(((source-prediction)@factor)**2,axis=1)
                domain_error=max(domain_error,float(np.max(abs(best_error-physical_error))))
            pca.append(dict(metric=metric,rank=rank,training_best_rank_SSE_max_error=float(optimum_error),domain_weighted_PCA_residual_max_error=domain_error))
            errors[metric+'_pca'+str(rank)]=max(float(optimum_error),domain_error)
    state=geom.save(OUT/'geometry_controls_cache.npz')
    loaded=TrainingGeometry.load(OUT/'geometry_controls_cache.npz')
    errors['geometry_save_load']=float(np.max(abs(loaded.Ghybrid-geom.Ghybrid)))
    report=dict(scope='Synthetic training-geometry arithmetic, physical range and exact PCA invariance; no VAE fitting/no evidence validation/no noise adequacy claim',
        seed=2026101301,synthetic_training_rows=256,synthetic_test_rows=32,geometry=geom.metadata,
        domains=domains,delays=delays,pca=pca,max_errors=errors,gate=1e-8,passed=bool(max(errors.values())<1e-8),
        code_sha256=sha(__file__),geometry_code_sha256=sha(HERE/'geometry.py'),input_inventory_sha256=sha(inventory_path),
        training_source_sha256=train_record['sha256'],reference_archive_sha256=episode['sha256'],optional_cache=state,
        independent_covariance_reference_sha256=sha(reference_path),
        package_backend='Existing JAX runtime with read-only updated wdm_transform source',jax_version=jax.__version__,
        seconds=time.perf_counter()-start)
    (OUT/'geometry_controls.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('GEOMETRY_CONTROLS',report['passed'],max(errors.values()),'seconds',report['seconds'],flush=True)
    return report


if __name__=='__main__':run_controls()
