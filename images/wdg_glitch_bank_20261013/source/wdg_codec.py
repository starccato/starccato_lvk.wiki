"""Training-only signed physical Gaussian WDG deployment archives.

The independent packing removes Wilson edge duplication; it does not assert
statistical independence. Shape generators retain their published hidden
layers and empirical 97-point index. Amplitude is external, with no decoder
normalization and no claim about a continuous latent prior.
"""
from __future__ import annotations
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

import bank_compression as c

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'out_wdg_glitch_bank_20261013'
DEST=OUT/'wdg_codec'
OPTIONS=dict(fs=4096.,nt=64,nu=.5,support=16)
N=2048
SIGMA_H=1e-21*np.sqrt(407/OPTIONS['fs'])
GATE=.01
BANKS=dict(globalPCA8='physical_time_pca8',localWDGPCA8='physical_wdg_local8')
EXPECTED_BANK_FREEZE='ee7d97b3f5dcfeaa8beb552d3681d10f7797dbcb1cba31d6a8ae47e8424f95f5'


def analysis(physical):
    """Physical rows ->2048 signed independent Gaussian Wilson coordinates."""
    x=np.atleast_2d(np.asarray(physical,dtype=np.float64))
    c.require(x.shape[1]==N and np.isfinite(x).all(),'Invalid physical codec input')
    return c._forward(x,'gaussian',OPTIONS)


def synthesis(coefficients):
    """Packed coordinates ->same complete physical frame, in float64."""
    q=np.atleast_2d(np.asarray(coefficients,dtype=np.float64))
    c.require(q.shape[1]==N and np.isfinite(q).all(),'Invalid independent coefficients')
    return c._inverse(q,'gaussian',OPTIONS)


def load_archive(path):
    with np.load(path,allow_pickle=False) as z:return {k:np.asarray(z[k]) for k in z.files}


def hidden_activations(a,codes):
    z=jnp.asarray(codes,dtype=jnp.float32)
    for i in range(2):z=jnp.tanh(z@jnp.asarray(a[f'decoder_{i}_w'])+jnp.asarray(a[f'decoder_{i}_b']))
    return np.asarray(z,dtype=np.float64)


def decode_coefficients(path,codes=None):
    """Direct coefficient decoder; default codes are the97 frozen train index."""
    a=load_archive(path)
    if 'coefficients' in a:
        c.require(codes is None,'Finite raw bank accepts only its stored index')
        return a['coefficients'].astype(np.float64)
    if 'basis_coefficients' in a:
        z=a['train_coordinates'] if codes is None else np.asarray(codes)
        return z.astype(np.float64)@a['basis_coefficients'].astype(np.float64).T+a['mean_coefficients'].astype(np.float64)
    z=a['train_latents'] if codes is None else codes
    h=hidden_activations(a,z)
    return h@a['decoder_2_w_coefficients'].astype(np.float64)+a['decoder_2_b_coefficients'].astype(np.float64)


def physical_deployment(a,method,codes=None):
    if method.startswith('pca'):
        z=a['train_coordinates'] if codes is None else codes
        return np.asarray(z,dtype=np.float64)@a['basis_source'].astype(np.float64).T+a['mean_source'].astype(np.float64)
    z=a['train_latents'] if codes is None else codes
    return hidden_activations(a,z)@a['decoder_2_w'].astype(np.float64)+a['decoder_2_b'].astype(np.float64)


def max_normal_score_drift(candidate,source,operator):
    """Max over97 (or probe) rows and4 fixed physical Normal observations.

    Observation noise is standard Normal in this declared stationary Fourier
    coordinate convention. This is a conditional arithmetic probe only.
    The delta expression avoids subtracting large, nearly equal scores.
    """
    x=np.asarray(source,dtype=np.float64)@operator.T
    delta=(np.asarray(candidate,dtype=np.float64)-source)@operator.T
    noise=np.random.default_rng(2026101342).normal(size=(4,len(operator)))
    observations=noise+x[0]
    drift=delta@observations.T-np.sum(x*delta,axis=1)[:,None]-.5*np.sum(delta*delta,axis=1)[:,None]
    return float(np.max(np.abs(drift)))


def compare(candidate,source,operators):
    relative=np.sum((candidate-source)**2,axis=1)/np.maximum(np.sum(source**2,axis=1),1e-300)
    scores={band:max_normal_score_drift(candidate,source,op) for band,op in operators.items()}
    return dict(physical_max_absolute=float(np.max(abs(candidate-source))),physical_relative_sse_max=float(np.max(relative)),
                max_normal_probe_score_discrepancy_nats=scores,score_gate_nats=GATE,score_gate_passed=max(scores.values())<=GATE)


def save_archive(path,arrays,**metadata):
    path.parent.mkdir(parents=True,exist_ok=True)
    c.require(not path.exists(),'Preserve existing codec archive')
    np.savez_compressed(path,**arrays)
    inventory={k:dict(shape=list(a.shape),dtype=str(a.dtype),payload_bytes=a.nbytes,sha256=c.digest(a)) for k,a in arrays.items()}
    return dict(path=str(path.resolve()),sha256=c.sha(path),payload_bytes=sum(a.nbytes for a in arrays.values()),
                archive_bytes=path.stat().st_size,array_schema=inventory,**metadata)


def immutable_snapshot():
    """Hash model artifacts only; never open detector/evaluation strain."""
    paths=[]
    for bank in BANKS:
        for tag in (bank,bank+'_shape'):
            folder=OUT/('compression_'+tag)
            paths.extend(p for p in folder.glob('compression_*') if p.is_file() and p.suffix in ('.npz','.json','.csv'))
    return {str(p.relative_to(OUT)):c.sha(p) for p in sorted(paths)}


def direct_timing(a,method):
    """4096 Normal inputs are cost probes, not a continuous prior."""
    dim=a['train_coordinates'].shape[1] if method.startswith('pca') else a['train_latents'].shape[1]
    z=jnp.asarray(np.random.default_rng(2026101377).normal(size=(4096,dim)),dtype=jnp.float32)
    if method.startswith('pca'):
        w=jnp.asarray(a['basis_coefficients'].T,dtype=jnp.float64);b=jnp.asarray(a['mean_coefficients'],dtype=jnp.float64)
        def kernel(v):return v.astype(jnp.float64)@w+b
    else:
        w=jnp.asarray(a['decoder_2_w_coefficients'],dtype=jnp.float64);b=jnp.asarray(a['decoder_2_b_coefficients'],dtype=jnp.float64)
        def kernel(v):
            for i in range(2):v=jnp.tanh(v@jnp.asarray(a[f'decoder_{i}_w'])+jnp.asarray(a[f'decoder_{i}_b']))
            return v.astype(jnp.float64)@w+b
    function=jax.jit(kernel)
    began=time.perf_counter();jax.block_until_ready(function(z));first=time.perf_counter()-began
    warm=[]
    for _ in range(3):
        began=time.perf_counter();jax.block_until_ready(function(z));warm.append(time.perf_counter()-began)
    return dict(draws=4096,compile_plus_first_seconds=first,warm_seconds=warm,warm_median_seconds=float(np.median(warm)),
                output_coefficients_bytes=4096*N*8,scope='Direct signed coefficient generation only; Normal inputs are a cost control')


def main():
    started=time.perf_counter()
    c.require(not(DEST/'manifest.json').exists(),'Codec is already frozen; use existing manifest')
    c.require(c.sha(OUT/'bank_freeze.json')==EXPECTED_BANK_FREEZE,'Bank input freeze changed')
    frozen=c.read(OUT/'bank_freeze.json');shape_freeze=c.read(OUT/'shape_compression_freeze.json')
    c.require(shape_freeze['bank_freeze_sha256']==EXPECTED_BANK_FREEZE,'Shape follow-up input differs')
    before=immutable_snapshot()
    with np.load(OUT/'bank_arrays.npz',allow_pickle=False) as z:
        ids=np.asarray(z['event_ids']).astype(str);roles=np.asarray(z['roles']).astype(str);training=roles=='train'
        raw={bank:np.asarray(z[key],dtype=float)[training] for bank,key in BANKS.items()}
    c.require(sum(training)==97 and sum(roles=='validation')==25,'Unexpected bank role counts')
    ids=ids[training];weights=np.full(97,1/97,dtype=np.float64)
    with np.load(OUT/'shape_compression_norms.npz',allow_pickle=False) as z:
        c.require(np.array_equal(np.asarray(z['event_ids']).astype(str)[training],ids),'Shape index changed')
        norms={bank:np.asarray(z[bank+'_shape'],dtype=float)[training] for bank in BANKS}
    with np.load(OUT/'prepared.npz',allow_pickle=False) as z:
        c.require(np.array_equal(np.asarray(z['event_ids']).astype(str)[training],ids),'Alignment index differs')
        keys=('detectors','catalog_gps','analysis_epochs','peak_epochs','frame_epochs','catalog_fractional_native_samples','crop_start','crop_stop','peak_index','observed_peak_sign')
        alignment={k:np.asarray(z[k])[training] for k in keys};alignment['event_ids']=ids;alignment['frame_time']=np.asarray(z['frame_time'])
    with np.load(OUT/'compression_reference_operators.npz',allow_pickle=False) as z:
        raw_operators={k:np.asarray(z[k],dtype=float) for k in ('primary','secondary')}
    shape_operators={k:v*SIGMA_H for k,v in raw_operators.items()}
    model_sources=c.sources();data_manifest=c.read(OUT/'data_manifest.json')
    c.require(c.sha(OUT/'data_manifest.json')==frozen['data_manifest_sha256'],'Conditioning provenance changed')
    c.require(model_sources['compression']==frozen['sources']['bank_compression.py'],'Frozen compression module changed')
    provenance=dict(status='Signed physical independent Wilson packing; training index only',codec_sha256=c.sha(__file__),
        bank_freeze_sha256=EXPECTED_BANK_FREEZE,bank_arrays_sha256=frozen['bank_arrays_sha256'],prepared_sha256=frozen['prepared_sha256'],
        data_manifest_sha256=frozen['data_manifest_sha256'],shape_compression_freeze_sha256=c.sha(OUT/'shape_compression_freeze.json'),
        reference_operators_sha256=c.sha(OUT/'compression_reference_operators.npz'),shape_norms_sha256=c.sha(OUT/'shape_compression_norms.npz'),
        transform_sources=model_sources,transform_options=OPTIONS,frame_samples=N,physical_frame_seconds=N/OPTIONS['fs'],
        independent_coefficients=2048,packing='Time-major interior64x31, then32 unique DC and32 unique Nyquist; unique edge times0..31 multipliedsqrt2; all coefficients dividedsqrt2048',
        signed_coefficients=True,magnitude_only=False,whitened=False,statistical_coefficient_independence_claim=False,
        frame_preserves_full_Nyquist=True,new_taper=False,new_shift=False,new_recenter=False,
        alignment='Frozen2048 sample crop of long4s denoiser synthesis; frame epochs and original native fractional catalog offsets retained',
        detector_class='GravitySpy blip point estimates; detector stored per training index',extraction_uncertainty_propagated=False,
        conditioning=data_manifest['conditioning'],conditioning_provenance_hash=frozen['data_manifest_sha256'],
        conditioning_array_hashes={k:data_manifest['array_schema'][k]['sha256'] for k in ('primary_gain_long','primary_mask_long','psd_long','window_long','primary_band_rms_scale')},
        prior_index_count=97,prior_role='train',weights='uniform1/97',validation_templates_in_prior=False,negative_templates_duplicated=False,
        external_amplitude='Raw bank can be converted to teacher shape by dividing by stored original complete-frame hRSS; shape generators already use teacher-normalized targets. Apply signed amplitude externally.',
        prior_probe_hRSS=SIGMA_H,no_after_decoder_normalization=True,continuous_latent_prior_validated=False,
        target_scope='Observed noisy/reference-denoised .5s bank estimates; no clean glitch truth; lost long-synthesis tails are unchanged',
        score_scope='Stationary untapered Fourier primary30-1024Hz/secondary300-800Hz first-training PSD;4 deterministic Normal observations, conditional numerical checks')
    DEST.mkdir(parents=True,exist_ok=True);c.write(DEST/'provenance.json',provenance)
    align=save_archive(DEST/'training_alignment.npz',alignment,kind='shared_training_only_alignment')
    records=[];checks=[]
    for bank,physical in raw.items():
        original_norm=np.sqrt(np.sum(physical**2,axis=1)/OPTIONS['fs'])
        c.require(np.array_equal(original_norm,norms[bank]),'Teacher hRSS changed')
        q=analysis(physical)
        for label,dtype in (('f64',np.float64),('f32',np.float32)):
            arrays=dict(coefficients=q.astype(dtype),event_ids=ids,uniform_weights=weights,original_complete_frame_hRSS=norms[bank])
            record=save_archive(DEST/'banks'/f'{bank}_{label}.npz',arrays,kind='signed_physical_training_bank',bank=bank,dtype=str(np.dtype(dtype)),
                coefficient_units='strain',hRSS_units='strain sqrt(s)',source_key=BANKS[bank],default_recommended=label=='f64')
            replay=synthesis(arrays['coefficients']);check=compare(replay,physical,raw_operators)
            check.update(bank=bank,method='original',precision=label,comparison='WDG bank synthesis vs frozen original physical bank',event_count=97)
            records.append(record);checks.append(check)
        folder=OUT/('compression_'+bank+'_shape');assessment=c.read(folder/'compression_assessment.json')
        meta=c.read(folder/'compression_prepare.json');trained=c.read(folder/'compression_frozen.json')
        c.require(c.sha(folder/'compression_prepare.json')==trained['prepare_sha256'],'Shape preparation changed')
        c.require(meta['transform_options']==OPTIONS and meta['sources']==model_sources,'Frozen transform/model source changed')
        c.require(assessment['predictions_sha256']==c.sha(folder/'compression_predictions.npz'),'Published finite templates changed')
        methods=[f'pca{r}' for r in (4,8,16,32)]+[f'{domain}_beta1_d8_s{seed}' for domain in ('time','meyer','gaussian') for seed in (0,1)]
        deploy_index={v['method']:v for v in assessment['deployments']}
        with np.load(folder/'compression_predictions.npz',allow_pickle=False) as published:
            for method in methods:
                path=folder/f'compression_{method}_deployment.npz'
                c.require(c.sha(path)==deploy_index[method]['sha256'],'Physical deployment changed')
                source=load_archive(path);finite=np.asarray(published[method+'__train'],dtype=np.float64)
                deployed=physical_deployment(source,method)
                if method.startswith('pca'):
                    transform=dict(mean_coefficients=analysis(source['mean_source'][None,:])[0],basis_coefficients=analysis(source['basis_source'].T).T,
                                   train_coordinates=source['train_coordinates'])
                else:
                    transform={k:source[k] for k in ('decoder_0_w','decoder_0_b','decoder_1_w','decoder_1_b','train_latents')}
                    transform.update(decoder_2_w_coefficients=analysis(source['decoder_2_w']),decoder_2_b_coefficients=analysis(source['decoder_2_b'][None,:])[0])
                for label,dtype in (('f64',np.float64),('f32',np.float32)):
                    arrays={k:(v.astype(dtype) if 'coefficients' in k else v) for k,v in transform.items()}
                    arrays.update(event_ids=ids,uniform_weights=weights,original_complete_frame_hRSS=norms[bank])
                    archive=DEST/'generators'/ (bank+'_shape') /f'{method}_{label}.npz'
                    record=save_archive(archive,arrays,kind='direct_shape_coefficient_generator',bank=bank,method=method,dtype=str(np.dtype(dtype)),
                        coefficient_units='unit teacher hRSS shape (s^-1/2)',physical_deployment_sha256=c.sha(path),
                        published_finite_templates_sha256=assessment['predictions_sha256'],physical_float32_deployment_payload_bytes=deploy_index[method]['payload_bytes'],
                        no_after_decoder_normalization=True,continuous_latent_prior_validated=False,empirical_training_index_count=97,
                        arithmetic_mode='Original float32 hidden layers and empirical codes; stored coefficient final layer promoted to float64 for final affine and inverse',
                        default_recommended=label=='f64')
                    q_replay=decode_coefficients(archive);replay=synthesis(q_replay)
                    arith=compare(replay,deployed,shape_operators);fidelity=compare(replay,finite,shape_operators)
                    check=dict(bank=bank,method=method,precision=label,event_count=97,
                        arithmetic_replay_vs_float64_physical_deployment=arith,fidelity_to_exact_published_float32_finite_templates=fidelity,
                        published_template_reference='Exact stored float32 waveform promoted to float64, external fixed sigma_H, no normalization',
                        coefficient_affine_relative_sse_max=float(np.max(np.sum((q_replay-analysis(deployed))**2,axis=1)/np.maximum(np.sum(deployed**2,axis=1),1e-300))))
                    if label=='f64':
                        record['direct_coefficient_decoder_timing']=direct_timing(arrays,method)
                        # Cache can be set up from only the transformed final rows,
                        # using the actual finite Gaussian inverse. No2048-square
                        # physical/WDG map is stored or required per draw.
                        began=time.perf_counter()
                        w=arrays['basis_coefficients'].T if method.startswith('pca') else arrays['decoder_2_w_coefficients']
                        b=arrays['mean_coefficients'] if method.startswith('pca') else arrays['decoder_2_b_coefficients']
                        score_columns=synthesis(w)@shape_operators['primary'].T;score_offset=synthesis(b[None,:])[0]@shape_operators['primary'].T
                        obs=np.random.default_rng(2026101342).normal(size=len(shape_operators['primary']))+shape_operators['primary']@finite[0]
                        linear=score_columns@(obs-score_offset);gram=score_columns@score_columns.T;constant=np.asarray(score_offset@obs-.5*score_offset@score_offset)
                        record['optional_score_cache']=dict(payload_bytes=linear.nbytes+gram.nbytes+constant.nbytes,setup_seconds=time.perf_counter()-began,
                            dimension=len(w),temporary_columns_bytes=score_columns.nbytes,physical_reference_operator_bytes=shape_operators['primary'].nbytes,
                            per_draw_WDG_inverse_required=False,shared_dense_2048_square_map_bytes=0,
                            interpretation='Conditional fixed stationary likelihood cache; external nuisance changes require rebuilding')
                        coordinates=arrays['train_coordinates'].astype(float) if method.startswith('pca') else hidden_activations(arrays,arrays['train_latents'])
                        cached=constant+coordinates@linear-.5*np.sum((coordinates@gram)*coordinates,axis=1)
                        whitened=replay@shape_operators['primary'].T;direct=whitened@obs-.5*np.sum(whitened*whitened,axis=1)
                        check['cached_score_vs_direct_max_discrepancy_nats']=float(np.max(abs(cached-direct)))
                        check['cached_score_gate_passed']=check['cached_score_vs_direct_max_discrepancy_nats']<=GATE
                    records.append(record);checks.append(check)
                print('CODEC_GENERATOR',bank,method,flush=True)
    c.require(before==immutable_snapshot(),'Existing raw/shape training artifacts mutated')
    recommended=[v for v in checks if v['precision']=='f64']
    passed=all(v.get('score_gate_passed',True) and v.get('arithmetic_replay_vs_float64_physical_deployment',{}).get('score_gate_passed',True)
        and v.get('fidelity_to_exact_published_float32_finite_templates',{}).get('score_gate_passed',True) and v.get('cached_score_gate_passed',True) for v in recommended)
    failures=[v for v in checks if not(v.get('score_gate_passed',True) and v.get('arithmetic_replay_vs_float64_physical_deployment',{}).get('score_gate_passed',True)
        and v.get('fidelity_to_exact_published_float32_finite_templates',{}).get('score_gate_passed',True) and v.get('cached_score_gate_passed',True))]
    c.write(DEST/'checks.json',dict(status='Recommendedfloat64codec passed' if passed else 'Recommendedcodec failed',checks=checks,
        failures_preserved=failures,score_gate_nats=GATE,original_compression_artifacts_immutable=True,prior_archive_train_only=True,
        fixed_probe_hRSS=SIGMA_H,observations=4,reference_noise_calibration_validated=False))
    c.write(DEST/'manifest.json',dict(status='wdg_codec_complete' if passed else 'wdg_codec_failed',provenance_sha256=c.sha(DEST/'provenance.json'),
        checks_sha256=c.sha(DEST/'checks.json'),shared_alignment=align,archives=records,archive_count=len(records),
        recommended_float64_archives=sum(v['default_recommended'] for v in records),float32_candidate_archives=sum(not v['default_recommended'] for v in records),
        total_payload_bytes=sum(v['payload_bytes'] for v in records)+align['payload_bytes'],total_archive_bytes=sum(v['archive_bytes'] for v in records)+align['archive_bytes'],
        elapsed_seconds=time.perf_counter()-started,all_recommended_codec_gates_passed=passed,
        numerical_failure_count=len(failures),existing_model_artifacts_immutable=True,no_validation_templates_in_prior_archives=True,
        independent_replay_pending=True,scope='Local signed coefficient deployment; no real-noise evidence claim or continuous latent prior validation'))
    print('WDG_CODEC_COMPLETE',passed,'archives',len(records),'failures',len(failures),flush=True)
    c.require(passed,'Recommendedfloat64codec failed; checks/failures preserved')


if __name__=='__main__':main()
