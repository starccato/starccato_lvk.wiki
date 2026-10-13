"""Independent signed-WDG archive/decoder and native real-observation replay.

Every44 archive is checked without altering it. NumPy supplies independent
Wilson packing/synthesis; the declared float32 hidden arithmetic is separately
evaluated with JAX. Native-crop finite evidence fidelity uses all25 development
validation observations and the same97x33 finite prior. No timing benchmark,
new fit, data fetch or final/evaluation role is performed.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import matmul_toeplitz, solve_triangular
from scipy.special import logsumexp

import audit as transform_reference
import evidence_audit as evidence_reference
import wdg_codec as codec_api

jax.config.update('jax_enable_x64',True)
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'out_wdg_glitch_bank_20261013'
DEST=OUT/'wdg_codec'
N,NL,FS=2048,16384,4096
SIGMA=1e-21*np.sqrt(407/FS)
GATE=.01


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    temporary=Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temporary.replace(path)


def load(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}


def hidden(a):
    z=jnp.asarray(a['train_latents'],dtype=jnp.float32)
    for i in range(2):z=jnp.tanh(z@jnp.asarray(a[f'decoder_{i}_w'],dtype=jnp.float32)+jnp.asarray(a[f'decoder_{i}_b'],dtype=jnp.float32))
    return np.asarray(z,dtype=np.float64)


def decoded(a):
    if 'coefficients' in a:return a['coefficients'].astype(float)
    if 'basis_coefficients' in a:
        return a['train_coordinates'].astype(float)@a['basis_coefficients'].astype(float).T+a['mean_coefficients'].astype(float)
    return hidden(a)@a['decoder_2_w_coefficients'].astype(float)+a['decoder_2_b_coefficients'].astype(float)


def physical(a):
    if 'basis_source' in a:
        return a['train_coordinates'].astype(float)@a['basis_source'].astype(float).T+a['mean_source'].astype(float)
    return hidden(a)@a['decoder_2_w'].astype(float)+a['decoder_2_b'].astype(float)


def probe_drift(candidate,source,operator):
    x=source@operator.T;delta=(candidate-source)@operator.T
    observed=np.random.default_rng(2026101342).normal(size=(4,len(operator)))+x[0]
    values=delta@observed.T-np.sum(x*delta,axis=1)[:,None]-.5*np.sum(delta*delta,axis=1)[:,None]
    return float(np.max(abs(values)))


def check_inventory(a,record):
    return (set(a)==set(record['array_schema']) and all(list(a[k].shape)==v['shape'] and str(a[k].dtype)==v['dtype']
        and a[k].nbytes==v['payload_bytes'] and transform_reference.array_sha(a[k])==v['sha256']
        for k,v in record['array_schema'].items()))


def fft_features(x):
    value=np.fft.rfft((x-x.mean(axis=-1,keepdims=True))*np.asarray(__import__('scipy').signal.windows.tukey(N,.2)),axis=-1)/FS
    value=value[...,150:401]
    return np.c_[value.real,value.imag]


def feature_bank(frames):
    return fft_features(np.concatenate([evidence_reference.shift(frames*SIGMA,j) for j in range(-16,17)]))


def metric(psd_long,psd_short,rows):
    lag=np.fft.irfft(FS*psd_long/2,n=NL)[:N]
    w=np.tile(np.sqrt(4*(FS/N)/psd_short[150:401]),2)
    covariance=(rows@matmul_toeplitz((lag,lag),rows.T,check_finite=True))*w[:,None]*w[None,:]
    covariance=(covariance+covariance.T)/2
    l=np.linalg.cholesky(covariance)
    return l,w


def logbf(features,observation,chol,weights):
    t=solve_triangular(chol,(features*weights).T,lower=True).T
    b=t@observation;q=np.einsum('ij,ij->i',t,t)
    return float(logsumexp(.5*b*b/(1+q)-.5*np.log1p(q))-np.log(len(t)))


def run():
    began=time.perf_counter();manifest=json.loads((DEST/'manifest.json').read_text())
    provenance=json.loads((DEST/'provenance.json').read_text())
    frozen={str(p):sha(p) for p in (DEST/'manifest.json',DEST/'checks.json',DEST/'provenance.json',HERE/'wdg_codec.py',HERE/'codec_audit.py')}
    frozen.update({r['path']:sha(r['path']) for r in manifest['archives']})
    report=dict(status='started',gate_nats=GATE,inputs=frozen,
        reference='Independent NumPy signed Wilson transforms; separately evaluated declared float32 hidden affine/tanh; original25validation native-crop evidence fidelity.',
        no_sealed_evaluation_or_final_reads=True,no_archive_model_or_data_changes=True)
    write(OUT/'codec_audit_inputs.json',report)
    try:
        if sha(DEST/'provenance.json')!=manifest['provenance_sha256'] or sha(DEST/'checks.json')!=manifest['checks_sha256']:
            raise ValueError('Codec export metadata changed')
        if sha(OUT/'bank_arrays.npz')!=provenance['bank_arrays_sha256'] or sha(OUT/'prepared.npz')!=provenance['prepared_sha256']:
            raise ValueError('Codec source bank/metadata changed')
        with np.load(OUT/'prepared.npz',allow_pickle=False) as f:
            roles=f['roles'].copy();ids=f['event_ids'].copy();train=roles=='train';validation=roles=='validation'
            originals={k:f[k].copy() for k in ('raw_frame','psd_short','psd_long')}
            alignment={k:f[k][train].copy() for k in ('detectors','catalog_gps','analysis_epochs','peak_epochs','frame_epochs',
                'catalog_fractional_native_samples','crop_start','crop_stop','peak_index','observed_peak_sign')}
            alignment['event_ids']=ids[train];alignment['frame_time']=f['frame_time'].copy()
        shared=load(DEST/'training_alignment.npz')
        alignment_matches=all(np.array_equal(shared[k],v) for k,v in alignment.items())
        with np.load(OUT/'bank_arrays.npz',allow_pickle=False) as f:
            raw={tag:f[key][train].copy() for tag,key in {'globalPCA8':'physical_time_pca8','localWDGPCA8':'physical_wdg_local8'}.items()}
        with np.load(OUT/'compression_reference_operators.npz',allow_pickle=False) as f:
            operators={k:f[k].copy() for k in ('primary','secondary')}
        archive_rows=[];candidates={};published={};max_probe=0.
        for record in manifest['archives']:
            path=Path(record['path']);a=load(path)
            if sha(path)!=record['sha256'] or not check_inventory(a,record):raise ValueError('Codec archive inventory mismatch '+str(path))
            if not np.array_equal(a['event_ids'],ids[train]) or not np.array_equal(a['uniform_weights'],np.full(97,1/97)):
                raise ValueError('Codec includes changed/nontraining empirical prior')
            norm=np.sqrt(np.sum(raw[record['bank']]**2,axis=1)/FS)
            if not np.array_equal(norm,a['original_complete_frame_hRSS']):raise ValueError('Physical original normalizers changed')
            q=decoded(a)
            api=codec_api.decode_coefficients(path)
            api_error=transform_reference.error(q,api)
            reconstructed=transform_reference.inverse(q)
            if record['kind']=='signed_physical_training_bank':
                source=raw[record['bank']];expected=transform_reference.forward(source)
                coefficient_error=transform_reference.error(q,expected)
                score={band:probe_drift(reconstructed,source,op) for band,op in operators.items()}
                reference='Frozen original raw physical bank'
                fidelity=score
            else:
                method=record['method'];folder=OUT/('compression_'+record['bank']+'_shape')
                deployment=load(folder/f'compression_{method}_deployment.npz')
                source=physical(deployment);expected=transform_reference.forward(source)
                coefficient_error=transform_reference.error(q,expected)
                score={band:probe_drift(reconstructed,source,op*SIGMA) for band,op in operators.items()}
                key=(record['bank'],method)
                if key not in published:
                    with np.load(folder/'compression_predictions.npz',allow_pickle=False) as f:published[key]=np.asarray(f[method+'__train'],dtype=float)
                fidelity={band:probe_drift(reconstructed,published[key],op*SIGMA) for band,op in operators.items()}
                reference='Declared hidden float32 + physical final float64 deployment; separately compare exact published finite float32 templates'
                if record['dtype']=='float64':candidates[key]=reconstructed
            maximum=max(*score.values(),*fidelity.values());max_probe=max(max_probe,maximum)
            archive_rows.append(dict(bank=record['bank'],method=record.get('method','original'),precision=record['dtype'],
                inventory_passed=True,training_ids_and_weights_passed=True,api_coefficient_relative_error=api_error,
                independent_analysis_coefficient_relative_error=coefficient_error,
                physical_relative_sse_max=float(np.max(np.sum((reconstructed-source)**2,axis=1)/np.maximum(np.sum(source*source,axis=1),1e-300))),
                same_model_probe_score_errors_nats=score,published_finite_probe_score_errors_nats=fidelity,
                all_probe_score_gates_passed=maximum<=GATE,reference=reference))
        # All25 native-crop observations: direct f64 generator model versus exact
        # published float32 finite bank. Same template indices/amplitude/arrivals.
        source_features={k:feature_bank(v) for k,v in published.items()}
        candidate_features={k:feature_bank(v) for k,v in candidates.items()}
        with (OUT/'evidence_screen/scores.csv').open() as f:
            old={(r['case'],r['model']):float(r['logBF']) for r in csv.DictReader(f) if r['kind']=='observed_blip' and r['role']=='validation'}
        rows=evidence_reference.analysis_rows();real=[];max_delta=max_source_replay=0.
        for i in np.flatnonzero(validation):
            l,w=metric(originals['psd_long'][i],originals['psd_short'][i],rows)
            d=solve_triangular(l,fft_features(originals['raw_frame'][i][None,:])[0]*w,lower=True)
            for key,features in candidate_features.items():
                base=logbf(source_features[key],d,l,w);value=logbf(features,d,l,w)
                delta=value-base;stored=old[('observed_'+str(ids[i]),key[0]+'__'+key[1])]
                max_delta=max(max_delta,abs(delta));max_source_replay=max(max_source_replay,abs(base-stored))
                real.append(dict(event_id=str(ids[i]),bank=key[0],method=key[1],published_logBF=base,
                    direct_f64_codec_logBF=value,codec_minus_published_logBF=delta,
                    published_replay_difference=abs(base-stored),gate_passed=abs(delta)<=GATE))
            print('CODEC_REAL_VALIDATION',str(ids[i]),flush=True)
        with (OUT/'codec_native_fidelity.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,list(real[0]));writer.writeheader();writer.writerows(real)
        failures=[r for r in archive_rows if not r['all_probe_score_gates_passed']]
        native_failures=[r for r in real if not r['gate_passed']]
        report.update(status='PASS' if not failures and not native_failures and alignment_matches else 'FAIL',
            archives_checked=len(archive_rows),recommended_f64=22,candidate_f32=22,archive_checks=archive_rows,
            shared_alignment_matches_original_training=True if alignment_matches else False,
            maximum_stationary_probe_discrepancy_nats=max_probe,
            actual_native_validation_events=int(sum(validation)),actual_native_f64_model_comparisons=len(real),
            maximum_actual_native_codec_minus_published_logBF=max_delta,
            maximum_published_native_score_replay_difference=max_source_replay,
            native_score_fidelity_passed=not native_failures,probe_failures_preserved=failures,native_failures_preserved=native_failures,
            native_fidelity_rows=real,native_fidelity_csv_sha256=sha(OUT/'codec_native_fidelity.csv'),
            original_exports_unchanged=all(sha(p)==h for p,h in frozen.items()),
            transform_package_matches_export=all(sha(p)==h for p,h in provenance['transform_sources']['wdm'].items()),
            packing_clarification='Independent edge storage indicesj=0..31 correspond physical time rows2j; not rowsj. All2048signed coordinates/fullNyquist are retained.',
            material_limitations=['Float64 coefficient archive retains original float32 hidden layers/codes; published waveform rounding and final-affine arithmetic can change the finite model.',
                'All25real native-crop fidelity tested; scores remain observed-peak-conditioned diagnostics and original model coverage remains deficient.',
                'Coefficient independence is algebraic packing only; no diagonal colored/noise covariance claim.',
                'Raw/shape templates are denoised estimates; extraction uncertainty and lost long tails are not propagated.',
                'No runtime benchmark or continuous latent prior validity tested in this audit.'],
            versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','jax')})
        if not report['original_exports_unchanged'] or not report['transform_package_matches_export']:report['status']='FAIL: export/source mutated'
    except Exception as exc:
        report['status']='FAIL';report['exception']=repr(exc);raise
    finally:
        report['wall_seconds']=time.perf_counter()-began
        write(DEST/'independent_replay.json',report);write(OUT/'codec_independent_audit.json',report)
        prose='\n'.join(['# Independent signed-WDG codec replay','',
            '- **Status:** '+report['status']+'. Original archives and models preserved.',
            '- **Coverage:** all44 archives; signed independent packing and fullNyquist; training-only97indices and normalized weights; unchanged physical alignment.',
            '- **Direct f64 model versus exact published finite model:** all25real validation observations,97indices and33discrete arrivals, with the frozen native4s crop covariance.',
            '- **Maximum native logBF change:** '+str(report.get('maximum_actual_native_codec_minus_published_logBF','unavailable'))+' nat; gate0.01nat.',
            '- **Maximum stationary Normal probe discrepancy:** '+str(report.get('maximum_stationary_probe_discrepancy_nats','unavailable'))+' nat.',
            '- **Precision:** float32 hidden arithmetic remains; final affine/published waveform rounding are separate from coordinate-transform parity.',
            '- **Limitations:** observed-peak selection, deficient glitch coverage, estimated/noisy teacher bank and omitted extraction uncertainty remain. No search/FAR or continuous-VAE-prior validation.',''])
        (DEST/'independent_replay.md').write_text(prose);(OUT/'codec_independent_audit.md').write_text(prose)
    print(json.dumps({k:report[k] for k in ('status','maximum_actual_native_codec_minus_published_logBF','maximum_stationary_probe_discrepancy_nats','wall_seconds')},indent=2))
    return report


if __name__=='__main__':
    result=run()
    if result['status']!='PASS':raise SystemExit(1)
