"""Finite-bank compression control; run from starccato_lvk with uv --no-sync."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/starccato_mpl')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bank_math import gaussian_amplitude_log_bayes_factor, normalized_trapezoid_weights
from studies.faithful_pilot.common import sha, read_json, write_json, check_hash, save_npz
from studies.faithful_pilot.data import parse_identity, stratified_rows, extrinsics, assert_no_overlap, source_intervals
from studies.faithful_pilot.likelihood import prepare_segment, Projection, response, cubic, template_matrix
from studies.faithful_pilot.train import load_vae
from scipy.signal.windows import tukey
from scipy.signal import butter, sosfiltfilt, sosfreqz
from scipy.special import logsumexp
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
jax.config.update('jax_enable_x64', True)

FROZEN = REPO / 'out_faithful_pca_vae'
OUT = REPO / 'out_compressed_bank_20261010'
SEED = 2026101007
CFG = dict(fs=4096, duration=4, band=[300., 800.], data_tukey_alpha=0.,
           template_tukey_alpha=.2, amplitude_sigma=1e-22, highpass_hz=50., highpass_order=6)
FILTER = butter(6, 50., btype='highpass', fs=4096, output='sos')


class FilteredProjection(Projection):
    """Shared compact products including the zero-phase source filter response."""
    def __init__(self,segment,times,oversample=32,half_time=.04):
        self.segment,self.times=segment,np.asarray(times)
        self.sigma,self.alpha=1e-22,.2
        gain=abs(sosfreqz(FILTER,worN=segment.frequency,fs=segment.fs)[1])**2
        self.fd=template_matrix(segment,times,self.sigma,self.alpha)*gain[:,None]
        gram=np.real(self.fd.conj().T@(segment.weight[:,None]*self.fd))
        values,vectors=np.linalg.eigh((gram+gram.T)/2)
        keep=values>values.max()*1e-12
        self.root=vectors[:,keep]*np.sqrt(values[keep])
        self.inverse=vectors[:,keep]/np.sqrt(values[keep])
        fd=self.fd@self.inverse
        self.spacing=1/(segment.fs*oversample)
        self.first=int(np.floor(-half_time/self.spacing))-2
        indices=np.arange(self.first,int(np.ceil(half_time/self.spacing))+4)
        self.table=np.empty((len(indices),len(values[keep])))
        size=segment.nfft*oversample
        bins=np.rint(segment.frequency/(segment.fs/segment.nfft)).astype(int)
        for first in range(0,len(values[keep]),4):
            stop=min(first+4,len(values[keep]))
            spectrum=np.zeros((segment.nfft//2+1,stop-first),dtype=complex)
            spectrum[bins]=fd[:,first:stop].conj()*(segment.data*segment.weight)[:,None]
            correlation=.5*size*np.fft.irfft(spectrum,n=size,axis=0)
            self.table[:,first:stop]=correlation[indices%size]


def shape(x):
    x = np.asarray(x, dtype=np.float64)
    scale = np.sqrt(np.mean((x*tukey(x.shape[-1], .2))**2, axis=-1, keepdims=True))
    if np.any(scale < 1e-12):
        raise ValueError('Degenerate waveform shape')
    return x/scale


def freeze():
    OUT.mkdir(exist_ok=True)
    dest = OUT/'plan.json'
    if dest.exists():
        plan = read_json(dest)
        check_hash(HERE/'PROTOCOL.md', plan['protocol_sha256'])
        return plan
    train = np.load(FROZEN/'waveforms_train.npz')
    held = np.load(FROZEN/'waveforms_evidence_validation.npz')
    assert not set(train['names']) & set(held['names'])
    assert not {parse_identity(n)[0] for n in train['names']} & {parse_identity(n)[0] for n in held['names']}
    rows = [dict(row=i, name=str(n), eos=parse_identity(n)[0], a_km=parse_identity(n)[1],
                 omega=parse_identity(n)[2], role='development') for i,n in enumerate(held['names'])]
    chosen = stratified_rows(rows, 'development', 16, SEED+1)
    rng = np.random.default_rng(SEED)
    inventory = read_json(FROZEN/'episodes.json')
    selected = []
    for host in ('H1','L1'):
        pool = sorted([e for e in inventory if e['event']['split']=='calibration' and e['event']['host']==host],
                      key=lambda e:e['event']['id'])
        selected.extend([pool[int(i)] for i in rng.permutation(len(pool))[:8]])
    assert len({e['event']['block'] for e in selected}) == 16
    assert_no_overlap(source_intervals(selected))
    assignments = []
    for i, ep in enumerate(selected):
        cohort = 'calibration' if i%8 < 4 else 'evaluation'
        sky = extrinsics(rng)
        sky['arrival'] = .003173
        weak = i in (0,4)
        if weak:
            for _ in range(10000):
                factors = response(ep['event']['gps'], sky)
                power = np.array([(r['plus_zero']*np.cos(2*sky['psi'])+r['plus_quarter']*np.sin(2*sky['psi']))**2 for r in factors.values()])
                if power.sum()>1e-3 and power.min()/power.sum()<.01:
                    break
                sky = extrinsics(rng); sky['arrival'] = .003173
            else:
                raise RuntimeError('Weak response could not be selected')
        assignments.append(dict(episode=ep, cohort=cohort, waveform=chosen[i], sky=sky,
                                weak_partner=weak))
    plan = dict(seed=SEED, assignments=assignments, cfg=CFG, snrs=[4,6,8,12],
                protocol_sha256=sha(HERE/'PROTOCOL.md'),
                train_sha256=sha(FROZEN/'waveforms_train.npz'),
                heldout_sha256=sha(FROZEN/'waveforms_evidence_validation.npz'),
                frozen_manifest_sha256=sha(FROZEN/'manifest.json'),
                input_role='Historical development only; sealed final evaluation untouched')
    write_json(dest, plan)
    return plan


def banks(plan):
    check_hash(FROZEN/'waveforms_train.npz', plan['train_sha256'])
    check_hash(FROZEN/'waveforms_evidence_validation.npz', plan['heldout_sha256'])
    x = np.asarray(np.load(FROZEN/'waveforms_train.npz')['x'], dtype=np.float32)
    held = np.asarray(np.load(FROZEN/'waveforms_evidence_validation.npz')['x'], dtype=np.float32)
    grid = np.load(FROZEN/'waveforms_train.npz')['time']
    origin = np.asarray(x, dtype=np.float64).mean(0)
    _, singular, vt = np.linalg.svd(np.asarray(x,dtype=np.float64)-origin, full_matrices=False)
    records, raw_banks, predictions = [], {}, {}
    store = OUT/'deployment'; store.mkdir(exist_ok=True)
    np.save(store/'original.npy',x,allow_pickle=False)
    raw_banks['original']=shape(x)
    records.append(dict(method='original', rank=407, seed=-1, payload_bytes=int(x.nbytes),
                        artifact_bytes=(store/'original.npy').stat().st_size, decode_seconds=0., encoder_bytes=0))
    def timing(fn):
        fn()
        values=[]
        for _ in range(7):
            t=time.perf_counter(); a=fn(); values.append(time.perf_counter()-t)
        return a,float(np.median(values))
    for d in (4,8,16,32):
        basis=vt[:d].T.astype(np.float32); mean=origin.astype(np.float32)
        coeff=(x-mean)@basis
        fn=lambda: coeff@basis.T+mean
        pred,seconds=timing(fn)
        key=f'pca{d}'
        raw_banks[key]=shape(pred)
        predictions[key]=shape((held-mean)@basis@basis.T+mean)
        path=store/f'{key}.npz'; np.savez(path,mean=mean,basis=basis,coefficients=coeff)
        records.append(dict(method=key,rank=d,seed=-1,payload_bytes=int(mean.nbytes+basis.nbytes+coeff.nbytes),
                            artifact_bytes=path.stat().st_size,decode_seconds=seconds,encoder_bytes=0,
                            pca_training_only=True, singular_value=float(singular[d-1])))
    for d in (4,8):
        for s in (0,1,2):
            fit=FROZEN/'models'/f'vae_d{d}_seed{s}'/'fit_8000.json'
            model,params,metadata=load_vae(FROZEN,fit)
            if read_json(FROZEN/f'extension_d{d}.json')['extend_all_seeds']:
                raise ValueError('Protocol assumes 8000 selected updates')
            z=model.apply({'params':params},jnp.asarray(x),method=model.encode_mean)
            decode=jax.jit(lambda latent:model.apply({'params':params},latent,method=model.generate))
            fn=lambda:np.asarray(decode(z))
            pred,seconds=timing(fn)
            key=f'vae{d}_s{s}'
            raw_banks[key]=shape(pred)
            zh=model.apply({'params':params},jnp.asarray(held),method=model.encode_mean)
            predictions[key]=shape(np.asarray(decode(zh)))
            arrays={'latents':np.asarray(z,dtype=np.float32)}
            def flatten(tree,prefix=''):
                for name,v in tree.items():
                    if hasattr(v,'items'): yield from flatten(v,prefix+name+'_')
                    else: yield prefix+name,np.asarray(v,dtype=np.float32)
            arrays.update(dict(flatten(params['decoder'],'decoder_')))
            path=store/f'{key}.npz'; np.savez(path,**arrays)
            encoder_bytes=sum(np.asarray(v).size*4 for v in jax.tree.leaves(params['encoder']))
            replay=model.apply({'params':params},jnp.asarray(x),method=model.reconstruct_from_mean)[0]
            replay_error=float(np.max(abs(np.asarray(replay)-pred)))
            if replay_error>1e-5: raise ValueError('Decoder replay failed')
            records.append(dict(method=key,rank=d,seed=s,payload_bytes=sum(a.nbytes for a in arrays.values()),
                                artifact_bytes=path.stat().st_size,decode_seconds=seconds,encoder_bytes=encoder_bytes,
                                model_sha256=metadata['artifact_sha256'],fit_sha256=sha(fit),
                                decoder_replay_max_error=replay_error))
    write_json(OUT/'models.json',records)
    save_npz(OUT/'banks.npz',**{k:v.astype(np.float32) for k,v in raw_banks.items()})
    save_npz(OUT/'heldout_reconstructions.npz',original=shape(held),**{k:v.astype(np.float32) for k,v in predictions.items()})
    return raw_banks,predictions,shape(held),grid,records


@jax.jit
def amplitude_grid(bh,bl,qh,ql,fh,fl,tw):
    b=bh[:,:,None]*fh+bl[:,:,None]*fl
    q=qh[:,None,None]*fh**2+ql[:,None,None]*fl**2
    logs=-.5*jnp.log1p(q)+.5*b*b/(1+q)+jnp.log(tw)[None,:,None]
    return jax.scipy.special.logsumexp(logs,axis=(1,2))-jnp.log(len(fh))


def score(bh,bl,qh,ql,factors,nodes,angles,offset=0.):
    ts=np.linspace(-.01,.01,nodes)
    tw=normalized_trapezoid_weights(ts)
    # Signed A makes the integrand exactly pi/2-periodic. These are the
    # unique nodes of the declared full-pi grid, with the same normalized sum.
    psi=(np.arange(angles//2)+offset)*np.pi/angles
    fh=factors['H1']['plus_zero']*np.cos(2*psi)+factors['H1']['plus_quarter']*np.sin(2*psi)
    fl=factors['L1']['plus_zero']*np.cos(2*psi)+factors['L1']['plus_quarter']*np.sin(2*psi)
    result=[]
    for first in range(0,len(qh),64):
        stop=min(first+64,len(qh))
        result.append(np.asarray(amplitude_grid(bh[first:stop],bl[first:stop],qh[first:stop],ql[first:stop],fh,fl,tw)))
    return np.concatenate(result)


def run(limit=None):
    wall=time.monotonic(); plan=freeze()
    all_banks,reconstructed,held,grid,models=banks(plan)
    methods=list(all_banks); nbank=len(all_banks['original'])
    combined=np.concatenate([all_banks[k] for k in methods])
    slices={k:slice(i*nbank,(i+1)*nbank) for i,k in enumerate(methods)}
    rows=[]; audits=[]; fidelity=[]
    assignments=plan['assignments'][:limit]
    for index,a in enumerate(assignments):
        ep=a['episode']; path=REPO.parent/ep['path']; check_hash(path,ep['sha256'])
        factors=response(ep['event']['gps'],a['sky'])
        wave=held[a['waveform']['row']]
        with np.load(path) as saved:
            for category in ('noise','glitch'):
                begin=time.monotonic(); projections={}; coordinates={}; truth={}; snr2={}; audit={}
                for det in ('H1','L1'):
                    prefix=category+'_'+det
                    full=sosfiltfilt(FILTER,np.asarray(saved[prefix+'_full'],dtype=float))
                    frequencies=np.fft.rfftfreq(16384,1/4096)
                    gain=abs(sosfreqz(FILTER,worN=frequencies,fs=4096)[1])**2
                    psd=np.asarray(saved[prefix+'_psd'])*gain**2
                    segment=prepare_segment(full,float(saved[prefix+'_t0']),float(saved[prefix+'_gps']),psd,CFG)
                    projection=FilteredProjection(segment,grid,oversample=32,half_time=.04)
                    projections[det]=projection
                    coordinates[det]=combined@projection.root
                    r=factors[det]
                    fplus=r['plus_zero']*np.cos(2*a['sky']['psi'])+r['plus_quarter']*np.sin(2*a['sky']['psi'])
                    truth[det]=projection.fd@wave*fplus*np.exp(-2j*np.pi*segment.frequency*(a['sky']['arrival']+r['delay']))
                    snr2[det]=float(np.sum(abs(truth[det])**2*segment.weight))
                    probes=np.vstack([wave]+[all_banks[k][0] for k in methods])
                    audit[det]=projection.audit(probes,[-.017413,.003173,.019217])
                    audit[det]['band_power_to_gaussian_expectation']=segment.dd/(2*len(segment.data))
                    audit[det]['median_whitened_power']=float(np.median(abs(segment.data)**2*segment.weight/2))
                    if not audit[det]['passed']: raise ValueError('Fourier parity gate failed')
                setup=time.monotonic()-begin
                q={d:np.sum(coordinates[d]**2,axis=1) for d in coordinates}
                # Actual-PSD network shape fidelity before noise is read into the score.
                if category=='noise':
                    ftruth={d:r['plus_zero']*np.cos(2*a['sky']['psi'])+r['plus_quarter']*np.sin(2*a['sky']['psi'])
                            for d,r in factors.items()}
                    g=sum(ftruth[d]**2*(p.root@p.root.T) for d,p in projections.items())
                    for role,truths,preds in [('training',all_banks['original'],{k:v for k,v in all_banks.items() if k!='original'}),
                                              ('heldout',held,reconstructed)]:
                        true_g=truths@g; denom_true=np.sum(truths*true_g,axis=1)
                        for k,pred in preds.items():
                            denom_pred=np.sum((pred@g)*pred,axis=1)
                            mismatch=1-np.abs(np.sum(true_g*pred,axis=1))/np.sqrt(denom_true*denom_pred)
                            fidelity.extend(dict(episode=ep['event']['id'],cohort=a['cohort'],role=role,method=k,
                                                 waveform=i,mismatch=float(v)) for i,v in enumerate(mismatch))
                    # Original training bank adequacy at fixed time, sign optimized.
                    overlap=np.abs((wave@g)@all_banks['original'].T)/np.sqrt((wave@g@wave)*np.sum((all_banks['original']@g)*all_banks['original'],axis=1))
                    audit['original_bank_fixed_time_best_mismatch']=float(1-overlap.max())
                audit.update(episode=ep['event']['id'],category=category,cohort=a['cohort'],setup_seconds=setup,
                             original_network_snr2=snr2,source_sha256=ep['sha256'],cfg=CFG)
                scenarios=[(category,0)] + ([('signal',s) for s in plan['snrs']] if category=='noise' else [])
                for kind,snr in scenarios:
                    started=time.monotonic(); previous=None; converged=False; history=[]
                    over_refine=index in (0,4) and kind=='signal' and snr==12
                    amp=snr/np.sqrt(sum(snr2.values())) if snr else 0.
                    for nodes,angles in [(129,32),(257,64),(513,128),(1025,256),(2049,512)]:
                        ts=np.linspace(-.01,.01,nodes)
                        b={}
                        for det,p in projections.items():
                            t=ts+factors[det]['delay']
                            base=cubic(p.table,p.first,p.spacing,t)@coordinates[det].T
                            if snr:
                                # Exact injection-template inner product; no interpolation of injected truth.
                                fd=p.fd@p.inverse
                                injection_table=np.real((np.exp(2j*np.pi*t[:,None]*p.segment.frequency)*
                                    (truth[det]*p.segment.weight)[None,:])@fd.conj())
                                base+=amp*injection_table@coordinates[det].T
                            b[det]=base.T
                        step=time.monotonic()
                        individual=score(b['H1'],b['L1'],q['H1'],q['L1'],factors,nodes,angles)
                        scores=np.array([logsumexp(individual[slices[k]])-np.log(nbank) for k in methods])
                        delta=float(np.max(abs(scores-previous))) if previous is not None else None
                        history.append(dict(time_nodes=nodes,polarization_nodes=angles,max_delta=delta,
                                            integration_seconds=time.monotonic()-step))
                        print(f"GRID {index+1} {kind} {snr} {nodes}/{angles} delta={delta} sec={time.monotonic()-step:.2f}",flush=True)
                        if delta is not None and delta<.01:
                            if over_refine:
                                shifted=score(b['H1'],b['L1'],q['H1'],q['L1'],factors,nodes,angles,offset=.5)
                                shifted_scores=np.array([logsumexp(shifted[slices[k]])-np.log(nbank) for k in methods])
                                repeat_error=float(np.max(abs(shifted_scores-scores)))
                                history[-1]['offset_polarization_repeat_error']=repeat_error
                                if repeat_error>=.01:
                                    previous=scores; continue
                            converged=True; break
                        previous=scores
                    seconds=time.monotonic()-started
                    for k,value in zip(methods,scores):
                        rows.append(dict(case=f"{ep['event']['id']}_{kind}_{snr}",episode=ep['event']['id'],
                            cohort=a['cohort'],category=kind,snr=snr,method=k,log_bf=float(value),
                            valid=converged,time_nodes=nodes,polarization_nodes=angles,max_grid_delta=delta,
                            waveform=a['waveform']['name'] if snr else '',weak_partner=a['weak_partner'],
                            scoring_seconds_all_methods=seconds))
                    audit.setdefault('cases',[]).append(dict(category=kind,snr=snr,history=history,converged=converged,seconds=seconds))
                    pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False)
                    write_json(OUT/'audits.json',audits+[audit])
                    print(f"{index+1}/{len(assignments)} {ep['event']['id']} {kind} SNR{snr}: valid={converged} grid={nodes}/{angles} sec={seconds:.2f}",flush=True)
                audits.append(audit)
        pd.DataFrame(fidelity).to_csv(OUT/'fidelity.csv',index=False)
    source_files=[HERE/'run.py',HERE/'bank_math.py',HERE/'PROTOCOL.md',Path(sys.modules['studies.faithful_pilot.likelihood'].__file__),Path(sys.modules['studies.faithful_pilot.train'].__file__)]
    write_json(OUT/'completion.json',dict(episodes=len(assignments),cases=len(rows)//len(methods),score_rows=len(rows),
        all_grid_passed=all(r['valid'] for r in rows),seconds=time.monotonic()-wall,
        plan_sha256=sha(OUT/'plan.json'),model_records_sha256=sha(OUT/'models.json'),
        implementation_sha256={str(p.relative_to(REPO)):sha(p) for p in source_files},
        result_sha256={n:sha(OUT/n) for n in ['scores.csv','fidelity.csv','audits.json','banks.npz','heldout_reconstructions.npz']},
        versions={n:importlib.metadata.version(n) for n in ['numpy','scipy','jax','jaxlib']},
        scope='Historical targeted-candidate development; no search FAR or sealed final evaluation'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--limit',type=int)
    args=parser.parse_args(); run(args.limit)
