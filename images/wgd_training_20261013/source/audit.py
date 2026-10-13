"""Independent reconstruction/deployment replay and isolated local scorer.

Only this module's report is written. The final mode refuses all development
waveform-value reads until the complete frozen fit and finished output gates
pass. The candidate scorer leaves selected checkpoints and scoring artifacts
unchanged; its inverse kernels are the actual Gaussian synthesis, with the
finite source-image Gram correction retained explicitly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal.windows import tukey
from wdm_transform import WDM

from geometry import TrainingGeometry, DOMAINS, N, FS, NT, independent_unpack
import models

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'out_wgd_training_20261013'
POOL = REPO / 'out_faithful_pca_vae'
ROLES = ('train', 'checkpoint_validation', 'evidence_validation')
CONTEXT_NAMES = ('reference_delay0', 'reference_delay0p003173', 'reference_delay0p02', 'secondary_delay0')
NAMESPACE = 'wgd_training_20261013_scoring_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def array_digest(value):
    array=np.ascontiguousarray(value)
    digest=hashlib.sha256(str((array.dtype.str,array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def eos(name):
    return re.sub(r'^A[^_]+_', '', str(name)).split('_ecapture_')[0]


def seed(label):
    return int.from_bytes(hashlib.sha256(f'{NAMESPACE}/{label}'.encode()).digest()[:4], 'little')


def draws(dimension, count=65536):
    return np.random.default_rng(seed(f'latent_dimension_{dimension}')).standard_normal((count, dimension)).astype(np.float32)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def common_gate(final=False):
    prepare = read(OUT / 'prepare.json')
    for path, expected in prepare['core_sources'].items():
        check(sha(path) == expected, 'Frozen core hash differs: ' + path)
    for filename, key in (('geometry.npz', 'geometry_sha256'), ('features.npz', 'features_sha256')):
        check(sha(OUT / filename) == prepare[key], 'Frozen input hash differs: ' + filename)
    check(sha(POOL / 'manifest.json') == prepare['source_manifest_sha256'], 'Source manifest changed')
    for path, expected in prepare['wdm_sources'].items():
        check(sha(path) == expected, 'Frozen transform source changed: ' + path)
    frozen = None
    if final:
        check((OUT / 'models_frozen.json').exists(), 'Freeze all60 selected fits before development reads')
        frozen = read(OUT / 'models_frozen.json')
        check(frozen['prepare_sha256'] == sha(OUT / 'prepare.json'), 'Preparation differs from model freeze')
        wanted = {row['method'] for row in prepare['fits']}
        check(len(wanted) == 60 and len(frozen['fits']) == 60 and {row['method'] for row in frozen['fits']} == wanted,
              'Incomplete or duplicate frozen model matrix')
        check(len(frozen['pca']) == 12 and frozen['pca'] == prepare['pca'], 'Frozen PCA matrix differs')
        for row in frozen['fits']:
            folder = OUT / 'models' / row['method']
            check(sha(folder / 'fit.json') == row['fit_sha256'] and sha(folder / 'params.npz') == row['params_sha256'],
                  'Frozen selected fit changed: ' + row['method'])
        for row in frozen['pca']:
            check(sha(row['path']) == row['artifact_sha256'], 'Frozen PCA changed: ' + row['method'])
        check((OUT / 'assessment_manifest.json').exists() and (OUT / 'scoring/completion.json').exists(),
              'Finish assessment and scoring before final audit')
        completion = read(OUT / 'scoring/completion.json')
        check(completion['method_count'] == 72 and len(completion['methods']) == 72, 'Incomplete scoring matrix')
        check(completion['frozen_manifest_sha256'] == sha(OUT / 'models_frozen.json'), 'Scoring freeze hash differs')
        check(completion['scoring_sha256']==sha(HERE/'scoring.py'),'Scoring implementation changed after completion')
        assessment=read(OUT/'assessment_manifest.json')
        check(assessment['inputs']['assessment_source_sha256']==sha(HERE/'assess.py'),'Assessment implementation changed after frozen input gate')
    return prepare, frozen


def manual_source(native, geometry):
    """Native embedding, Nyquist removal, source phase and normalization."""
    grid = geometry.source_time
    start = N // 2 + int(np.floor(grid[0] * FS))
    offset = grid[0] - (start - N // 2) / FS
    full = np.zeros((len(native), N))
    full[:, start:start+407] = native * tukey(407, geometry.metadata['source_taper_alpha'])
    spectrum = np.fft.rfft(full, axis=1)
    spectrum[:, -1] = 0
    full = np.fft.irfft(spectrum * np.exp(-2j*np.pi*np.fft.rfftfreq(N, 1/FS)*offset), n=N, axis=1)
    full *= np.sqrt(407 / np.sum(full * full, axis=1))[:, None]
    return full @ geometry.source_basis


def target_pool(role, geometry, manifest):
    check(role in ROLES, 'Forbidden waveform role')
    if role == 'evidence_validation':
        check((OUT / 'models_frozen.json').exists(), 'Reserved development read before model freeze')
    path = POOL / f'waveforms_{role}.npz'
    check(sha(path) == manifest['artifacts'][path.name], 'Targeted waveform hash mismatch: ' + role)
    with np.load(path, allow_pickle=False) as saved:
        check(np.array_equal(saved['time'], geometry.source_time), 'Source grid differs: ' + role)
        source = manual_source(np.asarray(saved['x'], dtype=np.float64), geometry)
        names = np.asarray(saved['names']).astype(str)
    return source, names


def metric_rows(truth, prediction, geometry, operators):
    delta = prediction - truth
    result = dict(hybrid_relative_residual=np.einsum('bi,ij,bj->b', delta, geometry.Ghybrid, delta)
                  / np.einsum('bi,ij,bj->b', truth, geometry.Ghybrid, truth),
                  physical_relative_residual=np.sum(delta**2, axis=1)/np.sum(truth**2, axis=1))
    for prefix, operator in operators.items():
        observed = truth @ operator.T
        modeled = prediction @ operator.T
        tt = np.sum(observed**2, axis=1)
        pp = np.sum(modeled**2, axis=1)
        cross = np.sum(observed*modeled, axis=1)
        cosine = np.clip(np.where(pp > 0, cross / np.sqrt(tt*np.maximum(pp, 1e-300)), 0.), -1., 1.)
        result.update({prefix+'weighted_relative_residual': np.sum((observed-modeled)**2, axis=1)/tt,
                       prefix+'absolute_mismatch': 1.-abs(cosine), prefix+'signed_mismatch': 1.-cosine,
                       prefix+'amplitude_optimized_residual': np.maximum(0., 1.-cosine**2)})
    return result


def contexts(geometry, first_training, secondary):
    noise = np.random.default_rng(seed('supported_synthetic_noise')).standard_normal(502)
    result = []
    for name, psd, delay in zip(CONTEXT_NAMES, (None, None, None, secondary), (0., .003173, .02, 0.)):
        operator = geometry.measurement_operator(fullPSD=psd, delay=delay)
        result.append((name, operator, operator @ first_training + noise))
    return result


def physical_score(source, operator, observed):
    transformed = np.asarray(source, dtype=np.float64) @ operator.T
    return transformed @ observed - .5*np.sum(transformed**2, axis=1)


def deployment_accounting(record):
    """Actual required tensor/archive sizes, separate from optional caches."""
    folder=OUT/'scoring'/record['method']
    with np.load(folder/'decoder.npz',allow_pickle=False) as data:
        arrays={name:np.asarray(data[name]) for name in data.files}
    check(all(a.dtype==np.float32 for a in arrays.values()),'Deployment tensor dtype differs')
    if record['kind']=='affine_pca':
        check(sum(a.nbytes for a in arrays.values())==record['basis_mean_scale_float32_payload_bytes'],'PCA payload accounting differs')
    else:
        check(sum(a.nbytes for key,a in arrays.items() if key.startswith('decoder_'))==record['decoder_float32_payload_bytes'],'Decoder payload accounting differs')
        check(arrays['source_mean'].nbytes+arrays['feature_scale'].nbytes==record['stored_source_mean_scale_float32_bytes'],'Mean/scale payload accounting differs')
    with np.load(folder/'training_latents.npz',allow_pickle=False) as data:
        latent=np.asarray(data['latent'])
    check(latent.dtype==np.float32 and latent.shape==(1065,record['dimension']) and latent.nbytes==record['training_bank_latent_float32_bytes'],
          'Training bank coordinate accounting differs')
    for filename,key in (('decoder.npz','actual_decoder_archive_bytes'),('training_latents.npz','actual_latent_archive_bytes'),
                         ('configuration.json','mandatory_configuration_file_bytes')):
        check((folder/filename).stat().st_size==record[key],'Archive/configuration size differs')
    config=read(folder/'configuration.json')
    check(config['source_basis_cache_float32_bytes']==2048*405*4,'Optional source basis cache size differs')
    if record.get('optional_local_source_map_float32_bytes',0):
        with np.load(folder/'optional_source_map.npz',allow_pickle=False) as data:
            projection=np.asarray(data['reduction'])
        check(projection.shape==(2048,405) and projection.dtype==np.float32 and projection.nbytes==record['optional_local_source_map_float32_bytes'],
              'Optional local source projection accounting differs')
    for context in record['contexts']:
        path=folder/f"cache_{context['name']}.npz"
        with np.load(path,allow_pickle=False) as data:
            cache_arrays=[np.asarray(data[key]) for key in data.files]
        check(all(a.dtype==np.float32 for a in cache_arrays),'Optional score cache dtype differs')
        check(sum(a.nbytes for a in cache_arrays)==context['optional_cache']['optional_score_cache_float32_bytes'],'Optional cache payload accounting differs')
        check(path.stat().st_size==context['optional_score_cache_archive_bytes'],'Optional cache archive size differs')
    return dict(method=record['method'],payload_archive_bytes=record['actual_decoder_archive_bytes']+record['actual_latent_archive_bytes']+record['mandatory_configuration_file_bytes'],
        optional_projection_bytes=record.get('optional_local_source_map_float32_bytes',0),
        shared_optional_source_basis_bytes=2048*405*4,actual_tensor_archive_accounting_passed=True)


def cached_probe(record, source, activations, context_values):
    """Saved float32 cache versus direct float64 physical score, independently."""
    errors=[]
    for name,operator,observed in context_values:
        with np.load(OUT/'scoring'/record['method']/f'cache_{name}.npz',allow_pickle=False) as data:
            cache={key:np.asarray(data[key],dtype=np.float64) for key in data.files}
        if record['kind']=='raw_local_with_optional_source_map':
            x=np.asarray(source,dtype=float)
            cached=x@cache['b_source']-.5*np.einsum('bi,ij,bj->b',x,cache['G_source'],x)
        else:
            x=np.asarray(activations,dtype=float)
            cached=float(cache['constant'])+x@cache['b_h']-.5*np.einsum('bi,ij,bj->b',x,cache['G_h'],x)
        direct=physical_score(source,operator,observed)
        error=float(np.max(abs(direct-cached)))
        check(error<=.01,'Saved score cache fails independent physical probe: '+record['method']+'/'+name)
        errors.append(error)
        recorded=next(row for row in record['contexts'] if row['name']==name)
        check(recorded['measurement']['operator_sha256']==array_digest(operator) and recorded['measurement']['data_sha256']==array_digest(observed),
              'Saved scoring context differs from independent seed/operator replay')
    return max(errors)


def candidate_setup(geometry):
    """Reduce actual Gaussian adjoint to native active samples and finite Gram.

    Let F=(I-nn.T/N)E for the405 active sample sites. F.T F=I-uu.T/N.
    Its inverse is I+uu.T/(N-405). Undo source phase after dropping full-frame
    Nyquist. The native-to-orthonormal map below retains the nonidentity finite
    Gaussian image Gram; treating synthesis alone as an exact inverse is not
    assumed. Fixed maps can subsequently fold entirely into a405-score cache.
    """
    began = time.perf_counter()
    active = np.asarray(geometry.metadata['active_native_indices'], dtype=int)
    sites = active + geometry.metadata['source_start_index']
    u = (-1.)**sites
    phase = np.exp(2j*np.pi*np.fft.rfftfreq(N, 1/FS)*geometry.metadata['source_fractional_offset_seconds'])
    unshifted = np.fft.irfft(np.fft.rfft(geometry.source_basis, axis=0)*phase[:, None], n=N, axis=0)
    local = unshifted[sites]
    local += np.outer(u, u @ local)/(N-len(sites))
    image = geometry.images['gaussian']
    gram = image.T @ image
    corrected = np.linalg.solve(gram, local.T).T
    phase = jnp.asarray(phase, dtype=jnp.complex128)
    sites = jnp.asarray(sites, dtype=jnp.int32)

    def active_values(packed):
        raw = independent_unpack(packed, xp=jnp)*np.sqrt(N)
        frame = WDM(raw, dt=1/FS, backend='jax', window='gaussian',
                    nu=geometry.metadata['nu'], support=geometry.metadata['support']).to_time_series().data
        spectrum = jnp.fft.rfft(frame, axis=-1).at[..., -1].set(0)
        unshifted_frame = jnp.fft.irfft(spectrum*phase, n=N, axis=-1)
        return unshifted_frame[..., sites]

    return active_values, corrected, dict(setup_seconds=time.perf_counter()-began,
        finite_gaussian_image_gram_max_error=float(np.max(abs(gram-np.eye(405)))),
        optional_native_to_source_float64_bytes=int(corrected.nbytes),
        runtime_undo_phase_complex128_bytes=1025*16, runtime_active_indices_int32_bytes=405*4,
        gaussian_kernel_window_float64_bytes=int(geometry.metadata['support']*NT*8),
        original_source_map_float32_bytes=2048*405*4,
        final_conv_expanded_variable_map_float32_bytes=8*2048*405*4,
        final_conv_expanded_variable_map_MACs_per_draw=8*2048*405,
        original_source_map_MACs_per_draw=2048*405,
        final_conv_fixed_position_bias_can_fold_into_one_source_offset=True)


def timed(kernel, latent, chunk=256):
    values = jnp.asarray(latent.reshape((-1, chunk, latent.shape[1])))
    function = jax.jit(lambda z: jax.lax.map(kernel, z).reshape((-1,)))
    began = time.perf_counter(); output = function(values); jax.block_until_ready(output)
    first = time.perf_counter()-began
    repeats = []
    for _ in range(3):
        began = time.perf_counter(); output = function(values); jax.block_until_ready(output)
        repeats.append(time.perf_counter()-began)
    return np.asarray(output), dict(draws=len(latent), chunk=chunk, first_pass_compile_seconds=first,
        warm_seconds=repeats, warm_median_seconds=float(np.median(repeats)))


def analytic_candidate(geometry, source_mean, scale, context_values, params=None, count=4096):
    active_values, native_map, setup = candidate_setup(geometry)
    rng = np.random.default_rng(2026101371)
    arbitrary = rng.normal(size=(256, 2048))
    direct = arbitrary @ geometry.reductions['gaussian']
    actual = np.asarray(jax.jit(active_values)(jnp.asarray(arbitrary))) @ native_map
    error = float(np.max(abs(direct-actual)))
    check(error < 1e-8, 'Analytic Gaussian source projection differs from exact finite-Gram reduction')
    report = dict(setup=setup, arbitrary_coordinate_float64_max_source_error=error,
        arbitrary_coordinate_gate=1e-8, arbitrary_coordinate_draws=len(arbitrary),
        status='synthetic_projection_passed', timed=False,
        interpretation='Isolated actual Gaussian synthesis/analytic source projection; frozen scorer unchanged')
    if params is None:
        return report
    latent = draws(int(params['decoder']['seed']['w'].shape[0]), count)
    mean = np.asarray(source_mean, dtype=np.float32)
    scalar = np.float32(scale)
    reduction = jnp.asarray(geometry.reductions['gaussian'], dtype=jnp.float32)
    corrected = scale*native_map
    report['contexts'] = []
    for name, operator, observed in context_values:
        began = time.perf_counter()
        columns = corrected @ operator.T
        offset = np.asarray(source_mean) @ operator.T
        linear = (columns @ (observed-offset)).astype(np.float32)
        gram = (columns @ columns.T).astype(np.float32)
        constant = np.float32(offset @ observed-.5*(offset @ offset))
        cache_setup = time.perf_counter()-began
        source_linear = (operator.T @ observed).astype(np.float32)
        source_gram = (operator.T @ operator).astype(np.float32)

        def baseline(z):
            source = models.decode(params, z) @ reduction*scalar + jnp.asarray(mean)
            return source @ jnp.asarray(source_linear)-.5*jnp.sum((source @ jnp.asarray(source_gram))*source, axis=1)

        def candidate(z):
            y = active_values(models.decode(params, z)).astype(jnp.float32)
            return constant+y @ jnp.asarray(linear)-.5*jnp.sum((y @ jnp.asarray(gram))*y, axis=1)

        a, original_time = timed(baseline, latent)
        b, candidate_time = timed(candidate, latent)
        score_error = float(np.max(abs(a.astype(float)-b.astype(float))))
        check(score_error <= .01, 'Analytic local scorer exceeds frozen float32 score gate')
        report['contexts'].append(dict(name=name, float32_score_max_error=score_error, gate=.01,
            passed=True, cache_setup_seconds=cache_setup,
            optional_score_cache_float32_bytes=int(linear.nbytes+gram.nbytes+constant.nbytes),
            baseline=original_time, candidate=candidate_time,
            source_map_runtime_required=False,
            baseline_over_candidate_speed_ratio=original_time['warm_median_seconds']/candidate_time['warm_median_seconds']))
    report.update(status='bounded_checkpoint_benchmark_passed', timed=True,
        benchmark_scope=f'One selected local checkpoint;{count} draws; all4 fixed synthetic contexts; CPU warm kernel comparison, not full72-method benchmark')
    return report


def preflight():
    prepare, _ = common_gate()
    geometry = TrainingGeometry.load(OUT/'geometry.npz')
    with np.load(OUT/'features.npz', allow_pickle=False) as data:
        source = np.asarray(data['train_source']);mean=np.asarray(data['mean_source']);scale=float(data['scale'])
        measured=np.asarray(data['train_measure']);inputs={d:np.asarray(data['train_'+d]) for d in DOMAINS}
        secondary=np.asarray(data['secondary_psd'])
    check(abs(scale**2-np.mean(np.sum((source-mean)**2, axis=1))/2048)<1e-12, 'Shared source loss scale changed')
    errors={d:float(np.max(abs(inputs[d]@geometry.loss_operator(d)-measured))) for d in DOMAINS}
    check(max(errors.values())<1e-4, 'Domain inputs do not reproduce common loss targets')
    candidate=analytic_candidate(geometry,mean,scale,contexts(geometry,source[0],secondary))
    return dict(status='preflight_passed', passed=True, development_values_read=False,
        common_metric_target_max_errors=errors, shared_scale=scale, source_rank=geometry.source_rank,
        isolated_local_candidate=candidate, frozen_prepare_sha256=sha(OUT/'prepare.json'))


def final_audit(candidate=True):
    prepare, frozen = common_gate(final=True)
    geometry=TrainingGeometry.load(OUT/'geometry.npz')
    manifest=read(POOL/'manifest.json')
    # The complete freeze and output gates above precede this only development read.
    values={};names={}
    for role in ROLES:
        values[role],names[role]=target_pool(role,geometry,manifest)
    for a,b in (('train','checkpoint_validation'),('train','evidence_validation'),('checkpoint_validation','evidence_validation')):
        check(not (set(names[a])&set(names[b])) and not ({eos(n) for n in names[a]}&{eos(n) for n in names[b]}), 'Source/EOS split overlap')
    with np.load(OUT/'features.npz',allow_pickle=False) as data:
        mean=np.asarray(data['mean_source']);scale=float(data['scale']);secondary=np.asarray(data['secondary_psd']);first_training=np.asarray(data['train_source'][0])
        input_values={role:{d:np.asarray(data[role+'_'+d]) for d in DOMAINS} for role in ROLES[:2]}
        check(np.max(abs(data['train_source']-values['train']))<1e-10,'Independent native source replay differs')
        check(np.max(abs(data['checkpoint_validation_source']-values['checkpoint_validation']))<1e-10,'Independent checkpoint source replay differs')
    input_values['evidence_validation']={d:((values['evidence_validation']-mean)@geometry.images[d].T/scale).astype(np.float32) for d in DOMAINS}
    check(np.max(abs(mean-values['train'].mean(0)))<1e-12,'Training mean differs')
    context_values=contexts(geometry,first_training,secondary)
    operators={prefix:op for prefix,(_,op,_) in zip(('reference_','delay003173_','delay020_','secondary_'),context_values)}
    metric_table={}
    with (OUT/'metrics.csv').open() as stream:
        for row in csv.DictReader(stream):metric_table.setdefault((row['method'],row['role']),[]).append(row)
    assessment=read(OUT/'assessment_manifest.json')
    for filename,expected in assessment['outputs'].items():check(sha(OUT/filename)==expected,'Assessment output changed: '+filename)
    completion=read(OUT/'scoring/completion.json')
    summary=read(OUT/'reconstruction_summary.json')
    check(len(summary['rows'])==216 and len(summary['seed_groups'])==60,'Incomplete reconstruction matrix')
    summary_lookup={(row['method'],row['role']):row for row in summary['rows']}
    probe_indices=np.r_[np.arange(256),np.linspace(256,65535,256,dtype=int)]
    selected=[];pca_checks=[];max_metric_error=0.;max_deployment_score_error=0.;paired={};local_params=None

    def metric_replay(method,role,prediction):
        nonlocal max_metric_error
        observed_rows=metric_table[(method,role)]
        check([r['waveform'] for r in observed_rows]==list(names[role]),'Assessment waveform order differs')
        expected=metric_rows(values[role],prediction,geometry,operators)
        for key,value in expected.items():
            actual=np.asarray([float(r[key]) for r in observed_rows])
            error=float(np.max(abs(actual-value)))
            max_metric_error=max(max_metric_error,error)
            check(np.allclose(actual,value,rtol=2e-5,atol=2e-7),'Independent metric replay differs: '+method+'/'+role+'/'+key)
            reported=summary_lookup[(method,role)]['metrics'][key]
            for name,number in (('median',np.median(value)),('p90',np.quantile(value,.9)),('maximum',np.max(value)),('minimum',np.min(value))):
                check(np.isclose(reported[name],number,rtol=2e-5,atol=2e-7),'Scalar reconstruction summary differs: '+method+'/'+role+'/'+key+'/'+name)

    for entry in frozen['fits']:
        method=entry['method'];folder=OUT/'models'/method;fit=read(folder/'fit.json');domain=fit['domain']
        declared=next(row for row in prepare['fits'] if row['method']==method)
        check(all(fit[key]==declared[key] for key in declared),'Selected fit metadata differs from the frozen roster')
        for filename,key in (('history.csv','history_sha256'),('last_params.npz','last_params_sha256')):
            check(sha(folder/filename)==fit[key],'Fit diagnostics changed: '+method)
        with (folder/'history.csv').open() as stream:history=list(csv.DictReader(stream))
        best=min(history,key=lambda r:float(r['checkpoint_validation_sse']))
        check(len(history)==80 and [int(r['update']) for r in history]==list(range(100,8001,100)), 'Training history incomplete')
        check(int(best['update'])==fit['selected_update'], 'Selected update differs from earliest minimum validation')
        key=(fit['variant'],fit['dimension'],fit['seed'])
        paired.setdefault(key,[]).append((fit['initial_tree_sha256'],fit['random_stream_seed']))
        params=models.read_params(folder/'params.npz')
        initial=models.init(fit['seed'],fit['dimension'],fit['architecture'],input_values['train'][domain].shape[1])
        check(models.tree_hash(initial)==fit['initial_tree_sha256'],'Recorded initialization differs')
        deployed=models.read_params(OUT/'scoring'/method/'decoder.npz')
        record=read(OUT/'scoring'/method/'result.json')
        check(record['numerical_parity_passed'],'Reported score parity failure retained: '+method)
        for filename,expected in record['artifact_sha256'].items():check(sha(OUT/'scoring'/method/filename)==expected,'Scoring artifact changed')
        validation=jnp.asarray(input_values['checkpoint_validation'][domain]);mu,_=models.encode(params,validation)
        raw=np.asarray(models.decode(params,mu));target=(values['checkpoint_validation']-mean)/scale
        sse=float(np.mean(np.sum(((raw@geometry.reductions[domain]-target)@geometry.factor_hybrid)**2,axis=1)))
        check(abs(sse-fit['checkpoint_validation_sse'])<=1e-4+1e-6*abs(sse),'Independent selected-checkpoint replay differs: '+method)
        reduction=np.asarray(geometry.reductions[domain],dtype=np.float32)
        for role in ROLES:
            mu,_=models.encode(params,jnp.asarray(input_values[role][domain]));mu=np.asarray(mu,dtype=np.float32)
            if isinstance(params['decoder'],list):prediction=np.asarray(models.decode(deployed,jnp.asarray(mu)),dtype=float)
            else:prediction=(np.asarray(models.decode(deployed,jnp.asarray(mu)))@reduction*np.float32(scale)+mean.astype(np.float32)).astype(float)
            metric_replay(method,role,prediction)
        latent=draws(fit['dimension'])[probe_indices]
        raw=np.asarray(models.decode(params,jnp.asarray(latent)),dtype=float)
        original=scale*raw@geometry.reductions[domain]+mean
        if isinstance(params['decoder'],list):deployment=np.asarray(models.decode(deployed,jnp.asarray(latent)),dtype=float)
        else:deployment=(raw.astype(np.float32)@reduction*np.float32(scale)+mean.astype(np.float32)).astype(float)
        activations=None if isinstance(params['decoder'],dict) else np.asarray(models.decoder_activations(deployed,jnp.asarray(latent)),dtype=float)
        cache_error=cached_probe(record,deployment,activations,context_values)
        errors=[]
        for _,operator,observed in context_values:
            error=float(np.max(abs(physical_score(original,operator,observed)-physical_score(deployment,operator,observed))))
            errors.append(error);max_deployment_score_error=max(max_deployment_score_error,error)
            check(error<=.01,'Original selected checkpoint/deployment score quantization exceeds.01nat: '+method)
        selected.append(dict(method=method,selected_update=fit['selected_update'],independent_checkpoint_sse=sse,
            original_to_deployed_score_max_error=max(errors),saved_cache_vs_physical_max_score_error=cache_error,score_probe_count=len(latent)))
        if candidate and method=='gaussian_local_beta1_d8_s0':local_params=params
        jax.clear_caches()
    check(len(paired)==30 and all(len(v)==2 and v[0]==v[1] for v in paired.values()),'Beta-pair initial/random streams differ')
    for metric in ('hybrid','physical','band'):
        factor={'hybrid':geometry.factor_hybrid,'physical':np.eye(405),'band':geometry.band_factor}[metric]
        centered=values['train']-mean
        singular=np.linalg.svd(centered@factor,compute_uv=False)
        for rank in (4,8,16,32):
            method=f'pca_{metric}{rank}'
            with np.load(OUT/'pca'/(method+'.npz'),allow_pickle=False) as data:
                pmean=np.asarray(data['mean_source']);basis=np.asarray(data['basis_source']);score_map=np.asarray(data['score_map'])
                train_scores=np.asarray(data['training_scores'])
            check(np.max(abs(pmean-mean))<1e-12 and np.max(abs(centered@score_map-train_scores))<1e-10,'PCA training provenance differs')
            residual=(centered-train_scores@basis.T)@factor
            optimum_error=float(abs(np.sum(residual**2)-np.sum(singular[rank:]**2)))
            check(optimum_error<1e-7+1e-9*np.sum(singular**2),'Training-only PCA optimum differs')
            for role in ROLES:
                coords=((values[role]-pmean)@score_map).astype(np.float32)
                prediction=(pmean.astype(np.float32)+coords@basis.astype(np.float32).T).astype(float)
                metric_replay(method,role,prediction)
            with np.load(OUT/'scoring'/method/'decoder.npz',allow_pickle=False) as data:
                gaussian_weight=(np.asarray(data['basis_source'])*np.asarray(data['gaussian_coordinate_scale'])[None,:]).T
                deployed_mean=np.asarray(data['mean_source'])
            latent=draws(rank)[probe_indices]
            generated=(latent@gaussian_weight+deployed_mean).astype(float)
            cache_error=cached_probe(read(OUT/'scoring'/method/'result.json'),generated,latent,context_values)
            pca_checks.append(dict(method=method,independent_training_optimum_SSE_error=optimum_error,saved_cache_vs_physical_max_score_error=cache_error))
    score_rows=[]
    for item in completion['methods']:
        path=OUT/'scoring'/item['method']/'result.json'
        check(sha(path)==item['result_sha256'],'Completion score hash differs')
        record=read(path)
        check(record['draw_count']==65536 and [r['name'] for r in record['contexts']]==list(CONTEXT_NAMES),'Score draw/context roster differs')
        for context in record['contexts']:
            check(context['float32_score_gate']==.01 and context['float32_score_parity_passed'] and context['float64_independent_control']['passed'],'Scoring numerical gate failed')
        score_rows.append(deployment_accounting(record))
    for group in summary['seed_groups']:
        check(len(group['methods'])==3,'Incomplete summarized seed group')
        for key,reported in group['metrics'].items():
            medians=[summary_lookup[(method,group['role'])]['metrics'][key]['median'] for method in group['methods']]
            for name,value in (('median_of_seed_medians',np.median(medians)),('seed_median_min',min(medians)),('seed_median_max',max(medians))):
                check(np.isclose(reported[name],value,rtol=1e-12,atol=1e-12),'Seed group scalar summary differs')
    candidate_report=analytic_candidate(geometry,mean,scale,context_values,local_params) if candidate else dict(status='not_requested')
    return dict(status='final_independent_audit_passed',passed=True,development_values_read=True,final_source_or_strain_values_read=False,
        independent_native_source_replay=True,number_selected_fits=len(selected),number_PCA_controls=len(pca_checks),
        selected_fit_replays=selected,PCA_replays=pca_checks,maximum_metric_absolute_replay_error=max_metric_error,
        maximum_original_checkpoint_to_deployment_score_error=max_deployment_score_error,score_deployment_gate=.01,
        score_probe_count_per_selected_fit=len(probe_indices),all_reported_full_draw_score_gates_passed=True,
        isolated_local_candidate=candidate_report,mandatory_archive_replay=score_rows,
        frozen_manifest_sha256=sha(OUT/'models_frozen.json'),assessment_manifest_sha256=sha(OUT/'assessment_manifest.json'),
        scoring_completion_sha256=sha(OUT/'scoring/completion.json'),
        scope='Independent selected-checkpoint, source, PCA optimum and scalar reconstruction/deployment arithmetic; bounded local candidate; no evidence/prior/noise adequacy/search validation')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('preflight','final'),default='preflight')
    parser.add_argument('--no-candidate',action='store_true');args=parser.parse_args()
    began=time.perf_counter()
    try:
        report=preflight() if args.stage=='preflight' else final_audit(candidate=not args.no_candidate)
        report.update(audit_sha256=sha(__file__),seconds=time.perf_counter()-began)
    except Exception as error:
        report=dict(status='audit_failed',passed=False,stage=args.stage,error=repr(error),audit_sha256=sha(__file__),seconds=time.perf_counter()-began)
        (OUT/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
        raise
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(report['status'],report['passed'],'seconds',report['seconds'],flush=True)


if __name__=='__main__':
    main()
