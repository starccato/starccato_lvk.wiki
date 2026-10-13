"""Frozen training-index inputs for the two exact released blip VAEs.

Only named old TRAIN arrays and local released HDF5 parameters are read.
The empirical97-code diagnostic is distinct from each released continuous
Normal latent prior. No downloads, training, scoring or additional decoder
normalization are performed.
"""
from __future__ import annotations
import hashlib
import inspect
import json
from pathlib import Path
import time

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from starccato_jax.vae import StarccatoVAE
from starccato_jax.vae.core.io import array_sha256
import starccato_jax.vae.core.io as model_io
import starccato_jax.vae.core.model as model_core
import starccato_jax.waveforms as registry

jax.config.update('jax_enable_x64',True)
HERE=Path(__file__).resolve().parent
LVK=HERE.parents[1];ROOT=LVK.parent
OUT=LVK/'out_glitch_regression_20261013/released'
MODELS={
    'released_o2_gengli':dict(model_id='blip_o2_gengli',release='v0.4.0',sha256='4f7d590bfe5f23f07785fa6b16b68ed8115a8ad1e8333c87341b7731c27c9879'),
    'released_o3_pca8':dict(model_id='blip_o3_pca8',release='v0.5.0',sha256='b8b70912267e4853eea5dbda974bbdcb70b89474d6b87d651d8ecf872ddb75f5'),
}
OLD_TRAIN_HASH='268472520dcc0fab872ea755b4ee2e5798c02ed5c60134e1a5d92bf988e73db9'
FS,N=4096,2048


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def require(value,message):
    if not value:raise ValueError(message)
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
def load_named(path,names):
    with np.load(path,allow_pickle=False) as f:return {k:np.asarray(f[k]) for k in names}


def prepare():
    """Return the frozen preparation and input rows, before model outputs."""
    OUT.mkdir(parents=True,exist_ok=True)
    require(not(OUT/'released_training_shapes.npz').exists(),'Preserve existing released outputs')
    source=ROOT/'blip_train_grouped/blip_o3a_grouped.npz'
    a=load_named(source,['train','train_groups']);raw=np.asarray(a['train'],dtype=np.float64);groups=a['train_groups'].astype(str)
    require(raw.shape==(194,512) and np.array_equal(groups[::2],groups[1::2]) and np.array_equal(raw[::2],-raw[1::2]),'Old training-only sign pairs differ')
    full=((raw-raw.mean(axis=1,keepdims=True))/raw.std(axis=1,keepdims=True)).astype(np.float32)
    require(array_sha256(full)==OLD_TRAIN_HASH,'Exact old standardized inputs differ')
    ids=groups[::2];inputs=full[::2]
    with np.load(LVK/'out_glitch_regression_20261013/comparison_training_shapes.npz',allow_pickle=False) as f:
        require(np.array_equal(ids,f['event_ids']),'Prior training indices changed')
    models=[]
    package=Path(inspect.getfile(StarccatoVAE)).parents[1]
    sources={str(p):sha(p) for p in (Path(__file__),Path(inspect.getfile(StarccatoVAE)),Path(model_io.__file__),Path(model_core.__file__),Path(registry.__file__))}
    for tag,spec in MODELS.items():
        path=package/'data/default_weights'/spec['model_id']/'model.h5'
        require(path.is_file() and sha(path)==spec['sha256'],'Exact local released artifact missing or changed')
        with h5py.File(path,'r') as h:
            config=json.loads(h['config'][()].decode());meta=json.loads(h['artifact_metadata'][()].decode())
            architecture=json.loads(h['architecture'][()].decode());library=str(h.attrs.get('library_version'))
        require(config['data_dim']==512 and config['latent_dim']==5 and config['normalize_decoder_output'],'Released callable convention differs')
        models.append(dict(tag=tag,model_path=str(path),model_id=spec['model_id'],release=spec['release'],model_sha256=spec['sha256'],
            saved_library_version=library,config=config,artifact_metadata=meta,architecture=architecture,
            callable='StarccatoVAE(explicit local model directory).encode_mean(float32 targets), then generate(float32 empirical codes)',
            default_alias='Current get_model(blip) aliases to blip_o3_pca8; explicit local paths prevent alias drift or downloads'))
    plan=dict(status='Released model identities and empirical TRAIN inputs frozen before outputs',models=models,
        source_sha256=sha(source),source_role='train only; no val/evaluation/final array read',source_path=str(source),
        full_standardized_training_shape=[194,512],full_standardized_training_hash=OLD_TRAIN_HASH,
        selected_training_shape=[97,512],selected_training_hash=array_sha256(inputs),event_ids_sha256=array_sha256(ids),
        training_index_count=97,unique_event_count=97,sign_copy_selection='First stored row of each original pair; uniform97 indices, external signed amplitude',
        standardization='NumPy float64 (row-row.mean)/row.std(ddof=0), then cast float32; select rows0,2,...192',
        embedding=dict(output_samples=N,sample_rate=FS,start=768,stop=1280,fixed_scale=float(np.sqrt(FS/512)),
            units='Unit-hRSS teacher shape estimate (s^-1/2), external physical strain sqrt(s) amplitude',
            after_decoder_normalization_added=False,intrinsic_released_zero_mean_unitRMS_normalization_retained=True),
        prior='Fixed97 encoder-mean code index only. This does not integrate or validate the released continuous Normal latent prior.',
        arithmetic='Original float32 model parameters, encoder/decoder tensors and intrinsic normalization; center padding and fixed sqrt8 multiplication float64',
        decoder_sources=sources,no_download=True,no_retraining=True,no_score_comparisons=True)
    path=OUT/'released_input_freeze.json'
    if path.exists():require(read(path)==plan,'Existing released preparation differs')
    else:write(path,plan)
    return plan,ids,inputs


def main():
    began=time.perf_counter();plan,ids,inputs=prepare()
    print('RELEASED_IDENTITIES_FROZEN',len(plan['models']),len(ids),flush=True)
    freeze_sha=sha(OUT/'released_input_freeze.json')
    arrays=dict(event_ids=ids,uniform_weights=np.full(97,1/97),old_standardized_training_cores=inputs)
    records=[]
    for entry in plan['models']:
        path=Path(entry['model_path']);model=StarccatoVAE(str(path.parent))
        require(model.data_dim==512 and model.latent_dim==5 and model.normalize_decoder_output,'Loaded released model differs')
        codes=np.asarray(model.encode_mean(jnp.asarray(inputs,dtype=jnp.float32)),dtype=np.float32)
        generated=np.asarray(model.generate(jnp.asarray(codes,dtype=jnp.float32)),dtype=np.float32)
        require(codes.shape==(97,5) and generated.shape==(97,512) and np.isfinite(codes).all() and np.isfinite(generated).all(),'Invalid released output')
        padded=np.zeros((97,N),dtype=np.float64);padded[:,768:1280]=generated.astype(np.float64)*np.sqrt(FS/512)
        require(np.max(abs(generated.mean(axis=1)))<1e-6 and np.max(abs(np.mean(generated.astype(float)**2,axis=1)-1))<1e-6,'Released intrinsic standardization failed')
        arrays[entry['tag']]=padded;arrays[entry['tag']+'__latents']=codes
        norm=np.sqrt(np.sum(padded*padded,axis=1)/FS)
        records.append(dict(tag=entry['tag'],model_id=entry['model_id'],release=entry['release'],model_sha256=entry['model_sha256'],
            output_shape=list(padded.shape),latent_shape=list(codes.shape),codes_sha256=array_sha256(codes),shape_sha256=array_sha256(padded),
            generated_float32_sha256=array_sha256(generated),hRSS_min=float(norm.min()),hRSS_max=float(norm.max()),
            raw_generated_zero_mean_max=float(np.max(abs(generated.mean(axis=1)))),post_decoder_normalization_added=False))
        print('RELEASED_TRAINING_SHAPES',entry['tag'],flush=True)
    require(sha(OUT/'released_input_freeze.json')==freeze_sha,'Released preparation changed during generation')
    require(sha(plan['source_path'])==plan['source_sha256'] and all(sha(e['model_path'])==e['model_sha256'] for e in plan['models']),'Existing training/model artifacts changed')
    path=OUT/'released_training_shapes.npz';np.savez_compressed(path,**arrays)
    report=dict(status='released_training_inputs_complete',freeze_sha256=freeze_sha,models=records,
        archive_path=str(path),archive_sha256=sha(path),payload_bytes=sum(a.nbytes for a in arrays.values()),archive_bytes=path.stat().st_size,
        array_schema={k:dict(shape=list(v.shape),dtype=str(v.dtype),payload_bytes=v.nbytes,sha256=array_sha256(v)) for k,v in arrays.items()},
        training_index_count=97,validation_templates_in_prior=False,no_retraining_or_existing_artifact_changes=True,no_score_comparisons=True,
        prior_scope='Matched97 empirical encoder-code diagnostic for exact released decoders; no continuous-prior evidence claim',
        elapsed_seconds=time.perf_counter()-began)
    write(OUT/'released_input_provenance.json',report)
    print('RELEASED_INPUTS_COMPLETE',report['elapsed_seconds'],flush=True)


if __name__=='__main__':main()
