"""Copy reviewable scalar/source evidence to the local wiki, without publishing."""
from pathlib import Path
import hashlib
import json
import shutil
from run import HERE, OUT, write

DEST=HERE.parents[2]/'WIKI/images/wgd_inference_20261012'
SCALARS=('input_inventory.json','model_checks.json','geometry_controls.json','geometry_control_manifest.json',
    'cases.json','code_freeze.json','native_pca_controls.json','summary.json','scores.csv',
    'target_controls.json','target_controls_manifest.json','target_timing.json',
    'posterior_metrics.json','amplitude_prior_check.json','radial_prior_diagnostic.json')

def main():
    summary=json.loads((OUT/'summary.json').read_text())
    if summary['completed_targets']!=188:raise ValueError('Full matrix must finish before export')
    freeze=json.loads((OUT/'code_freeze.json').read_text())
    for name,digest in freeze['sources'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen core source changed: '+name)
    for name,key in [('cases.json','cases_sha256'),('prepared.npz','prepared_sha256')]:
        if hashlib.sha256((OUT/name).read_bytes()).hexdigest()!=freeze[key]:raise ValueError('Frozen input changed: '+name)
    DEST.mkdir(parents=True,exist_ok=True)
    for name in SCALARS:
        path=OUT/name
        if path.exists():shutil.copy2(path,DEST/name)
    for name in ('model_scores.png','domain_parity.png','posterior_source.png'):shutil.copy2(OUT/name,DEST/name)
    for name in ('README.md','PROTOCOL.md','INPUTS.md'):shutil.copy2(HERE/name,DEST/name)
    source=DEST/'source';source.mkdir(exist_ok=True)
    for path in HERE.glob('*.py'):shutil.copy2(path,source/path.name)
    references=DEST/'references';references.mkdir(exist_ok=True)
    for path in (OUT/'references').rglob('*.json'):
        if path.name.endswith('.running.json'):continue
        target=references/path.relative_to(OUT/'references');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    for path in (OUT/'importance_smoke').glob('*.json'):
        if path.name in ('smoke_check.json','engine_checks.json'):
            shutil.copy2(path,DEST/path.name)
    records={str(p.relative_to(DEST)):dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='SHA256.json'}
    write(DEST/'SHA256.json',dict(files=records,no_raw_strain_or_waveforms_or_posterior_draws_copied=True,
        scope='Local wiki only; no remote publication',matrix_targets=188))
    print(json.dumps(dict(files=len(records),destination=str(DEST),manifest_sha256=hashlib.sha256((DEST/'SHA256.json').read_bytes()).hexdigest()),indent=2))

if __name__=='__main__':main()
