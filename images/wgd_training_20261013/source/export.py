"""Copy an explicit scalar/source whitelist into the local wiki."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'out_wgd_training_20261013'
DEST = REPO.parent / 'WIKI/images/wgd_training_20261013'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    # No waveform arrays, model/checkpoint/latent NPZs, posterior draws or PSDs.
    scalars = ('summary.json', 'group_reconstruction.csv', 'costs.csv', 'tables.md', 'pca_controls.md', 'all_vae_groups.md',
        'reconstruction_summary.json', 'deployments.json', 'latent_diagnostics.json',
        'deployment_parity.json', 'geometry_metadata.json', 'geometry_controls.json',
        'assessment_controls.json', 'assessment_controls_lvk.json', 'scoring_controls.json', 'prepare.json',
        'models_frozen.json', 'assessment_inputs_frozen.json', 'assessment_manifest.json',
        'report_manifest.json', 'audit.json')
    scoring = ('completion.json', 'contexts.json', 'benchmarks.csv')
    required = [OUT / name for name in scalars] + [OUT / 'scoring' / name for name in scoring]
    missing = [str(p) for p in required if not p.exists()]
    if missing: raise ValueError('Incomplete export: ' + ', '.join(missing))
    audit = json.loads((OUT / 'audit.json').read_text())
    if not audit.get('passed') or audit.get('status') != 'final_independent_audit_passed':
        raise ValueError('Finish the independent final audit before wiki export')
    DEST.mkdir(parents=True, exist_ok=True)
    for p in required:
        target = DEST / ('scoring_' + p.name if p.parent.name == 'scoring' else p.name)
        shutil.copyfile(p, target)
    for directory, patterns in ((HERE, ('*.py', '*.md')), (OUT / 'figures', ('*.png',))):
        for pattern in patterns:
            for p in directory.glob(pattern):
                target = DEST / 'source' / p.name if directory == HERE else DEST / p.name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(p, target)
    controls = DEST / 'model_controls'; controls.mkdir(exist_ok=True)
    for name in ('progressive_controls.json', 'progressive_runtime.json'):
        shutil.copyfile(OUT / 'model_controls' / name, controls / name)
    manifest = {str(p.relative_to(DEST)):sha(p) for p in sorted(DEST.rglob('*'))
                if p.is_file() and p.name != 'SHA256SUMS'}
    (DEST / 'SHA256SUMS').write_text(''.join(f'{digest}  {name}\n' for name, digest in manifest.items()))
    print('EXPORTED', len(manifest), 'files;', sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file()), 'bytes')

if __name__ == '__main__': main()
