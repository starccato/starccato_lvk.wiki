"""Export only figures, scalar summaries and source provenance to the wiki."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
LVK=HERE.parents[1]
OUT=LVK/'out_wdg_glitch_bank_20261013'
DEST=LVK.parent/'WIKI/images/wdg_glitch_bank_20261013'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy(source,relative):
    source=Path(source)
    if source.suffix not in ('.md','.py','.json','.csv','.png','.pdf'):
        raise ValueError('Export extension outside the scalar/source/figure whitelist')
    destination=DEST/relative
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,destination)
    if sha(source)!=sha(destination):raise ValueError('Export identity mismatch')


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    for source in sorted(HERE.iterdir()):
        if source.suffix in ('.py','.md'):copy(source,Path('source')/source.name)
    for name in ('models.py','geometry.py'):
        copy(LVK/'studies/wgd_training_20261013'/name,Path('reused_source')/name)
    for source in sorted(OUT.iterdir()):
        if source.is_file() and source.suffix in ('.png','.pdf','.json','.csv','.md'):
            copy(source,Path(source.name))
    for bank in ('globalPCA8','localWDGPCA8','globalPCA8_shape','localWDGPCA8_shape'):
        folder=OUT/('compression_'+bank)
        for source in sorted(folder.iterdir()):
            if source.is_file() and source.suffix in ('.json','.csv'):
                copy(source,Path(folder.name)/source.name)
    screen=OUT/'evidence_screen'
    for name in ('plan.json','controls.json','summary.json','completion.json',
                 'replay_check.json','failures.json','acceptance.csv','paired_differences.csv',
                 'prior_predictive.csv','noise_audit.csv'):
        copy(screen/name,Path('evidence_screen')/name)
    # Adapt only navigation in the reporting README, leaving local outcomes intact.
    reporting=(screen/'README.md').read_text()
    reporting=reporting.replace('../../studies/wdg_glitch_bank_20261013/SCORING.md','../source/SCORING.md')
    reporting=reporting.replace('[Joint reference](joint_reference.csv)',
        'Joint reference: full `joint_reference.csv` remains in the local evidence output')
    reporting+='\nReporting navigation adapted for this wiki snapshot; the local README identity remains in the original completion manifest.\n'
    (DEST/'evidence_screen/README.md').write_text(reporting)
    for source in sorted(screen.glob('gaussian_group*.json')):
        copy(source,Path('evidence_screen')/source.name)
    # These compact metadata paths are optional until the deployment audit finishes.
    for folder_name in ('wdg_codec','evidence_independent_audit'):
        folder=OUT/folder_name
        if folder.is_dir():
            for source in sorted(folder.rglob('*')):
                if source.is_file() and source.suffix in ('.json','.csv','.md'):
                    copy(source,Path(folder_name)/source.relative_to(folder))
    files=[p for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='SHA256.json']
    if any(p.suffix=='.npz' for p in files):raise ValueError('Raw/model archive in wiki export')
    manifest=dict(status='verified scalar/source/figure snapshot',
                  local_output_directory=str(OUT),
                  excluded='Strain, model parameters, predictions, bank NPZs, per-case scores/joint tables and attempt archives remain local',
                  adapted_reporting_readme_source_sha256=sha(screen/'README.md'),
                  files={str(p.relative_to(DEST)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files})
    (DEST/'SHA256.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(files=len(files),total_bytes=sum(p.stat().st_size for p in files),
                         manifest_sha256=sha(DEST/'SHA256.json'))))


if __name__=='__main__':main()
