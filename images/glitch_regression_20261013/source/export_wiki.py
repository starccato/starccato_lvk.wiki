"""Small source/scalar/figure snapshot; strain and model arrays remain local."""
from pathlib import Path
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
LVK=HERE.parents[1]
OUT=LVK/'out_glitch_regression_20261013'
DEST=LVK.parent/'WIKI/images/glitch_regression_20261013'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'source').mkdir(exist_ok=True)
    for p in HERE.iterdir():
        if p.suffix in ('.py','.md'):shutil.copyfile(p,DEST/'source'/p.name)
    for name in ('extraction_diagnosis.py','lineclean_counterfactual.py'):
        shutil.copyfile(OUT/name,DEST/'source'/name)
    for p in OUT.iterdir():
        if p.is_file() and (p.suffix in ('.json','.png','.pdf') or p.name in ('acceptance.csv','coverage.csv','span_bounds.csv')):
            shutil.copyfile(p,DEST/p.name)
    released = OUT/'released'
    if released.exists():
        (DEST/'released').mkdir(exist_ok=True)
        scalar_csv = {'released_acceptance.csv','released_coverage.csv','released_encoded_prior_diagnostic.csv',
                      'continuous_fits.csv','amplitude_width_acceptance.csv','amplitude_width_profile_summary.csv',
                      'released_spectral_diagnosis.csv'}
        for p in released.iterdir():
            if p.is_file() and (p.suffix in ('.json','.png','.pdf') or p.name in scalar_csv):
                shutil.copyfile(p,DEST/'released'/p.name)
    files=[p for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='SHA256.json']
    assert not any(p.suffix=='.npz' for p in files)
    manifest=dict(status='verified source/scalar/figure snapshot',local_output=str(OUT),
        excluded='Detector strain, model/bank/shape arrays and full per-case score/statistic tables remain local',
        files={str(p.relative_to(DEST)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files})
    (DEST/'SHA256.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(files=len(files),bytes=sum(p.stat().st_size for p in files),manifest_sha256=sha(DEST/'SHA256.json'))))


if __name__=='__main__':main()
