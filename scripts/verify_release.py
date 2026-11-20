"""Verify the published source/reference snapshot using only Python's stdlib."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
REQUIRED=(
    'README.md','LICENSE','CITATION.cff','requirements.txt','requirements-deep.txt',
    'docs/INSTALL.md','docs/DATA.md','docs/REPRODUCE.md','docs/PAPER_CODE_MAP.md',
    'src/run.py','src/reproduce.py','src/step3/knobs.py','src/step2/main.py',
    'src/step3/availability/run.py','src/step3/statgraph/run.py',
    'external/road_transformer/README.md','scripts/fetch_road_transformer.py',
    'provenance/paper_code_map.json','provenance/reference_results_manifest.json',
    'provenance/release_manifest.json',
)

def verify(root=ROOT):
    root=Path(root).resolve()
    missing=[name for name in REQUIRED if not (root/name).is_file()]
    if missing:raise ValueError('Required release files are absent: '+repr(missing))
    spec=json.loads((root/'provenance/release_manifest.json').read_text(encoding='utf-8'))
    failures=[]
    names=set()
    for row in spec['files']:
        relative=Path(row['path'])
        path=(root/relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root):
            raise ValueError('Invalid release manifest path: '+row['path'])
        if row['path'] in names:raise ValueError('Duplicate manifest entry: '+row['path'])
        names.add(row['path'])
        if not path.is_file():failures.append({'path':row['path'],'error':'missing'});continue
        raw=path.read_bytes()
        if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:
            failures.append({'path':row['path'],'error':'size or SHA-256 mismatch'})
    for name in REQUIRED:
        if name!='provenance/release_manifest.json' and name not in names:
            failures.append({'path':name,'error':'required file is not tracked by manifest'})
    reference=json.loads((root/'provenance/reference_results_manifest.json').read_text(encoding='utf-8'))
    for row in reference['files']:
        raw=(root/row['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['sha256']:
            failures.append({'path':row['path'],'error':'reference result changed'})
    if failures:raise ValueError(json.dumps(failures,indent=2))
    return {'status':'PASS','files_verified':len(names),'reference_files_verified':len(reference['files']),
            'code_version':spec['code_version'],'raw_datasets_included':False,
            'new_model_fits':0,'scope':'File membership and byte identity; not a retraining or scientific-result certification.'}

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    args=ap.parse_args(argv)
    try:result=verify(args.root)
    except (ValueError,OSError,KeyError) as exc:
        print('Release verification failed: '+str(exc),file=sys.stderr);return 1
    print(json.dumps(result,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
