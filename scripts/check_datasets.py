"""Check installed raw-data paths/metadata without fitting or scanning full logs."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from configs.car_hacking import CarHackingConfig
from configs.mirgu import MirguConfig
from configs.road import RoadConfig
from step3.utils import get_representative_attacks

CONFIGS={'car_hacking':CarHackingConfig,'mirgu':MirguConfig,'road':RoadConfig}

def inspect(dataset,root=None):
    cfg=CONFIGS[dataset](data_root=root)
    benign=cfg.get_benign_files();attacks=cfg.get_attack_files()
    representative=get_representative_attacks(cfg,attacks)
    expected=4 if dataset=='car_hacking' else 5
    if not benign:raise ValueError(f'{dataset}: no benign files found under {cfg.data_root}; see docs/DATA.md')
    if len(representative)!=expected:raise ValueError(f'{dataset}: found {len(representative)}/{expected} representative attacks; check the documented directory layout')
    if any(not f.path.is_file() for f in [*benign,*representative]):raise ValueError('Missing enumerated data file')
    if any(f.label_source=='metadata' and not f.attack_intervals for f in representative):
        raise ValueError(f'{dataset}: representative attacks lack interval metadata')
    result={'dataset':dataset,'data_root':str(cfg.data_root),'benign_files':len(benign),
            'primary_benign':benign[0].path.name,'attack_files':len(attacks),
            'representative_attacks':[{'name':f.attack_type,'file':f.path.name,'label_source':f.label_source,
                                        'intervals':len(f.attack_intervals)} for f in representative],
            'full_raw_data_scanned':False,'model_fits':0}
    if dataset=='mirgu':result['metadata_coverage']=cfg.metadata_coverage()
    return result

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=(*CONFIGS,'all'),default='all')
    ap.add_argument('--data-root',action='append',default=[],metavar='DATASET=PATH')
    ap.add_argument('--json',type=Path)
    args=ap.parse_args(argv)
    roots={}
    for value in args.data_root:
        ds,sep,path=value.partition('=')
        if not sep or ds not in CONFIGS or not path or ds in roots:ap.error('Use unique DATASET=PATH values')
        roots[ds]=path
    selected=CONFIGS if args.dataset=='all' else [args.dataset]
    try:rows=[inspect(ds,roots.get(ds)) for ds in selected]
    except (ValueError,OSError) as exc:ap.error(str(exc))
    text=json.dumps({'status':'PASS_LAYOUT_AND_METADATA','datasets':rows},indent=2)
    if args.json:
        if args.json.exists():raise FileExistsError('Preserve previous check: '+str(args.json))
        args.json.parent.mkdir(parents=True,exist_ok=True);args.json.write_text(text+'\n',encoding='utf-8')
    print(text)

if __name__=='__main__':main()
