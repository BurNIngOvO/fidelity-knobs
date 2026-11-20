"""Recompute analysis from bundled scalar references; never train or score models."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]

def plan(output):
    datasets=('car_hacking','mirgu','road')
    result_args=[x for ds in datasets for x in ('--results',f'{ds}={ROOT}/outputs/{ds}/step3_v4/step3_results.json')]
    specifications=[
        ('dr','src/step3/compute_v4_dr.py',result_args+['--out-dir',str(output/'dr')]),
        ('significance','src/step3/compute_significance_grid.py',['--out-dir',str(output/'significance')]),
        ('prediction','src/step3/compute_predictive_validation.py',['--out-dir',str(output/'prediction')]),
        ('envelopes','src/step3/compute_fidelity_envelopes.py',['--out-dir',str(output/'envelopes')]),
        ('tables','src/step3/gen_v4_summary_table.py',['--out-dir',str(output/'tables')]),
        ('selectivity-table','src/step3/compute_knob_validation.py',['--table-from',str(ROOT/'outputs/paper_figures/knob_validation_metrics.json'),'--out-dir',str(output/'selectivity')]),
        ('manuscript-figures','src/step3/paper_figures_2026_09.py',result_args+['--out-dir',str(output/'figures')]),
    ]
    return [{'name':n,'argv':[sys.executable,'-B',str(ROOT/s),*a]} for n,s,a in specifications]

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--plan',action='store_true',help='Print commands; run nothing and write nothing')
    args=ap.parse_args(argv)
    output=(args.output or ROOT/'outputs/runs'/('reference_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid.uuid4().hex[:8])).resolve()
    if not output.is_relative_to((ROOT/'outputs/runs').resolve()):ap.error('Use a new directory under outputs/runs')
    commands=plan(output)
    if args.plan:
        print(json.dumps({'mode':'archived_scalar_analysis','new_model_fits':0,'output':str(output),'commands':commands},indent=2))
        return
    if output.exists():raise FileExistsError(f'Preserve existing output; choose a new directory: {output}')
    reference=json.loads((ROOT/'provenance/reference_results_manifest.json').read_text(encoding='utf-8'))
    for item in reference['files']:
        if hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError(f'Reference source changed: {item["path"]}')
    output.mkdir(parents=True)
    receipt={'mode':'archived_scalar_analysis','new_model_fits':0,'status':'RUNNING','commands':commands,'completed':[]}
    def save():
        (output/'reference_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    save()
    try:
        for command in commands:
            print(command['name'],flush=True)
            with (output/(command['name']+'.log')).open('w',encoding='utf-8') as log:
                subprocess.run(command['argv'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            receipt['completed'].append(command['name']);save()
    except Exception as exc:
        receipt.update(status='FAILED',error=str(exc));save();raise
    receipt['status']='COMPLETE';save()
    print(output)

if __name__=='__main__':main()
