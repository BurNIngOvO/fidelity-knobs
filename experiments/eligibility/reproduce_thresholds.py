"""Portable archive-AUC arithmetic. Python 3 + NumPy + SciPy; no models or raw logs.

Run: python reproduce_thresholds.py --inputs auc_inputs.csv --out recomputed.json
"""
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t

PROBES=['timing','sequence','payload','hybrid','hybrid_timing','hybrid_frequency','hybrid_payload','payload_pct','timing_ks','timing_gmm']
TARGETS={'1':['timing','timing_ks','timing_gmm'],'2':['sequence'],'3':['timing','timing_ks','timing_gmm'],'4':['payload']}
DATASETS=['car_hacking','mirgu','road'];LEVELS=[0,.25,.5,.75,1]
def ci(values):
    if not values:return {'n':0,'mean':None,'ci_low':None,'ci_high':None}
    a=np.asarray(values,float);m=float(a.mean());n=len(a)
    h=float(t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n)) if n>1 else None
    return {'n':n,'mean':m,'ci_low':m-h if h is not None else None,'ci_high':m+h if h is not None else None}

def reproduce(path):
    rows=list(csv.DictReader(Path(path).open(encoding='utf-8')))
    # This mirrors the declared aggregation order, not a pooled frame AUC.
    by_attack=defaultdict(list);by_seed=defaultdict(list)
    for r in rows:
        ds,k,p=r['dataset'],r['knob'],r['probe'];lv=float(r['level']);s=r['seed'];v=float(r['roc_auc'])
        assert math.isfinite(v) and 0<=v<=1
        by_attack[ds,k,p,lv,r['attack']].append(v)
        by_seed[ds,k,p,s,lv].append(v)
    baseline_knob=defaultdict(list)
    for (ds,k,p,lv,attack),values in by_attack.items():
        if lv==0:baseline_knob[ds,k,p].append(float(np.mean(values)))
    baseline=defaultdict(dict)
    for ds in DATASETS:
        for p in PROBES:
            vals=[float(np.mean(v)) for (d,k,b),v in baseline_knob.items() if d==ds and b==p]
            baseline[ds][p]=float(np.mean(vals)) if vals else None
    curves=defaultdict(dict)
    for (ds,k,p,s,lv),values in by_seed.items():curves[ds,k,p,s][lv]=float(np.mean(values))
    output=[];seed_output=[]
    for threshold in [.5,.55,.6]:
        for ds in DATASETS:
            valid=[p for p in PROBES if baseline[ds][p] is not None and baseline[ds][p]>=threshold]
            for k in ['1','2','3','4']:
                tg=[p for p in valid if p in TARGETS[k]];off=[p for p in valid if p not in TARGETS[k]]
                cell={'dataset':ds,'knob':k,'threshold':threshold,'eligible':valid,'targets':tg,'off_targets':off,
                      'n_targets':len(tg),'n_off_targets':len(off)}
                if not any(d==ds and knob==k for d,knob,p,s in curves):status='not_applicable'
                elif not tg:status='no_eligible_target'
                elif not off:status='no_eligible_off_target'
                else:status='computable'
                cell['status']=status
                et=[];eo=[];cs=[];drs=[];eds=[];norms=[];seed_rows=[]
                if status=='computable':
                    sets=[{s for d,knob,p,s in curves if (d,knob,p)==(ds,k,b)} for b in tg+off]
                    seeds=sorted(set.intersection(*sets),key=int)
                    for s in seeds:
                        e={};mx={}
                        for p in tg+off:
                            cv=curves[ds,k,p,s];assert sorted(cv)==LEVELS
                            e[p]=abs(cv[1]-cv[0]);mx[p]=max(abs(cv[lv]-cv[0]) for lv in LEVELS)
                        a=float(np.mean([e[p] for p in tg]));b=float(np.mean([e[p] for p in off]))
                        et.append(a);eo.append(b);cs.append(a-b)
                        denom=sum(mx.values());d=sum(mx[p] for p in tg)/denom if denom>=.005 else None
                        if d is not None:drs.append(d)
                        erden=sum(e.values());ed=sum(e[p] for p in tg)/erden if erden>=.005 else None
                        if ed is not None:eds.append(ed)
                        row={'dataset':ds,'knob':k,'threshold':threshold,'seed':s,'n_targets':len(tg),'n_off_targets':len(off),
                             'E_T':a,'E_O':b,'C':a-b,'max_grid_DR':d,'endpoint_DR':ed,
                             'targets':tg,'off_targets':off}
                        seed_rows.append(row);seed_output.append(row)
                cell.update(E_T=ci(et),E_O=ci(eo),C=ci(cs),max_grid_DR=ci(drs),endpoint_DR=ci(eds),per_seed=seed_rows)
                output.append(cell)
    return {'input_rows':len(rows),'thresholds':[.5,.55,.6],'baseline_auc':dict(baseline),'cells':output,'per_seed':seed_output,
            'definition':'Screen: seed means within attack, equal attack means, then available level-zero knobs. C: endpoint absolute responses, within-group means, paired seed differences. DR: mean seed ratios with max-over-grid responses, total>=.005. Intervals: pointwise Student t; no new confirmatory test.'}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',default='auc_inputs.csv');ap.add_argument('--out',default='recomputed.json')
    a=ap.parse_args();result=reproduce(a.inputs)
    Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Recomputed',len(result['cells']),'threshold/dataset/knob cells from',result['input_rows'],'archived per-attack AUC entries.')
