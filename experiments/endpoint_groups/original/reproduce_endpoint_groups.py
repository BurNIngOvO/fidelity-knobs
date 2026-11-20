"""Reproduce endpoint target/off-target comparisons from the adjacent macro-AUC CSV.
Pure Python standard library. Run from any location:
    python reproduce_endpoint_groups.py
Writes only endpoint_group_reproduced.json beside this script. No CAN records, models or workspace paths needed.
The input holds archived 4dp attack AUCs after within-seed attack averaging; aggregation does not restore raw precision.
"""
from pathlib import Path
import csv,json,math,statistics,hashlib
from collections import defaultdict
HERE=Path(__file__).resolve().parent
INPUT=HERE/'endpoint_auc_inputs.csv'
rows=list(csv.DictReader(INPUT.open(encoding='utf8',newline='')))
TARGETS={1:['timing','timing_ks','timing_gmm'],2:['sequence'],3:['timing','timing_ks','timing_gmm'],4:['payload'],5:[]}
# Two-sided Student-t 95% critical values. Computed with scipy.stats.t.ppf(.975,df)
# in the provenance analysis; only df=9 is used by the six eligible comparisons.
T975={4:2.7764451051977987,9:2.2621571628540993}
def yes(s):return s=='True'
def stats(vals):
 n=len(vals);m=statistics.mean(vals)
 if n<2:return {'mean':m,'n_seeds':n,'sample_sd':None,'ci95_low':None,'ci95_high':None}
 sd=statistics.stdev(vals);h=T975[n-1]*sd/math.sqrt(n)
 return {'mean':m,'n_seeds':n,'sample_sd':sd,'ci95_low':m-h,'ci95_high':m+h}
# Verify score changes, the provided screen, and reconstruct the balanced baseline screen.
base=defaultdict(lambda:defaultdict(list));groups=defaultdict(lambda:defaultdict(dict))
for r in rows:
 ds,k,sd,p=r['dataset'],int(r['knob']),int(r['seed']),r['probe']
 a0,a1=float(r['macro_auc0']),float(r['macro_auc1'])
 assert abs((a1-a0)-float(r['signed_endpoint_change']))<1e-14
 assert abs(abs(a1-a0)-float(r['absolute_endpoint_change']))<1e-14
 assert yes(r['predefined_target'])==(p in TARGETS[k])
 assert yes(r['target_defined'])==bool(TARGETS[k])
 base[(ds,p)][k].append(a0);groups[(ds,k)][sd][p]=r
screen={dp:statistics.mean(statistics.mean(v) for v in kd.values()) for dp,kd in base.items()}
for r in rows:
 x=screen[(r['dataset'],r['probe'])]
 assert abs(x-float(r['baseline_screen_auc0']))<1e-12
 assert (x>=.55)==yes(r['eligible'])
cells=[]
for ds in ['car_hacking','mirgu','road']:
 for k in range(1,6):
  sg=groups.get((ds,k));tg=[p for p in TARGETS[k] if screen.get((ds,p),0)>=.55]
  off=[p for d,p in screen if d==ds and p not in TARGETS[k] and screen[(d,p)]>=.55]
  c={'dataset':ds,'knob':k,'eligible_targets':tg,'eligible_off_targets':off}
  if not TARGETS[k]:c.update(status='not_evaluable',reason='No predefined target for K5')
  elif not sg:c.update(status='not_evaluable',reason='No applicable archived grid')
  elif not tg:c.update(status='not_evaluable',reason='No target passes fixed baseline screen')
  elif not off:c.update(status='not_evaluable',reason='No eligible off-target')
  else:
   seedrows=[]
   for seed,pr in sorted(sg.items()):
    assert all(p in pr for p in tg+off)
    et=statistics.mean(float(pr[p]['absolute_endpoint_change']) for p in tg)
    eo=statistics.mean(float(pr[p]['absolute_endpoint_change']) for p in off)
    # Do not filter C on total response: C=0 is defined even when a DR denominator is zero.
    seedrows.append({'seed':seed,'E_T':et,'E_O':eo,'C':et-eo,'endpoint_group_normalized_DR':et/(et+eo) if et+eo else None})
   c.update(status='computed',n_seeds=len(seedrows),per_seed=seedrows)
   for key in ['E_T','E_O','C','endpoint_group_normalized_DR']:
    vals=[r[key] for r in seedrows if r[key] is not None];c[key]=stats(vals) if vals else None
  cells.append(c)
assert sum(c['status']=='computed' for c in cells)==6
# If the supplied expected summary is present, check every mean and interval independently.
reference=HERE/'endpoint_group_comparison.csv';matched=None
if reference.exists():
 expected={(r['dataset'],int(r['knob'])):r for r in csv.DictReader(reference.open(encoding='utf8',newline=''))}
 for c in cells:
  if c['status']!='computed':continue
  r=expected[(c['dataset'],c['knob'])]
  for key in ['E_T','E_O','C','endpoint_group_normalized_DR']:
   for stat in ['mean','ci95_low','ci95_high']:
    assert abs(c[key][stat]-float(r[key+'_'+stat]))<1e-12,(c['dataset'],c['knob'],key,stat)
 matched=True
result={'input_file':INPUT.name,'input_sha256':hashlib.sha256(INPUT.read_bytes()).hexdigest(),'rows':len(rows),'threshold':.55,'interval':'pointwise seed t95%, paired C differences; no p-values or multiplicity-adjusted claims','precision':'4dp archived per-attack AUCs, retained macro arithmetic; no recovered raw AUC precision','screen':'Fixed observed baseline screen; balanced attack membership was verified when exporting these macro-AUC inputs.','expected_summary_matches':matched,'cells':cells}
(HERE/'endpoint_group_reproduced.json').write_text(json.dumps(result,indent=2),'utf8')
print(f'Reproduced {sum(c["status"]=="computed" for c in cells)} comparisons from {len(rows)} rows; expected summary matches: {matched}')
