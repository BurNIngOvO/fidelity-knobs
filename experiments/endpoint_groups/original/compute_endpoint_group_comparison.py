from pathlib import Path
import json,csv,hashlib,sys,contextlib,io
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).resolve().parent
PROBES=['timing','sequence','payload','hybrid','hybrid_timing','hybrid_frequency','hybrid_payload','payload_pct','timing_ks','timing_gmm']
TARGETS={'1':['timing','timing_ks','timing_gmm'],'2':['sequence'],'3':['timing','timing_ks','timing_gmm'],'4':['payload'],'5':[]}
SOURCES={ds:ROOT/f'outputs/{ds}/step3_v4/step3_results.json' for ds in ['car_hacking','mirgu','road']}
OLD_PATH=ROOT/'outputs/reviewer/13_followup_2026-09-07/01_reanalysis/dr_comparison.json'
old=json.loads(OLD_PATH.read_text('utf8'))
raw={ds:json.loads(p.read_text('utf8')) for ds,p in SOURCES.items()}
hashes_before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*SOURCES.values(),OLD_PATH]}
# Independent traversal of the archived attack-level AUCs: do not use the DR curve extractor.
macros={};attack_members={};baseline_screen={}
for ds,data in raw.items():
 macros[ds]={}; attack_members[ds]={}
 for knob,kd in data['results'].items():
  macros[ds][knob]={};attack_members[ds][knob]={}
  for lstr,ld in kd['levels'].items():
   lv=float(lstr);macros[ds][knob][lv]={};attack_members[ds][knob][lv]={}
   for seed,ad in ld['seeds'].items():
    by_probe={};members={}
    for probe in PROBES:
     vals=[(a,float(v[probe]['roc_auc'])) for a,v in ad.items() if not a.startswith('_') and isinstance(v,dict) and probe in v and v[probe].get('roc_auc') is not None]
     assert vals and all(np.isfinite(v) for _,v in vals),(ds,knob,lv,seed,probe)
     by_probe[probe]=float(np.mean([v for _,v in vals]));members[probe]=sorted(a for a,_ in vals)
    macros[ds][knob][lv][seed]=by_probe;attack_members[ds][knob][lv][seed]=members
 for probe in PROBES:
  knob_baselines=[]
  for knob,kd in data['results'].items():
   if '0.0' not in kd['levels']:continue
   ad={}
   for seed,sd in kd['levels']['0.0']['seeds'].items():
    for atk,v in sd.items():
     if not atk.startswith('_') and isinstance(v,dict) and probe in v:
      ad.setdefault(atk,[]).append(float(v[probe]['roc_auc']))
   knob_baselines.append(float(np.mean([np.mean(vals) for vals in ad.values()])))
  auc0=float(np.mean(knob_baselines));baseline_screen[f'{ds}|{probe}']={'auc0':auc0,'eligible':auc0>=0.55}
  assert (auc0<0.55)==old['near_random_map'][f'{ds}|{probe}']

def summary(vals):
 a=np.asarray(vals,dtype=float);n=len(a);m=float(a.mean());sd=float(a.std(ddof=1));se=sd/np.sqrt(n);h=float(t.ppf(.975,n-1)*se)
 return {'mean':m,'sample_sd':sd,'se':float(se),'ci95_low':m-h,'ci95_high':m+h,'n_seeds':n,'df':n-1}

cells=[];all_seed_rows=[];long_rows=[];checks=[]
for ds in SOURCES:
 for knob in ['1','2','3','4','5']:
  target=[p for p in TARGETS[knob] if baseline_screen[f'{ds}|{p}']['eligible']]
  off=[p for p in PROBES if p not in TARGETS[knob] and baseline_screen[f'{ds}|{p}']['eligible']]
  cell={'dataset':ds,'knob':int(knob),'canonical_targets':TARGETS[knob],'eligible_targets':target,'eligible_off_targets':off,'n_targets':len(target),'n_off_targets':len(off)}
  if not TARGETS[knob]:cell.update(status='not_evaluable',reason='No predefined target set for K5');cells.append(cell);continue
  if knob not in macros[ds]:cell.update(status='not_evaluable',reason='K3 is inapplicable to the evaluated Car-Hacking training trace; no archived K3 grid');cells.append(cell);continue
  if not target:cell.update(status='not_evaluable',reason='No canonical target passes the fixed dataset baseline screen at AUC0 >= 0.55');cells.append(cell);continue
  if not off:cell.update(status='not_evaluable',reason='No eligible off-target probe');cells.append(cell);continue
  grid=macros[ds][knob];seed_ids=sorted(set(grid[0.0])&set(grid[1.0]),key=int);rows=[];low_total_diagnostics=[]
  for seed in seed_ids:
   magnitudes={};signed={};grid_mags={}
   for probe in target+off:
    # Require the same attack membership at both endpoints within each seed.
    assert attack_members[ds][knob][0.0][seed][probe]==attack_members[ds][knob][1.0][seed][probe]
    a0=grid[0.0][seed][probe];a1=grid[1.0][seed][probe]
    signed[probe]=a1-a0;magnitudes[probe]=abs(a1-a0)
    assert all(seed in grid[lv] for lv in [0,.25,.5,.75,1])
    grid_mags[probe]=max(abs(grid[lv][seed][probe]-a0) for lv in [0,.25,.5,.75,1])
   total=float(sum(magnitudes.values()));total_grid=float(sum(grid_mags.values()))
   if total<.005 or total_grid<.005:
    low_total_diagnostics.append({'seed':int(seed),'endpoint_total':total,'max_grid_total':total_grid})
    # C remains defined even at zero total response: do not apply the DR denominator gate here.
   et=float(np.mean([magnitudes[p] for p in target]));eo=float(np.mean([magnitudes[p] for p in off]));c=et-eo;ratio=et/(et+eo) if et+eo>0 else None
   row={'dataset':ds,'knob':int(knob),'seed':int(seed),'E_T':et,'E_O':eo,'C_target_minus_off':c,'endpoint_group_normalized_DR':ratio,'endpoint_original_DR':sum(magnitudes[p] for p in target)/total if total>0 else None,'endpoint_total_absolute_response':total,'max_grid_total_absolute_response':total_grid,'target_probe_magnitudes':{p:magnitudes[p] for p in target},'off_target_probe_magnitudes':{p:magnitudes[p] for p in off},'signed_endpoint_changes':signed}
   rows.append(row);all_seed_rows.append(row)
   for p in target+off:
    long_rows.append({'dataset':ds,'knob':int(knob),'seed':int(seed),'probe':p,'group':'target' if p in target else 'off_target','macro_auc0':grid[0.0][seed][p],'macro_auc1':grid[1.0][seed][p],'signed_change':signed[p],'absolute_change':magnitudes[p],'attack_files':';'.join(attack_members[ds][knob][0.0][seed][p])})
  assert len(rows)==10,(ds,knob,len(rows))
  cell.update(status='computed',retained_seed_ids=[r['seed'] for r in rows],n_seeds=len(rows),excluded_seed_details=[],below_DR_total_gate_diagnostics=low_total_diagnostics,E_T=summary([r['E_T'] for r in rows]),E_O=summary([r['E_O'] for r in rows]),C=summary([r['C_target_minus_off'] for r in rows]),endpoint_group_normalized_DR=summary([r['endpoint_group_normalized_DR'] for r in rows]),per_seed=rows)
  oldcell=old['endpoint']['per_seed_dr'][knob][ds]
  for newkey,oldkey in [('mean','dr_norm_mean'),('ci95_low','dr_norm_ci_lo'),('ci95_high','dr_norm_ci_hi')]:
   actual=cell['endpoint_group_normalized_DR'][newkey];expected=oldcell[oldkey];assert round(actual,4)==expected,(ds,knob,newkey,actual,expected)
   checks.append({'dataset':ds,'knob':int(knob),'field':oldkey,'independent_unrounded':actual,'archived_4dp':expected,'match_at_archived_precision':True})
  assert sorted(round(r['endpoint_group_normalized_DR'],4) for r in rows)==sorted(oldcell['per_seed_dr_normalized'])
  assert sorted(round(r['endpoint_original_DR'],4) for r in rows)==sorted(oldcell['per_seed_dr'])
  cells.append(cell)
# Cross-check the independently reconstructed masks, seed membership and ratios with the CURRENT estimator.
sys.path.insert(0,str(ROOT/'src'))
from step3 import compute_v4_dr as dr
with contextlib.redirect_stdout(io.StringIO()):
 curves=dr.extract_curves(raw,baselines=PROBES,metric='roc_auc');ps=dr.extract_per_seed_curves(raw,baselines=PROBES)
 mask=dr.compute_near_random_map(curves,.55);ref=dr.compute_diagonal_ratio_with_ci_v4(ps,mask,delta_rule='endpoint')
for c in cells:
 if c['status']!='computed':continue
 r=ref[str(c['knob'])][c['dataset']]
 assert sorted(map(int,r['retained_seeds']))==c['retained_seed_ids']
 assert r['dr_norm_mean']==round(c['endpoint_group_normalized_DR']['mean'],4)
 assert all(mask[(c['dataset'],p)]==not_eligible for p,not_eligible in [(p,not baseline_screen[f"{c['dataset']}|{p}"]['eligible']) for p in PROBES])
checks.append({'check':'current_estimator_mask_seed_and_ratio_crosscheck','passed':True})
assert len([c for c in cells if c['status']=='computed'])==6
hashes_after={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*SOURCES.values(),OLD_PATH]}
assert hashes_before==hashes_after
meta={'date':'2026-10-12','analysis_type':'New descriptive arithmetic summary of existing archived AUCs; no model retraining, rescoring or source edits.','formulas':{'A_jks':'Equally weighted mean of recorded attack-file AUCs, within a dataset, knob, seed, level and probe.','e_jks':'abs(A_jks(1) - A_jks(0)); absolute value AFTER attack-file averaging and BEFORE seed averaging.','E_T_ks':'mean_j_in_eligible_target e_jks','E_O_ks':'mean_j_in_eligible_off_target e_jks','C_ks':'E_T_ks - E_O_ks','group_normalized_endpoint_ratio':'E_T_ks/(E_T_ks+E_O_ks), calculated per seed and then averaged.'},'mask':'AUC0 >= 0.55 using the same fixed dataset/probe mask as the current DR and PKG5 reanalysis; baseline means seed-within-attack, then attack, then available level-zero knobs.','retention':'C uses every complete paired seed under the fixed eligibility mask and target map, without a total-response gate: it remains defined when all responses are zero. For these six archived cells all ten seeds also pass both endpoint and max-grid DR total-response gates (.005), so C and existing DR happen to use identical seed sets. Small individual probe responses are never discarded.','intervals':'Pointwise Student t 95% seed intervals: mean +/- t(.975,n-1)*sample_sd/sqrt(n); C intervals use paired within-seed E_T-E_O, not independent-group standard errors.','interpretation':'Descriptive conditional summaries of seed variation on fixed recordings, probe panel, target map and screen. No multiplicity-adjusted hypothesis test, no general population/vehicle inference and no causal isolation of a physical data property.','precision':'Inputs are archived per-attack AUCs rounded to 4 decimals; full arithmetic precision is retained downstream but does not restore lost input precision.','no_significance_labels_or_pvalues':True,'abs_response_includes_improvements':True,'unavailable':'K5 has no target; ROAD has no eligible predefined target; K2 CAN-MIRGU has no eligible sequence target; K3 Car-Hacking inapplicable. Unavailable comparisons are not null/zero responses or disconfirmations.','existing_DR_retained':'The maximum-over-grid DR and its group-normalized version remain separate descriptive summaries; this endpoint comparison does not replace them.','source_sha256':hashes_before,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
result={'metadata':meta,'baseline_screen':baseline_screen,'cells':cells,'validation':{'computed_cells':6,'not_evaluable_cells':9,'per_seed_rows':len(all_seed_rows),'probe_seed_rows':len(long_rows),'source_hashes_unchanged':True,'checks':checks},'summary_zh':'六个可计算条件的target组endpoint平均绝对响应均大于off-target组平均；各C的pointwise seed区间均为正。这是固定设置下的描述性支持，不代表每个target超过每个off-target，也不是跨模型/车辆总体的独立确认。'}
(OUT/'endpoint_group_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
fields=['dataset','knob','n_targets','n_off_targets','n_seeds','E_T_mean','E_T_ci95_low','E_T_ci95_high','E_O_mean','E_O_ci95_low','E_O_ci95_high','C_mean','C_ci95_low','C_ci95_high','endpoint_group_normalized_DR_mean','endpoint_group_normalized_DR_ci95_low','endpoint_group_normalized_DR_ci95_high','eligible_targets','eligible_off_targets','retained_seed_ids']
with (OUT/'endpoint_group_comparison.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for c in cells:
  if c['status']!='computed':continue
  row={k:c[k] for k in ['dataset','knob','n_targets','n_off_targets','n_seeds']}
  for key in ['E_T','E_O','C','endpoint_group_normalized_DR']:
   for stat in ['mean','ci95_low','ci95_high']:row[key+'_'+stat]=c[key][stat]
  for key in ['eligible_targets','eligible_off_targets','retained_seed_ids']:row[key]=';'.join(map(str,c[key]))
  w.writerow(row)
with (OUT/'endpoint_group_per_seed.csv').open('w',newline='',encoding='utf8') as f:
 fields2=[k for k in all_seed_rows[0] if not isinstance(all_seed_rows[0][k],dict)];w=csv.DictWriter(f,fieldnames=fields2,extrasaction='ignore');w.writeheader();w.writerows(all_seed_rows)
with (OUT/'endpoint_probe_seed_inputs.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=list(long_rows[0]));w.writeheader();w.writerows(long_rows)
labels={'car_hacking':'Car-Hacking','mirgu':'CAN-MIRGU','road':'ROAD'}
tex=[r'% Proposed insert only: generated from archived AUCs; no formal manuscript changed.',r'\begin{table}[t]',r'\centering',r'\caption{Endpoint target--off-target comparison on the fixed eligible probe panel. Entries are mean absolute AUC responses; brackets give pointwise paired-seed 95\% intervals for $C=E_T-E_O$. Each row uses ten seeds, one target, and seven off-target probes on Car-Hacking or six on CAN-MIRGU. These are descriptive conditional summaries, not multiplicity-adjusted hypothesis tests.}',r'\label{tab:endpoint-groups}',r'\footnotesize',r'\begin{tabular}{llrrl}',r'\toprule Dataset & Knob & $\overline E_T$ & $\overline E_O$ & $\overline C$ [95\% CI] \\',r'\midrule']
for c in cells:
 if c['status']=='computed':
  v=c['C'];tex.append(f"{labels[c['dataset']]} & K{c['knob']} & {c['E_T']['mean']:.4f} & {c['E_O']['mean']:.4f} & {v['mean']:.4f} [{v['ci95_low']:.4f}, {v['ci95_high']:.4f}] "+r'\\')
tex.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
(OUT/'endpoint_group_table_proposed.tex').write_text('\n'.join(tex)+'\n','utf8')
# Portable macro-AUC inputs for ALL archived probe/knob/seed endpoint pairs, including excluded probes and K5.
portable=[]
for ds in SOURCES:
 for knob,grid in macros[ds].items():
  for seed in sorted(set(grid[0.0])&set(grid[1.0]),key=int):
   for probe in PROBES:
    a0=grid[0.0][seed][probe];a1=grid[1.0][seed][probe]
    members=attack_members[ds][knob][0.0][seed][probe]
    assert members==attack_members[ds][knob][1.0][seed][probe]
    # Balanced attack membership makes averaging seed-macro baselines equivalent to the fixed mask's attack-then-seed means.
    assert all(attack_members[ds][knob][0.0][other_seed][probe]==members for other_seed in grid[0.0])
    portable.append({'dataset':ds,'knob':int(knob),'seed':int(seed),'probe':probe,'macro_auc0':a0,'macro_auc1':a1,'signed_endpoint_change':a1-a0,'absolute_endpoint_change':abs(a1-a0),'max_grid_absolute_change':max(abs(grid[lv][seed][probe]-a0) for lv in [0,.25,.5,.75,1]),'baseline_screen_auc0':baseline_screen[f'{ds}|{probe}']['auc0'],'eligible':baseline_screen[f'{ds}|{probe}']['eligible'],'predefined_target':probe in TARGETS[knob],'target_defined':bool(TARGETS[knob]),'n_attack_files':len(members),'attack_files':';'.join(members)})
with (OUT/'endpoint_auc_inputs.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=list(portable[0]));w.writeheader();w.writerows(portable)
result['validation']['portable_all_probe_endpoint_rows']=len(portable)
result['metadata']['portable_input_file']='endpoint_auc_inputs.csv'
result['metadata']['portable_reproduction_script']='reproduce_endpoint_groups.py'
result['metadata']['portable_input_sha256']=hashlib.sha256((OUT/'endpoint_auc_inputs.csv').read_bytes()).hexdigest()
(OUT/'endpoint_group_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
for c in cells:
 if c['status']=='computed': print(c['dataset'],'K'+str(c['knob']),f"ET={c['E_T']['mean']:.6f}",f"EO={c['E_O']['mean']:.6f}",f"C={c['C']['mean']:.6f}",f"CI=[{c['C']['ci95_low']:.6f},{c['C']['ci95_high']:.6f}]")
print('checks passed: six cells,60 seeds,450 probe-seed records,source unchanged,current mask/seed/ratio match,old ratio means/CIs/per-seed lists match')
