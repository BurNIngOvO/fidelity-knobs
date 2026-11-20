"""Independent matched-follow-up arithmetic and declared-family statistics.

Inputs are exporter CSV + hash-bound NEW checkpoint snapshots and OWN-stage
historical references. No src, fitting, scoring or main-grid AUC0 is imported.
"""
from __future__ import annotations
import csv,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def outcsv(p,rows):
    if not rows:return
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
def paired(x,y,omission=False):
    x=np.asarray(x,float);y=np.asarray(y,float);d=x-y;n=len(d);m=float(d.mean());sd=float(d.std(ddof=1)) if n>1 else None
    r={'n_seeds':n,'mean_delta':m,'median_delta':float(np.median(d)),'sd_delta':sd,'equiv_delta':.005,'contrast_policy':'range_1e-12'}
    if n<2 or float(np.ptp(d))<1e-12:
        r.update(test_status='deterministic',sd_delta=0.,ci95_lo=None if omission else m,ci95_hi=None if omission else m,t_stat=None,p_t=None,w_stat=None,p_w=None,tost_p=None,within_delta_descriptive=abs(m)<.005);return r
    se=sd/math.sqrt(n);t,p=stats.ttest_rel(x,y);w,wp=stats.wilcoxon(d,zero_method='wilcox',alternative='two-sided')
    r.update(test_status='tested',t_stat=float(t),p_t=float(p),w_stat=float(w),p_w=float(wp),ci95_lo=m-float(stats.t.ppf(.975,n-1))*se,ci95_hi=m+float(stats.t.ppf(.975,n-1))*se,ci90_lo=m-float(stats.t.ppf(.95,n-1))*se,ci90_hi=m+float(stats.t.ppf(.95,n-1))*se,cohens_dz=m/sd,tost_p=float(max(1.-stats.t.cdf((m+.005)/se,n-1),stats.t.cdf((m-.005)/se,n-1))))
    return r
def adjust(cells,key,out,holm=False):
    valid=[x for x in cells if x.get(key) is not None and math.isfinite(x[key])]
    if not valid:return
    p=np.array([x[key] for x in valid]);order=np.argsort(p);rank=np.arange(1,len(p)+1)
    adjusted=np.minimum(1.,np.maximum.accumulate(p[order]*(len(p)-rank+1))) if holm else np.minimum(1.,np.minimum.accumulate((p[order]*len(p)/rank)[::-1])[::-1])
    for i,a in zip(order,adjusted):valid[int(i)][out]=float(a)

def recompute(base:Path,out:Path,source=None,compare_runner_statistics=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    source=Path(source) if source else base/'rerun_summaries/followup_per_attack_auc.csv'
    if not source.exists():return {'status':'NOT_INDEPENDENTLY_RECOMPUTED_NO_FOLLOWUP_EXPORT','new_training_or_scoring':False}
    raw=source.read_bytes();rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()));proofs=[];groups=defaultdict(list);cache={};errors=[]
    def checkpoint(path,expected):
        p=base/path
        if path not in cache:
            b=p.read_bytes()
            if hashlib.sha256(b).hexdigest()!=expected:raise RuntimeError('Follow-up snapshot SHA mismatch '+path)
            parsed={}
            for n,line in enumerate(b.decode('utf-8-sig').splitlines(),1):
                if not line.strip():continue
                try:parsed[n]=json.loads(line)
                except json.JSONDecodeError:
                    # Exporter records a concurrent incomplete tail; no CSV row
                    # can refer to this unparsed line.
                    if n==len(b.decode('utf-8-sig').splitlines()) and not b.endswith(b'\n'):continue
                    raise
            cache[path]=(expected,parsed)
        if cache[path][0]!=expected:raise RuntimeError('Multiple identity hashes for same immutable snapshot')
        return cache[path][1]
    for i,r in enumerate(rows,2):
        rr=checkpoint(r['source_file'],r['source_sha256'])[int(r['source_jsonl_line'])];v=rr['results'][r['probe']]['per_attack'][r['attack']];exported=float(r['roc_auc'])
        same=(v==exported and rr['training_sha256']==r['training_sha256'] and rr['results'][r['probe']]['score_sha256'][r['attack']]==r['score_sha256'])
        p={k:r[k] for k in ['run_id','campaign','dataset','condition','probe','seed','level','attack']};p.update(export_csv_line=i,new_auc=float(v),new_source_values_match_export=bool(same),archive_auc=None,signed_difference=None,absolute_difference=None,status='ARCHIVED_REFERENCE_UNAVAILABLE',score_hash_match=None,training_hash_match=None)
        if r['archived_source_file']:
            old=checkpoint(r['archived_source_file'],r['archived_source_sha256'])[int(r['archived_source_jsonl_line'])];oldres=old.get('results',{}).get(r['probe'],{});av=oldres.get('per_attack',{}).get(r['attack'])
            if av is not None:
                p.update(archive_auc=float(av),signed_difference=float(v)-float(av),absolute_difference=abs(float(v)-float(av)),status='EXACT_NUMERIC' if float(v)==float(av) else 'NUMERIC_DIFFERENCE',score_hash_match=oldres.get('score_sha256',{}).get(r['attack'])==r['score_sha256'],training_hash_match=old['training_sha256']==r['training_sha256'])
                if not p['training_hash_match']:p['status']='INPUT_IDENTITY_MISMATCH'
        if not same:p['status']='MISMATCH_EXPORTED_SOURCE_VALUES';errors.append(p)
        proofs.append(p)
        key=tuple(r[k] for k in ['run_id','campaign','dataset','condition','probe','seed','level']);groups[key].append(r)
    macros=[];index={};attacks={}
    omcfgpath=base/'protocols/followup_omission_config.json';cfgpath=base/'protocols/followup_control_config.json'
    om=readj(omcfgpath) if omcfgpath.exists() else None;cfg=readj(cfgpath) if cfgpath.exists() else None
    for key,rs in groups.items():
        run,stage,ds,condition,probe,seed,lv=key;names=[x['attack'] for x in rs]
        if len(set(names))!=len(names):raise RuntimeError('Duplicated follow-up attack membership')
        expected=set(om['expected_attacks'][ds]) if om else None;complete=set(names)==expected if expected else len(names)==(4 if ds=='car_hacking' else 5)
        macro=float(np.mean([float(x['roc_auc']) for x in rs]));recorded={float(x['recorded_macro_auc']) for x in rs}
        if len(recorded)!=1:raise RuntimeError('Inconsistent repeated checkpoint macro value')
        difference=macro-next(iter(recorded));m=dict(zip(['run_id','campaign','dataset','condition','probe','seed','level'],key));m.update(n_attack_files=len(rs),attack_files=';'.join(names),macro_auc=macro,recorded_macro_auc=next(iter(recorded)),difference_from_checkpoint_macro=difference,status='INCOMPLETE_ATTACK_MEMBERSHIP' if not complete else 'PASS_NEW_PER_ATTACK_MACRO_ARITHMETIC' if abs(difference)<=1e-14 else 'MISMATCH_MACRO_ARITHMETIC')
        if m['status']=='MISMATCH_MACRO_ARITHMETIC':errors.append(m)
        macros.append(m);index[(run,stage,ds,condition,probe,seed,float(lv),'macro')]=macro if m['status'].startswith('PASS') else None
        for r in rs:index[(run,stage,ds,condition,probe,seed,float(lv),r['attack'])]=float(r['roc_auc']) if complete else None
        attacks[ds]=names
    cells=[];seedrows=[];families=[]
    if cfg is None or om is None:
        families=[{'status':'NOT_INDEPENDENTLY_RECOMPUTED_MISSING_PROTOCOL_CONFIG','config':str(cfgpath),'omission_config':str(omcfgpath)}]
    else:
        for run in sorted({r['run_id'] for r in rows}):
            for stage in ['duration','interaction','precision','omission']:
                specs={d:{'probes':om['probes'],'n_seeds':len(om['seeds'])} for d in om['datasets']} if stage=='omission' else cfg['duration' if stage=='precision' else stage]['datasets']
                levels=om['levels'] if stage=='omission' else cfg['duration' if stage=='precision' else stage]['levels']
                for ds,spec in specs.items():
                    seeds=list(map(str,om['seeds'] if stage=='omission' else cfg['seeds'][:spec['n_seeds']]))
                    if not any(r['run_id']==run and r['campaign']==stage and r['dataset']==ds for r in rows):
                        families.append({'run_id':run,'campaign':stage,'dataset':ds,'status':'NOT_INDEPENDENTLY_RECOMPUTED_NO_NEW_STAGE_ROWS'});continue
                    units=['macro']+om['expected_attacks'][ds] if stage=='omission' else ['macro']
                    staged=[]
                    for probe in spec['probes']:
                        for lv in levels:
                            if stage=='duration':
                                definitions=[(str(k),name,[(1,'duration',f'K{k}_{left}',lv)],[(1,'duration','original',0) if right=='original' else (1,'duration',f'K{k}_{right}',lv)]) for k in spec['knobs'] for name,left,right in [('operator-original','operator','original'),('duration_only-original','duration_only','original'),('duration_normalized-original','duration_normalized','original'),('operator-duration_only','operator','duration_only'),('duration_normalized-operator','duration_normalized','operator')]]
                            elif stage=='precision':definitions=[(str(k),name,[(1,'precision',f'K{k}_relative_normalized',lv)],[(1,'duration',ref,rl)]) for k in spec['knobs'] for name,ref,rl in [('relative-original','original',0),('relative-operator',f'K{k}_operator',lv),('relative-epoch',f'K{k}_duration_normalized',lv)]]
                            elif stage=='interaction':
                                a,b=spec['pair'];common=[(1,'interaction',f'K{a}',lv),(1,'interaction',f'K{b}',lv)]
                                definitions=[(f'K{a}+K{b}','interaction_AB',common+[(-1,'interaction',f'K{a}_then_K{b}',lv),(-1,'interaction','original',0)],[]),(f'K{a}+K{b}','interaction_BA',common+[(-1,'interaction',f'K{b}_then_K{a}',lv),(-1,'interaction','original',0)],[]),(f'K{a}+K{b}','order_AB-minus-BA',[(1,'interaction',f'K{a}_then_K{b}',lv)],[(1,'interaction',f'K{b}_then_K{a}',lv)])]
                            else:definitions=[('',f'{a}_minus_{b}',[(1,'omission',a,lv)],[(1,'omission',b,0 if b=='baseline' else lv)]) for a,b in [('contiguous','random'),('random','baseline'),('contiguous','baseline')]]
                            for knob,name,left,right in definitions:
                                for unit in units:
                                    xv=[];yv=[];used=[]
                                    for seed in seeds:
                                        def get(terms):
                                            values=[index.get((run,st,ds,cond,probe,seed,float(level),unit)) for sign,st,cond,level in terms]
                                            return None if any(v is None for v in values) else sum(term[0]*v for term,v in zip(terms,values))
                                        x,y=get(left),get(right)
                                        if x is not None and y is not None:
                                            xv.append(x);yv.append(y);used.append(seed);seedrows.append({'run_id':run,'campaign':stage,'dataset':ds,'probe':probe,'knob_or_pair':knob,'level':lv,'contrast':name,'unit':unit,'seed':seed,'left':x,'right':y,'signed_difference':x-y,'reference_rule':'declared same-run own-stage conditions; precision uses its new duration parent'})
                                    staged.append({'run_id':run,'campaign':stage,'dataset':ds,'probe':probe,'knob_or_pair':knob,'level':lv,'contrast':name,'unit':unit,'n_seeds':len(used),'expected_seeds':len(seeds),'seed_ids':';'.join(used),'mean_delta':float(np.mean(np.array(xv)-np.array(yv))) if xv else None,'_x':xv,'_y':yv})
                    # Omission macro and ALL attack-specific cells are distinct
                    # original families, not one adjustment per attack.
                    for unitfamily in ['macro','per_attack'] if stage=='omission' else ['macro']:
                        subset=[x for x in staged if (x['unit']=='macro')==(unitfamily=='macro')];complete=bool(subset) and all(x['n_seeds']==len(seeds) for x in subset)
                        for c in subset:
                            if complete:c.update(paired(c['_x'],c['_y'],stage=='omission'),inference_status='COMPLETE_DECLARED_FAMILY_INDEPENDENT_NUMERIC_RECOMPUTATION')
                            else:c.update(test_status='NOT_INDEPENDENTLY_RECOMPUTED_INCOMPLETE_FAMILY',inference_status='INCOMPLETE_NO_P_Q_TOST_CONFIRMATION',p_t=None,p_w=None,tost_p=None)
                        if complete:
                            adjust(subset,'p_t','p_t_bh');adjust(subset,'tost_p','tost_p_holm',True)
                            if stage=='omission':adjust(subset,'p_w','p_w_bh')
                        families.append({'run_id':run,'campaign':stage,'dataset':ds,'unit_family':unitfamily,'planned_cells':len(subset),'cells_with_complete_seeds':sum(x['n_seeds']==len(seeds) for x in subset),'tested_nonconstant':sum(x.get('test_status')=='tested' for x in subset),'status':'COMPLETE_DECLARED_FAMILY_INDEPENDENT_NUMERIC_RECOMPUTATION' if complete else 'INCOMPLETE_NOT_INDEPENDENTLY_RECOMPUTED','family_rule':'All declared probes/levels/contrasts within stage+dataset; omission macro vs complete per-attack family separate; t BH, TOST Holm; Wilcoxon BH only for omission','confirmatory_new_dataset_or_generalisation_claim':False})
                    for c in staged:c.pop('_x',None);c.pop('_y',None)
                    cells.extend(staged)
    outcsv(out/'followup_independent_per_attack_comparisons.csv',proofs);outcsv(out/'followup_independent_macro_auc.csv',macros);outcsv(out/'followup_paired_seed_values.csv',seedrows);outcsv(out/'followup_independent_contrasts.csv',cells)
    result={'status':'MISMATCH' if errors else 'PARTIAL_FOLLOWUP_RECOMPUTATION_RECORDED','input_sha256':hashlib.sha256(raw).hexdigest(),'input_rows':len(rows),'new_macro_rows':len(macros),'per_attack_status_counts':dict(Counter(p['status'] for p in proofs)),'macro_status_counts':dict(Counter(p['status'] for p in macros)),'max_macro_vs_checkpoint_difference':max((abs(m['difference_from_checkpoint_macro']) for m in macros),default=None),'families':families,'inference_status_counts':dict(Counter(x['status'] for x in families)),'raw_full_score_auc_recomputed':False,'runner_statistical_output_compared':False,'runner_statistics_comparison_status':'NOT_INDEPENDENTLY_COMPARED_TO_RUNNER_STATISTIC_TABLES','scope':'Independent new checkpoint→per-attack→macro and declared paired algebra/statistics. Incomplete families have no p/q/TOST confirmation. Same-run duration parent only for precision; no main-grid or archived AUC0 substitution.'}
    if compare_runner_statistics:
        from compare_new_followup_statistics import compare,apply_comparison
        result=apply_comparison(result,compare(base,out,result))
    (out/'followup_independent_recomputation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');return result
