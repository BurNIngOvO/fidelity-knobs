"""Independent original deep-grid statistics, portable without src or models.

Only deep_normal_only/deep_grid rows enter fresh families. Archived records
are used in a separate arithmetic regression, never to fill missing new data.
Original families: 16 macro t/W/TOST-BH-sensitivity cells per model and 64
attack-specific t-BH cells per model. Deep TOST was nominal, not Holm adjusted.
"""
from __future__ import annotations
import argparse,collections,csv,hashlib,io,json,math,re
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from scipy import stats
from live_io import read_bytes,read_text

BASE=Path(__file__).resolve().parents[1]
MODELS=['lstm','transformer','transformer_nf'];KNOBS=[1,2,4,5]
LEVELS=[.25,.5,.75,1.];SEEDS=[42,123,456,789,1024,2048,3333,4096,5555,7777]
# Preserve the original record insertion order for floating point macro means.
ATTACKS=['DoS','Fuzzy','gear','RPM'];MARGIN=.005
PATTERN=re.compile(r'^deep_grid_(lstm|transformer_nf|transformer)_K([1245])_L(0(?:\.0)?|0\.25|0\.5|0\.75|1(?:\.0)?)$')
METRICS=['n_seeds','auc0_mean','auc_level_mean','mean_delta','sd_delta','median_delta','t_stat','p_t','ci95_lo','ci95_hi','ci90_lo','ci90_hi','cohens_dz','tost_p','p_w','w_stat']

def readcsv(p):return list(csv.DictReader(io.StringIO(read_text(p))))
def sha(p):return hashlib.sha256(read_bytes(p)).hexdigest()
def writej(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def writecsv(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def bh(values):
    # Deliberately independent of the production adjustment implementation.
    order=np.argsort(np.asarray(values,dtype=float),kind='stable');n=len(order)
    adjusted=np.minimum(1.,np.minimum.accumulate((np.asarray(values)[order]*n/np.arange(1,n+1))[::-1])[::-1])
    result=np.empty(n);result[order]=adjusted;return list(map(float,result))

def paired(x1,x0,complete):
    a=np.asarray(x1,dtype=float);b=np.asarray(x0,dtype=float);d=a-b;n=len(d)
    out={k:None for k in METRICS};out.update(n_seeds=n,expected_seeds=len(SEEDS),contrast_policy='sd_zero',
        auc0_mean=float(np.mean(b)) if n else None,auc_level_mean=float(np.mean(a)) if n else None,
        mean_delta=float(np.mean(d)) if n else None,sd_delta=float(np.std(d,ddof=1)) if n>1 else None,
        median_delta=float(np.median(d)) if n else None,test_status='INCOMPLETE_FAMILY',
        inference_scope='original paired seeds on fixed recordings; pointwise t intervals')
    if not complete:return out
    if n!=len(SEEDS):raise ValueError('Complete deep family has wrong seed membership')
    if not out['sd_delta']>0:
        out.update(test_status='deterministic',ci95_lo=out['mean_delta'],ci95_hi=out['mean_delta'])
        return out
    mean=out['mean_delta'];sd=out['sd_delta'];se=sd/math.sqrt(n);t=mean/se;df=n-1
    t95=float(stats.t.ppf(.975,df));t90=float(stats.t.ppf(.95,df))
    out.update(test_status='tested',t_stat=t,p_t=float(2*stats.t.sf(abs(t),df)),
        ci95_lo=mean-t95*se,ci95_hi=mean+t95*se,ci90_lo=mean-t90*se,ci90_hi=mean+t90*se,
        cohens_dz=mean/sd,tost_p=float(max(1.-stats.t.cdf((mean+MARGIN)/se,df),stats.t.cdf((mean-MARGIN)/se,df))))
    if np.count_nonzero(d)==0:out.update(w_stat=0.,p_w=1.)
    else:
        w,p=stats.wilcoxon(d,zero_method='wilcox',alternative='two-sided')
        out.update(w_stat=float(w),p_w=float(p))
    return out

def calculate(index,label):
    macro=[];attack=[];families=[]
    for model in MODELS:
        expected={(model,k,l,s,a) for k in KNOBS for l in [0.]+LEVELS for s in SEEDS for a in ATTACKS}
        missing=expected-set(index);complete=not missing
        family_status='COMPLETE_ORIGINAL_DEEP_FAMILY' if complete else 'INCOMPLETE_ORIGINAL_DEEP_FAMILY'
        families.append({'model':model,'dataset':'car_hacking','scope':label,'status':family_status,
            'expected_attack_auc_rows':len(expected),'observed_attack_auc_rows':len(expected)-len(missing),
            'missing_attack_auc_rows':len(missing),'missing_examples':[list(x) for x in sorted(missing)[:12]],
            'macro_family_size_planned':16,'per_attack_family_size_planned':64,
            'macro_tested_finite_family_size':None,'per_attack_tested_finite_family_size':None,
            'tost_policy':'nominal .005 margin; BH across same 16 macro TOST values is sensitivity only; no invented Holm family'})
        mm=[];aa=[]
        for k in KNOBS:
            for level in LEVELS:
                paired_seeds=[s for s in SEEDS if all((model,k,l,s,a) in index for l in [0.,level] for a in ATTACKS)]
                x0=[float(np.mean([index[(model,k,0.,s,a)] for a in ATTACKS])) for s in paired_seeds]
                x1=[float(np.mean([index[(model,k,level,s,a)] for a in ATTACKS])) for s in paired_seeds]
                row={'model':model,'dataset':'car_hacking','knob':k,'level':level,'scope':label,'family_status':family_status,
                    'paired_seed_membership':','.join(map(str,paired_seeds)),**paired(x1,x0,complete),
                    'p_t_bh_all16':None,'p_w_bh_all16':None,'tost_bh_all16_new_sensitivity':None}
                mm.append(row)
                for a in ATTACKS:
                    ss=[s for s in SEEDS if all((model,k,l,s,a) in index for l in [0.,level])]
                    aa.append({'model':model,'dataset':'car_hacking','knob':k,'level':level,'attack':a,
                        'scope':label,'family_status':family_status,'paired_seed_membership':','.join(map(str,ss)),
                        **paired([index[(model,k,level,s,a)] for s in ss],[index[(model,k,0.,s,a)] for s in ss],complete),
                        'p_t_bh_all64':None})
        if complete:
            for key,dest in [('p_t','p_t_bh_all16'),('p_w','p_w_bh_all16'),('tost_p','tost_bh_all16_new_sensitivity')]:
                valid=[r for r in mm if r[key] is not None and math.isfinite(r[key])]
                for r,value in zip(valid,bh([r[key] for r in valid])):r[dest]=value
            valid=[r for r in aa if r['p_t'] is not None and math.isfinite(r['p_t'])]
            for r,value in zip(valid,bh([r['p_t'] for r in valid])):r['p_t_bh_all64']=value
            families[-1]['macro_tested_finite_family_size']=sum(r['p_t'] is not None for r in mm)
            families[-1]['per_attack_tested_finite_family_size']=len(valid)
        macro+=mm;attack+=aa
    return macro,attack,families

def load_archive(base):
    index={};sources=[]
    for model in MODELS:
        p=base/f'audit/additional_archived_evidence/deep_probe_{model}_results.json'
        if not p.exists():raise FileNotFoundError('Required frozen original deep source missing: '+str(p))
        data=json.loads(read_text(p));meta=data['metadata']
        if meta['dataset']!='car_hacking' or meta['model']!=model or sorted(meta['seeds'])!=SEEDS or sorted(meta['knobs'])!=KNOBS or meta.get('mode')!='grid':raise ValueError('Frozen deep protocol identity differs: '+str(p))
        sources.append({'path':p.relative_to(base).as_posix(),'sha256':sha(p),'records':len(data['records']),'auc_precision':'stored four decimals'})
        for rec in data['records']:
            if set(rec['attack_results'])!=set(ATTACKS):raise ValueError('Archived deep attack membership drift')
            for a,v in rec['attack_results'].items():
                key=(model,int(rec['knob']),float(rec['level']),int(rec['seed']),a)
                if key in index and index[key]!=float(v['roc_auc']):raise ValueError('Conflicting archived deep record')
                index[key]=float(v['roc_auc'])
    return index,sources

def compare(computed,reference,kind,tolerance=1e-10):
    key=lambda r:(r['model'],int(r['knob']),float(r['level']))+((r['attack'],) if kind=='attack' else ())
    lookup={key(r):r for r in computed};rows=[]
    for number,old in enumerate(reference,2):
        r=lookup.get(key(old))
        for field,value in old.items():
            if field in ['model','dataset','knob','level','attack'] or value in ['',None]:continue
            expected=float(value);got=r.get(field) if r else None
            status='NOT_RECOMPUTED' if got is None else 'PASS' if math.isclose(float(got),expected,rel_tol=tolerance,abs_tol=tolerance) else 'NUMERIC_DIFFERENCE'
            rows.append({'kind':kind,'model':old['model'],'knob':old['knob'],'level':old['level'],'attack':old.get('attack',''),
                'reference_csv_line':number,'field':field,'archived_value':expected,'recomputed_value':got,
                'absolute_difference':abs(float(got)-expected) if got is not None else None,'status':status})
    return rows

def recompute(base=BASE,out=None,input_path=None,reuse_archive_regression=False):
    base=Path(base).resolve();out=Path(out or base/'audit');out.mkdir(parents=True,exist_ok=True)
    inp=Path(input_path or base/'rerun_summaries/per_attack_auc.csv');inputsha=sha(inp);source=readcsv(inp);index={};identities={};pointers=[];duplicates=[];excluded=0
    for number,row in enumerate(source,2):
        if row.get('campaign')!='deep_normal_only':continue
        match=PATTERN.fullmatch(row.get('tag',''))
        if not match:excluded+=1;continue
        model,k,level=match.group(1),int(match.group(2)),float(match.group(3));seed=int(row['seed']);a=row['attack']
        if row['dataset']!='car_hacking' or row['probe']!=model or int(row['knob'])!=k or float(row['level'])!=level or seed not in SEEDS or a not in ATTACKS:raise ValueError('Fresh deep tag/row protocol identity mismatch at line '+str(number))
        key=(model,k,level,seed,a);value=float(row['roc_auc'])
        identity=tuple(row.get(k) for k in ['file_sha256','score_sha256','label_sha256'])
        if not math.isfinite(value):raise ValueError('Nonfinite fresh deep AUC')
        if key in index:
            if index[key]!=value or identities[key]!=identity:raise ValueError('Conflicting fresh deep logical key or score identity '+str(key))
            duplicates.append({'csv_line':number,'logical_key':list(key),'policy':'same exact raw AUC, counted once'})
            continue
        index[key]=value;identities[key]=identity;pointers.append({'csv_line':number,'model':model,'knob':k,'level':level,'seed':seed,'attack':a,'roc_auc':value,'file':row.get('file'),'file_sha256':row.get('file_sha256'),'score_sha256':row.get('score_sha256')})
    macro,attack,families=calculate(index,'FRESH_UNROUNDED_DEEP_GRID_ONLY')
    refs=[base/'archived_reference/supplementary/deep_macro_comparisons.csv',base/'archived_reference/supplementary/deep_per_attack_comparisons.csv']
    sourcepaths=[base/f'audit/additional_archived_evidence/deep_probe_{m}_results.json' for m in MODELS]+refs
    fingerprint={'script_sha256':sha(Path(__file__)),'fixture_sha256':{p.relative_to(base).as_posix():sha(p) for p in sourcepaths}}
    prior={};previous=out/'fresh_deep_stats.json';regcsv=out/'deep_archived_statistical_regression.csv'
    if reuse_archive_regression and previous.exists():prior=json.loads(read_text(previous)).get('archived_regression',{})
    cached=bool(prior.get('status')=='PASS' and prior.get('identity_fingerprint')==fingerprint and regcsv.exists() and prior.get('comparison_csv_sha256')==sha(regcsv))
    if cached:
        archive_result=dict(prior);archive_result['reused_identical_script_and_sources']=True;archivepass=True
    else:
        archive,sources=load_archive(base);am,aa,af=calculate(archive,'ARCHIVED_ARITHMETIC_REGRESSION_NOT_NEW_TRAINING')
        regression=compare(am,readcsv(refs[0]),'macro')+compare(aa,readcsv(refs[1]),'attack')
        archivepass=all(r['status']=='PASS' for r in regression) and all(f['status']=='COMPLETE_ORIGINAL_DEEP_FAMILY' for f in af)
        for p in refs:sources.append({'path':p.relative_to(base).as_posix(),'sha256':sha(p)})
        writecsv(regcsv,regression)
        archive_result={'status':'PASS' if archivepass else 'FAIL','scope':'ARCHIVED_RECOMPUTATION, not new fits or fresh completion',
            'macro_rows':len(am),'per_attack_rows':len(aa),'numeric_comparisons':len(regression),'status_counts':dict(collections.Counter(r['status'] for r in regression)),
            'max_absolute_difference':max((r['absolute_difference'] or 0 for r in regression),default=None),'absolute_and_relative_tolerance':1e-10,'sources':sources,
            'identity_fingerprint':fingerprint,'comparison_csv_sha256':sha(regcsv),'reused_identical_script_and_sources':False}
    freshcomparison=compare(macro,readcsv(refs[0]),'macro')+compare(attack,readcsv(refs[1]),'attack')
    changed=sha(inp)!=inputsha;complete=all(f['status']=='COMPLETE_ORIGINAL_DEEP_FAMILY' for f in families)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'ARCHIVE_REGRESSION_FAILED' if not archivepass else 'INPUT_CHANGED_RERUN_REQUIRED' if changed else 'COMPLETE_FRESH_DEEP_STATISTICS_RECOMPUTED' if complete else 'INCOMPLETE_FRESH_DEEP_FAMILIES',
        'input_file':inp.relative_to(base).as_posix() if inp.is_relative_to(base) else str(inp),'input_sha256':inputsha,'input_changed_during_recompute':changed,
        'selected_fresh_attack_rows':len(index),'excluded_deep_pilot_or_smoke_rows':excluded,'duplicate_identical_auc_rows':duplicates,'fresh_families':families,
        'fresh_macro_rows':len(macro),'fresh_per_attack_rows':len(attack),'imports_src_or_training_runner':False,
        'archived_regression':archive_result,
        'original_family_policy':'Separate each model/dataset: all16 macro paired-t BH and W BH; nominal TOST .005 plus original same16 TOST BH sensitivity. Separate all64 per-attack paired-t BH; per-attack W/TOST nominal only. sd_zero constants descriptive/excluded. No Holm family introduced.',
        'fresh_to_archive_comparison_note':'Fresh raw AUC precision versus archived four-decimal AUC precision can change derived numeric statistics; compare rows explicitly, do not demand identical p/q from differently rounded inputs.',
        'production_statistic_table_parity':'NOT_INDEPENDENTLY_COMPARED_TO_NEW_PRODUCTION_STATISTIC_TABLES',
        'full_protocol_complete':False,'scope':'This subgate covers the original corrected Car-Hacking deep grids only; pilots/smokes excluded; no archive observations fill new rows.'}
    writecsv(out/'fresh_deep_macro_comparisons.csv',macro);writecsv(out/'fresh_deep_per_attack_comparisons.csv',attack)
    writecsv(out/'fresh_deep_input_trace.csv',pointers);writecsv(out/'fresh_deep_vs_archived_statistics.csv',freshcomparison)
    writej(out/'fresh_deep_stats.json',result)
    if out.resolve()==(base/'audit').resolve():
        lines=['# Deep 原网格独立统计','',f"状态：`{result['status']}`。只选择 `deep_normal_only` 且 tag 为 `deep_grid_<model>_K<knob>_L<level>` 的新记录；本次 {len(index)} 条，排除 {excluded} 条 pilot/smoke。",'',
            '每个模型原定义包含 16 个 attack-macro 比较及独立的 64 个逐攻击比较。两端按同 knob、同 seed 配对；先等权四攻击平均，再求 Δ。完整 800 条逐攻击输入到齐前，整 family 不生成 inferential t/W/CI/TOST 或 BH 通过结论。缺失输入不会从归档补齐。','',
            '原宏 family：paired t BH、Wilcoxon BH 各按该模型的全部 16 项；TOST margin 0.005 为 nominal，另保留相同 16 项 TOST 的 BH sensitivity。原逐攻击 family：全部 64 项 paired t BH；W/TOST 仅 nominal。常量规则保留原 sd_zero，未新增 Holm 校正范围。','',
            f"归档独立回归为 `{result['archived_regression']['status']}`：48 宏 + 192 逐攻击行，共 {archive_result['numeric_comparisons']} 项数值核对，最大绝对误差 {archive_result['max_absolute_difference']}；绝对/相对容差 1e-10。本次是否复用相同脚本/5项fixture/回归CSV哈希的既有PASS：{cached}。归档为原 JSON 四位 AUC 精度，属于 ARCHIVED_RECOMPUTATION，不是新训练。新原浮点与旧四位输入的派生 p/q 可不同，差值单列。",'',
            '| model | new complete attack rows / 800 | family status |','|---|---:|---|']
        lines += [f"| {f['model']} | {f['observed_attack_auc_rows']} | {f['status']} |" for f in families]
        lines += ['', '输出见 audit/fresh_deep_{macro,per_attack}_comparisons.csv、fresh_deep_input_trace.csv、deep_archived_statistical_regression.csv 和 fresh_deep_stats.json。默认不加载模型、原始 CAN、NPZ 或 src；本子 gate 不代表完整论文统计 gate 通过。']
        p=base/'reports/fresh_deep_statistics.md';p.parent.mkdir(parents=True,exist_ok=True);p.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,default=BASE);ap.add_argument('--input',type=Path);ap.add_argument('--out-dir',type=Path);ap.add_argument('--reuse-archive-regression',action='store_true');a=ap.parse_args()
    r=recompute(a.base,a.out_dir,a.input,a.reuse_archive_regression);print(json.dumps({k:r[k] for k in ['status','selected_fresh_attack_rows','fresh_families','archived_regression']},ensure_ascii=False,indent=2))
    return 1 if r['status'] in ['ARCHIVE_REGRESSION_FAILED','INPUT_CHANGED_RERUN_REQUIRED'] else 0
if __name__=='__main__':raise SystemExit(main())
