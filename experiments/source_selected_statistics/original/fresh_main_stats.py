"""Independent main-grid statistics; consume only fresh per-attack AUC rows.

No fitting. Missing members withhold the entire original multiplicity family.
Archive inputs are a separate regression population, never completion rows.
Primary constant policy sd_zero is preserved; all_equal is diagnostic only.
"""
from __future__ import annotations
import argparse, collections, contextlib, csv, datetime, hashlib, io, json, math
import pathlib, shutil, sys, warnings, functools, runpy
import numpy as np
from scipy import stats

BASE=pathlib.Path(__file__).resolve().parents[1]
ROOT=BASE.parents[2]
PROBES=['timing','sequence','payload','hybrid','hybrid_timing','hybrid_frequency','hybrid_payload','payload_pct','timing_ks','timing_gmm']
LEVELS=[0.,.25,.5,.75,1.]
FINE=[.05,.1,.15,.2]
TARGETS={1:['timing','timing_ks','timing_gmm'],2:['sequence'],3:['timing','timing_ks','timing_gmm'],4:['payload'],5:[]}
TOLERANCES=[.02,.05,.10]
ATOL=1e-12  # arithmetic validation only; never a test/constant/effect threshold
PRODUCTION_PARITY=False
PRODUCTION_CACHE={}

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    if isinstance(x,pathlib.Path):return str(x)
    return x
def writej(p,x):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def writecsv(p,rows):
    if not rows:return
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        w.writerows({k:json.dumps(clean(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else clean(v) for k,v in r.items()} for r in rows)
def equal(a,b):
    if a is None or b is None:return a is b
    if isinstance(a,(bool,str)) or isinstance(b,(bool,str)):return a==b
    if isinstance(a,(int,float,np.number)) and isinstance(b,(int,float,np.number)):
        return bool(np.isclose(a,b,atol=ATOL,rtol=0,equal_nan=True))
    return a==b
def summary(values):
    a=np.asarray(values,dtype=float);n=len(a)
    if not n:return dict(n=0,mean=None,ci_low=None,ci_high=None)
    m=float(np.mean(a));h=float(stats.t.ppf(.975,n-1)*np.std(a,ddof=1)/math.sqrt(n)) if n>1 else None
    return dict(n=n,mean=m,ci_low=m-h if h is not None else None,ci_high=m+h if h is not None else None)

def paired(x1,x0,policy):return dict(paired_cached(tuple(x1),tuple(x0),policy))

@functools.lru_cache(maxsize=20000)
def paired_cached(x1,x0,policy):
    """Independent arithmetic: one-sample t on paired deltas, not producer call."""
    d=np.asarray(x1,dtype=float)-np.asarray(x0,dtype=float);n=len(d)
    mean=float(d.mean());sd=float(d.std(ddof=1));constant=not(sd>0) if policy=='sd_zero' else bool(np.all(d==d[0]))
    out=dict(n_seeds=n,mean_delta=mean,sd_delta=sd,median_delta=float(np.median(d)),equiv_delta=.005,
        contrast_policy=policy,seed_differences=d.tolist(),exact_constant=bool(np.all(d==d[0])),unique_difference_count=len(np.unique(d)))
    if constant:
        out.update(test_status='deterministic',t_stat=None,p_t=None,w_stat=None,p_w=None,tost_p=None,
            ci95_lo=mean,ci95_hi=mean,cohens_dz=None,within_delta_descriptive=abs(mean)<.005,
            interval_semantics='Repeated descriptive value only; no inferential interval/test')
        return out
    test=stats.ttest_1samp(d,popmean=0.0);se=sd/math.sqrt(n)
    h95=float(stats.t.ppf(.975,n-1))*se;h90=float(stats.t.ppf(.95,n-1))*se
    tost=max(1-float(stats.t.cdf((mean+.005)/se,n-1)),float(stats.t.cdf((mean-.005)/se,n-1)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        w=stats.wilcoxon(d,zero_method='wilcox',alternative='two-sided') if np.any(d!=0) else None
    out.update(test_status='tested',t_stat=float(test.statistic),p_t=float(test.pvalue),
        ci95_lo=mean-h95,ci95_hi=mean+h95,ci90_lo=mean-h90,ci90_hi=mean+h90,cohens_dz=mean/sd,
        tost_p=tost,equivalent_tost=tost<.05,w_stat=float(w.statistic) if w else 0.,p_w=float(w.pvalue) if w else 1.,
        wilcoxon_min_p_two_sided=2./2**n)
    return out

def own_bh(rows,key,outkey,rejectkey):
    """BH step-up via independently implemented sort/reverse cumulative minimum."""
    valid=[r for r in rows if r.get(key) is not None and math.isfinite(r[key])]
    if not valid:return
    order=np.argsort([r[key] for r in valid],kind='stable');m=len(order);running=1.
    for rank in range(m,0,-1):
        r=valid[int(order[rank-1])];running=min(running,r[key]*m/rank)
        r[outkey]=float(min(1.,running));r[rejectkey]=running<.05

def conclude(r):
    if r['test_status']!='tested':return 'deterministic'
    significant=r.get('reject_t',False);equivalent=r.get('equivalent_tost',False)
    return 'significant-within-δ' if significant and equivalent else 'significant' if significant else 'equivalent' if equivalent else 'inconclusive'

def index_rows(rows,population):
    """AUC key includes campaign before indexing; no archival/new substitution."""
    out={};duplicates=[]
    for lineno,r in enumerate(rows,2):
        key=(r['dataset'],int(r['knob']),r['probe'],int(r['seed']),float(r['level']),r['attack'])
        v=float(r['roc_auc'])
        if not math.isfinite(v) or not 0<=v<=1:raise ValueError(f'Invalid AUC {population} line {lineno}')
        if key in out:duplicates.append(dict(key=key,csv_line=lineno,previous_csv_line=out[key]['csv_line']))
        else:out[key]=dict(auc=v,csv_line=lineno,history_family=r.get('history_family',''),track=r.get('track',''))
    return out,duplicates

def requirements(index,ds,knobs,seeds,levels,attacks,probes=PROBES):
    expected=[(ds,k,p,s,l,a) for k in knobs for p in probes for s in seeds for l in levels for a in attacks]
    missing=[key for key in expected if key not in index]
    return dict(expected_observations=len(expected),observed_observations=len(expected)-len(missing),missing_observations=len(missing),missing_key_sample=missing[:30],complete=not missing)

def macro(index,ds,k,p,s,l,attacks):return float(np.mean([index[ds,k,p,s,l,a]['auc'] for a in sorted(attacks)]))

def baseline_screen(index,ds,knobs,seeds,attacks):
    check=requirements(index,ds,knobs,seeds,[0.],attacks)
    baseline={}
    if check['complete']:
        for p in PROBES:
            # Same declared order: seeds within attack, equal attacks, equal
            # applicable level-zero knob blocks. No pooling of frames.
            baseline[p]=float(np.mean([np.mean([np.mean([index[ds,k,p,s,0.,a]['auc'] for s in seeds]) for a in sorted(attacks)]) for k in knobs]))
    return baseline,check

def seed_tree(index,ds):
    out={}
    for (d,k,p,s,l,a),v in index.items():
        if d==ds:out.setdefault(k,{}).setdefault(l,{}).setdefault(s,{}).setdefault(a,{})[p]=v['auc']
    return out

def production_family(index,ds,baseline,levels,kind,exploratory,policy):
    """Separate comparison path only; independent results above are authoritative."""
    import step3.compute_significance_grid as producer
    cache_key=(id(index),ds,exploratory,policy)
    if cache_key not in PRODUCTION_CACHE:
        original=producer.paired_tests
        if policy!='sd_zero':producer.paired_tests=lambda x,y:original(x,y,policy=policy)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                PRODUCTION_CACHE[cache_key]=producer.collect_cells(seed_tree(index,ds),ds,{p:baseline[p]<.55 for p in PROBES},include_near_random=exploratory)
        finally:producer.paired_tests=original
    cells,attacks=PRODUCTION_CACHE[cache_key]
    chosen=[dict(r) for r in (cells if kind=='macro' else attacks) if r['level'] in levels]
    producer.bh_adjust(chosen,'p_t','q_t','reject_t')
    if kind=='macro' and not exploratory:producer.bh_adjust(chosen,'p_w','q_w','reject_w')
    for r in chosen:producer.set_conclusion(r,'reject_t')
    return chosen

def cell_key(r):return (int(r['knob']),float(r['level']),r.get('baseline',r.get('probe')),r.get('attack',''))

def family(index,ds,knobs,seeds,attacks,baseline,basecheck,levels,kind,exploratory,policy,duplicates):
    name=f"{ds}/{'exploratory' if exploratory else 'eligible'}/{kind}/{'L1' if levels==[1.] else 'ALL'}/{policy}"
    check=requirements(index,ds,knobs,seeds,[0.]+levels,attacks)
    metadata=dict(family=name,dataset=ds,constant_policy=policy,role='PRIMARY_ORIGINAL_PROTOCOL' if policy=='sd_zero' else 'DIAGNOSTIC_NOT_ADOPTED',
        near_random_filter='all ten probes, including near-random' if exploratory else 'new complete baseline AUC >=0.55',
        levels=levels,kind=kind,exploratory=exploratory,**check)
    if not check['complete'] or not basecheck['complete'] or any(x['key'][0]==ds for x in duplicates):
        metadata.update(status='INCOMPLETE',reason='No partial multiplicity family is tested or adjusted; no archive rows substituted',cells=[])
        return metadata
    probes=PROBES if exploratory else [p for p in PROBES if baseline[p]>=.55]
    cells=[]
    for k in knobs:
        for l in levels:
            for p in probes:
                for attack in [''] if kind=='macro' else sorted(attacks):
                    x0=[macro(index,ds,k,p,s,0.,attacks) if not attack else index[ds,k,p,s,0.,attack]['auc'] for s in seeds]
                    x1=[macro(index,ds,k,p,s,l,attacks) if not attack else index[ds,k,p,s,l,attack]['auc'] for s in seeds]
                    r=dict(dataset=ds,knob=k,level=l,baseline=p,near_random=baseline[p]<.55,on_target=p in TARGETS[k],
                        auc0_mean=float(np.mean(x0)),auc_level_mean=float(np.mean(x1)),seed_ids=seeds,baseline_vector=x0,level_vector=x1)
                    if attack:r['attack']=attack
                    r.update(paired(x1,x0,policy));cells.append(r)
    own_bh(cells,'p_t','q_t','reject_t')
    if kind=='macro' and not exploratory:own_bh(cells,'p_w','q_w','reject_w')
    for r in cells:r['conclusion']=conclude(r)
    production=production_family(index,ds,baseline,levels,kind,exploratory,policy) if PRODUCTION_PARITY else None
    by_key={cell_key(r):r for r in production or []};differences=[]
    fields=['n_seeds','mean_delta','sd_delta','test_status','t_stat','p_t','w_stat','p_w','ci95_lo','ci95_hi','tost_p','equivalent_tost','q_t','reject_t','q_w','reject_w','conclusion']
    for r in cells if production is not None else []:
        p=by_key.get(cell_key(r),{})
        mismatch={f:dict(independent=r.get(f),production=p.get(f)) for f in fields if not equal(r.get(f),p.get(f))}
        if mismatch:differences.append(dict(cell=cell_key(r),fields=mismatch))
    if production is not None and set(by_key)!={cell_key(r) for r in cells}:differences.append(dict(reason='Production/independent key coverage mismatch'))
    metadata.update(status='PASS' if not differences else 'PRODUCTION_COMPARISON_MISMATCH',cells=cells,
        original_family_member_cells=len(cells),finite_t_p_values=sum(r.get('p_t') is not None for r in cells),finite_w_p_values=sum(r.get('p_w') is not None for r in cells),
        deterministic_cells=sum(r['test_status']=='deterministic' for r in cells),production_comparison=dict(status=('PASS' if not differences else 'MISMATCH') if production is not None else 'NOT_RUN_OPTIONAL',arithmetic_atol=ATOL,boolean_decisions_exact=True,differences=differences))
    return metadata

def statistics(index,duplicates,protocol,attacks):
    families=[];screens={}
    for ds,c in protocol.items():
        knobs=[1,2,4,5] if ds=='car_hacking' else [1,2,3,4,5];seeds=c['seeds']
        baseline,check=baseline_screen(index,ds,knobs,seeds,attacks[ds]);screens[ds]=dict(status='PASS' if check['complete'] else 'INCOMPLETE',values=baseline,coverage=check)
        specs=[([1.],'macro',False),(LEVELS[1:],'macro',False),([1.],'per_attack',False)]
        if ds=='road':specs += [([1.],'macro',True),([1.],'per_attack',True)]
        for policy in ['sd_zero','all_equal']:
            for levels,kind,exploratory in specs:families.append(family(index,ds,knobs,seeds,attacks[ds],baseline,check,levels,kind,exploratory,policy,duplicates))
    return dict(families=families,baseline_screens=screens)

def sensitivity(index,protocol,attacks,screens):
    cells=[]
    for threshold in [.5,.55,.6]:
        for ds,c in protocol.items():
            knobs=[1,2,4,5] if ds=='car_hacking' else [1,2,3,4,5];seeds=c['seeds']
            check=requirements(index,ds,knobs,seeds,LEVELS,attacks[ds]);base=screens[ds]['values']
            for k in [1,2,3,4]:
                row=dict(dataset=ds,knob=k,threshold=threshold)
                if ds=='car_hacking' and k==3:row.update(status='NOT_APPLICABLE');cells.append(row);continue
                if not check['complete'] or screens[ds]['status']!='PASS':row.update(status='INCOMPLETE',coverage=check);cells.append(row);continue
                eligible=[p for p in PROBES if base[p]>=threshold];targets=[p for p in eligible if p in TARGETS[k]];off=[p for p in eligible if p not in TARGETS[k]]
                row.update(eligible=eligible,targets=targets,off_targets=off,n_targets=len(targets),n_off_targets=len(off))
                if not targets or not off:
                    row.update(status='no_eligible_target' if not targets else 'no_eligible_off_target');cells.append(row);continue
                per_seed=[]
                for s in seeds:
                    endpoint={};maximum={}
                    for p in eligible:
                        cv={l:macro(index,ds,k,p,s,l,attacks[ds]) for l in LEVELS};zero=cv[0.]
                        endpoint[p]=abs(cv[1.]-zero);maximum[p]=max(abs(v-zero) for v in cv.values())
                    et=float(np.mean([endpoint[p] for p in targets]));eo=float(np.mean([endpoint[p] for p in off]));mt=float(np.mean([maximum[p] for p in targets]));mo=float(np.mean([maximum[p] for p in off]))
                    md=sum(maximum.values());ed=sum(endpoint.values())
                    per_seed.append(dict(seed=str(s),E_T=et,E_O=eo,C=et-eo,max_grid_DR=sum(maximum[p] for p in targets)/md if md>=.005 else None,
                        endpoint_DR=sum(endpoint[p] for p in targets)/ed if ed>=.005 else None,group_DR=mt/(mt+mo) if md>=.005 else None,
                        endpoint_group_DR=et/(et+eo) if ed>=.005 else None))
                row.update(status='computable',per_seed=per_seed)
                for key in ['E_T','E_O','C','max_grid_DR','endpoint_DR','group_DR','endpoint_group_DR']:row[key]=summary([r[key] for r in per_seed if r[key] is not None])
                cells.append(row)
    return dict(thresholds=[.5,.55,.6],cells=cells,definition='Original eligibility sensitivity; equal-weight attack macro, paired seeds; C has no total-response exclusion; DR total>=.005; pointwise Student-t intervals, no new confirmatory test')

def envelope(points,threshold):
    """Independent segment partition at both absolute-band crossing roots."""
    levels=[p['level'] for p in points];values=[p['mean']-points[0]['mean'] for p in points]
    accepted=[]
    for left,right,d0,d1 in zip(levels[:-1],levels[1:],values[:-1],values[1:]):
        cuts=[0.,1.]
        if d1!=d0:
            cuts += [u for u in [(threshold-d0)/(d1-d0),(-threshold-d0)/(d1-d0)] if 0<=u<=1]
        cuts=sorted(set(cuts));pieces=[]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            if abs(d0+(d1-d0)*(lo+hi)/2)<=threshold:pieces.append([left+lo*(right-left),left+hi*(right-left)])
        # Preserve an isolated tangency exactly at a sampled vertex.
        for u in [0.,1.]:
            if abs(d0+(d1-d0)*u)<=threshold and not any(a<=left+u*(right-left)<=b for a,b in pieces):pieces.append([left+u*(right-left)]*2)
        for lo,hi in sorted(pieces):
            if accepted and abs(accepted[-1][1]-lo)<=1e-12:accepted[-1][1]=float(hi)
            else:accepted.append([float(lo),float(hi)])
    outside=[i for i,v in enumerate(values) if abs(v)>threshold]
    return dict(threshold=threshold,boundary_level=accepted[0][1],crossing_bracket=[levels[outside[0]-1],levels[outside[0]]] if outside else None,
        reaches_grid_end=not outside,accepted_intervals=accepted,reentry_intervals=accepted[1:],reentry_count=max(0,len(accepted)-1),
        crossing_direction='positive' if outside and values[outside[0]]>0 else 'negative' if outside else 'none',interpretation='piecewise-linear descriptive first exit and later re-entry; no safety guarantee')

def tolerance_tables(main,fine,protocol,attacks,screens):
    if PRODUCTION_PARITY:
        from step3.revision_followup.reanalysis import absolute_envelope
    curves=[];rows=[];coverage=[];comparisons=[]
    def add(ds,k,p,seeds,levels,tree,label):
        points=[dict(level=l,mean=float(np.mean([macro(tree,ds,k,p,s,l,attacks[ds]) for s in seeds]))) for l in levels]
        meta=dict(source=label,dataset=ds,knob=k,probe=p,n_seeds=len(seeds),seed_ids=seeds,near_random=screens[ds]['values'][p]<.55,canonical_target=p in TARGETS[k],paper_reference_row=p in TARGETS[k] or (k==5 and p=='hybrid'))
        curves.append(dict(**meta,points=points))
        for threshold in TOLERANCES:
            independent=envelope(points,threshold);production=absolute_envelope(points,threshold) if PRODUCTION_PARITY else None
            fields=['boundary_level','crossing_bracket','reaches_grid_end','accepted_intervals','crossing_direction']
            mismatch={key:dict(independent=independent[key],production=production[key]) for key in fields if not deep_equal(independent[key],production[key])} if production else {}
            rows.append(dict(**meta,**independent,production_comparison=('PASS' if not mismatch else 'MISMATCH') if production else 'NOT_RUN_OPTIONAL',production_differences=mismatch))
    for ds,c in protocol.items():
        knobs=[1,2,4,5] if ds=='car_hacking' else [1,2,3,4,5]
        check=requirements(main,ds,knobs,c['seeds'],LEVELS,attacks[ds]);coverage.append(dict(source='fresh_main_coarse',dataset=ds,status='PASS' if check['complete'] else 'INCOMPLETE',**check))
        if check['complete'] and screens[ds]['status']=='PASS':
            for k in knobs:
                for p in PROBES:add(ds,k,p,c['seeds'],LEVELS,main,'fresh_main_coarse')
    # All three historically real five-seed fine grids, every ten probes. New
    # coarse anchors use those same five seeds, never ten-seed averages.
    fine_specs=[('car_hacking',1),('car_hacking',4),('mirgu',2)]
    for ds,k in fine_specs:
        seeds=[42,123,456,789,1024];coarse=requirements(main,ds,[k],seeds,LEVELS,attacks[ds]);extra=requirements(fine,ds,[k],seeds,FINE,attacks[ds])
        complete=coarse['complete'] and extra['complete'] and screens[ds]['status']=='PASS'
        coverage.append(dict(source='fresh_five_seed_fine',dataset=ds,knob=k,status='PASS' if complete else 'INCOMPLETE',coarse=coarse,fine=extra))
        if not complete:continue
        combined=dict(main);combined.update(fine)
        for p in PROBES:
            add(ds,k,p,seeds,LEVELS,main,'fresh_five_seed_coarse_comparator')
            add(ds,k,p,seeds,sorted(LEVELS+FINE),combined,'fresh_five_seed_fine')
    keyed={(r['source'],r['dataset'],r['knob'],r['probe'],r['threshold']):r for r in rows}
    for key,r in keyed.items():
        if key[0]!='fresh_five_seed_fine':continue
        c=keyed[('fresh_five_seed_coarse_comparator',)+key[1:]]
        comparisons.append(dict(dataset=r['dataset'],knob=r['knob'],probe=r['probe'],threshold=r['threshold'],n_seeds=5,
            coarse_boundary=c['boundary_level'],fine_boundary=r['boundary_level'],fine_minus_coarse_boundary=r['boundary_level']-c['boundary_level'],
            coarse_first_exit_bracket=c['crossing_bracket'],fine_first_exit_bracket=r['crossing_bracket'],coarse_reentry_intervals=c['reentry_intervals'],fine_reentry_intervals=r['reentry_intervals']))
    return dict(coverage=coverage,curves=curves,envelopes=rows,fine_coarse_comparisons=comparisons)

def deep_equal(a,b):
    if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(deep_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(deep_equal(a[k],b[k]) for k in a)
    return equal(a,b)

def reference_snapshot(out,relative,name):
    directory=out/'reference_snapshots';directory.mkdir(parents=True,exist_ok=True)
    original=ROOT/relative
    if original.exists():
        digest=sha(original);target=directory/f'{name}.{digest[:16]}.json'
        if not target.exists():shutil.copy2(original,target)
        if sha(target)!=digest:raise ValueError('Reference snapshot identity changed')
        return target
    copies=list(directory.glob(f'{name}.*.json'))
    if len(copies)!=1:raise FileNotFoundError(f'No unambiguous frozen regression reference for {relative}')
    return copies[0]

def archived_regression(out,protocol,attacks):
    archive=BASE/'archived_reference/supplementary/october_evidence/eligibility_sensitivity/auc_inputs.csv'
    rows=list(csv.DictReader(archive.open(encoding='utf-8-sig',newline='')));index,duplicates=index_rows(rows,'ARCHIVE_REGRESSION_ONLY')
    result=statistics(index,duplicates,protocol,attacks)
    stored_path=reference_snapshot(out,'outputs/reviewer/02_significance/significance_grid_v4.json','significance_grid_v4')
    stored=readj(stored_path);comparisons=[]
    for f in result['families']:
        if f['constant_policy']!='sd_zero' or f['status']!='PASS':continue
        ds=f['dataset'];parts=f['family'].split('/');kind=f['kind'];endpoint=f['levels']==[1.]
        source=stored['road_exploratory'] if f['exploratory'] else stored['single_knob'][ds]
        old={cell_key(r):r for r in source['cells' if kind=='macro' else 'per_attack_cells'] if float(r['level']) in f['levels']}
        fieldmap={key:key for key in ['n_seeds','mean_delta','sd_delta','test_status','p_t','p_w','ci95_lo','ci95_hi','tost_p']}
        fieldmap['q_t']='p_t_bh' if f['exploratory'] else 'p_t_bh_L1' if endpoint else 'p_t_bh_ALL'
        fieldmap['reject_t']='sig_t_bh' if f['exploratory'] else 'sig_t_bh_L1' if endpoint else 'sig_t_bh_ALL'
        fieldmap['equivalent_tost']='equivalent_tost'
        if endpoint:fieldmap['conclusion']='conclusion'
        if kind=='macro' and not f['exploratory']:
            fieldmap['q_w']='p_w_bh_L1' if endpoint else 'p_w_bh_ALL'
            fieldmap['reject_w']='sig_w_bh_L1' if endpoint else 'sig_w_bh_ALL'
        differences=[]
        for r in f['cells']:
            previous=old.get(cell_key(r),{})
            mismatch={a:dict(independent=r.get(a),archived=previous.get(b)) for a,b in fieldmap.items() if not equal(r.get(a),previous.get(b))}
            if mismatch:differences.append(dict(cell=cell_key(r),fields=mismatch))
        if set(old)!={cell_key(r) for r in f['cells']}:differences.append(dict(reason='Archive population coverage mismatch'))
        comparisons.append(dict(family=f['family'],status='PASS' if not differences else 'MISMATCH',cells=len(f['cells']),differences=differences))
    gate=sensitivity(index,protocol,attacks,result['baseline_screens']);gate_path=archive.with_name('gate_sensitivity_recomputed.json');old_gate=readj(gate_path)
    old_cells={(r['dataset'],r['knob'],r['threshold']):r for r in old_gate['cells']};gate_diffs=[]
    for r in gate['cells']:
        old=old_cells[r['dataset'],str(r['knob']),r['threshold']] if (r['dataset'],str(r['knob']),r['threshold']) in old_cells else old_cells[r['dataset'],r['knob'],r['threshold']]
        if r['status']=='NOT_APPLICABLE':continue
        fields=['eligible','targets','off_targets','n_targets','n_off_targets','status']
        if r['status']=='computable':fields+=['E_T','E_O','C','max_grid_DR','endpoint_DR']
        mismatch={key:dict(independent=r.get(key),archived=old.get(key)) for key in fields if not deep_equal(r.get(key),old.get(key))}
        if mismatch:gate_diffs.append(dict(dataset=r['dataset'],knob=r['knob'],threshold=r['threshold'],fields=mismatch))
    # Last-record-wins is the historical fine producer's declared semantics.
    fine_rows=[];fine_sources=[]
    for ds in ['car_hacking','mirgu']:
        p=ROOT/f'outputs/{ds}/step3_v4/fine_sweep_checkpoint.jsonl'
        if not p.exists():p=BASE/f'archived_reference/campaign_checkpoints/R2_fine_sweep/{ds}/fine_sweep_checkpoint.jsonl'
        if not p.exists():
            local=list((out/'reference_snapshots').glob(f'{ds}_fine_sweep.*.jsonl'))
            if len(local)!=1:raise FileNotFoundError('No unambiguous frozen historical five-seed fine regression source')
            p=local[0]
        snapshot=out/'reference_snapshots'/f'{ds}_fine_sweep.{sha(p)[:16]}.jsonl'
        if not snapshot.exists():shutil.copy2(p,snapshot)
        fine_sources.append(dict(path=str(snapshot),sha256=sha(snapshot)))
        selected={}
        for line in snapshot.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                r=json.loads(line);selected[int(r['knob_id']),float(r['level']),int(r['seed'])]=r
        for (k,l,s),r in selected.items():
            for a,probes in r['attacks'].items():
                if not a.startswith('_'):
                    for p,v in probes.items():fine_rows.append(dict(dataset=ds,knob=k,level=l,seed=s,probe=p,attack=a,roc_auc=v))
    fine_index,fine_duplicates=index_rows(fine_rows,'ARCHIVE_FINE_REGRESSION_ONLY')
    tolerance=tolerance_tables(index,fine_index,protocol,attacks,result['baseline_screens'])
    envelope_path=reference_snapshot(out,'outputs/reviewer/13_followup_2026-09-07/01_reanalysis/envelope_reanalysis.json','envelope_reanalysis')
    old_envelope=readj(envelope_path);old_envelopes={(r['source'],r['dataset'],r['knob'],r['probe'],r['threshold']):r for r in old_envelope['envelopes']};envelope_diffs=[];envelope_checks=0
    for r in tolerance['envelopes']:
        if r['source']=='fresh_five_seed_coarse_comparator':continue
        source='main_grid' if r['source']=='fresh_main_coarse' else 'archived_five_seed_fine_sweep'
        old=old_envelopes[source,r['dataset'],r['knob'],r['probe'],r['threshold']];envelope_checks+=1
        fields=['boundary_level','crossing_bracket','reaches_grid_end','accepted_intervals','crossing_direction']
        mismatch={key:dict(independent=r[key],archived=old[key]) for key in fields if not deep_equal(r[key],old[key])}
        if mismatch:envelope_diffs.append(dict(dataset=r['dataset'],knob=r['knob'],probe=r['probe'],threshold=r['threshold'],source=source,fields=mismatch))
    status='PASS' if len(comparisons)==11 and all(r['status']=='PASS' for r in comparisons) and all(f['status']=='PASS' for f in result['families']) and not gate_diffs and not envelope_diffs and not fine_duplicates else 'MISMATCH'
    reference_files=[archive,gate_path,stored_path,envelope_path,BASE/'protocols/campaigns.json',*[BASE/f'protocols/{ds}_actual_processed_input_identity.json' for ds in protocol],*[pathlib.Path(r['path']) for r in fine_sources]]
    return dict(status=status,population='ARCHIVE_REGRESSION_ONLY; never merged into fresh statistics',input_rows=len(rows),input_sha256=sha(archive),script_sha256=sha(pathlib.Path(__file__)),
        reference_files=[dict(path=p.relative_to(BASE).as_posix(),sha256=sha(p)) for p in reference_files],
        significance_reference=str(stored_path),significance_comparisons=comparisons,all_policy_production_comparisons=[dict(family=f['family'],status=f.get('production_comparison',{}).get('status','NOT_RUN_INCOMPLETE')) for f in result['families']],
        production_parity_status='RUN' if PRODUCTION_PARITY else 'NOT_RUN_OPTIONAL',constant_policy_differences=policy_differences(result),
        eligibility_cells_checked=len(gate['cells']),eligibility_differences=gate_diffs,envelope_rows_checked=envelope_checks,envelope_differences=envelope_diffs,fine_sources=fine_sources,
        envelope_reference=str(envelope_path),arithmetic_atol=ATOL,boolean_decisions_exact=True)

def policy_differences(result):
    groups={f['family'].rsplit('/',1)[0]:{} for f in result['families']};differences=[]
    for f in result['families']:groups[f['family'].rsplit('/',1)[0]][f['constant_policy']]=f
    for name,pair in groups.items():
        if set(pair)!=set(['sd_zero','all_equal']) or any(f['status']!='PASS' for f in pair.values()):continue
        old={cell_key(r):r for r in pair['sd_zero']['cells']}
        for r in pair['all_equal']['cells']:
            prior=old[cell_key(r)]
            fields=['test_status','p_t','p_w','q_t','reject_t','q_w','reject_w','conclusion']
            changed={key:dict(original_sd_zero=prior.get(key),diagnostic_all_equal=r.get(key)) for key in fields if not equal(prior.get(key),r.get(key))}
            if changed:differences.append(dict(family=name,cell=cell_key(r),seed_differences=r['seed_differences'],original_sd=prior['sd_delta'],fields=changed))
    return dict(primary_policy='sd_zero',diagnostic_policy='all_equal; not adopted',changed_cells=differences,
        manuscript_impact_status='AUTHOR_REVIEW_OPEN; original scientific conclusions unchanged; exact-constant/multiplicity consequences are not closed by reproduction')

def main():
    global BASE,ROOT,PRODUCTION_PARITY
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=pathlib.Path,default=BASE);ap.add_argument('--input',type=pathlib.Path);ap.add_argument('--out',type=pathlib.Path);ap.add_argument('--require-complete',action='store_true');ap.add_argument('--production-parity',action='store_true',help='Optional comparison to project/src; default independent path has no production imports');ap.add_argument('--reuse-archive-regression',action='store_true',help='Reuse only an existing PASS whose fixture and script hashes still match');args=ap.parse_args()
    BASE=args.base.resolve();ROOT=BASE.parents[2];sys.dont_write_bytecode=True
    PRODUCTION_PARITY=args.production_parity and (ROOT/'src/step3/compute_significance_grid.py').exists()
    if PRODUCTION_PARITY:sys.path.insert(0,str(ROOT/'src'))
    out=args.out or BASE/'audit/fresh_main_stats';out.mkdir(parents=True,exist_ok=True)
    path=args.input or BASE/'rerun_summaries/per_attack_auc.csv';blob=path.read_bytes();input_hash=hashlib.sha256(blob).hexdigest()
    snapshot=out/f'per_attack_auc_input.{input_hash[:16]}.csv'
    if not snapshot.exists():snapshot.write_bytes(blob)
    rows=list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))
    main_rows=[r for r in rows if r['campaign']=='main_grid'];fine_rows=[r for r in rows if r['campaign']=='R2_fine_sweep']
    index,duplicates=index_rows(main_rows,'FRESH_MAIN');fine_index,fine_duplicates=index_rows(fine_rows,'FRESH_FINE')
    campaigns=readj(BASE/'protocols/campaigns.json')['campaigns'];protocol={r['dataset']:r for r in campaigns if r['campaign']=='R1_main_grid'}
    attacks={ds:sorted(readj(BASE/f'protocols/{ds}_actual_processed_input_identity.json')['tests']) for ds in protocol}
    fresh=statistics(index,duplicates,protocol,attacks);gates=sensitivity(index,protocol,attacks,fresh['baseline_screens'])
    tolerances=tolerance_tables(index,fine_index,protocol,attacks,fresh['baseline_screens'])
    previous=readj(out/'archive_regression.json') if args.reuse_archive_regression and (out/'archive_regression.json').exists() else {}
    fixture=BASE/'archived_reference/supplementary/october_evidence/eligibility_sensitivity/auc_inputs.csv'
    if previous.get('status')=='PASS' and previous.get('script_sha256')==sha(pathlib.Path(__file__)) and previous.get('input_sha256')==sha(fixture) and previous.get('reference_files') and all((BASE/r['path']).is_file() and sha(BASE/r['path'])==r['sha256'] for r in previous['reference_files']):
        regression=dict(previous,reused_verified_regression=True)
    else:regression=archived_regression(out,protocol,attacks)
    policy=policy_differences(fresh)
    complete=not duplicates and not fine_duplicates and all(f['status']=='PASS' for f in fresh['families']) and all(r['status']=='PASS' for r in tolerances['coverage']) and all(r['production_comparison']!='MISMATCH' for r in tolerances['envelopes'])
    failed=regression['status']!='PASS' or any(f['status']=='PRODUCTION_COMPARISON_MISMATCH' for f in fresh['families'])
    status='FAIL_REGRESSION_OR_PRODUCTION_PARITY' if failed else 'PASS_COMPLETE_FRESH_ORIGINAL_MATRIX' if complete else 'INCOMPLETE'
    sources=[ROOT/'src/step3/compute_significance_grid.py',ROOT/'src/step3/revision_followup/reanalysis.py',ROOT/'src/step3/compute_fidelity_envelopes.py',pathlib.Path(__file__)]
    manifest=dict(status=status,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),input_path=str(path),input_snapshot=str(snapshot),input_sha256=input_hash,
        fresh_main_auc_rows=len(main_rows),fresh_fine_auc_rows=len(fine_rows),duplicates=duplicates,fine_duplicates=fine_duplicates,
        complete_statistics_families=sum(f['status']=='PASS' for f in fresh['families']),expected_statistics_families=len(fresh['families']),
        archive_regression_status=regression['status'],constant_policy='sd_zero primary; all_equal diagnostic only',
        computations='Independent attack macro construction, scipy ttest_1samp/Wilcoxon and own BH; production collect_cells/paired_tests/BH is a separate optional comparison path',
        production_parity_status='RUN' if PRODUCTION_PARITY else 'NOT_AVAILABLE' if args.production_parity else 'NOT_RUN_OPTIONAL',
        family_definition='Within each dataset: eligible macro L1 and ALL (t and W BH), eligible per-attack L1 (t BH); separate ROAD all-ten-probe macro/per-attack L1 exploratory t BH. Deterministic p=None excluded. TOST delta=.005 unchanged.',
        no_archived_rows_complete_new_results=True,pointwise_interval_scope='actual paired seeds; no multiplicity-adjusted interval claim',
        eligibility_thresholds=[.5,.55,.6],tolerance_thresholds=TOLERANCES,manuscript_impact_status=policy['manuscript_impact_status'],
        scipy=__import__('scipy').__version__,numpy=np.__version__,source_identity={str(p):sha(p) for p in sources if p.exists()},output_root=str(out))
    writej(out/'fresh_significance_families.json',fresh);writej(out/'fresh_eligibility_sensitivity.json',gates);writej(out/'fresh_tolerance_analysis.json',tolerances)
    writej(out/'archive_regression.json',regression);writej(out/'constant_policy_differences.json',policy)
    writecsv(out/'fresh_significance_cells.csv',[dict(family=f['family'],**r) for f in fresh['families'] for r in f.get('cells',[])])
    writecsv(out/'fresh_eligibility_sensitivity.csv',gates['cells']);writecsv(out/'fresh_tolerance_boundaries.csv',tolerances['envelopes']);writecsv(out/'fresh_fine_coarse_comparison.csv',tolerances['fine_coarse_comparisons'])
    writej(out/'summary.json',manifest);writej(BASE/'audit/fresh_main_stats.json',manifest)
    comparison_module=runpy.run_path(str(pathlib.Path(__file__).with_name('compare_fresh_main_stats.py')),run_name='fresh_main_comparison_library')
    comparison=comparison_module['compare'](BASE,out/'fresh_significance_families.json',out/'comparison')
    manifest['fresh_to_historical_paper_comparison']=dict(status=comparison['status'],summary=str(out/'comparison/summary.json'),
        compared_significance_cells=comparison['compared_significance_cells'],claim_pointers=comparison['claim_pointers'],
        precision_policy=comparison['precision_policy'])
    writej(out/'summary.json',manifest);writej(BASE/'audit/fresh_main_stats.json',manifest)
    (out/'README.md').write_text('\n'.join([
        '# Independent fresh main-grid statistics','',f"Status: {status}. Fresh main AUC rows: {len(main_rows)}; fresh fine AUC rows: {len(fine_rows)}.",
        f"Complete original multiplicity families: {manifest['complete_statistics_families']}/{len(fresh['families'])}, including two explicitly separated constant policies.",
        'Only complete original families receive p/q values. Missing observations are never filled from archives. Deep, omission, matched-control and supervised campaigns are outside this main/fine scope.',
        'The original sd_zero policy remains primary. all_equal is a diagnostic, with reclassification and q-value changes retained in constant_policy_differences.json. Manuscript consequences remain open for author review.',
        'The independent path constructs equal attack macros and uses scipy ttest_1samp on paired seed differences, Wilcoxon and its own BH step-up implementation. --production-parity runs a separate optional producer comparison; ROOT/src is unnecessary by default.',
        f"Archive-only regression: {regression['status']}; {len(regression['significance_comparisons'])} original families, {regression['eligibility_cells_checked']} threshold cells, {regression['envelope_rows_checked']} coarse/fine boundaries. All necessary regression fixtures are frozen under reference_snapshots or archived_reference.",
        'Eligibility sensitivity uses 0.50/0.55/0.60 with the original paired-seed C and maximum-over-grid DR definitions. Tolerance uses 0.02/0.05/0.10, first exit plus later accepted intervals; fine/coarse comparisons share the same historical five seed IDs. Interpolated intervals are descriptive and give no safety guarantee.',
        'comparison/ traces complete primary families to original significance JSON, endpoint/main-grid CSV rows, historical headline p/q and explicit paper/reply claim pointers. Exact raw-versus-four-decimal statistical differences are descriptive, without a new tolerance or automatic reproduction failure. Incomplete families have no inferential comparison.',
        'Future full recomputation: python scripts/fresh_main_stats.py --require-complete. Lightweight refresh can add --reuse-archive-regression; reuse requires identical script and every reference fixture hash.','']),encoding='utf-8')
    print(json.dumps(clean(manifest),ensure_ascii=False),flush=True)
    return 2 if failed or args.require_complete and not complete else 0

if __name__=='__main__':sys.exit(main())
