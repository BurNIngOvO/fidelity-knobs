"""Independent audit from exported AUCs, with optional complete score arrays.

From any working directory:
  python /path/to/unpacked_core/scripts/independent_recompute.py
  python /path/to/core/scripts/independent_recompute.py --scores-dir /path/to/local_full_archive

Python 3.10+, NumPy and SciPy are required. No training runner, model module,
source repository, raw CAN data, GPU, or local E:/ path is imported or needed.
The optional score root must contain the CSV's relative runs/... paths.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,math,shutil,subprocess,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,t as student_t

PROBES=['timing','sequence','payload','hybrid','hybrid_timing','hybrid_frequency','hybrid_payload','payload_pct','timing_ks','timing_gmm']
LEVELS={0.,.25,.5,.75,1.}
TARGETS={'1':['timing','timing_ks','timing_gmm'],'2':['sequence'],'3':['timing','timing_ks','timing_gmm'],'4':['payload']}
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def array_identity(a):
    """Declared array identity contract: shape/dtype prefix, then exact bytes.

    This independently implements the exported receipt's documented hash
    encoding; it does not import the production array_hash function.
    """
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str((a.shape,str(a.dtype))).encode());h.update(memoryview(a).cast('B'))
    return h.hexdigest()
def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def writejson(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def writecsv(p,rs):
    if not rs:return
    fields=list(dict.fromkeys(k for r in rs for k in r))
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rs)
def finite_auc(s):
    v=float(s)
    if not math.isfinite(v) or not 0<=v<=1:raise ValueError(f'Invalid AUC {s}')
    return v
def seed_summary(values):
    if not values:return {'n':0,'mean':None,'ci95_low':None,'ci95_high':None}
    a=np.asarray(values,dtype=float);m=float(a.mean())
    h=float(student_t.ppf(.975,len(a)-1)*a.std(ddof=1)/math.sqrt(len(a))) if len(a)>1 else None
    return {'n':len(a),'mean':m,'ci95_low':m-h if h is not None else None,'ci95_high':m+h if h is not None else None}
def auc_from_rank(y,score):
    """Mann-Whitney rank statistic; average ranks give half credit to ties."""
    y=np.asarray(y);score=np.asarray(score)
    if y.ndim!=1 or score.shape!=y.shape:raise ValueError('score and labels must be aligned 1D arrays')
    if not np.isfinite(score).all():raise ValueError('Nonfinite score; no coercion or silent replacement allowed')
    if not np.isin(y,[0,1]).all():raise ValueError('Labels must be 0/1')
    positive=y==1;np_=int(positive.sum());nn=len(y)-np_
    if np_==0 or nn==0:return None
    ranks=rankdata(score,method='average')
    return float((ranks[positive].sum()-np_*(np_+1)/2)/(np_*nn))

def compare_trees(ref,new):
    diffs=[];missing=[]
    def walk(a,b,path):
        if isinstance(a,bool) or a is None:return
        if isinstance(a,(float,int)) and isinstance(b,(float,int)):
            diffs.append((abs(float(a)-float(b)),path));return
        if isinstance(a,dict):
            for k,v in a.items():
                if k in b:walk(v,b[k],path+'.'+k)
                elif isinstance(v,(float,int,list,dict)):missing.append(path+'.'+k)
        elif isinstance(a,list):
            if not isinstance(b,list) or len(a)!=len(b):missing.append(path+'.length')
            else:
                for i,(v,z) in enumerate(zip(a,b)):walk(v,z,f'{path}[{i}]')
    walk(ref,new,'$');maxdiff=max((v for v,_ in diffs),default=0.)
    return {'numeric_leaf_comparisons':len(diffs),'max_absolute_numeric_difference':maxdiff,'missing_numeric_paths':missing,'status':'PASS_ARCHIVED_RECOMPUTATION' if not missing and maxdiff<=1e-12 else 'MISMATCH','tolerance':1e-12,'evidence_role':'ARCHIVED_AUC_RECOMPUTATION_NOT_NEW_TRAINING'}

def archived_recompute(base,out):
    results={};sup=base/'archived_reference/supplementary/october_evidence'
    gate=sup/'eligibility_sensitivity';go=out/'archived_recomputation/gate';go.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,str(gate/'reproduce_thresholds.py'),'--inputs',str(gate/'auc_inputs.csv'),'--out',str(go/'gate_recomputed.json')]
    run=subprocess.run(cmd,cwd=go,capture_output=True,text=True)
    results['eligibility_gate']={'command':[Path(v).name if i in [0,1] else v.replace(str(base),'<PACKAGE>') for i,v in enumerate(cmd)],'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_sha256':sha_file(gate/'reproduce_thresholds.py')}
    if run.returncode==0:results['eligibility_gate'].update(compare_trees(js(gate/'gate_sensitivity_recomputed.json'),js(go/'gate_recomputed.json')))
    else:results['eligibility_gate']['status']='BLOCKED'
    endpoint=sup/'endpoint_group_comparison';eo=out/'archived_recomputation/endpoint';eo.mkdir(parents=True,exist_ok=True)
    for name in ['reproduce_endpoint_groups.py','endpoint_auc_inputs.csv','endpoint_group_comparison.csv']:
        shutil.copy2(endpoint/name,eo/name)
    run=subprocess.run([sys.executable,str(eo/'reproduce_endpoint_groups.py')],cwd=eo,capture_output=True,text=True)
    results['endpoint_groups']={'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_sha256':sha_file(endpoint/'reproduce_endpoint_groups.py'),'status':'PASS_ARCHIVED_RECOMPUTATION' if run.returncode==0 and js(eo/'endpoint_group_reproduced.json').get('expected_summary_matches') else 'MISMATCH','evidence_role':'ARCHIVED_AUC_RECOMPUTATION_NOT_NEW_TRAINING'}
    return results

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--input',type=Path);ap.add_argument('--out-dir',type=Path);ap.add_argument('--scores-dir',type=Path);ap.add_argument('--skip-archived',action='store_true');ap.add_argument('--followup-input',type=Path);ap.add_argument('--skip-followups',action='store_true')
    args=ap.parse_args();base=args.base.resolve();inp=args.input or base/'rerun_summaries/per_attack_auc.csv';out=(args.out_dir or base/'audit').resolve();out.mkdir(parents=True,exist_ok=True)
    start=time.time();raw=inp.read_bytes();rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))));input_sha=sha_bytes(raw)
    (out/'independent_per_attack_input_snapshot.csv').write_bytes(raw)
    errors=[];sanity=[]
    for name,y,s,expected in [('ties',[0,1],[3.,3.],.5),('negative_score_perfect',[0,1],[-2.,-1.],1.),('reversed',[0,1],[1.,0.],0.),('mixed_ties',[0,0,1,1],[0.,1.,1.,2.],.875)]:
        actual=auc_from_rank(y,s);assert actual==expected,(name,actual,expected);sanity.append({'case':name,'expected':expected,'actual':actual,'status':'PASS'})
    archive=base/'archived_reference/supplementary/october_evidence/eligibility_sensitivity/auc_inputs.csv';arch={}
    with archive.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['dataset'],r['probe'],r['seed'],r['knob'],float(r['level']),r['attack'])
            if key in arch:raise RuntimeError(f'Duplicate archived AUC key {key}')
            arch[key]=finite_auc(r['roc_auc'])
    # Matched follow-ups have independent references; resolve each from its
    # own copied checkpoint, never the main-grid or another campaign.
    followup={};followup_sources=[];extra_refs={}
    for p in (base/'archived_reference/campaign_checkpoints').rglob('*.jsonl'):
        campaign,ds=p.relative_to(base/'archived_reference/campaign_checkpoints').parts[:2]
        sourcehash=sha_file(p);followup_sources.append({'path':p.relative_to(base).as_posix(),'sha256':sourcehash})
        for lineno,line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(),1):
            if not line.strip():continue
            r= json.loads(line)
            if campaign in ['R2_fine_sweep','R4_joint10']:
                attacks=r.get('attacks',{}) if campaign=='R2_fine_sweep' else r.get('seed_results',{})
                for attack,probes in attacks.items():
                    for probe,auc in probes.items():
                        key=(campaign,ds,str(r['knob_id']),float(r['level']),str(r['seed']),probe,attack) if campaign=='R2_fine_sweep' else (campaign,ds,r['key'],probe,attack)
                        pointer=f'JSONL line {lineno}; '+('attacks' if campaign=='R2_fine_sweep' else 'seed_results')+f'.{attack}.{probe}'
                        # Original resume semantics use the last completed
                        # checkpoint line for a logical condition. Preserve its
                        # exact source line rather than averaging duplicates.
                        extra_refs[key]=(float(auc),p.relative_to(base).as_posix(),sourcehash,pointer)
                continue
            for probe,data in r.get('results',{}).items():
                for attack,auc in data.get('per_attack',{}).items():
                    key=(campaign,ds,probe,str(r['seed']),float(r['level']),r['condition'],attack)
                    entry=(float(auc),p.relative_to(base).as_posix(),sourcehash,f'JSONL line {lineno}; results.{probe}.per_attack.{attack}',data.get('score_sha256',{}).get(attack),r.get('training_sha256'))
                    if key in followup and followup[key]!=entry:raise RuntimeError(f'Ambiguous archived follow-up identity {key}')
                    followup[key]=entry
    deeprefs={}
    for deepfile in (base/'audit/additional_archived_evidence').glob('deep_probe_*_results.json'):
        model=deepfile.stem[len('deep_probe_'):-len('_results')]
        deepdata=js(deepfile)
        for i,r in enumerate(deepdata.get('records',[])):
            for attack,data in r.get('attack_results',{}).items():
                key=('car_hacking',model,str(r['seed']),str(r['knob']),float(r['level']),attack,'full_grid')
                entry=(float(data['roc_auc']),deepfile.relative_to(base).as_posix(),sha_file(deepfile),f'records[{i}].attack_results.{attack}.roc_auc')
                if key in deeprefs:raise RuntimeError('Duplicate deep archive row')
                deeprefs[key]=entry
    for deepfile in (base/'archived_reference/deep_pilots').glob('*/*_pilot_results.json'):
        model=deepfile.stem[len('deep_probe_'):-len('_pilot_results')];ds=deepfile.parent.name
        for i,r in enumerate(js(deepfile).get('records',[])):
            for attack,data in r.get('attack_results',{}).items():
                key=(ds,model,str(r['seed']),str(r['knob']),float(r['level']),attack,'pilot')
                if key in deeprefs:raise RuntimeError('Duplicate archived deep pilot identity')
                deeprefs[key]=(float(data['roc_auc']),deepfile.relative_to(base).as_posix(),sha_file(deepfile),f'records[{i}].attack_results.{attack}.roc_auc')
    comparisons=[];group=defaultdict(list);scoreproof=[];backupcomparisons=[];backupcache={}
    identity_fields=['campaign','dataset','probe','seed','knob','level','condition','tag','history_family','track']
    fullkeys=set()
    for ix,r in enumerate(rows,2):
        # Pilot/full grid/smoke are separate actual fits, even at identical
        # level-zero inputs. Preserve them as separate curves; never average
        # or silently choose between independent repeated model states.
        if r['campaign']=='deep_normal_only':
            tag=r.get('tag','')
            inferred='full_grid' if tag.startswith('deep_grid_') else 'pilot' if tag.startswith('deep_pilot_') else 'diagnostic_smoke' if tag.startswith('smoke_deep_') else None
            if not inferred:raise RuntimeError('Unclassified deep campaign tag: '+tag)
            if r.get('track') and r['track']!=inferred:raise RuntimeError('Deep track conflicts with explicit tag')
            r={**r,'track':inferred}
        v=finite_auc(r['roc_auc']);key=tuple(r.get(k,'') for k in identity_fields)
        fk=key+(r['attack'],)
        if fk in fullkeys:raise RuntimeError(f'Duplicate exported AUC row {fk}')
        fullkeys.add(fk);group[key].append((ix,r,v))
        av=None;status='ARCHIVED_REFERENCE_UNAVAILABLE';archivepath=archive.relative_to(base).as_posix();archivesha=sha_file(archive);archivepointer='';archprecision='four-decimal';historical_score_hash=None
        if r['campaign']=='main_grid':
            av=arch.get((r['dataset'],r['probe'],r['seed'],r['knob'],float(r['level']),r['attack']))
            if av is not None:status='MATCH_ARCHIVED_ROUNDING' if f'{v:.4f}'==f'{av:.4f}' else 'NUMERIC_DIFFERENCE'
            backup=base/f'archived_reference/results_checkpoint_v4/{r["dataset"]}_step3_results.json'
            if backup.exists():
                if backup not in backupcache:backupcache[backup]=js(backup)['results']
                try:
                    bv=float(backupcache[backup][str(r['knob'])]['levels'][str(float(r['level']))]['seeds'][str(r['seed'])][r['attack']][r['probe']]['roc_auc'])
                    backupcomparisons.append({'dataset':r['dataset'],'probe':r['probe'],'seed':r['seed'],'knob':r['knob'],'level':r['level'],'attack':r['attack'],'new_auc':v,'official_submission_archived_auc_4dp':av,'backup_auc':bv,'backup_differs_from_official_submission':bv!=av,'new_matches_backup_4dp':f'{v:.4f}'==f'{bv:.4f}','new_matches_official_submission_4dp':f'{v:.4f}'==f'{av:.4f}' if av is not None else None,'backup_file':backup.relative_to(base).as_posix(),'backup_sha256':sha_file(backup),'role':'SEARCHABLE_BACKUP_NOT_CURRENT_PRODUCTION_BASELINE'})
                except KeyError:pass
        elif r['campaign'] in ['duration_controls','joint','omission']:
            condition=r.get('condition','')
            if r['campaign']=='duration_controls' and condition!='original':condition='K'+r['knob']+'_'+condition
            if r['campaign']=='joint':condition={'AB':'K1_then_K4','BA':'K4_then_K1'}.get(condition,condition)
            old=followup.get((r['campaign'],r['dataset'],r['probe'],r['seed'],float(r['level']),condition,r['attack']))
            if old:
                av,archivepath,archivesha,archivepointer,historical_score_hash,oldtraining=old;archprecision='unrounded_checkpoint'
                status='EXACT_NUMERIC' if v==av else 'NUMERIC_DIFFERENCE'
        elif r['campaign']=='deep_normal_only':
            reference_track='pilot' if r['track']=='pilot' else 'full_grid'
            old=deeprefs.get((r['dataset'],r['probe'],r['seed'],r['knob'],float(r['level']),r['attack'],reference_track))
            if old:
                av,archivepath,archivesha,archivepointer=old;archprecision='four-decimal'
                status='MATCH_ARCHIVED_ROUNDING' if f'{v:.4f}'==f'{av:.4f}' else 'NUMERIC_DIFFERENCE'
        elif r['campaign'] in ['R2_fine_sweep','R4_joint10']:
            lookup=(r['campaign'],r['dataset'],r['knob'],float(r['level']),r['seed'],r['probe'],r['attack']) if r['campaign']=='R2_fine_sweep' else (r['campaign'],r['dataset'],r['historical_key'],r['probe'],r['attack'])
            old=extra_refs.get(lookup)
            if old:
                av,archivepath,archivesha,archivepointer=old;archprecision='four-decimal'
                status='MATCH_ARCHIVED_ROUNDING' if f'{v:.4f}'==f'{av:.4f}' else 'NUMERIC_DIFFERENCE'
        if av is None and r.get('archived_auc_4dp'):
            # These values have no separately supplied per-seed archive lookup
            # in this portable input, so retain them as runner-reported only.
            status='RUNNER_REPORTED_REFERENCE_NOT_INDEPENDENTLY_RESOLVED'
        comparisons.append({'input_csv_line':ix,**{k:r.get(k,'') for k in identity_fields},'attack':r['attack'],'new_auc':v,'independent_archived_auc':av,'archive_precision':archprecision,'runner_reported_archived_auc_4dp':r.get('archived_auc_4dp',''),'signed_difference':v-av if av is not None else None,'absolute_difference':abs(v-av) if av is not None else None,'rounded_match':f'{v:.4f}'==f'{av:.4f}' if av is not None else None,'status':status,'archive_identity_file':archivepath,'archive_pointer':archivepointer,'archive_sha256':archivesha,'historical_score_hash_matches_exported_new_hash':historical_score_hash==r.get('score_sha256') if historical_score_hash else None})
        if args.scores_dir:
            path=args.scores_dir.resolve()/Path(r['file'])
            proof={'input_csv_line':ix,'file':r['file'],'dataset':r['dataset'],'probe':r['probe'],'attack':r['attack'],'status':'BLOCKED_FILE_MISSING'}
            if path.is_file():
                with np.load(path,allow_pickle=False) as npz:
                    yy=npz['y_true'];ss=npz['score'];auc=auc_from_rank(yy,ss)
                    lh=array_identity(yy);sh=array_identity(ss);fh=sha_file(path)
                    diff=abs(auc-v) if auc is not None else None
                    proof.update({'frames':len(yy),'positive_labels':int((yy==1).sum()),'score_sha256':sh,'label_sha256':lh,'file_sha256':fh,'score_raw_bytes_only_sha256':sha_bytes(np.ascontiguousarray(ss).tobytes()),'label_raw_bytes_only_sha256':sha_bytes(np.ascontiguousarray(yy).tobytes()),'array_hash_contract':'sha256(str((shape,str(dtype))).encode() + contiguous_array_bytes)','score_hash_match':sh==r['score_sha256'],'label_hash_match':lh==r['label_sha256'],'file_hash_match':fh==r['file_sha256'],'independent_rank_auc':auc,'runner_auc':v,'signed_difference':auc-v if auc is not None else None,'absolute_difference':diff,'bitwise_float_equal':auc==v,'numeric_tolerance':1e-12})
                    proof['status']='PASS' if diff is not None and diff<=1e-12 and proof['score_hash_match'] and proof['label_hash_match'] and proof['file_hash_match'] and len(yy)==int(r['frames']) and int((yy==1).sum())==int(r['positives']) else 'MISMATCH'
            scoreproof.append(proof)
            if proof['status']!='PASS':errors.append(proof)
            if len(scoreproof)%25==0:print(f'Independent complete-score AUC validation {len(scoreproof)}/{len(rows)}',flush=True)
    # Each attack gets equal weight, regardless of its frame count.
    macros=[];macro_index={}
    for key,values in sorted(group.items()):
        r=values[0][1];expected=4 if r['dataset']=='car_hacking' else 5
        if len({x[1]['attack'] for x in values})!=len(values):raise RuntimeError('Duplicate attack membership in macro')
        m={**dict(zip(identity_fields,key)),'n_attack_files':len(values),'expected_attack_files':expected,'attack_files':';'.join(sorted(x[1]['attack'] for x in values)),'attack_macro_auc':float(np.mean([x[2] for x in values])),'csv_lines':';'.join(str(x[0]) for x in values),'status':'PASS' if len(values)==expected else 'INCOMPLETE_ATTACK_MEMBERSHIP'}
        macros.append(m);macro_index[key]=m
    endpoints=[];curves=defaultdict(dict)
    for m in macros:
        if m['campaign'] in ['main_grid','deep_normal_only']:
            k=tuple(m[x] for x in ['campaign','dataset','probe','seed','knob','history_family','track'])
            lv=float(m['level'])
            if lv in curves[k]:raise RuntimeError('Ambiguous same-campaign level; no automatic reference substitution')
            curves[k][lv]=m
    for key,cv in sorted(curves.items()):
        q={**dict(zip(['campaign','dataset','probe','seed','knob','history_family','track'],key)),'observed_levels':sorted(cv),'missing_levels':sorted(LEVELS-set(cv))}
        if 0. in cv and 1. in cv and all(m['status']=='PASS' for m in [cv[0.],cv[1.]]):
            if cv[0.]['attack_files']!=cv[1.]['attack_files']:raise RuntimeError('Endpoint attack membership changed')
            diff=cv[1.]['attack_macro_auc']-cv[0.]['attack_macro_auc'];q.update(auc0=cv[0.]['attack_macro_auc'],auc1=cv[1.]['attack_macro_auc'],signed_delta=diff,E_absolute_endpoint=abs(diff),endpoint_status='PASS_SINGLE_SEED_ENDPOINT')
        else:q['endpoint_status']='INCOMPLETE_BASELINE_OR_ENDPOINT'
        if set(cv)==LEVELS and 0. in cv and all(x['status']=='PASS' for x in cv.values()):q.update(D_max_full_grid=max(abs(x['attack_macro_auc']-cv[0.]['attack_macro_auc']) for x in cv.values()),D_status='PASS_FULL_LEVEL_GRID')
        else:q.update(D_max_full_grid=None,D_status='INCOMPLETE_LEVEL_GRID')
        endpoints.append(q)
    # Controls retain their own campaign reference, never main-grid baselines.
    controlgroups=defaultdict(dict);controls=[]
    for m in macros:
        if m['campaign'] in ['duration_controls','joint','omission']:
            k=tuple(m[x] for x in ['campaign','dataset','probe','seed','knob']);cond=m['condition']
            if cond in controlgroups[k]:raise RuntimeError(f'Ambiguous control conditions {k} {cond}')
            controlgroups[k][cond]=m
    for key,cv in sorted(controlgroups.items()):
        q=dict(zip(['campaign','dataset','probe','seed','knob'],key));values={k:v['attack_macro_auc'] for k,v in cv.items()};q['conditions']=values;q['uncertainty_status']='INCOMPLETE_MULTI_SEED_NO_CI_OR_TEST'
        if key[0]=='joint' and set(['original','K1','K4','AB','BA'])<=set(cv):q.update(I_AB=values['K1']+values['K4']-values['AB']-values['original'],I_BA=values['K1']+values['K4']-values['BA']-values['original'],O_AB_minus_BA=values['AB']-values['BA'],status='PASS_SINGLE_SEED_ALGEBRA')
        elif key[0]=='duration_controls' and 'original' in values:q.update(contrasts_to_original={k:v-values['original'] for k,v in values.items() if k!='original'},restored_minus_operator=values['duration_normalized']-values['operator'] if set(['duration_normalized','operator'])<=set(values) else None,status='PASS_SINGLE_SEED_ALGEBRA')
        elif key[0]=='omission':q.update(contiguous_minus_random=values['contiguous']-values['random'] if set(['contiguous','random'])<=set(values) else None,baseline_status='INCOMPLETE_OWN_CAMPAIGN_BASELINE' if 'baseline' not in values else 'PRESENT',status='PASS_SINGLE_SEED_PAIRED_C_MINUS_R_ONLY')
        else:q['status']='INCOMPLETE_CONDITIONS'
        controls.append(q)
    protocols=js(base/'protocols/campaigns.json')['campaigns'];groups=[]
    mc={}
    for key,cv in curves.items():
        if key[0]=='main_grid':
            ck=(key[1],key[2],key[3],key[4])
            if ck in mc:raise RuntimeError('Multiple fresh tracks/families for same probe/seed/knob; choose no reference implicitly')
            mc[ck]=cv
    screens={};screenstatus={}
    for campaign in protocols:
        if campaign['campaign']!='R1_main_grid':continue
        ds=campaign['dataset'];ks=['1','2','4','5'] if ds=='car_hacking' else ['1','2','3','4','5'];seeds=list(map(str,campaign['seeds']))
        complete=all(0. in mc.get((ds,p,s,k),{}) and mc[(ds,p,s,k)][0.]['status']=='PASS' for p in PROBES for s in seeds for k in ks)
        screenstatus[ds]='COMPLETE_NEW_BASELINE_SCREEN' if complete else 'INCOMPLETE_ALL_BASELINE_KNOBS_SEEDS_PROBES'
        if complete:screens[ds]={p:float(np.mean([np.mean([mc[(ds,p,s,k)][0.]['attack_macro_auc'] for s in seeds]) for k in ks])) for p in PROBES}
    for campaign in protocols:
        if campaign['campaign']!='R1_main_grid':continue
        ds=campaign['dataset'];ks=['1','2','4','5'] if ds=='car_hacking' else ['1','2','3','4','5']
        for knob in ks:
            available=[e for e in endpoints if e['campaign']=='main_grid' and e['dataset']==ds and e['knob']==knob]
            pairs={(x['probe'],x['seed']) for x in available if x['endpoint_status']=='PASS_SINGLE_SEED_ENDPOINT'};expected={(p,str(s)) for p in PROBES for s in campaign['seeds']}
            missing=expected-pairs;full=not missing and all(x['D_status']=='PASS_FULL_LEVEL_GRID' for x in available)
            q={'dataset':ds,'knob':knob,'observed_endpoint_probe_seed_pairs':len(pairs),'expected_endpoint_probe_seed_pairs':len(expected),'missing_endpoint_probe_seed_pairs':len(missing),'observed_seeds':sorted({x['seed'] for x in available},key=int),'C_status':'NOT_APPLICABLE_K5_NO_TARGET_MAPPING' if knob=='5' else 'INCOMPLETE_PROTOCOL_MATRIX' if not full else 'INCOMPLETE_NEW_FULL_ELIGIBILITY_SCREEN','DR_status':'NOT_APPLICABLE_K5_NO_TARGET_MAPPING' if knob=='5' else 'INCOMPLETE_LEVEL_GRID_AND_SEED_PANEL' if not full else 'INCOMPLETE_NEW_FULL_ELIGIBILITY_SCREEN','new_screen_status':screenstatus[ds],'C':None,'DR':None,'reason':'Fresh results are not completed with archived observations or independent follow-up references.' if knob!='5' else 'NOT_APPLICABLE_K5_NO_TARGET_MAPPING'}
            if knob!='5' and full and ds in screens:
                eligible=[p for p in PROBES if screens[ds][p]>=.55];targets=[p for p in eligible if p in TARGETS[knob]];off=[p for p in eligible if p not in TARGETS[knob]]
                q.update(eligible=eligible,targets=targets,off_targets=off,threshold=.55)
                if not targets:q.update(C_status='UNDEFINED_NO_ELIGIBLE_TARGET',DR_status='UNDEFINED_NO_ELIGIBLE_TARGET')
                elif not off:q.update(C_status='UNDEFINED_NO_ELIGIBLE_OFF_TARGET',DR_status='UNDEFINED_NO_ELIGIBLE_OFF_TARGET')
                else:
                    ss=[]
                    for seed in map(str,campaign['seeds']):
                        e={};dm={}
                        for p in targets+off:
                            cv=mc[(ds,p,seed,knob)]
                            if len({x['attack_files'] for x in cv.values()})!=1:raise RuntimeError('Attack membership changed across full grid')
                            zero=cv[0.]['attack_macro_auc'];e[p]=abs(cv[1.]['attack_macro_auc']-zero);dm[p]=max(abs(cv[l]['attack_macro_auc']-zero) for l in LEVELS)
                        et=float(np.mean([e[p] for p in targets]));eo=float(np.mean([e[p] for p in off]));mt=float(np.mean([dm[p] for p in targets]));mo=float(np.mean([dm[p] for p in off]));dt=sum(dm.values());de=sum(e.values())
                        ss.append({'seed':seed,'E_T':et,'E_O':eo,'C':et-eo,'DR':sum(dm[p] for p in targets)/dt if dt>=.005 else None,'group_DR':mt/(mt+mo) if dt>=.005 else None,'endpoint_DR':sum(e[p] for p in targets)/de if de>=.005 else None,'endpoint_group_DR':et/(et+eo) if de>=.005 else None,'max_grid_total_response':dt,'endpoint_total_response':de})
                    q.update(C_status='PASS_FRESH_FULL_PANEL',DR_status='PASS_FRESH_FULL_LEVEL_GRID_AND_PANEL',per_seed=ss,C=seed_summary([x['C'] for x in ss]),DR=seed_summary([x['DR'] for x in ss if x['DR'] is not None]),group_DR=seed_summary([x['group_DR'] for x in ss if x['group_DR'] is not None]),endpoint_DR=seed_summary([x['endpoint_DR'] for x in ss if x['endpoint_DR'] is not None]),endpoint_group_DR=seed_summary([x['endpoint_group_DR'] for x in ss if x['endpoint_group_DR'] is not None]),interval_scope='pointwise t intervals across actual complete paired seeds; no multiplicity-adjusted claim')
            groups.append(q)
    archives={} if args.skip_archived else archived_recompute(base,out)
    if args.skip_followups:followups={'status':'NOT_INDEPENDENTLY_RECOMPUTED_EXPLICIT_SKIP'}
    else:
        from recompute_followups import recompute as recompute_followup_values
        followups=recompute_followup_values(base,out,args.followup_input)
        if followups.get('status')=='MISMATCH':errors.append({'followup_source_or_export_mismatch':True})
    writecsv(out/'independent_attack_comparisons.csv',comparisons);writecsv(out/'independent_macro_auc.csv',macros);writecsv(out/'independent_endpoint_responses.csv',endpoints)
    writecsv(out/'stale_backup_reference_comparison.csv',backupcomparisons)
    if scoreproof:writecsv(out/'independent_auc_validation.csv',scoreproof)
    largest=sorted([r for r in comparisons if r['absolute_difference'] is not None],key=lambda r:r['absolute_difference'],reverse=True)[:10]
    changed=sha_file(inp)!=input_sha
    result={'status':'MISMATCH' if errors else 'INPUT_CHANGED_RERUN_REQUIRED' if changed else 'PARTIAL_RECOMPUTATION_COMPLETE_FULL_PROTOCOL_INCOMPLETE','independent_of_training_runner':True,'imports_src_or_training_code':False,'input_csv':inp.relative_to(base).as_posix() if inp.is_relative_to(base) else str(inp),'input_sha256':input_sha,'input_changed_during_execution':changed,'new_per_attack_rows':len(rows),'new_logical_condition_macro_rows':len(macros),'comparison_status_counts':dict(Counter(x['status'] for x in comparisons)),'macro_membership_statuses':dict(Counter(x['status'] for x in macros)),'new_endpoint_rows':endpoints,'new_group_C_DR':groups,'same_campaign_controls':controls,'largest_10_archive_differences':largest,'score_validation':{'requested':bool(args.scores_dir),'status_counts':dict(Counter(x['status'] for x in scoreproof)),'rows':len(scoreproof),'max_absolute_auc_difference':max((x.get('absolute_difference',0.) or 0. for x in scoreproof),default=None),'numeric_tolerance':1e-12,'method':'Mann-Whitney average ranks with half credit for ties; no sklearn or training runner','complete_labels_and_scores_required':True},'algebra_sanity_checks':sanity,'archived_recomputation':archives,'elapsed_seconds':time.time()-start,'scope':'New raw AUCs -> equal attack macro -> paired signed Delta/E. Missing levels, seeds or panels never become a full C/DR or significance PASS. Archived arithmetic is separately labelled; it is not new training.'}
    result['independently_resolved_followup_sources']=followup_sources
    result['followup_recomputation']=followups
    result['stale_backup_reference_comparison']={'rows':len(backupcomparisons),'backup_differs_from_official_submission':sum(x['backup_differs_from_official_submission'] for x in backupcomparisons),'new_matches_backup_4dp':sum(x['new_matches_backup_4dp'] for x in backupcomparisons),'new_matches_official_submission_4dp':sum(x['new_matches_official_submission_4dp'] for x in backupcomparisons),'role':'Backups are provenance evidence; official-submission frozen auc_inputs is the scientific comparison baseline.'}
    writejson(out/'independent_recomputation.json',result)
    report=base/'reports/independent_recomputation_report.md';report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(f'''# 独立指标复算

状态：`{result['status']}`。本脚本只读取新的逐攻击 AUC 和可选完整 NPZ，独立于训练 runner，不导入 `src` 或 sklearn。输入 SHA-256：`{input_sha}`；执行期间输入是否变化：{changed}。

本次读取 {len(rows)} 条新 per-attack AUC，形成 {len(macros)} 条等权 attack-macro 条件记录。逐攻击比较状态：`{json.dumps(result['comparison_status_counts'],ensure_ascii=False)}`。每条签名差、绝对差、来源指针及精度见 `audit/independent_attack_comparisons.csv`。新宏平均与端点 signed Δ/E 见 `independent_macro_auc.csv` / `independent_endpoint_responses.csv`。最大差异列表在 JSON 中；归档四位匹配不等于逐帧、模型状态或高精度历史 AUC 完全相同。

可选完整分数检验：请求={bool(args.scores_dir)}；状态计数=`{json.dumps(result['score_validation']['status_counts'])}`；实际完整 NPZ 条数={len(scoreproof)}；独立 Mann–Whitney 平均秩 AUC 与 runner 的最大绝对差={result['score_validation']['max_absolute_auc_difference']}。数值容差固定为 1e-12；没有为对齐结果扩大容差。文件 SHA、按 shape/dtype/bytes 约定的数组 SHA、帧数与标签正例数逐项记录在 `independent_auc_validation.csv`。未提供分数文件时核心包仍可重算 AUC→macro→Δ/E，但不能声称本次重新从完整预测算出 AUC。

新 C/DR 完整计算的 levels/seeds/panel 不足，逐 dataset/knob 明确标记 INCOMPLETE；K5 无预定义 target，标 NOT_APPLICABLE。没有从历史归档或独立 follow-up 拼入缺失条件。单 seed duration / joint / contiguous-minus-random 可以作代数核对，未产生 seed CI、p/q 或全协议稳健性通过结论。omission 未跑自己的 baseline 时不借用 main-grid baseline。

当前投稿的 per-attack 比较基线是冻结 `archived_reference/supplementary/october_evidence/eligibility_sensitivity/auc_inputs.csv`。搜索发现的旧 `results_checkpoint_v4` 备份只作来源对照，结果见 `stale_backup_reference_comparison.csv`：{len(backupcomparisons)} 条可比较行中，{result['stale_backup_reference_comparison']['backup_differs_from_official_submission']} 条旧备份值与当前投稿值不同；新结果对旧备份四位匹配 {result['stale_backup_reference_comparison']['new_matches_backup_4dp']} 条，对当前投稿四位匹配 {result['stale_backup_reference_comparison']['new_matches_official_submission_4dp']} 条。不能把错用备份参照造成的差异归因于新拟合。

归档独立复算另外保存于 `audit/archived_recomputation/`：eligibility/gate 与 endpoint-group 脚本处理的是旧投稿归档，不是新训练。其子状态和数值比较数见 `independent_recomputation.json.archived_recomputation`。新结果、旧 12 selected fits/50 archived AUC 首轮评分审计，以及当前 18 项源 hash 验证保持三个不同层次。

校验器的早期修正记录在 `audit/validator_correction_receipt.json`：初版把 raw-bytes-only SHA 与含 shape/dtype 的数组身份 SHA 混比，文件 SHA 和秩 AUC 已相符。修正的是校验器编码，模型/预测未因此修改；初版诊断 CSV 保留。

使用：在解压核心包任意工作目录执行 `python /absolute/path/to/core/scripts/independent_recompute.py`。完整本地 score 档案可加 `--scores-dir /absolute/path/to/local_full_archive`；目录内须保留 CSV 的相对 `runs/...` 路径。只交付诊断抽样不能用于重算这些完整攻击 AUC。依赖为 Python、NumPy、SciPy，版本取 `environment/` 锁定记录。
''',encoding='utf8')
    print(json.dumps({k:result[k] for k in ['status','new_per_attack_rows','new_logical_condition_macro_rows','comparison_status_counts','macro_membership_statuses','score_validation','elapsed_seconds']},ensure_ascii=False,indent=2))
    return 1 if errors or changed else 0
if __name__=='__main__':raise SystemExit(main())
