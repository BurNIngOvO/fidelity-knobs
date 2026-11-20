"""Independently verify complete NEW followup arrays, without detector imports.

The normal hook invocation verifies all frozen CSV rows and declared protocols:
  python verify_followup_full_scores.py --base STAGING --scores-dir ORIGINAL --out-dir OUT
Use --plan for metadata only, or --smoke 3 for three prespecified real arrays.
Neither plan nor smoke can produce the full PASS status. No model is loaded,
scored or fitted, and all writes are confined to --out-dir.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import argparse,ast,csv,hashlib,io,json,math,os,sys,time,traceback
import numpy as np
from live_io import read_bytes,open_shared_read

BASE=Path(__file__).resolve().parents[1]
FOLDERS={'duration':'02_duration','interaction':'03_interaction','precision':'02_duration/precision_sensitivity','omission':'05_omission'}
ATOL=1e-12  # arithmetic agreement only; no alteration of scientific thresholds

def require(ok,reason):
    if not ok:raise ValueError(reason)
def sha(path):
    h=hashlib.sha256()
    with open_shared_read(path) as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def blobsha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return blobsha(json.dumps(x,sort_keys=True).encode())
def table(p,rs):
    if not rs:return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def norm(x):return str(x).replace('\\','/').lower()
def inside(root,value):
    # Absolute original ROOT paths are provenance, never implicit file authority.
    q=Path(value)
    q=q.resolve() if q.is_absolute() else (root/q).resolve()
    require(q.is_relative_to(root),'Path escapes explicit root: '+str(value));return q
def array_hash(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a);h.update(str((a.shape,str(a.dtype))).encode());h.update(memoryview(a).cast('B'))
    return h.hexdigest()
def tie_group_u(y,s):
    require(y.ndim==s.ndim==1 and y.shape==s.shape,'Labels and scores must be equal complete 1D vectors')
    require(s.dtype.kind in 'buif' and np.isfinite(s).all(),'Scores are not finite real numeric values')
    require(np.isin(y,[0,1]).all(),'Labels are not binary 0/1')
    n1=int(np.count_nonzero(y));n0=len(y)-n1;require(n0>0 and n1>0,'Single-class AUROC is undefined; never fill from archive')
    denominator=2*n1*n0;require(denominator<np.iinfo(np.int64).max,'Integer pair counts exceed int64 implementation bound')
    order=np.argsort(s,kind='stable');ordered=s[order]
    starts=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
    sizes=np.diff(np.r_[starts,len(y)]);positive=np.add.reduceat((y[order]==1).astype(np.int64),starts)
    negative=sizes-positive;below=np.cumsum(negative,dtype=np.int64)-negative
    numerator=int(np.sum(positive*(2*below+negative),dtype=np.int64))
    require(0<=numerator<=denominator,'Integer-U count outside mathematical bounds')
    return dict(independent_auc=numerator/denominator,twice_u_integer=numerator,twice_pairs_integer=denominator,
                frames=len(y),positive_frames=n1,negative_frames=n0,tie_groups=len(starts))

class Audit:
    def __init__(self,base,scores,out):
        self.base=base;self.scores=scores;self.out=out;self.meta={};self.sources={};self.protocols={};self.execs={}
        self.models={};self.physical={};self.logical=[];self.identity_errors=[];self.missing=[];self.array_errors=[]
        self._missing=set();self._model_done={};self._input_done={};self._test_done={};self.input_proofs=[]
        self.csvpath=base/'rerun_summaries/followup_per_attack_auc.csv'
        self.raw=read_bytes(self.csvpath);self.inputsha=blobsha(self.raw)
        self.rows=list(csv.DictReader(io.StringIO(self.raw.decode('utf-8-sig'))))
        self.config=self.json(base/'protocols/followup_control_config.json')
        self.omission=self.json(base/'protocols/followup_omission_config.json')
        self.env=self.json(base/'environment/environment.json')
        inv=base/'inventory/source_files.csv';ib=read_bytes(inv);self.bind(inv,ib)
        self.inventory={norm(r['source_path']):r for r in csv.DictReader(io.StringIO(ib.decode('utf-8-sig')))}
        self.main_source=base/'source_snapshot/current/src/step3/main.py'
        self.common_source=base/'source_snapshot/current/src/step3/revision_followup/common.py'
        main=self.source(self.main_source);common=self.source(self.common_source)
        self.train_source_sha=blobsha(main)
        fn=next(n for n in ast.parse(main).body if isinstance(n,ast.FunctionDef) and n.name=='train_all_baselines')
        mapping=next(n.value for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='specifications' for t in n.targets))
        self.classes={ast.literal_eval(k):'step2.main.'+v.elts[0].id for k,v in zip(mapping.keys,mapping.values)}
        self.random=next(ast.literal_eval(n.value) for n in ast.parse(common).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RANDOM_PROBES' for t in n.targets))
        self.wrapper_sha=blobsha(self.source(base/'scripts/run_followup_protocols.py'))

    def bind(self,p,b):
        p=p.resolve();h=blobsha(b)
        if p in self.meta:require(self.meta[p]['sha256']==h,'Metadata changed between reads: '+str(p))
        self.meta[p]=dict(sha256=h,bytes=len(b))
        return h
    def source(self,p):
        p=p.resolve()
        if p not in self.sources:
            b=read_bytes(p);self.sources[p]=dict(sha256=blobsha(b),bytes=len(b),blob=b)
        return self.sources[p]['blob']
    def json(self,p):
        p=p.resolve()
        if p not in self.meta or 'value' not in self.meta[p]:
            b=read_bytes(p);h=self.bind(p,b);v=json.loads(b.decode('utf-8-sig'));self.meta[p]['value']=v
            snapshot=self.out/'metadata_snapshots'/(h+'.json')
            if not snapshot.exists():snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_bytes(b)
        return self.meta[p]['value']
    def lines(self,p,expected):
        p=p.resolve()
        if p not in self.meta or 'lines' not in self.meta[p]:
            b=read_bytes(p);require(self.bind(p,b)==expected,'Checkpoint snapshot hash mismatch')
            ls=b.decode('utf-8-sig').splitlines();data={i:json.loads(v) for i,v in enumerate(ls,1) if v.strip()}
            require(len(data)==len({r['key'] for r in data.values()}),'Duplicate trial keys in immutable checkpoint')
            self.meta[p]['lines']=data;self.meta[p]['keys']={r['key']:r for r in data.values()}
        require(self.meta[p]['sha256']==expected,'Conflicting checkpoint CSV source binding')
        return self.meta[p]['lines'],self.meta[p]['keys']
    def src_binding(self,value,expected):
        item=self.inventory.get(norm(value))
        if item:
            p=inside(self.base,item['snapshot_path']);require(item['sha256']==expected,'FREEZE vs inventoried source hash mismatch')
            require(blobsha(self.source(p))==expected,'Frozen source snapshot bytes differ');return
        # Precision also freezes its own NEW duration parent checkpoint/tables.
        normalized=str(value).replace('\\','/')
        if '/runs/' in normalized and '/followups/' in normalized:
            p=inside(self.scores,'runs/'+normalized.split('/runs/',1)[1]);b=read_bytes(p)
            require(self.bind(p,b)==expected,'New same-run precision-parent dependency changed');return
        raise ValueError('Unresolved FREEZE source; no arbitrary absolute-path fallback: '+str(value))
    def follow(self,run):return self.scores/'runs'/run/'followups'
    def protocol(self,run,stage,ds):
        k=run,stage,ds
        if k in self.protocols:return self.protocols[k]
        require(stage in FOLDERS,'Unknown followup campaign '+stage)
        follow=self.follow(run);fr=self.json(follow/FOLDERS[stage]/ds/'FREEZE.json')
        require(canonical({f:fr[f] for f in ['protocol','inputs','sources','environment']})==fr['signature'],'FREEZE signature invalid')
        require(fr['inputs']['dataset']==ds and fr['protocol']['dataset']==ds,'FREEZE dataset mismatch')
        if stage in ['duration','interaction']:
            require(fr['protocol']['stage']==stage and fr['protocol']['config']==self.config,'Control protocol/config differs')
        elif stage=='omission':require(fr['protocol']['config']==self.omission,'Omission protocol/config differs')
        else:
            spec=self.config['duration']['datasets'][ds]
            require(fr['protocol']['stage']=='precision_sensitivity' and fr['protocol']['spec']==spec,'Precision protocol differs')
            require(fr['protocol']['seeds']==self.config['seeds'][:spec['n_seeds']] and fr['protocol']['levels']==self.config['duration']['levels'],'Precision configured seed/levels differ')
            parent=self.json(follow/'02_duration'/ds/'FREEZE.json')
            require(fr['protocol']['reference_freeze']==parent['signature'],'Precision parent is not same-run duration freeze')
        for p,h in fr['sources'].items():self.src_binding(p,h)
        for f,ek in [('numpy','numpy'),('scipy','scipy'),('sklearn','scikit-learn')]:
            require(fr['environment'][f]==self.env['packages'][ek],'Historical environment identity differs: '+f)
        require(fr['environment']['python']==self.env['python'].split()[0],'Historical Python version differs')
        cfg=self.base/'protocols'/('followup_omission_config.json' if stage=='omission' else 'followup_control_config.json')
        cfgsha=sha(cfg)
        manifests=[];complete_manifest=False
        for p in (follow/'execution_manifests').glob(stage+'_*.json'):
            ex=self.json(p);i=ex['identity']
            if ds not in i['datasets']:continue
            require(i['stage']==stage and i['config_sha256']==cfgsha and i['wrapper_sha256']==self.wrapper_sha,'Execution identity/config/wrapper mismatch')
            require(i['production_train_source_sha256']==self.train_source_sha and i['score_storage']=='all','Production trainer/storage identity differs')
            require(i['numpy']==fr['environment']['numpy'],'Execution numpy differs from FREEZE');manifests.append(str(p))
            complete_manifest |= ex.get('status')=='COMPLETE'
        require(manifests,'No actual execution manifest for followup dataset')
        dm=self.json(self.scores/'runs'/run/'data'/ds/'manifest.json')
        require(dm['training_sha256']==fr['inputs']['training_sha256'] and dm['tests']==fr['inputs']['tests'],'Followup input/test manifest differs from actual processed source cache')
        self.protocols[k]=dict(freeze=fr,config_sha256=cfgsha,execution_manifests=manifests,execution_complete=complete_manifest,main_manifest=dm)
        return self.protocols[k]
    def model(self,run,stage,ds,probe,origin,originrow,mapping,proto):
        folder=self.follow(run)/'artifacts'/stage/ds/hashlib.sha256(origin.encode()).hexdigest()[:20]/probe
        fp=folder/'fit.json';sp=folder/'score_proofs.json'
        require(inside(self.scores,mapping['fit_file'])==fp and inside(self.scores,mapping['score_proofs'])==sp,'Physical model pointer is not canonical origin')
        fit=self.json(fp);i=fit['identity'];model=inside(self.scores,fit['model_file'])
        require(model==folder/'model.joblib','Model path not bound to physical fit')
        require(canonical(i)==fit['identity_sha256'] and fit['actual_new_fit'] is True,'Saved actual-fit identity digest invalid')
        require((i['stage'],i['dataset'],i['probe'],i['source_key'],i['seed'])==(stage,ds,probe,origin,originrow['seed']),'Model source/probe/seed identity differs')
        require(i['full_training_sha256']==originrow['training_sha256'],'Model full input does not match origin checkpoint')
        require(i['fixed_test_manifest']==proto['freeze']['inputs']['tests'],'Model fixed test input manifest differs')
        require(i['config_sha256']==proto['config_sha256'] and i['wrapper_sha256']==self.wrapper_sha and i['production_train_all_baselines_sha256']==self.train_source_sha,'Model protocol/trainer source drift')
        require(fit['model_sha256']==mapping['model_sha256'],'Model SHA differs between trial and fit record')
        require(fit['model_config']['class']==self.classes[probe],'Model class is not declared production probe class')
        clsfile=self.base/'source_snapshot/current/src/step2/main.py'
        require(fit['model_config']['class_source_sha256']==blobsha(self.source(clsfile)),'Model class source changed')
        if probe in self.random:require(fit['model_config']['simple_attributes'].get('random_state')==i['seed'],'Random probe constructor seed differs')
        if not model.is_file():raise FileNotFoundError('Saved physical model missing: '+str(model))
        require(model.stat().st_size==fit['model_bytes'],'Saved model asset size differs')
        record=dict(fit_path=fp,fit=fit,model_path=model,proof_path=sp,proofs=self.json(sp),run_id=run,stage=stage,dataset=ds,probe=probe)
        if str(fp) in self.models:require(self.models[str(fp)]['fit']==fit,'Conflicting physical fit references')
        self.models[str(fp)]=record;return record
    def expected(self,runs):
        expected=set()
        attacks=self.omission['expected_attacks']
        for run in runs:
            for stage in ['duration','interaction','precision']:
                cfgstage='duration' if stage=='precision' else stage
                for ds,spec in self.config[cfgstage]['datasets'].items():
                    for seed in self.config['seeds'][:spec['n_seeds']]:
                        trials=[] if stage=='precision' else [(0.,'original')]
                        for level in self.config[cfgstage]['levels']:
                            if stage=='duration':trials += [(level,f'K{k}_{v}') for k in spec['knobs'] for v in ['operator','duration_only','duration_normalized']]
                            elif stage=='precision':trials += [(level,f'K{k}_relative_normalized') for k in spec['knobs']]
                            else:
                                a,b=spec['pair'];trials += [(level,c) for c in [f'K{a}',f'K{b}',f'K{a}_then_K{b}',f'K{b}_then_K{a}']]
                        for level,condition in trials:
                            trial=f'{seed}|{level:.4f}|{condition}'
                            expected.update((run,stage,ds,trial,p,a) for p in spec['probes'] for a in attacks[ds])
            for ds in self.omission['datasets']:
                for seed in self.omission['seeds']:
                    for level,condition in [(0.,'baseline')]+[(l,c) for l in self.omission['levels'] for c in ['random','contiguous']]:
                        trial=f's{seed}_{condition}_p{level:g}'
                        expected.update((run,'omission',ds,trial,p,a) for p in self.omission['probes'] for a in attacks[ds])
        return expected
    def build(self):
        expected=self.expected({r['run_id'] for r in self.rows});seen=set()
        for line,r in enumerate(self.rows,2):
            ident=tuple(r[k] for k in ['run_id','campaign','dataset','trial_key','probe','attack'])
            try:
                require(ident not in seen,'Duplicate logical CSV row');seen.add(ident)
                require(ident in expected,'Row not in unchanged declared followup protocol')
                run,stage,ds,trial,probe,attack=ident;proto=self.protocol(run,stage,ds)
                snap=inside(self.base,r['source_file']);lines,bykey=self.lines(snap,r['source_sha256'])
                cp=lines[int(r['source_jsonl_line'])]
                require((cp['key'],cp['seed'],float(cp['level']),cp['condition'])==(trial,int(r['seed']),float(r['level']),r['condition']),'CSV vs checkpoint condition identity differs')
                require(cp['freeze']==proto['freeze']['signature'] and cp['training_sha256']==r['training_sha256'],'Checkpoint freeze/input identity differs')
                res=cp['results'][probe];v=float(r['roc_auc']);require(math.isfinite(v) and 0<=v<=1,'Invalid fresh AUC; no clipping or historical fill')
                require(v==float(res['per_attack'][attack]) and float(r['recorded_macro_auc'])==float(res['auc']),'Fresh AUC not the pointed checkpoint scalar')
                require(set(res['per_attack'])==set(proto['freeze']['inputs']['tests']),'Incomplete checkpoint attack membership')
                require(abs(float(np.mean(list(res['per_attack'].values())))-float(res['auc']))<=1e-14,'Checkpoint equal-attack macro differs')
                require(res['score_sha256'][attack]==r['score_sha256'] and res['training_dependency_sha256']==r['training_dependency_sha256'],'CSV effective input/score identity differs')
                origin=res['source_key'];require(origin==r['model_source_key'] and str(res['cache_hit'])==r['cache_hit'],'Cache-origin export differs')
                desired=self.json(self.follow(run)/'artifacts'/stage/ds/hashlib.sha256(trial.encode()).hexdigest()[:20]/'trial_audit.json')
                require((desired['stage'],desired['dataset'],desired['source_key'],desired['seed'])==(stage,ds,trial,int(r['seed'])),'Desired trial audit identity differs')
                require(desired['full_training_sha256']==r['training_sha256'] and desired['actual_fit_hook']=='common.train_all_baselines' and desired['preserved_production_cache'] is True,'Desired full input/capture contract differs')
                mapping=desired['models'][probe]
                require(mapping['source_key']==origin and mapping['cache_hit']==res['cache_hit'] and mapping['training_dependency_sha256']==res['training_dependency_sha256'],'Desired/origin effective input cache proof differs')
                ocp=bykey[origin];ores=ocp['results'][probe]
                require(ores['source_key']==origin and ores['cache_hit'] is False and ores['training_dependency_sha256']==res['training_dependency_sha256'],'Origin is not a real first fitted-input evaluation')
                require(ores['per_attack']==res['per_attack'] and ores['score_sha256']==res['score_sha256'],'Cache alias does not reuse exact complete scores')
                if probe in self.random:require(ocp['seed']==int(r['seed']),'Random-probe cache alias crosses seeds')
                oa=self.json(self.follow(run)/'artifacts'/stage/ds/hashlib.sha256(origin.encode()).hexdigest()[:20]/'trial_audit.json')
                require((oa['stage'],oa['dataset'],oa['source_key'],oa['seed'])==(stage,ds,origin,ocp['seed']),'Physical origin trial audit identity differs')
                require(oa['full_training_sha256']==ocp['training_sha256'],'Origin trial full input differs')
                om=oa['models'][probe]
                require(om['source_key']==origin and om['cache_hit'] is False and om['training_dependency_sha256']==res['training_dependency_sha256'],'Origin actual-fit cache proof differs')
                require(all(om[f]==mapping[f] for f in ['fit_file','score_proofs','model_sha256']),'Alias does not reference origin physical fit')
                model=self.model(run,stage,ds,probe,origin,ocp,mapping,proto)
                proof=model['proofs'][attack]
                if not proof.get('score_file'):raise FileNotFoundError('Only hashes were saved; no complete NPZ for '+str(ident))
                path=inside(self.scores,proof['score_file'])
                require(path==model['model_path'].parent/('score_'+hashlib.sha256(attack.encode()).hexdigest()[:16]+'.npz'),'Score path not canonical physical model/attack')
                require(proof['attack']==attack and proof['score_sha256']==r['score_sha256'] and proof['nonfinite_scores']==0,'Captured score proof identity differs')
                if not path.is_file():raise FileNotFoundError('Complete NPZ missing: '+str(path))
                require(path.stat().st_size==proof['bytes'],'Complete score NPZ size differs')
                test=proto['freeze']['inputs']['tests'][attack]
                require(proof['frames']==test['frames'] and proof['positive_frames']==test['positive_frames'] and proof['negative_frames']==test['frames']-test['positive_frames'],'Frame/positive coverage differs from fixed test manifest')
                signature=(proof['file_sha256'],proof['score_sha256'],proof['label_sha256'],proof['frames'],proof['positive_frames'],v,str(model['fit_path']))
                if str(path) in self.physical:require(self.physical[str(path)]['signature']==signature,'Conflicting references to same physical full-score file')
                else:self.physical[str(path)]=dict(path=path,proof=proof,auc=v,model=model,run_id=run,dataset=ds,attack=attack,signature=signature)
                self.logical.append(dict(csv_line=line,identity='|'.join(ident),file=path.relative_to(self.scores).as_posix(),physical_path=str(path),
                    model_file=model['fit']['model_file'],roc_auc=v,cache_hit=res['cache_hit'],desired_training_sha256=r['training_sha256'],
                    physical_training_sha256=model['fit']['identity']['full_training_sha256'],training_dependency_sha256=r['training_dependency_sha256']))
            except FileNotFoundError as e:
                if str(e) not in self._missing:self._missing.add(str(e));self.missing.append(dict(csv_line=line,identity=list(ident),error=str(e)))
            except Exception as e:self.identity_errors.append(dict(csv_line=line,identity=list(ident),error=str(e),type=type(e).__name__))
        missing=expected-seen;extra=seen-expected
        self.coverage=dict(expected_logical_attack_rows=len(expected),observed_logical_attack_rows=len(seen),missing_logical_attack_rows=len(missing),
            unexpected_logical_attack_rows=len(extra),complete=bool(expected) and not missing and not extra,missing_key_sample=[list(x) for x in sorted(missing)[:40]],
            observed_by_campaign=dict(Counter(r['campaign'] for r in self.rows)),expected_by_campaign=dict(Counter(x[1] for x in expected)),
            observed_execution_manifests_complete=all(p['execution_complete'] for p in self.protocols.values()))
        self.coverage['complete'] &= self.coverage['observed_execution_manifests_complete']

    def model_bytes(self,model):
        p=model['model_path']
        if str(p) not in self._model_done:
            before=p.stat();actual=sha(p);require(actual==model['fit']['model_sha256'],'Saved model file SHA changed')
            after=p.stat();require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Model changed during SHA read')
            self._model_done[str(p)]=actual
    def actual_inputs(self,run,ds,attack):
        proto=self.protocols[next(k for k in self.protocols if k[0]==run and k[2]==ds)]
        dm=proto['main_manifest'];folder=self.scores/'runs'/run/'data'/ds
        if (run,ds) not in self._input_done:
            paths=[folder/('train_'+k+'.npy') for k in ['ts','ids','dlc','pay']]
            arrays=[np.load(p,mmap_mode='r',allow_pickle=False) for p in paths];actual=array_hash(*arrays)
            require(actual==dm['training_sha256'],'Actual processed base training cache differs')
            self.input_proofs.append(dict(run_id=run,dataset=ds,kind='base_training',array_sha256=actual,frames=len(arrays[0])))
            self._input_done[run,ds]=actual;del arrays
        if (run,ds,attack) not in self._test_done:
            paths=[folder/attack/(k+'.npy') for k in ['ts','ids','pay','labels']]
            arrays=[np.load(p,mmap_mode='r',allow_pickle=False) for p in paths];actual=array_hash(*arrays);labels=arrays[-1]
            require(actual==dm['tests'][attack]['sha256'],'Actual complete processed test stream differs')
            record=dict(run_id=run,dataset=ds,attack=attack,kind='complete_test',array_sha256=actual,label_sha256=array_hash(labels),frames=len(labels))
            require(record['frames']==dm['tests'][attack]['frames'],'Actual test input length differs')
            self._test_done[run,ds,attack]=record;self.input_proofs.append(record);del arrays
        return self._test_done[run,ds,attack]
    def verify_array(self,a):
        p=a['path'];proof=a['proof'];self.model_bytes(a['model']);test=self.actual_inputs(a['run_id'],a['dataset'],a['attack'])
        before=p.stat();actual=sha(p);require(actual==proof['file_sha256'],'Complete NPZ file SHA differs')
        with np.load(p,allow_pickle=False) as z:require(set(z.files)=={'y_true','score'},'Unexpected full-score NPZ array schema');y=z['y_true'];s=z['score']
        require(array_hash(y)==proof['label_sha256']==test['label_sha256'],'NPZ complete labels differ from actual fixed test stream')
        require(array_hash(s)==proof['score_sha256'],'NPZ complete score array SHA differs')
        u=tie_group_u(y,s)
        for field in ['frames','positive_frames','negative_frames']:require(u[field]==proof[field],'Complete NPZ count differs: '+field)
        require(abs(u['independent_auc']-a['auc'])<=ATOL,'Independent integer-U AUROC differs from fresh checkpoint')
        after=p.stat();require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'NPZ changed during complete verification')
        return dict(file=p.relative_to(self.scores).as_posix(),file_sha256=actual,score_sha256=proof['score_sha256'],label_sha256=proof['label_sha256'],
            producer_auc=a['auc'],absolute_auc_difference=abs(u['independent_auc']-a['auc']),model_file=a['model']['fit']['model_file'],
            model_sha256=a['model']['fit']['model_sha256'],**u,status='PASS_COMPLETE_PHYSICAL_SCORE_FILE')

def run(args):
    base=args.base.resolve();scores=(args.scores_dir or base).resolve();out=(args.out_dir or base/'audit/followup_full_scores').resolve()
    require(not out.is_relative_to(scores/'runs'),'Verifier output must not enter original run assets')
    out.mkdir(parents=True,exist_ok=True);require(not (out/'summary.json').exists(),'Use a fresh out-dir; earlier validation evidence is preserved')
    started=time.monotonic();a=Audit(base,scores,out);a.build()
    (out/('input_snapshot.'+a.inputsha[:16]+'.csv')).write_bytes(a.raw)
    planned=[dict(file=x['path'].relative_to(scores).as_posix(),file_sha256=x['proof']['file_sha256'],score_sha256=x['proof']['score_sha256'],label_sha256=x['proof']['label_sha256'],
        frames=x['proof']['frames'],producer_auc=x['auc'],model_file=x['model']['fit']['model_file'],model_sha256=x['model']['fit']['model_sha256']) for x in a.physical.values()]
    save(out/'physical_score_plan.json',planned);table(out/'logical_score_plan.csv',a.logical)
    selected=list(a.physical.values())
    if args.plan:selected=[]
    elif args.smoke:
        chosen=[]
        # Prespecified identity-only selection: one file per dataset, preferring
        # a legal cache alias. No AUC/reference value participates in selection.
        for ds in ['car_hacking','mirgu','road']:
            candidates=[r for r in a.logical if a.physical[r['physical_path']]['dataset']==ds]
            candidates.sort(key=lambda r:(not r['cache_hit'],r['csv_line']))
            if candidates:chosen.append(a.physical[candidates[0]['physical_path']])
        for x in selected:
            if len(chosen)>=args.smoke:break
            if x not in chosen:chosen.append(x)
        selected=chosen[:args.smoke]
    save(out/'selected_validation_plan.json',dict(mode='PLAN' if args.plan else 'SMOKE' if args.smoke else 'FULL',
        input_sha256=a.inputsha,files=[x['path'].relative_to(scores).as_posix() for x in selected],selection_uses_auc=False))
    sanity=[]
    for y,s,expected in [([0,1],[1.,1.],.5),([0,1],[0.,1.],1.),([0,1],[1.,0.],0.),([0,0,1,1],[0.,1.,1.,2.],.875)]:
        u=tie_group_u(np.asarray(y),np.asarray(s));require(u['independent_auc']==expected,'Independent rank sanity failed');sanity.append(dict(expected=expected,actual=u['independent_auc']))
    verified=[]
    if not a.identity_errors and not a.missing:
        for x in selected:
            try:verified.append(a.verify_array(x))
            except FileNotFoundError as e:a.missing.append(dict(file=str(x['path']),error=str(e)))
            except Exception as e:a.array_errors.append(dict(file=str(x['path']),error=str(e),type=type(e).__name__))
    changed=blobsha(read_bytes(a.csvpath))!=a.inputsha
    for p,info in a.meta.items():
        if sha(p)!=info['sha256']:a.identity_errors.append(dict(file=str(p),error='Bound metadata changed during validation'))
    for p,info in a.sources.items():
        if sha(p)!=info['sha256']:a.identity_errors.append(dict(file=str(p),error='Frozen production source changed during validation'))
    if changed:a.identity_errors.append(dict(error='Input CSV changed during execution'))
    paths={r['file'] for r in verified};validated_logical=sum(r['file'] in paths for r in a.logical)
    errors=a.missing or a.identity_errors or a.array_errors
    status='INCOMPLETE_OR_MISMATCH_FOLLOWUP_FULL_SCORES' if errors else 'PLAN_ONLY_NOT_RUN' if args.plan else 'SMOKE_PASS_PARTIAL_NOT_FULL' if args.smoke else 'INCOMPLETE_DECLARED_PROTOCOL_COVERAGE' if not a.coverage['complete'] else 'PASS_COMPLETE_FRESH_FOLLOWUP_FULL_SCORES'
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),status=status,verifier_sha256=sha(Path(__file__)),
        base=str(base),scores_dir=str(scores),input_sha256=a.inputsha,input_changed_during_execution=changed,
        logical_attack_rows=len(a.rows),metadata_bound_logical_attack_rows=len(a.logical),validated_logical_attack_rows=validated_logical,
        physical_score_files=len(a.physical),validated_physical_score_files=len(verified),physical_model_files=len(a.models),validated_model_files=len(a._model_done),
        missing_assets=a.missing,identity_errors=a.identity_errors,array_errors=a.array_errors,new_fits=0,no_archived_auc_fills=True,
        production_modules_imported=False,models_loaded=False,model_score_calls=0,declared_protocol_coverage=a.coverage,
        maximum_independent_auc_difference=max((r['absolute_auc_difference'] for r in verified),default=None),arithmetic_tolerance=ATOL,
        scope='Only frozen fresh followup CSV and its same-run completed trial/physical-fit chain. No historical AUC fills; logical aliases do not become additional fits.',
        cache_identity_policy='Source-key checkpoint/trial/fit plus equal effective dependency/fixed tests; random probes require same seed. Desired full input and origin full input remain distinct.',
        input_identity_scope='Rehash actual processed base training and complete source test arrays for each verified dataset/attack; transformed full/effective input identity is cross-bound to recorded desired/origin metadata, not a second transform replay.',
        limitations=['Plan and smoke are never full-score PASS; all undeclared/unverified assets remain NOT_RUN.',
            'Model bytes/class/config/input/source are checked; no model is loaded or rescored. Earlier selected reloads do not replace this array check.',
            'Full status also requires all original duration/interaction/precision/omission logical members; absent protocols remain INCOMPLETE.'],
        analytical_rank_sanity=sanity,elapsed_seconds=time.monotonic()-started)
    table(out/'physical_score_verification.csv',verified);save(out/'actual_processed_input_verification.json',a.input_proofs)
    bindings=[dict(path=str(p),sha256=v['sha256'],bytes=v['bytes']) for p,v in a.meta.items()]
    bindings += [dict(path=str(p),sha256=v['sha256'],bytes=v['bytes'],role='frozen source') for p,v in a.sources.items()]
    save(out/'metadata_source_bindings.json',bindings);save(out/'summary.json',result)
    print(json.dumps({k:result[k] for k in ['status','logical_attack_rows','physical_score_files','validated_physical_score_files','validated_logical_attack_rows','physical_model_files','maximum_independent_auc_difference']},indent=2))
    return 1 if errors or (not args.plan and not args.smoke and not a.coverage['complete']) else 0

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--scores-dir',type=Path);p.add_argument('--out-dir',type=Path)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--plan',action='store_true');mode.add_argument('--smoke',type=int,metavar='N')
    args=p.parse_args()
    if args.smoke is not None and not 1<=args.smoke<=5:p.error('--smoke N must be1..5')
    try:return run(args)
    except Exception as e:
        out=(args.out_dir or args.base/'audit/followup_full_scores').resolve();out.mkdir(parents=True,exist_ok=True)
        failure=dict(created_utc=datetime.now(timezone.utc).isoformat(),status='INCOMPLETE_OR_MISMATCH_FOLLOWUP_FULL_SCORES',error=str(e),error_type=type(e).__name__,traceback=traceback.format_exc(),
            new_fits=0,no_archived_auc_fills=True,verifier_sha256=sha(Path(__file__)))
        # A prior summary is never overwritten when a user accidentally reuses
        # its directory. Keep a separate failure receipt in that case.
        dest=out/('failure_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json') if (out/'summary.json').exists() else out/'summary.json'
        save(dest,failure);print(json.dumps(failure,indent=2));return 1

if __name__=='__main__':raise SystemExit(main())
