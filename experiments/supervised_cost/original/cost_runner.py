"""Historical scientific worker ASTs only. Private controllers/manuscript/state code excluded.
Original full-source hash is in provenance/paper_source_snapshots.json.
Call only through ../leaf.py, which binds explicit paths and validates inputs.
"""
from __future__ import annotations
import ast,copy,ctypes,csv,gc,hashlib,importlib,json,os,statistics,subprocess,sys,threading,time
from pathlib import Path
from datetime import datetime,timezone
BASE=Path('.')
ROOT=EXT=DATA=None
CONFIG=PRODUCTION={}
def read_shared(path):return Path(path).read_bytes()
def replace_with_retry(source,destination):return os.replace(source,destination)


def now(): return datetime.now(timezone.utc).isoformat()

def readj(p): return json.loads(read_shared(p).decode('utf-8-sig'))

def save(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    replace_with_retry(temp, p)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()

def append(p, v):
    with Path(p).open('a', encoding='utf-8') as f: f.write(json.dumps(v, allow_nan=False)+'\n')

def events():
    p=BASE/'events.jsonl'
    return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []

def record(event, **kw): append(BASE/'events.jsonl', dict(utc=now(), event=event, pid=os.getpid(), **kw))

def selected_training_ast(model):
    tree=ast.parse(PRODUCTION[model].read_text(encoding='utf-8'))
    if model=='transformer':
        run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        loop=next(n for n in run.body if isinstance(n,ast.For) and ast.unparse(n.target)=='seed')
        body=loop.body
        first=next(i for i,n in enumerate(body) if ast.unparse(n).startswith('seed_all(seed)'))
    else:
        run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit_condition')
        body=run.body; first=0
    last=next(i for i,n in enumerate(body) if ast.unparse(n).startswith('model.load_state_dict('))
    nodes=copy.deepcopy(body[first:last+1])
    assert sum(isinstance(n,ast.For) and ast.unparse(n.target)=='epoch' for n in nodes)==1
    assert not any(isinstance(n,ast.Break) for n in ast.walk(ast.Module(body=nodes,type_ignores=[])))
    return ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[]))

class RSS:
    """10 ms process working-set/RSS sampler; no psutil install in model env."""
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),
            ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
            ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
            ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
            ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
    def __init__(self):
        self.rows=[]; self.stop_event=threading.Event()
        ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
        ctypes.windll.psapi.GetProcessMemoryInfo.restype=ctypes.c_int
        self.handle=ctypes.windll.kernel32.GetCurrentProcess()
        self.sample()
        self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start()
    def sample(self):
        c=self.Counters();c.cb=ctypes.sizeof(c)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(self.handle,ctypes.byref(c),c.cb):
            raise ctypes.WinError()
        self.rows.append((time.perf_counter(),c.WorkingSetSize/1048576))
    def loop(self):
        while not self.stop_event.wait(.01): self.sample()
    def finish(self):
        self.sample();self.stop_event.set();self.thread.join()
        vals=[r[1] for r in self.rows]
        return {'rss_start_mib':vals[0],'rss_sampled_peak_mib':max(vals),
                'rss_delta_peak_mib':max(vals)-vals[0],'rss_samples':len(vals)}

def worker(model,seed,phase):
    assert seed in [1,2,3] and phase in ['fit','score']
    verify_frozen()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(EXT/'scripts'),str(ROOT/'src')]
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    import road_data
    # Production modules are imported only in the original environment.
    prod=importlib.import_module('run_pilot' if model=='transformer' else 'step3.statgraph.run')
    if model=='transformer':
        import baseline
        vendor=subprocess.check_output(['git','-C',str(baseline.VENDOR),'rev-parse','HEAD'],text=True).strip()
        dirty=subprocess.check_output(['git','-C',str(baseline.VENDOR),'status','--porcelain'],text=True).strip()
        assert vendor==baseline.UPSTREAM_COMMIT and not dirty
    assert torch.cuda.is_available()
    assert torch.__version__==('2.7.1+cu128' if model=='transformer' else '2.10.0+cu128')
    assert np.__version__==('1.26.4' if model=='transformer' else '2.3.1')
    device=torch.device('cuda:0')
    # Context initialization is outside timing, before actual seed/model creation.
    torch.empty(0,device=device);torch.cuda.synchronize(device)
    cfg=readj(CONFIG[model]); manifest=readj(DATA.with_suffix('.json'))
    training_code=compile(selected_training_ast(model),str(PRODUCTION[model]),'exec') if phase=='fit' else None
    expected,_=road_data.load_prepared(DATA)
    names=['train','val'] if phase=='fit' else ['test']
    metadata=readj(manifest['metadata_source']['path'])
    raw={}
    for c in manifest['captures']:
        if c['split'] in names:
            frames,receipt=road_data._read_capture(Path(c['path']),metadata[c['capture_name']],c['attack_class'])
            assert receipt['sha256']==c['sha256'];raw[c['capture_index']]=frames
    folder=BASE/'runs'/model/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    def array_hash(a):
        a=np.ascontiguousarray(a)
        return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
    expected_hashes={k:array_hash(v) for k,v in expected.items() if k.split('_',1)[0] in names}
    del expected
    prepared_identity={}
    def prepare(split,subset=None):
        # Apply exactly the frozen selected raw-row spans to already parsed
        # fixed-split records; rebuild all feature tensors and graphs each call.
        selected=[];indices=[];starts=[]
        for c in manifest['captures']:
            if c['split']!=split:continue
            for start in c['selected_window_start_rows']:
                if subset is not None and len(selected)>=subset:break
                selected.append(raw[c['capture_index']][start:start+15])
                indices.append(c['capture_index']);starts.append(start)
            if subset is not None and len(selected)>=subset:break
        ts=np.asarray([[f[0]/1000000 for f in w] for w in selected],dtype=np.float32)
        exact=np.asarray([[f[0] for f in w] for w in selected],dtype=np.int64)
        ids=np.asarray([[f[1] for f in w] for w in selected],dtype=np.int64)
        pay=np.asarray([[list(f[2]) for f in w] for w in selected],dtype=np.int64)
        nodes=np.asarray([[f[3] for f in w] for w in selected],dtype=np.int64)
        labels=nodes.max(axis=1)
        header=np.stack([(ids>>i)&15 for i in [12,8,4,0]],axis=-1)
        arrays={f'{split}_'+k:v for k,v in dict(timestamps=ts,header=header,payload=pay,
                labels=labels,capture_index=np.asarray(indices,dtype=np.int64),window_start=np.asarray(starts,dtype=np.int64)).items()}
        if model=='transformer':
            ds=prod.WindowDataset(arrays,split); graph_stats=None
            extra={'labels':labels,'capture_index':arrays[split+'_capture_index'],'window_start':arrays[split+'_window_start']}
        else:
            remap=lambda v: np.searchsorted([0,2,3,4,5,6],v).astype(np.int64)
            extra=dict(ids=ids,payload=pay,timestamps=ts,timestamps_us=exact,node_labels=remap(nodes),
                window_labels=remap(labels),capture_index=np.asarray(indices,dtype=np.int64),window_start=np.asarray(starts,dtype=np.int64))
            ds=prod.pack_graphs(extra);graph_stats=None
        return ds,extra,arrays
    def verify_arrays(arrays,split):
        assert all(array_hash(v)==expected_hashes[k] for k,v in arrays.items()), 'Frozen production array mismatch'
        prepared_identity[split]={k:array_hash(v) for k,v in arrays.items()}
    def sync():torch.cuda.synchronize(device)
    def measured(call,stage,repeat=0):
        sync();torch.cuda.reset_peak_memory_stats(device)
        sampler=RSS();start=time.perf_counter()
        result=call()
        sync();elapsed=time.perf_counter()-start
        mem=sampler.finish()
        mem.update(cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1048576,
                   cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device)/1048576)
        with (folder/f'{stage}_{repeat}_memory_samples.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['elapsed_s','parent_rss_mib'])
            w.writerows((t-sampler.rows[0][0],v) for t,v in sampler.rows)
        return result,elapsed,mem
    runtime=dict(python=sys.version,executable=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device),threads=torch.get_num_threads(),workers=0,
        cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,default_dtype=str(torch.get_default_dtype()),
        scoring_warmup_batches=1,score_repeats=3,RSS_definition='Windows process WorkingSetSize/RSS, sampled at 10 ms plus boundaries; no worker children.',
        timing_excludes='Disk reads/imports/device initialization/checkpoint loading for inference/metrics.',
        timing_includes='Raw-record window reconstruction, fixed preprocessing, graph construction where applicable, transfers, production computation and CPU final scores; monitoring overhead included.')
    from importlib import metadata as package_metadata
    runtime.update(numpy=np.__version__,sklearn=package_metadata.version('scikit-learn'),cudnn_version=torch.backends.cudnn.version(),
        interop_threads=torch.get_num_interop_threads(),cudnn_deterministic=torch.backends.cudnn.deterministic,
        OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),MKL_NUM_THREADS=os.environ.get('MKL_NUM_THREADS'),
        AMP=False,torch_compile=False,quantization=False,graph_dependency='Production standard-PyTorch implementation; no torch-geometric used.')
    runtime['gpu_driver_inventory']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,uuid','--format=csv'],text=True)
    assert runtime['gpu']=='NVIDIA GeForce RTX 5090' and runtime['cuda']=='12.8'
    prod.seed_all(seed)
    runtime.update(threads=torch.get_num_threads(),cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    save(folder/f'{phase}_environment.json',runtime)
    if phase=='fit':
        assert not (folder/'fit.json').exists(),'Do not refit an existing seed'
        partial={}
        def pipeline():
            t=time.perf_counter();train,train_extra,ta=prepare('train');val,val_extra,va=prepare('val')
            partial['train_prepare_s']=time.perf_counter()-t
            ns=dict(prod.__dict__)
            if model=='transformer':
                ns.update(seed=seed,protocol=cfg,output=folder,datasets={'train':train,'val':val},
                          manifest={'protocol_sha256':sha(CONFIG[model])})
            else:
                ns.update(seed=seed,config=cfg,folder=folder,train_data=train,
                          val_loader=DataLoader(val,batch_size=cfg['batch_size'],num_workers=0))
            sync();t=time.perf_counter()
            exec(training_code,ns)
            sync();partial['fit_s']=time.perf_counter()-t
            return ns,ta,va,train,val
        record('fit_pipeline_start',model=model,seed=seed)
        (ns,ta,va,train,val),total,mem=measured(pipeline,'train')
        verify_arrays(ta,'train');verify_arrays(va,'val')
        fitted=ns['model'];checkpoint=folder/(f'seed_{seed}_best.pt' if model=='transformer' else 'best.pt')
        row=dict(model=model,seed=seed,status='COMPLETE',**partial,train_pipeline_s=total,
            train_pipeline_residual_s=total-partial['train_prepare_s']-partial['fit_s'],**mem,
            epochs_run=len(ns['history']),best_epoch=ns['best_epoch'],checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
            total_parameters=sum(p.numel() for p in fitted.parameters()),trainable_parameters=sum(p.numel() for p in fitted.parameters() if p.requires_grad),
            input_identity=prepared_identity,precision='float32; production settings retained',preparation_included_in_fit_or_score=False)
        row.update(n_train_units=len(train),n_validation_units=len(val),n_train_captures=5,n_validation_captures=5,
            n_unique_train_input_frames=len(train)*15,n_unique_validation_input_frames=len(val)*15,
            training_batches_per_epoch=len(ns['train_loader']),validation_batches_per_epoch=len(ns['val_loader']))
        if model=='gcn':
            row['graph_statistics']={}
            for split,ds in [('train',train),('val',val)]:
                edges=np.count_nonzero(ds.tensors[1].numpy(),axis=(1,2))
                row['graph_statistics'][split]=dict(nodes_total=int(len(ds)*15),nodes_per_graph=15,
                    adjacency_nonzero_directed_including_self_loops_total=int(edges.sum()),
                    edges_min=int(edges.min()),edges_max=int(edges.max()),edges_median=float(np.median(edges)))
        assert row['epochs_run']==cfg['epochs']
        save(folder/'fit.json',row)
    else:
        fit=readj(folder/'fit.json');assert sha(fit['checkpoint'])==fit['checkpoint_sha256']
        if model=='transformer': net=prod.make_model('cuda')
        else:net=prod.StatGraphGCN(hidden_dim=cfg['hidden_dim'],dropout=cfg['dropout'],num_classes=cfg['classes']).to('cuda')
        net.load_state_dict(torch.load(fit['checkpoint'],map_location='cuda',weights_only=True)['state_dict'])
        # Exactly one representative batch, excluded; no parameter/statistics updates.
        warm,extra,arrays=prepare('test',cfg['batch_size']);warmloader=DataLoader(warm,batch_size=cfg['batch_size'],num_workers=0)
        weights_before={k:array_hash(v.detach().cpu().numpy()) for k,v in net.state_dict().items()}
        if model=='transformer':prod.evaluate(net,warmloader,'cuda')
        else:prod.evaluate(net,warmloader,'cuda',predictions=True)
        sync();assert weights_before=={k:array_hash(v.detach().cpu().numpy()) for k,v in net.state_dict().items()}
        del warm,warmloader,extra,arrays;gc.collect()
        score_rows=[];reference=None
        for repeat in range(1,4):
            parts={}
            def pipeline():
                t=time.perf_counter();ds,extra,arrays=prepare('test')
                parts['test_prepare_s']=time.perf_counter()-t
                sync();t=time.perf_counter();loader=DataLoader(ds,batch_size=cfg['batch_size'],num_workers=0)
                if model=='transformer':
                    loss,y,probabilities=prod.evaluate(net,loader,'cuda');scores=1-probabilities[:,0]
                else:
                    loss,probabilities=prod.evaluate(net,loader,'cuda',predictions=True)
                    scores=prod.window_scores(probabilities);y=extra['window_labels']
                scores=np.asarray(scores).copy();sync();parts['score_s']=time.perf_counter()-t
                return scores,y,probabilities,extra,arrays,ds
            record('scoring_pass_start',model=model,seed=seed,repeat=repeat)
            (scores,y,probs,extra,arrays,ds),total,mem=measured(pipeline,'score',repeat)
            verify_arrays(arrays,'test')
            assert len(scores)==8882 and np.isfinite(scores).all()
            assert np.array_equal(y,arrays['test_labels'] if model=='transformer' else np.searchsorted([0,2,3,4,5,6],arrays['test_labels']))
            digest=array_hash(scores)
            same=reference is None or reference==digest
            maximum=0.0
            if not same:
                with np.load(folder/'scores_1.npz',allow_pickle=False) as first:
                    maximum=float(np.max(np.abs(first['scores']-scores)))
            assert same, f'Original deterministic checkpoint repeated scores differ by {maximum}'
            if reference is None:reference=digest
            # Metrics and graph-size extraction stay outside score timing.
            t=time.perf_counter()
            if model=='transformer':metrics=prod.metrics(y,probs,cfg['observed_labels'])
            else:metrics=prod.measure(extra,probs)
            metric_s=time.perf_counter()-t
            graph=None
            if model=='gcn':
                edges=np.count_nonzero(ds.tensors[1].numpy(),axis=(1,2))
                graph=dict(nodes_total=int(len(scores)*15),nodes_per_graph=15,
                    adjacency_nonzero_directed_including_self_loops_total=int(edges.sum()),
                    edges_min=int(edges.min()),edges_max=int(edges.max()),edges_median=float(np.median(edges)))
            np.savez_compressed(folder/f'scores_{repeat}.npz',scores=scores,labels=y,
                capture_index=arrays['test_capture_index'],window_start=arrays['test_window_start'])
            row=dict(model=model,seed=seed,repeat=repeat,status='COMPLETE',**parts,score_pipeline_s=total,
                score_pipeline_residual_s=total-parts['test_prepare_s']-parts['score_s'],metric_s=metric_s,**mem,
                n_scored_units=len(scores),scoring_unit='windows' if model=='transformer' else 'graphs',
                n_test_captures=5,n_test_batches=(len(scores)+cfg['batch_size']-1)//cfg['batch_size'],
                n_unique_test_input_frames=len(scores)*15,throughput_units_per_s=len(scores)/total,
                input_frame_processing_throughput_per_s=len(scores)*15/total,checkpoint_sha256=fit['checkpoint_sha256'],
                sample_identity=prepared_identity['test'],label_hash=array_hash(y),score_hash=array_hash(scores),
                repeat_scores_exact=same,max_abs_score_difference=maximum,finite_scores=True,metrics=metrics,
                graph_statistics=graph,warmup_batches=1,warmup_excluded=True)
            score_rows.append(row);save(folder/f'score_{repeat}.json',row)
            del scores,y,probs,extra,arrays,ds;gc.collect()
        save(folder/'score_validation.json',dict(status='PASS',repeats=3,seed=seed,model=model,
            identity_labels_scores_exact=True,checkpoint_sha256=fit['checkpoint_sha256']))
    record('worker_complete',model=model,seed=seed,phase=phase)
