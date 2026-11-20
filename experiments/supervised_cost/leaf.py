"""Explicit fit/score measurement leaf for the two supervised ROAD cases.

No project-state controller is called. The historical selected training AST and
worker are reused with relocatable inputs and process-RSS sampling. This is a
new producer using the released sources, not a promise of old timing equality.
Default is a plan; --execute performs the requested single fit or scoring job.
Use the R7 Python 3.11/torch 2.7.1 environment or the R8 main deep environment.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[2]


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ProcessRSS:
    """10-ms psutil process RSS with beginning/end samples, in MiB."""
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.rows = []
        self.stop_event = threading.Event()
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def sample(self):
        self.rows.append((time.perf_counter(), self.process.memory_info().rss / 1048576))

    def loop(self):
        while not self.stop_event.wait(.01):
            self.sample()

    def finish(self):
        self.sample()
        self.stop_event.set()
        self.thread.join()
        values = [x[1] for x in self.rows]
        return dict(rss_start_mib=values[0], rss_sampled_peak_mib=max(values),
                    rss_delta_peak_mib=max(values)-values[0], rss_samples=len(values))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['transformer', 'gcn'], required=True)
    p.add_argument('--seed', choices=[1, 2, 3], type=int, required=True)
    p.add_argument('--phase', choices=['fit', 'score'], required=True)
    p.add_argument('--prepared-input', type=Path, required=True,
                   help='R7 prepared ROAD NPZ with its capture/metadata JSON sidecar')
    p.add_argument('--output', type=Path, required=True,
                   help='new root for fit; same root with fitted seed checkpoint for score')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    external = REPO / 'external/road_transformer'
    production = {'transformer': external/'scripts/run_pilot.py',
                  'gcn': REPO/'src/step3/statgraph/run.py'}
    configs = {'transformer': external/'configs/road_pilot_v1.json',
               'gcn': REPO/'src/step3/statgraph/config.json'}
    output = a.output.resolve()
    plan = {'producer': 'portable-supervised-cost-leaf-v1', 'model': a.model,
            'seed': a.seed, 'phase': a.phase, 'prepared_input': str(a.prepared_input.resolve()),
            'output': str(output), 'production': str(production[a.model]),
            'config': str(configs[a.model]), 'execute': a.execute,
            'protocol': 'unchanged historical selected training statements; GPU; RSS every 10ms; 1 warmup/3 score passes',
            'boundary': 'New producer/source identity; no historical timing or source-byte identity claim.'}
    print(json.dumps(plan, indent=2))
    if not a.execute:
        return 0
    if a.phase == 'fit' and output.exists():
        p.error('Fit requires a new output root; preserve old measurement files')
    if a.phase == 'score' and not (output/f'runs/{a.model}/seed_{a.seed}/fit.json').is_file():
        p.error('Scoring requires the fit receipt and checkpoint from this leaf')
    data = a.prepared_input.resolve()
    for path in [data, data.with_suffix('.json'), production[a.model], configs[a.model]]:
        if not path.is_file():
            p.error(f'Missing required input/source: {path}')
    output.mkdir(parents=True, exist_ok=True)
    original = Path(__file__).with_name('original')
    sys.path[:0] = [str(original), str(external/'scripts'), str(REPO/'src')]
    spec = importlib.util.spec_from_file_location('historical_cost_source', original/'cost_runner.py')
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.ROOT, legacy.EXT, legacy.DATA, legacy.BASE = REPO, external, data, output
    legacy.PRODUCTION, legacy.CONFIG, legacy.RSS = production, configs, ProcessRSS

    def explicit_contract():
        config = json.loads(configs[a.model].read_text(encoding='utf-8'))
        if config['seeds'] != [1, 2, 3] or config['epochs'] != (12 if a.model == 'transformer' else 30):
            raise ValueError('The published three-seed/epoch protocol must not change in this leaf')
        legacy.selected_training_ast(a.model)
        return {'producer': plan['producer']}

    legacy.verify_frozen = explicit_contract
    source = inspect.getsource(legacy.worker)
    old_vendor = "        vendor=subprocess.check_output(['git','-C',str(baseline.VENDOR),'rev-parse','HEAD'],text=True).strip()\n        dirty=subprocess.check_output(['git','-C',str(baseline.VENDOR),'status','--porcelain'],text=True).strip()\n        assert vendor==baseline.UPSTREAM_COMMIT and not dirty"
    replacements = [
        (old_vendor, '        baseline.load_upstream()  # pinned release vendor hash validation'),
        ("    assert runtime['gpu']=='NVIDIA GeForce RTX 5090' and runtime['cuda']=='12.8'",
         "    runtime['measurement_producer']='portable-supervised-cost-leaf-v1'"),
        ("    metadata=readj(manifest['metadata_source']['path'])",
         "    metadata_path=Path(manifest['metadata_source']['path'])\n    metadata=readj(metadata_path if metadata_path.is_absolute() else DATA.parent/metadata_path)"),
        ("road_data._read_capture(Path(c['path']),metadata[c['capture_name']],c['attack_class'])",
         "road_data._read_capture(Path(c['path']) if Path(c['path']).is_absolute() else DATA.parent/Path(c['path']),metadata[c['capture_name']],c['attack_class'])"),
        ('            ns=dict(prod.__dict__)',
         "            ns=dict(prod.__dict__)\n            if model=='transformer': ns['upstream']=baseline.load_upstream()"),
        ("RSS_definition='Windows process WorkingSetSize/RSS, sampled at 10 ms plus boundaries; no worker children.'",
         "RSS_definition='psutil process RSS, sampled at 10 ms plus boundaries; no worker children.'"),
    ]
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f'Historical worker shape changed; review adapter: {old[:80]}')
        source = source.replace(old, new)
    exec(compile(source, str(Path(__file__).resolve()), 'exec'), legacy.__dict__)
    receipt = dict(plan, source_hashes={str(x.relative_to(REPO)): _hash(x)
                   for x in [Path(__file__).resolve(), original/'cost_runner.py', production[a.model], configs[a.model]]},
                   input_sha256=_hash(data), sidecar_sha256=_hash(data.with_suffix('.json')))
    (output/f'leaf_{a.model}_{a.seed}_{a.phase}.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    legacy.worker(a.model, a.seed, a.phase)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
