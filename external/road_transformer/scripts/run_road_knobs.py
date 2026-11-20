"""Prepare, execute or summarize the prespecified external ROAD knob extension.

The existing run_pilot.run owns all training, checkpoint selection and scoring.
Preparation is non-scoring; training is a separate explicit CLI action.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from baseline import ROOT, sha256
from road_knob_data import RoadKnobSource, TRAIN_FEATURES
from run_pilot import run, write_json

DEFAULT_CONFIG = ROOT / 'configs' / 'road_knobs_2026-09-07.json'


def settings(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    output = (ROOT / config['output']).resolve()
    if output in (ROOT, ROOT.parents[1]) or output == path.parent:
        raise ValueError('Campaign output must be a dedicated new run directory')
    return config, output


def conditions(config):
    return [('baseline', None, 0.0)] + [
        (f'{knob}_L{level:g}', knob, level) for knob in config['knobs'] for level in config['levels']]


def source_hashes():
    names = ['baseline.py', 'road_data.py', 'run_pilot.py', 'road_knob_data.py', 'run_road_knobs.py']
    result = {name: sha256(ROOT / 'scripts' / name) for name in names}
    result['upstream_manifest.json'] = sha256(ROOT / 'upstream_manifest.json')
    return result


def prepare(config_path):
    config, output = settings(config_path)
    if output.exists():
        raise FileExistsError(f'Preserve existing preparation: {output}')
    source = RoadKnobSource(config)
    output.mkdir(parents=True)
    (output / 'prepared').mkdir()
    (output / 'protocols').mkdir()
    base = json.loads((ROOT / config['base_protocol']).read_text())
    frozen = {'created_utc': datetime.now(timezone.utc).isoformat(), 'config': config,
        'config_sha256': sha256(config_path), 'script_hashes': source_hashes(),
        'base_data_sha256': sha256(ROOT / config['base_data']),
        'base_manifest_sha256': sha256((ROOT / config['base_data']).with_suffix('.json')),
        'old_runner_sha256': config['old_runner_sha256'],
        'conditions': {}, 'completed': False, 'scoring_performed': False}
    write_json(output / 'preparation.json', frozen)
    for name, knob, level in conditions(config):
        protocol = dict(base)
        protocol.update(protocol_id=f"{config['campaign_id']}_{name}",
            created_before_scoring=config['date'], seeds=config['seeds'], epochs=config['epochs'],
            role=config['interpretation'], extension_condition={'knob': knob, 'level': level})
        protocol_path = output / 'protocols' / f'{name}.json'
        write_json(protocol_path, protocol)
        entry = {'knob': knob, 'level': level, 'protocol_sha256': sha256(protocol_path), 'seeds': {}}
        if knob:
            for seed in config['seeds']:
                changed, receipt = source.transform(knob, level, seed)
                path = output / 'prepared' / f'{name}_seed_{seed}.npz'
                np.savez_compressed(path, **{key: changed[key] for key in TRAIN_FEATURES})
                receipt['npz_sha256'] = sha256(path)
                receipt_path = path.with_suffix('.json')
                write_json(receipt_path, receipt)
                entry['seeds'][str(seed)] = {'npz_sha256': receipt['npz_sha256'],
                    'receipt_sha256': sha256(receipt_path),
                    'model_input_identical': receipt['model_input_identical'],
                    'changed_model_input_windows': receipt['changed_model_input_windows'],
                    'changed_time_index_fraction_benign': receipt['changed_time_index_fraction_benign']}
                print(json.dumps({'prepared': name, 'seed': seed,
                    'model_input_identical': receipt['model_input_identical'],
                    'changed_model_input_windows': receipt['changed_model_input_windows']}), flush=True)
        frozen['conditions'][name] = entry
        write_json(output / 'preparation.json', frozen)
    frozen['completed'] = True
    frozen['completed_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(output / 'preparation.json', frozen)
    print(json.dumps({'prepared': True, 'conditions': len(frozen['conditions']), 'scoring_performed': False}), flush=True)


def check_frozen(config_path, config, output):
    frozen = json.loads((output / 'preparation.json').read_text())
    if not frozen['completed'] or frozen['config_sha256'] != sha256(config_path):
        raise ValueError('Preparation incomplete or configuration changed')
    if frozen['script_hashes'] != source_hashes():
        raise ValueError('Execution source changed after preparation; preserve and prepare a new campaign')
    if frozen['base_data_sha256'] != sha256(ROOT / config['base_data']):
        raise ValueError('Baseline data changed')
    if frozen['base_manifest_sha256'] != sha256((ROOT / config['base_data']).with_suffix('.json')):
        raise ValueError('Baseline data manifest changed')
    if sha256((ROOT / config['knob_module']).resolve()) != config['knob_module_sha256']:
        raise ValueError('Canonical knob module changed')
    return frozen


def execute(config_path):
    config, output = settings(config_path)
    frozen = check_frozen(config_path, config, output)
    for name, knob, _ in conditions(config):
        entry = frozen['conditions'][name]
        protocol_path = output / 'protocols' / f'{name}.json'
        if sha256(protocol_path) != entry['protocol_sha256']:
            raise ValueError('Prepared protocol changed')
        target = output / name
        if target.exists():
            manifest = target / 'manifest.json'
            if manifest.exists() and json.loads(manifest.read_text()).get('completed'):
                print(json.dumps({'already_completed': name}), flush=True)
                continue
            raise FileExistsError(f'Preserve incomplete run for inspection: {target}')
        def transform(arrays, manifest, seed):
            path = output / 'prepared' / f'{name}_seed_{seed}.npz'
            record = entry['seeds'][str(seed)]
            if sha256(path) != record['npz_sha256'] or sha256(path.with_suffix('.json')) != record['receipt_sha256']:
                raise ValueError('Prepared transform changed')
            changed = dict(arrays)
            with np.load(path, allow_pickle=False) as archive:
                changed.update({key: archive[key] for key in TRAIN_FEATURES})
            return changed, json.loads(path.with_suffix('.json').read_text())
        extension = {'campaign_id': config['campaign_id'], 'condition': name,
            'preparation_sha256': sha256(output / 'preparation.json'),
            'old_runner_sha256': config['old_runner_sha256'],
            'interpretation': config['interpretation']}
        if knob and all(record['model_input_identical'] for record in entry['seeds'].values()):
            # Exact tensor equality is stronger than retraining on the same input.
            target.mkdir()
            result = json.loads((output / 'baseline' / 'results.json').read_text())
            result.update(protocol_id=f"{config['campaign_id']}_{name}",
                execution='shared_baseline_reused_due_to_identical_model_inputs')
            write_json(target / 'results.json', result)
            write_json(target / 'manifest.json', {'completed': True, 'extension': extension,
                'training_skipped': 'all three seeds have identical header, payload and encoded-time input',
                'baseline_results_sha256': sha256(output / 'baseline' / 'results.json')})
        else:
            run(protocol_path.resolve(), (ROOT / config['base_data']).resolve(), target.resolve(),
                train_transform=transform if knob else None, run_metadata=extension)
    summarize(config_path)


def summarize(config_path):
    config, output = settings(config_path)
    baseline = json.loads((output / 'baseline' / 'results.json').read_text())
    base_by_seed = {row['seed']: row for row in baseline['seeds']}
    rows, summary = [], []
    for name, knob, level in conditions(config):
        manifest = json.loads((output / name / 'manifest.json').read_text())
        if not manifest['completed']:
            raise ValueError(f'Condition incomplete: {name}')
        result = json.loads((output / name / 'results.json').read_text())
        condition_rows = []
        for entry in result['seeds']:
            seed = entry['seed']
            metrics = entry['metrics']
            original = base_by_seed[seed]['metrics']
            row = {'condition': name, 'knob': knob or 'baseline', 'level': level, 'seed': seed,
                'auc': metrics['binary_roc_auc'],
                'auc_change_after_minus_baseline': metrics['binary_roc_auc'] - original['binary_roc_auc'],
                'macro_f1': metrics['macro_f1_observed_6_classes'],
                'macro_f1_change_after_minus_baseline': metrics['macro_f1_observed_6_classes'] - original['macro_f1_observed_6_classes']}
            if knob:
                receipt = json.loads((output / 'prepared' / f'{name}_seed_{seed}.json').read_text())
                for key in ('changed_time_index_fraction_benign', 'changed_model_input_window_fraction_benign',
                            'benign_window_duration_ratio_median', 'run_overlap_count'):
                    row[key] = receipt[key]
            else:
                row.update(changed_time_index_fraction_benign=0.0, changed_model_input_window_fraction_benign=0.0,
                    benign_window_duration_ratio_median=1.0, run_overlap_count=0)
            condition_rows.append(row)
        rows.extend(condition_rows)
        aggregate = {'condition': name, 'knob': knob or 'baseline', 'level': level, 'n_seeds': len(condition_rows)}
        for key in ('auc', 'auc_change_after_minus_baseline', 'macro_f1', 'macro_f1_change_after_minus_baseline'):
            values = [row[key] for row in condition_rows]
            aggregate[f'{key}_mean'] = float(np.mean(values))
            aggregate[f'{key}_sd_ddof1'] = float(np.std(values, ddof=1))
        summary.append(aggregate)
    for filename, values in [('per_seed.csv', rows), ('summary.csv', summary)]:
        with (output / filename).open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    write_json(output / 'summary.json', {'completed': True, 'campaign_id': config['campaign_id'],
        'interpretation': config['interpretation'], 'analysis': config['analysis'],
        'seed_rows': rows, 'conditions': summary})
    print(json.dumps({'campaign_completed': True, 'conditions': len(summary)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'train', 'summarize'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    {'prepare': prepare, 'train': execute, 'summarize': summarize}[args.command](args.config.resolve())
