"""Fixed, exploratory ROAD pilot. Test only once after validation selection."""
from __future__ import annotations
import argparse
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from baseline import ROOT, UPSTREAM_COMMIT, VENDOR, WindowDataset, make_model, sha256, load_upstream, verify_vendor, assert_environment
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, roc_auc_score)
from torch.utils.data import DataLoader
from road_data import load_prepared, DEFAULT_ROAD_ROOT, FAMILIES, SPLIT_SUFFIX


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)


def move_batch(batch, device):
    return [tensor.to(device, non_blocking=True) for tensor in batch]


def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for batch in loader:
            header, payload, mask, ts, labels = move_batch(batch, device)
            logits = model(header, payload, mask, ts)
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite evaluation logits')
            loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction='sum').item()
            ys.append(labels.cpu().numpy())
            ps.append(logits.softmax(-1).cpu().numpy())
    return loss_sum / len(loader.dataset), np.concatenate(ys), np.concatenate(ps)


def metrics(y, probabilities, observed_labels):
    predictions = probabilities.argmax(1)
    binary = y != 0
    score = 1.0 - probabilities[:, 0]
    return {
        'binary_roc_auc': float(roc_auc_score(binary, score)),
        'binary_average_precision': float(average_precision_score(binary, score)),
        'attack_window_fraction': float(binary.mean()),
        'accuracy': float(accuracy_score(y, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y, predictions)),
        'macro_f1_observed_6_classes': float(f1_score(y, predictions, labels=observed_labels, average='macro', zero_division=0)),
        'per_class': classification_report(y, predictions, labels=list(range(7)), output_dict=True, zero_division=0),
        'confusion_matrix_7_classes': confusion_matrix(y, predictions, labels=list(range(7))).tolist(),
        'predicted_excluded_coolant_class': int((predictions == 1).sum()),
        'constant_score_roc_auc': 0.5,
    }


def run(protocol_path, npz_path, output, train_transform=None, run_metadata=None):
    """Run the preserved training protocol with an optional train-only transform.

    ``train_transform(arrays, data_manifest, seed)`` returns arrays and a JSON
    receipt. The caller owns the perturbation protocol; this runner enforces
    unchanged labels, membership, attack windows, validation and test inputs.
    Omitting the hook preserves the original pilot execution path.
    """
    protocol_path, npz_path, output = Path(protocol_path).resolve(), Path(npz_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Preserve existing run; select a new output directory: {output}')
    assert_environment()
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    if (protocol['window_size'], protocol['stride'], protocol['classes']) != (15, 15, 7):
        raise ValueError('This wrapper implements only the fixed W15/S15/7-class protocol')
    commit, dirty = verify_vendor()['commit'], ''
    upstream = load_upstream()
    if commit != UPSTREAM_COMMIT:
        raise RuntimeError('Vendor source must match the recorded unchanged commit and file hashes')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: this pilot does not silently fall back to CPU')
    arrays, data_manifest = load_prepared(npz_path)
    if (data_manifest['window_size'], data_manifest['stride'], data_manifest['upstream_output_class_count']) != (15, 15, 7):
        raise ValueError('Data geometry disagrees with the model')
    if data_manifest['per_capture_caps'] != protocol['caps_per_capture'] or protocol['split'] != SPLIT_SUFFIX:
        raise ValueError('Data caps or capture split disagree with protocol')
    road_root = Path(data_manifest['road_root'])
    metadata_record = data_manifest['metadata_source']
    if sha256(metadata_record['path']) != metadata_record['sha256']:
        raise ValueError('Raw metadata changed since preparation')
    if sha256(data_manifest['adapter_source']['path']) != data_manifest['adapter_source']['sha256']:
        raise ValueError('Data adapter changed since preparation')
    for split in ('train', 'val', 'test'):
        ids = arrays[f'{split}_capture_index']
        starts = arrays[f'{split}_window_start']
        captures = [c for c in data_manifest['captures'] if c['split'] == split]
        expected_names = {f'{family}_{SPLIT_SUFFIX[split]}' for _, family in FAMILIES}
        if {c['capture_name'] for c in captures} != expected_names:
            raise ValueError('Unexpected capture membership')
        if set(ids.tolist()) != {c['capture_index'] for c in captures}:
            raise ValueError('Array capture indices do not match manifest')
        for capture in captures:
            raw_path = road_root / 'attacks' / (capture['capture_name'] + '.log')
            if Path(capture['path']).resolve() != raw_path.resolve() or sha256(raw_path) != capture['sha256']:
                raise ValueError('Raw capture provenance mismatch')
            selected = starts[ids == capture['capture_index']]
            if selected.tolist() != capture['selected_window_start_rows']:
                raise ValueError('Array window membership does not match manifest')
            if len(selected) != capture['n_selected_windows'] or (np.diff(selected) < 15).any():
                raise ValueError('Window spans overlap or counts mismatch')
        if len(ids) != data_manifest['splits'][split]['n_selected_windows']:
            raise ValueError('Split count mismatch')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'protocol.json', protocol)
    datasets = {split: WindowDataset(arrays, split) for split in ('train', 'val', 'test')}
    for split, dataset in datasets.items():
        if sorted(dataset.labels.unique().tolist()) != protocol['observed_labels']:
            raise RuntimeError(f'Unexpected class support in {split}')
    capture_sets = {s: set(arrays[f'{s}_capture_index'].tolist()) for s in datasets}
    if any(capture_sets[a] & capture_sets[b] for a, b in [('train','val'),('train','test'),('val','test')]):
        raise RuntimeError('Capture membership overlaps')
    manifest = {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': sha256(protocol_path), 'data_sha256': sha256(npz_path),
        'data_manifest_sha256': sha256(npz_path.with_suffix('.json')),
        'upstream_commit': commit, 'vendor_dirty': dirty,
        'upstream_manifest_sha256': sha256(ROOT / 'upstream_manifest.json'),
        'upstream_file_hashes': verify_vendor()['files'],
        'python': sys.version, 'interpreter': sys.executable,
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0), 'gpu_capability': list(torch.cuda.get_device_capability(0)),
        'script_hashes': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
        'data_sizes': {s: len(d) for s, d in datasets.items()},
        'time_encoding': {s: {'unique_indices': np.unique(d.time_indices).tolist(),
                             'constant_within_window_fraction': float((d.time_indices.min(1) == d.time_indices.max(1)).mean())}
                          for s, d in datasets.items()},
        'completed': False,
    }
    if run_metadata is not None:
        manifest['extension'] = run_metadata
    if train_transform is not None:
        manifest['training_transforms'] = {}
    write_json(output / 'manifest.json', manifest)
    result_list = []
    train_majority = int(np.bincount(arrays['train_labels'], minlength=7).argmax())
    for seed in protocol['seeds']:
        if train_transform is not None:
            changed, receipt = train_transform(arrays, data_manifest, seed)
            validate_train_transform(arrays, changed)
            datasets['train'] = WindowDataset(changed, 'train')
            manifest['training_transforms'][str(seed)] = receipt
            write_json(output / 'manifest.json', manifest)
        seed_all(seed)
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(datasets['train'], batch_size=protocol['batch_size'], shuffle=True,
                                  generator=generator, num_workers=0, pin_memory=True)
        val_loader = DataLoader(datasets['val'], batch_size=protocol['batch_size'], num_workers=0)
        model = make_model('cuda')
        optimizer = torch.optim.Adam(model.parameters(), lr=protocol['learning_rate'])
        scheduler = upstream.CosineWarmupScheduler(optimizer, warmup=protocol['warmup_steps'],
                                                   max_iters=protocol['epochs'] * len(train_loader))
        best_loss, best_epoch = float('inf'), None
        history = []
        start = time.perf_counter()
        checkpoint = output / f'seed_{seed}_best.pt'
        for epoch in range(protocol['epochs']):
            model.train()  # Explicit repair of missing call in original execution script.
            total = 0.0
            for batch in train_loader:
                header, payload, mask, ts, labels = move_batch(batch, 'cuda')
                optimizer.zero_grad(set_to_none=True)
                logits = model(header, payload, mask, ts)
                loss = torch.nn.functional.cross_entropy(logits, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss; stop without tuning')
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += loss.item() * len(labels)
            val_loss, _, _ = evaluate(model, val_loader, 'cuda')
            row = {'epoch': epoch + 1, 'train_ce': total / len(datasets['train']), 'val_ce': val_loss}
            history.append(row)
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch + 1
                torch.save({'state_dict': model.state_dict(), 'seed': seed, 'epoch': best_epoch,
                            'protocol_sha256': manifest['protocol_sha256']}, checkpoint)
            write_json(output / f'seed_{seed}_history.json', history)
            print(json.dumps({'seed': seed, **row}), flush=True)
        model.load_state_dict(torch.load(checkpoint, map_location='cuda', weights_only=True)['state_dict'])
        test_loader = DataLoader(datasets['test'], batch_size=protocol['batch_size'], num_workers=0)
        test_loss, y, probabilities = evaluate(model, test_loader, 'cuda')
        outcome = {'seed': seed, 'selected_epoch': best_epoch, 'best_val_ce': best_loss,
                   'test_ce': test_loss, 'elapsed_seconds': time.perf_counter() - start,
                   'checkpoint_sha256': sha256(checkpoint),
                   'metrics': metrics(y, probabilities, protocol['observed_labels'])}
        majority = np.full_like(y, train_majority)
        outcome['majority_baseline'] = {'class_from_training': train_majority,
            'accuracy': float(accuracy_score(y, majority)),
            'macro_f1_observed_6_classes': float(f1_score(y, majority, labels=protocol['observed_labels'], average='macro', zero_division=0)),
            'balanced_accuracy': float(balanced_accuracy_score(y, majority))}
        np.savez_compressed(output / f'seed_{seed}_test_predictions.npz', labels=y, probabilities=probabilities)
        write_json(output / f'seed_{seed}_results.json', outcome)
        result_list.append(outcome)
        print(json.dumps({'seed': seed, 'test_metrics': outcome['metrics']}), flush=True)
        del model, optimizer, scheduler
        torch.cuda.empty_cache()
    aggregate = {key: {'mean': float(np.mean([r['metrics'][key] for r in result_list])),
                       'std_across_seeds_ddof1': float(np.std([r['metrics'][key] for r in result_list], ddof=1))}
                 for key in ('binary_roc_auc', 'binary_average_precision', 'accuracy',
                             'balanced_accuracy', 'macro_f1_observed_6_classes')}
    write_json(output / 'results.json', {'protocol_id': protocol['protocol_id'], 'seeds': result_list,
                                      'aggregate': aggregate,
                                      'interpretation': 'Adapted development pilot only; not exact published results or independent multi-vehicle validation. Seed SD is not a confidence interval.'})
    manifest['completed'] = True
    manifest['completed_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(output / 'manifest.json', manifest)
    print(json.dumps({'completed': True, 'aggregate': aggregate}), flush=True)


def validate_train_transform(original, changed):
    """Guard the supervised benign-window extension at the runner boundary."""
    if set(original) != set(changed):
        raise ValueError('Transform changed array keys')
    features = {'train_timestamps', 'train_header', 'train_payload'}
    attack = original['train_labels'] != 0
    for key, source in original.items():
        target = changed[key]
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(f'Transform changed geometry or dtype: {key}')
        if key not in features and not np.array_equal(source, target):
            raise ValueError(f'Transform changed protected array: {key}')
        if key in features and not np.array_equal(source[attack], target[attack]):
            raise ValueError(f'Transform changed attack-containing windows: {key}')
        if not np.isfinite(target).all():
            raise ValueError(f'Transform introduced nonfinite values: {key}')
    timestamps = changed['train_timestamps']
    if (timestamps < 0).any() or (np.diff(timestamps, axis=1) < 0).any():
        raise ValueError('Transform produced invalid within-window timestamps')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs' / 'road_pilot_v1.json')
    parser.add_argument('--data', type=Path, default=ROOT.parents[1] / 'outputs/runs/road_prepared/road_development.npz')
    parser.add_argument('--output', type=Path, default=ROOT.parents[1] / 'outputs/runs/road_pilot_v1')
    args = parser.parse_args()
    run(args.protocol.resolve(), args.data.resolve(), args.output.resolve())
