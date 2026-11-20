"""Reuse frozen ROAD membership and canonical knobs for a train-only extension."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import warnings

import numpy as np

from baseline import ROOT, sha256, time_features
from road_data import DEFAULT_ROAD_ROOT, WINDOW_SIZE, _read_capture, load_prepared
from run_pilot import validate_train_transform

TRAIN_FEATURES = ('train_timestamps', 'train_header', 'train_payload')


def array_hash(array):
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(json.dumps(list(value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def benign_runs(window_labels):
    """Return half-open raw-row spans, without joining separated benign runs."""
    benign = np.asarray(window_labels) == 0
    edges = np.diff(np.r_[False, benign, False].astype(np.int8))
    return [(int(a * WINDOW_SIZE), int(b * WINDOW_SIZE))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def encode_headers(ids):
    return ((np.asarray(ids, dtype=np.int64)[:, None] >> np.array([12, 8, 4, 0])) & 15)


def load_knobs(config):
    path = (ROOT / config['knob_module']).resolve()
    if sha256(path) != config['knob_module_sha256']:
        raise ValueError('Canonical knob source differs from the frozen campaign hash')
    spec = importlib.util.spec_from_file_location('p2_canonical_knobs', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def apply_knob(module, knob, timestamps, ids, payload, level, rng):
    """Dispatch only; scientific operators are imported, never reimplemented."""
    if knob == 'K1':
        timestamps = module.apply_timing_jitter(timestamps, ids, level, rng)
    elif knob == 'K2':
        timestamps, ids, _, payload = module.apply_id_permutation(
            timestamps, ids, np.full(len(ids), 8, dtype=np.int8), payload, level, rng)
    elif knob == 'K3':
        timestamps = module.apply_burst_ablation(timestamps, ids, level, rng)
    elif knob == 'K4':
        payload = module.apply_payload_degradation(payload, level, rng)
    elif knob == 'K5':
        payload = module.apply_cross_signal_decorrelation(payload, ids, level, rng)
    else:
        raise ValueError(f'Unknown knob: {knob}')
    return timestamps, ids, payload


def input_receipt(original, changed):
    validate_train_transform(original, changed)
    benign = original['train_labels'] == 0
    _, original_time = time_features(original['train_timestamps'])
    _, changed_time = time_features(changed['train_timestamps'])
    time_changed = original_time != changed_time
    feature_changed = (np.any(original['train_header'] != changed['train_header'], axis=2)
                       | np.any(original['train_payload'] != changed['train_payload'], axis=2)
                       | time_changed)
    protected = {key: array_hash(value) for key, value in changed.items()
                 if key not in TRAIN_FEATURES}
    durations = np.diff(changed['train_timestamps'], axis=1).sum(1)
    base_durations = np.diff(original['train_timestamps'], axis=1).sum(1)
    eligible = benign & (base_durations > 0)
    ratios = durations[eligible] / base_durations[eligible]
    return {
        'n_benign_training_windows': int(benign.sum()),
        'n_attack_training_windows_preserved': int((~benign).sum()),
        'model_input_identical': not bool(feature_changed.any()),
        'changed_model_input_windows': int(feature_changed.any(1).sum()),
        'changed_model_input_window_fraction_benign': float(feature_changed[benign].any(1).mean()),
        'changed_time_index_fraction_benign': float(time_changed[benign].mean()),
        'changed_time_index_windows_benign': int(time_changed[benign].any(1).sum()),
        'changed_raw_timestamp_fraction_benign': float((original['train_timestamps'][benign] != changed['train_timestamps'][benign]).mean()),
        'constant_time_index_window_fraction_benign_before': float((original_time[benign].min(1) == original_time[benign].max(1)).mean()),
        'constant_time_index_window_fraction_benign_after': float((changed_time[benign].min(1) == changed_time[benign].max(1)).mean()),
        'benign_window_duration_ratio_median': float(np.median(ratios)) if len(ratios) else None,
        'benign_window_duration_ratio_max': float(np.max(ratios)) if len(ratios) else None,
        'transformed_feature_hashes': {key: array_hash(changed[key]) for key in TRAIN_FEATURES},
        'protected_array_hashes': protected,
        'attack_feature_hashes': {key: array_hash(changed[key][~benign]) for key in TRAIN_FEATURES},
        'model_time_index_sha256': array_hash(changed_time),
        'all_protected_arrays_unchanged': True,
    }


class RoadKnobSource:
    """Cache raw training captures once; never read another corpus or resample."""
    def __init__(self, config):
        self.config = config
        self.module = load_knobs(config)
        self.arrays, self.manifest = load_prepared((ROOT / config['base_data']).resolve(),
                                                  road_root=config.get('road_root'))
        road_root = Path(self.manifest['road_root'])
        metadata_path = Path(self.manifest['metadata_source']['path'])
        if sha256(metadata_path) != self.manifest['metadata_source']['sha256']:
            raise ValueError('ROAD metadata changed')
        metadata = json.loads(metadata_path.read_text())
        self.captures = []
        for capture in self.manifest['captures']:
            if capture['split'] != 'train':
                continue
            path = road_root / 'attacks' / (capture['capture_name'] + '.log')
            frames, record = _read_capture(path, metadata[capture['capture_name']], capture['attack_class'])
            if record['sha256'] != capture['sha256']:
                raise ValueError('Raw training capture changed')
            n = len(frames) // WINDOW_SIZE * WINDOW_SIZE
            timestamps = np.array([f[0] / 1_000_000 for f in frames[:n]], dtype=np.float64)
            ids = np.array([f[1] for f in frames[:n]], dtype=np.int32)
            payload = np.array([list(f[2]) for f in frames[:n]], dtype=np.uint8)
            frame_labels = np.array([f[3] for f in frames[:n]], dtype=np.int64)
            labels = frame_labels.reshape(-1, WINDOW_SIZE).max(1)
            selected = np.flatnonzero(self.arrays['train_capture_index'] == capture['capture_index'])
            starts = self.arrays['train_window_start'][selected]
            rows = starts[:, None] + np.arange(WINDOW_SIZE)
            expected = (timestamps[rows].astype(np.float32), encode_headers(ids)[rows], payload[rows].astype(np.int64))
            for key, value in zip(TRAIN_FEATURES, expected):
                if not np.array_equal(value, self.arrays[key][selected]):
                    raise ValueError(f'Raw reconstruction differs from frozen feature: {key}')
            if not np.array_equal(labels[starts // WINDOW_SIZE], self.arrays['train_labels'][selected]):
                raise ValueError('Reconstructed training labels disagree')
            self.captures.append((capture, timestamps, ids, payload, labels, selected, rows))

    def transform(self, knob, level, seed):
        changed = dict(self.arrays)
        for key in TRAIN_FEATURES:
            changed[key] = self.arrays[key].copy()
        run_records, warning_counts = [], {}
        for capture, timestamps, ids, payload, labels, selected, rows in self.captures:
            changed_ts, changed_ids, changed_pay = timestamps.copy(), ids.copy(), payload.copy()
            for start, stop in benign_runs(labels):
                rng = np.random.default_rng(np.random.SeedSequence([
                    self.config['perturbation_seed_offset'], int(seed), int(knob[1:]),
                    capture['capture_index'], start]))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    ts, cid, pay = apply_knob(self.module, knob, timestamps[start:stop],
                        ids[start:stop], payload[start:stop], level, rng)
                for warning in caught:
                    message = str(warning.message)
                    warning_counts[message] = warning_counts.get(message, 0) + 1
                changed_ts[start:stop], changed_ids[start:stop], changed_pay[start:stop] = ts, cid, pay
                duration = timestamps[stop - 1] - timestamps[start]
                run_records.append({'capture_index': capture['capture_index'], 'start_row': start,
                    'stop_row_exclusive': stop, 'frames': stop - start,
                    'duration_ratio': float((ts[-1] - ts[0]) / duration) if duration > 0 else None,
                    'extends_past_next_original_frame': bool(stop < len(timestamps) and ts[-1] > timestamps[stop])})
            changed['train_timestamps'][selected] = changed_ts[rows].astype(np.float32)
            changed['train_header'][selected] = encode_headers(changed_ids)[rows]
            changed['train_payload'][selected] = changed_pay[rows].astype(np.int64)
        receipt = input_receipt(self.arrays, changed)
        receipt.update(knob=knob, level=level, seed=seed, run_count=len(run_records),
            runs=run_records, warnings=warning_counts,
            run_overlap_count=sum(row['extends_past_next_original_frame'] for row in run_records),
            interpretation=self.config['interpretation'])
        return changed, receipt
