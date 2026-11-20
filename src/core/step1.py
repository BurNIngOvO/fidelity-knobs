"""
Step 1: Dataset-Agnostic Dataset Examination
=============================================
Computes readiness checks, traffic fidelity metrics (timing, payload,
structural), and evaluation split strategy.

All dataset-specific logic is in the config object.
"""

import os
import sys
import json
import collections
import math
import time as time_module
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_config import DatasetConfig, FileEntry
from core.parsers import stream_frames, sha256_file, pad_data_to_8, shannon_entropy, jensen_shannon_divergence


# Lazy imports for plotting
def get_plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt

def get_sns():
    import seaborn as sns
    return sns


# ---------------------------------------------------------------------------
# 1.1/1.2 Readiness Checks
# ---------------------------------------------------------------------------
def compute_readiness(source_name, config, file_entry):
    """
    Stream through a data file, compute readiness checks.
    """
    print(f"  [1.1/1.2] Readiness checks for {source_name}...")

    total = 0
    invalid_ts = 0
    non_monotonic = 0
    non_monotonic_locations = []

    id_dlc_map = collections.defaultdict(set)
    id_payload_len = collections.defaultdict(set)
    label_counts = collections.Counter()
    id_counts = collections.Counter()

    prev_ts = None
    first_ts = None
    last_ts = None

    large_gaps = []
    GAP_THRESHOLD_S = 1.0

    for frame in stream_frames(file_entry.path, config, file_entry):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        total += 1
        if first_ts is None:
            first_ts = ts
        last_ts = ts

        if math.isnan(ts) or math.isinf(ts):
            invalid_ts += 1
            continue

        if prev_ts is not None:
            if ts < prev_ts:
                non_monotonic += 1
                if len(non_monotonic_locations) < 10:
                    non_monotonic_locations.append({"line": total, "ts": ts, "prev_ts": prev_ts})
            gap = ts - prev_ts
            if gap > GAP_THRESHOLD_S:
                large_gaps.append({"line": total, "ts": ts, "gap_s": round(gap, 4)})

        prev_ts = ts
        id_dlc_map[can_id].add(dlc)
        id_payload_len[can_id].add(len(data))
        label_counts[label] += 1
        id_counts[can_id] += 1

    dlc_inconsistent = {hex(k): sorted(v) for k, v in id_dlc_map.items() if len(v) > 1}

    payload_mismatch = {}
    for can_id in id_dlc_map:
        dlcs = id_dlc_map[can_id]
        lens = id_payload_len[can_id]
        if dlcs != lens:
            payload_mismatch[hex(can_id)] = {"dlcs": sorted(dlcs), "payload_lengths": sorted(lens)}

    return {
        "source": source_name,
        "total_frames": total,
        "invalid_timestamps": invalid_ts,
        "non_monotonic_count": non_monotonic,
        "non_monotonic_first_10": non_monotonic_locations,
        "session_gaps_gt_1s": large_gaps[:20],
        "session_gaps_count": len(large_gaps),
        "id_dlc_inconsistencies": dlc_inconsistent,
        "id_dlc_inconsistency_count": len(dlc_inconsistent),
        "payload_length_mismatches": payload_mismatch,
        "label_distribution": dict(label_counts),
        "unique_ids": len(id_dlc_map),
        "unique_id_list": [hex(k) for k in sorted(id_dlc_map.keys())],
        "top_20_ids_by_count": {hex(k): v for k, v in id_counts.most_common(20)},
        "first_ts": first_ts,
        "last_ts": last_ts,
        "duration_s": round(last_ts - first_ts, 4) if first_ts and last_ts else 0,
    }


# ---------------------------------------------------------------------------
# 1.3 Timing Metrics
# ---------------------------------------------------------------------------
def compute_timing(source_name, config, file_entry, benign_only=True,
                   burst_threshold_us=500):
    """
    Compute timing metrics: IAT distribution, burst detection, periodicity.
    """
    print(f"  [1.3] Timing metrics for {source_name}...")

    id_timestamps = collections.defaultdict(list)
    global_timestamps = []

    for frame in stream_frames(file_entry.path, config, file_entry):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        if benign_only and label != 'R':
            continue
        id_timestamps[can_id].append(ts)
        global_timestamps.append(ts)

    if len(global_timestamps) < 2:
        return {"error": f"Too few frames ({len(global_timestamps)}) for timing analysis"}

    global_ts = np.array(global_timestamps)
    global_iat = np.diff(global_ts)
    global_iat_us = global_iat * 1e6

    # Per-ID IAT
    per_id_timing = {}
    for can_id, ts_list in id_timestamps.items():
        if len(ts_list) < 2:
            continue
        ts_arr = np.array(ts_list)
        iat = np.diff(ts_arr)
        iat_us = iat * 1e6

        # Dominant period: mode of IAT histogram (binned to 10us)
        if len(iat_us) > 10:
            p99 = np.percentile(iat_us, 99)
            if p99 > 0:
                hist_counts, hist_edges = np.histogram(iat_us, bins=np.arange(0, p99 + 10, 10))
                if len(hist_counts) > 0:
                    dominant_bin = np.argmax(hist_counts)
                    dominant_period_us = (hist_edges[dominant_bin] + hist_edges[dominant_bin + 1]) / 2
                else:
                    dominant_period_us = float(np.median(iat_us))
            else:
                dominant_period_us = float(np.median(iat_us))
        else:
            dominant_period_us = float(np.median(iat_us))

        per_id_timing[hex(can_id)] = {
            "count": len(ts_list),
            "iat_mean_us": float(np.mean(iat_us)),
            "iat_std_us": float(np.std(iat_us)),
            "iat_median_us": float(np.median(iat_us)),
            "iat_min_us": float(np.min(iat_us)),
            "iat_max_us": float(np.max(iat_us)),
            "iat_p5_us": float(np.percentile(iat_us, 5)),
            "iat_p95_us": float(np.percentile(iat_us, 95)),
            "dominant_period_us": float(dominant_period_us),
            "cv": float(np.std(iat_us) / np.mean(iat_us)) if np.mean(iat_us) > 0 else 0,
        }

    # Burst detection
    burst_mask = global_iat_us < burst_threshold_us
    burst_ratio = float(np.mean(burst_mask))

    burst_sizes = []
    current_burst = 0
    for is_burst in burst_mask:
        if is_burst:
            current_burst += 1
        else:
            if current_burst > 0:
                burst_sizes.append(current_burst)
            current_burst = 0
    if current_burst > 0:
        burst_sizes.append(current_burst)

    burst_sizes_arr = np.array(burst_sizes) if burst_sizes else np.array([0])
    non_burst_iats = global_iat_us[~burst_mask]

    # Periodicity summary: count IDs with low CV (< 0.3) as "clearly periodic"
    n_periodic = sum(1 for v in per_id_timing.values() if v["cv"] < 0.3)

    # Multi-threshold burst sweep (10, 50, 100, 200, 500, 1000 us)
    sweep_thresholds = [10, 50, 100, 200, 300, 500, 1000]
    burst_sweep = {}
    for th in sweep_thresholds:
        mask = global_iat_us < th
        burst_sweep[th] = round(float(np.mean(mask)), 6)

    # IAT sample for plotting (cap at 500k for performance)
    rng = np.random.default_rng(42)
    sample_size = min(500000, len(global_iat_us))
    iat_sample = rng.choice(global_iat_us, size=sample_size, replace=False) if len(global_iat_us) > sample_size else global_iat_us

    return {
        "total_benign_frames": len(global_timestamps),
        "global_iat_stats": {
            "mean_us": float(np.mean(global_iat_us)),
            "std_us": float(np.std(global_iat_us)),
            "median_us": float(np.median(global_iat_us)),
            "min_us": float(np.min(global_iat_us)),
            "max_us": float(np.max(global_iat_us)),
            "p1_us": float(np.percentile(global_iat_us, 1)),
            "p5_us": float(np.percentile(global_iat_us, 5)),
            "p95_us": float(np.percentile(global_iat_us, 95)),
            "p99_us": float(np.percentile(global_iat_us, 99)),
        },
        "burst_detection": {
            "threshold_us": burst_threshold_us,
            "burst_ratio": burst_ratio,
            "total_bursts": len(burst_sizes),
            "burst_size_mean": float(np.mean(burst_sizes_arr)),
            "burst_size_max": int(np.max(burst_sizes_arr)),
            "burst_size_median": float(np.median(burst_sizes_arr)),
            "inter_burst_gap_mean_us": float(np.mean(non_burst_iats)) if len(non_burst_iats) > 0 else None,
            "inter_burst_gap_median_us": float(np.median(non_burst_iats)) if len(non_burst_iats) > 0 else None,
        },
        "burst_threshold_sweep": burst_sweep,
        "periodicity": {
            "n_periodic_ids_cv_lt_0.3": n_periodic,
            "n_total_ids": len(per_id_timing),
        },
        "per_id_timing_summary": per_id_timing,
        "_iat_sample_us": iat_sample.tolist(),
    }


# ---------------------------------------------------------------------------
# 1.3 Payload Metrics
# ---------------------------------------------------------------------------
def compute_payload(source_name, config, file_entry, benign_only=True):
    """
    Compute payload metrics: byte entropy, constant-byte ratio,
    byte-position constancy map, counter detection, n-gram stats.
    """
    print(f"  [1.3] Payload metrics for {source_name}...")

    id_byte_values = collections.defaultdict(lambda: [[] for _ in range(8)])
    id_frame_count = collections.Counter()
    id_dlc = {}

    for frame in stream_frames(file_entry.path, config, file_entry):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        if benign_only and label != 'R':
            continue
        id_frame_count[can_id] += 1
        id_dlc[can_id] = dlc
        for pos in range(min(dlc, 8)):
            id_byte_values[can_id][pos].append(data[pos] if pos < len(data) else 0)

    per_id_payload = {}
    byte_constancy_map = {}

    for can_id in sorted(id_byte_values.keys()):
        byte_vals = id_byte_values[can_id]
        dlc_eff = id_dlc.get(can_id, 8)

        byte_entropies = []
        byte_stds = []
        constancy = []
        for pos in range(dlc_eff):
            vals = byte_vals[pos]
            if vals:
                byte_entropies.append(shannon_entropy(vals))
                byte_stds.append(float(np.std(vals)))
                constancy.append(float(np.std(vals)) < 1.0)
            else:
                byte_entropies.append(0.0)
                byte_stds.append(0.0)
                constancy.append(True)

        constant_ratio = sum(1 for c in constancy if c) / max(len(constancy), 1)

        # Counter detection
        suspected_counters = []
        for pos in range(dlc_eff):
            vals = byte_vals[pos]
            if len(vals) < 100:
                continue
            sample = vals[:min(10000, len(vals))]
            diffs = np.diff(sample)
            positive_or_wrap = np.sum((diffs > 0) | (diffs < -200)) / len(diffs)
            if positive_or_wrap > 0.8:
                suspected_counters.append(pos)

        # Top-10 2-byte bigrams
        bigram_counts = collections.Counter()
        if dlc_eff >= 2:
            n_sample = min(50000, id_frame_count[can_id])
            for i in range(n_sample):
                if i >= len(byte_vals[0]):
                    break
                for pos in range(dlc_eff - 1):
                    if i < len(byte_vals[pos]) and i < len(byte_vals[pos + 1]):
                        bigram = (byte_vals[pos][i], byte_vals[pos + 1][i])
                        bigram_counts[bigram] += 1

        top_bigrams = [
            {"bytes": list(k), "hex": f"{k[0]:02x}{k[1]:02x}", "count": v}
            for k, v in bigram_counts.most_common(10)
        ]

        per_id_payload[hex(can_id)] = {
            "frame_count": id_frame_count[can_id],
            "effective_dlc": dlc_eff,
            "byte_entropies": [round(e, 4) for e in byte_entropies],
            "mean_byte_entropy": round(float(np.mean(byte_entropies)), 4) if byte_entropies else 0,
            "byte_stds": [round(s, 2) for s in byte_stds],
            "constant_byte_ratio": round(constant_ratio, 4),
            "constant_positions": [i for i, c in enumerate(constancy) if c],
            "variable_positions": [i for i, c in enumerate(constancy) if not c],
            "suspected_counter_positions": suspected_counters,
            "top_10_bigrams": top_bigrams,
        }

        byte_constancy_map[hex(can_id)] = constancy

    return {
        "per_id_payload": per_id_payload,
        "byte_constancy_map": byte_constancy_map,
    }


# ---------------------------------------------------------------------------
# 1.3 Structural Metrics
# ---------------------------------------------------------------------------
def compute_structural(source_name, config, file_entry, benign_only=True):
    """
    Compute structural metrics: ID frequency, frequency stability (JSD),
    ID transition matrix.
    """
    print(f"  [1.3] Structural metrics for {source_name}...")

    id_sequence = []
    id_counts = collections.Counter()

    for frame in stream_frames(file_entry.path, config, file_entry):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        if benign_only and label != 'R':
            continue
        id_sequence.append(can_id)
        id_counts[can_id] += 1

    n = len(id_sequence)
    all_ids = sorted(id_counts.keys())
    id_to_idx = {cid: i for i, cid in enumerate(all_ids)}

    id_freq = {hex(k): v for k, v in id_counts.most_common()}

    # Frequency stability: JSD between N=10 chunks
    N_CHUNKS = 10
    chunk_size = n // N_CHUNKS
    if chunk_size > 0:
        chunk_freqs = []
        for c in range(N_CHUNKS):
            start = c * chunk_size
            end = start + chunk_size if c < N_CHUNKS - 1 else n
            chunk_counter = collections.Counter(id_sequence[start:end])
            freq_arr = np.array([chunk_counter.get(cid, 0) for cid in all_ids], dtype=np.float64)
            chunk_freqs.append(freq_arr)

        jsd_values = []
        for i in range(len(chunk_freqs) - 1):
            jsd = jensen_shannon_divergence(chunk_freqs[i], chunk_freqs[i + 1])
            jsd_values.append(float(jsd))
    else:
        jsd_values = []

    # Transition matrix
    n_ids = len(all_ids)
    transition_matrix = np.zeros((n_ids, n_ids), dtype=np.int64)
    for i in range(len(id_sequence) - 1):
        src = id_to_idx[id_sequence[i]]
        dst = id_to_idx[id_sequence[i + 1]]
        transition_matrix[src, dst] += 1

    # Top-20 transitions
    top_transitions = []
    flat_indices = np.argsort(transition_matrix.ravel())[::-1]
    for idx in flat_indices[:20]:
        src_idx = idx // n_ids
        dst_idx = idx % n_ids
        count = transition_matrix[src_idx, dst_idx]
        if count == 0:
            break
        top_transitions.append({
            "from": hex(all_ids[src_idx]),
            "to": hex(all_ids[dst_idx]),
            "count": int(count),
            "probability": round(count / max(1, transition_matrix[src_idx].sum()), 4),
        })

    # Transition entropy per ID
    transition_entropy = {}
    for i, cid in enumerate(all_ids):
        row = transition_matrix[i].astype(np.float64)
        row_sum = row.sum()
        if row_sum == 0:
            transition_entropy[hex(cid)] = 0.0
            continue
        probs = row / row_sum
        probs = probs[probs > 0]
        ent = -np.sum(probs * np.log2(probs))
        transition_entropy[hex(cid)] = round(float(ent), 4)

    return {
        "id_frequency": id_freq,
        "frequency_stability": {
            "n_chunks": N_CHUNKS,
            "jsd_consecutive_pairs": jsd_values,
            "jsd_mean": round(float(np.mean(jsd_values)), 6) if jsd_values else None,
            "jsd_max": round(float(np.max(jsd_values)), 6) if jsd_values else None,
        },
        "top_20_transitions": top_transitions,
        "transition_entropy_per_id": transition_entropy,
        "_transition_matrix_ids": [hex(cid) for cid in all_ids],
        "_transition_matrix": transition_matrix.tolist() if n_ids <= 60 else "OMITTED_TOO_LARGE",
    }


# ---------------------------------------------------------------------------
# 1.4 Evaluation Splits (attack files only)
# ---------------------------------------------------------------------------
def compute_splits(source_name, config, file_entry, buffer_s=2.0):
    """
    Identify attack onset/offset, create train/test splits.
    Handles both inline labels and metadata-based labels.
    """
    print(f"  [1.4] Evaluation splits for {source_name}...")

    timestamps = []
    labels = []

    for frame in stream_frames(file_entry.path, config, file_entry):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        timestamps.append(ts)
        labels.append(label)

    ts_arr = np.array(timestamps)
    label_arr = np.array(labels)
    n = len(ts_arr)

    if n == 0:
        return {"error": "No frames found"}

    # Find attack intervals: contiguous blocks of 'T' labels
    is_attack = (label_arr == 'T')
    n_attack = int(np.sum(is_attack))

    if n_attack == 0:
        return {
            "attack_type": source_name,
            "n_attack_frames": 0,
            "note": "No attack frames found (label may be metadata-based with no matching intervals)",
        }

    diff = np.diff(is_attack.astype(int))
    onsets = np.where(diff == 1)[0] + 1
    offsets = np.where(diff == -1)[0]

    if is_attack[0]:
        onsets = np.concatenate([[0], onsets])
    if is_attack[-1]:
        offsets = np.concatenate([offsets, [n - 1]])

    attack_intervals = []
    for on_idx, off_idx in zip(onsets, offsets):
        attack_intervals.append({
            "onset_ts": float(ts_arr[on_idx]),
            "offset_ts": float(ts_arr[off_idx]),
            "onset_idx": int(on_idx),
            "offset_idx": int(off_idx),
            "n_attack_frames": int(off_idx - on_idx + 1),
            "duration_s": round(float(ts_arr[off_idx] - ts_arr[on_idx]), 4),
        })

    durations = [iv["duration_s"] for iv in attack_intervals]
    mean_dur = float(np.mean(durations)) if durations else 0
    max_dur = float(np.max(durations)) if durations else 0
    min_dur = float(np.min(durations)) if durations else 0

    # Buffer zone masking
    train_mask = np.ones(n, dtype=bool)
    for iv in attack_intervals:
        onset_ts = iv["onset_ts"]
        offset_ts = iv["offset_ts"]
        buf_start = np.searchsorted(ts_arr, onset_ts - buffer_s, side='left')
        buf_end = np.searchsorted(ts_arr, offset_ts + buffer_s, side='right')
        train_mask[buf_start:buf_end] = False

    train_count = int(np.sum(train_mask))
    test_count = n - train_count
    test_attack = int(np.sum(is_attack & ~train_mask))
    test_benign = test_count - test_attack

    # Buffer zone coverage
    recording_duration = float(ts_arr[-1] - ts_arr[0])
    buffer_coverage = 0.0
    if recording_duration > 0:
        # Merge overlapping buffer intervals
        buffer_intervals = []
        for iv in attack_intervals:
            buf_start_ts = iv["onset_ts"] - buffer_s
            buf_end_ts = iv["offset_ts"] + buffer_s
            buffer_intervals.append((buf_start_ts, buf_end_ts))
        buffer_intervals.sort()
        merged = []
        for start, end in buffer_intervals:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        total_buffer_time = sum(end - start for start, end in merged)
        buffer_coverage = total_buffer_time / recording_duration

    return {
        "attack_type": source_name,
        "attack_intervals": attack_intervals[:50],
        "n_attack_intervals": len(attack_intervals),
        "n_attack_frames": n_attack,
        "attack_duration_stats": {
            "mean_s": round(mean_dur, 4),
            "max_s": round(max_dur, 4),
            "min_s": round(min_dur, 4),
        },
        "buffer_window_s": buffer_s,
        "buffer_coverage_pct": round(buffer_coverage * 100, 2),
        "split_sizes": {
            "train_frames": train_count,
            "test_frames": test_count,
            "test_attack_frames": test_attack,
            "test_benign_frames": test_benign,
            "test_attack_ratio": round(test_attack / max(1, test_count), 4),
        },
        "temporal_order_preserved": True,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_iat_distribution(timing_results, source_name, out_dir, burst_threshold_us=500):
    """Plot IAT histogram with burst threshold annotation."""
    plt = get_plt()
    iat_sample = timing_results.get("_iat_sample_us", [])
    if not iat_sample:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    iat_arr = np.array(iat_sample)

    ax = axes[0]
    iat_clipped = np.clip(iat_arr, 0, 5000)
    ax.hist(iat_clipped, bins=200, density=True, alpha=0.7, color='steelblue')
    ax.axvline(x=burst_threshold_us, color='red', linestyle='--',
               label=f'Burst threshold ({burst_threshold_us} us)')
    ax.set_xlabel('Inter-arrival time (us)')
    ax.set_ylabel('Density')
    ax.set_title(f'{source_name} - Global IAT Distribution (0-5000 us)')
    ax.legend()

    ax = axes[1]
    iat_zoomed = iat_arr[iat_arr < 1000]
    if len(iat_zoomed) > 0:
        ax.hist(iat_zoomed, bins=200, density=True, alpha=0.7, color='steelblue')
        ax.axvline(x=burst_threshold_us, color='red', linestyle='--',
                   label=f'Burst threshold ({burst_threshold_us} us)')
        ax.set_xlabel('Inter-arrival time (us)')
        ax.set_ylabel('Density')
        ax.set_title(f'{source_name} - IAT Distribution (0-1000 us, zoomed)')
        ax.legend()

    plt.tight_layout()
    path = out_dir / f"iat_distribution_{source_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


def plot_id_frequency(structural_results, source_name, out_dir):
    """Plot ID frequency distribution."""
    plt = get_plt()
    freq = structural_results["id_frequency"]
    ids = list(freq.keys())
    counts = list(freq.values())

    fig, ax = plt.subplots(figsize=(max(10, len(ids) * 0.3), 5))
    ax.bar(range(len(ids)), counts, color='steelblue', alpha=0.8)
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(ids, rotation=90, fontsize=7)
    ax.set_ylabel('Frame count')
    ax.set_title(f'{source_name} - CAN ID Frequency (benign frames)')
    ax.set_xlabel('CAN ID')

    plt.tight_layout()
    path = out_dir / f"id_frequency_{source_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


def plot_byte_constancy(payload_results, source_name, out_dir):
    """Plot byte-position constancy map as heatmap."""
    plt = get_plt()
    sns = get_sns()

    constancy = payload_results["byte_constancy_map"]
    if not constancy:
        return

    ids = sorted(constancy.keys())
    max_dlc = max(len(v) for v in constancy.values())
    matrix = np.full((len(ids), max_dlc), np.nan)

    for i, cid in enumerate(ids):
        for j, is_const in enumerate(constancy[cid]):
            matrix[i, j] = 1.0 if is_const else 0.0

    fig, ax = plt.subplots(figsize=(8, max(6, len(ids) * 0.3)))
    sns.heatmap(matrix, ax=ax, cmap='RdYlGn', vmin=0, vmax=1,
                xticklabels=[f'B{i}' for i in range(max_dlc)],
                yticklabels=ids,
                cbar_kws={'label': 'Constant (1=constant, 0=variable)'})
    ax.set_xlabel('Byte position')
    ax.set_ylabel('CAN ID')
    ax.set_title(f'{source_name} - Byte Position Constancy Map (benign frames)')

    plt.tight_layout()
    path = out_dir / f"byte_constancy_{source_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


def plot_transition_matrix(structural_results, source_name, out_dir):
    """Plot ID transition matrix as heatmap."""
    plt = get_plt()
    sns = get_sns()

    matrix = structural_results.get("_transition_matrix")
    if matrix == "OMITTED_TOO_LARGE" or matrix is None:
        print(f"    Skipping transition matrix plot for {source_name} (too many IDs)")
        return

    ids = structural_results["_transition_matrix_ids"]
    mat = np.array(matrix, dtype=np.float64)

    if mat.ndim < 2 or mat.shape[0] < 2:
        print(f"    Skipping transition matrix plot for {source_name} (too few IDs: {len(ids)})")
        return

    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    mat_prob = mat / row_sums

    fig, ax = plt.subplots(figsize=(max(10, len(ids) * 0.25), max(8, len(ids) * 0.2)))
    sns.heatmap(mat_prob, ax=ax, cmap='YlOrRd',
                xticklabels=ids, yticklabels=ids,
                cbar_kws={'label': 'Transition probability'})
    ax.set_xlabel('To CAN ID')
    ax.set_ylabel('From CAN ID')
    ax.set_title(f'{source_name} - ID Transition Probability Matrix (benign)')

    plt.tight_layout()
    path = out_dir / f"transition_matrix_{source_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


# ---------------------------------------------------------------------------
# JSON cleaning
# ---------------------------------------------------------------------------
def clean_for_json(obj):
    """Recursively clean objects for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items()
                if not (isinstance(k, str) and k.startswith('_'))}
    elif isinstance(obj, list):
        return [clean_for_json(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def run_step1(config: DatasetConfig, primary_benign_source=None,
              primary_attack_for_payload=None, burst_threshold_us=500,
              max_benign_full=2, max_benign_readiness=4):
    """
    Execute Step 1 (Dataset Examination) for any dataset.

    Parameters
    ----------
    config : DatasetConfig
        Dataset configuration object.
    primary_benign_source : str, optional
        Name of the primary benign source for detailed analysis.
        If None, uses the first benign file.
    primary_attack_for_payload : str, optional
        Attack type for detailed payload/structural analysis.
        If None, computes payload/structural for all attack files.
    burst_threshold_us : int
        Primary burst detection threshold in microseconds.
    max_benign_full : int
        Maximum number of benign files to do full analysis (timing+payload+structural).
        Additional benign files only get readiness checks.
    max_benign_readiness : int
        Maximum number of benign files to process for readiness checks.
        Set to a large number (e.g., 999) to process all.
    """
    print("=" * 70)
    print(f"Step 1: Dataset Examination -- {config.display_name}")
    print("=" * 70)
    t_start = time_module.time()

    step1_out = config.output_root / "step1"
    os.makedirs(step1_out, exist_ok=True)

    all_results = {}
    file_entries = config.get_files()

    # Separate benign and attack files
    benign_entries = [fe for fe in file_entries if fe.role == "benign"]
    attack_entries = [fe for fe in file_entries if fe.role == "attack"]

    # ========================================
    # Part A: Benign traffic
    # ========================================
    n_benign = len(benign_entries)
    if n_benign > max_benign_readiness:
        print(f"\n  Note: {n_benign} benign files found, processing {max_benign_readiness} for readiness, "
              f"{max_benign_full} for full analysis")

    for i, fe in enumerate(benign_entries):
        if i >= max_benign_readiness:
            print(f"\n  Skipping remaining {n_benign - i} benign files (limit={max_benign_readiness})")
            break

        source_name = f"benign_{fe.path.stem}" if len(benign_entries) > 1 else "benign"
        print(f"\n{'=' * 60}")
        print(f"Processing: BENIGN [{i+1}/{min(n_benign, max_benign_readiness)}] — {fe.path.name}")
        print(f"{'=' * 60}")

        results = {}
        results["readiness"] = compute_readiness(source_name, config, fe)

        # Full analysis only for first N files
        is_primary = (primary_benign_source is None and i == 0) or \
                     (primary_benign_source and fe.path.stem == primary_benign_source)
        do_full = (i < max_benign_full) or is_primary

        if do_full:
            results["timing"] = compute_timing(source_name, config, fe,
                                               benign_only=False,
                                               burst_threshold_us=burst_threshold_us)

            if is_primary or (len(benign_entries) == 1) or (i == 0 and primary_benign_source is None):
                results["payload"] = compute_payload(source_name, config, fe, benign_only=False)
                results["structural"] = compute_structural(source_name, config, fe, benign_only=False)
            else:
                results["payload"] = "SEE_primary_benign"
                results["structural"] = "SEE_primary_benign"
        else:
            results["timing"] = "SKIPPED_readiness_only"
            results["payload"] = "SEE_primary_benign"
            results["structural"] = "SEE_primary_benign"

        all_results[source_name] = results

    # ========================================
    # Part B: Attack datasets
    # ========================================
    for fe in attack_entries:
        source_name = fe.attack_type
        print(f"\n{'=' * 60}")
        print(f"Processing: {source_name} ({fe.path.name})")
        print(f"{'=' * 60}")

        results = {}
        results["readiness"] = compute_readiness(source_name, config, fe)
        results["timing"] = compute_timing(source_name, config, fe,
                                           benign_only=True,
                                           burst_threshold_us=burst_threshold_us)

        # Payload/structural: per-config decision
        compute_full = (primary_attack_for_payload is None) or \
                       (fe.attack_type == primary_attack_for_payload)
        if compute_full:
            results["payload"] = compute_payload(source_name, config, fe, benign_only=True)
            results["structural"] = compute_structural(source_name, config, fe, benign_only=True)
        else:
            results["payload"] = f"SEE_{primary_attack_for_payload}_OR_benign"
            results["structural"] = f"SEE_{primary_attack_for_payload}_OR_benign"

        # Splits
        results["splits"] = compute_splits(source_name, config, fe)

        all_results[source_name] = results

    # ========================================
    # Plots
    # ========================================
    print(f"\n{'=' * 60}")
    print("Generating plots...")
    print(f"{'=' * 60}")

    for source_name, results in all_results.items():
        if isinstance(results.get("timing"), dict) and "error" not in results["timing"]:
            plot_iat_distribution(results["timing"], source_name, step1_out,
                                 burst_threshold_us=burst_threshold_us)

        if isinstance(results.get("structural"), dict):
            plot_id_frequency(results["structural"], source_name, step1_out)
            plot_transition_matrix(results["structural"], source_name, step1_out)

        if isinstance(results.get("payload"), dict):
            plot_byte_constancy(results["payload"], source_name, step1_out)

    # ========================================
    # Save results
    # ========================================
    results_clean = clean_for_json(all_results)

    results_path = step1_out / "step1_results.json"
    with open(results_path, 'w') as f:
        json.dump(results_clean, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    # Update checksums
    checksums_path = config.output_root / "checksums.json"
    if checksums_path.exists():
        with open(checksums_path, 'r') as f:
            checksums = json.load(f)
    else:
        checksums = {}

    for fpath in step1_out.glob("*"):
        if fpath.is_file():
            checksums[fpath.name] = sha256_file(fpath)

    with open(checksums_path, 'w') as f:
        json.dump(checksums, f, indent=2)

    elapsed = time_module.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"Step 1 complete in {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"{'=' * 70}")

    # Print summary
    for source_name, results in all_results.items():
        r = results.get("readiness", {})
        if not isinstance(r, dict):
            continue
        print(f"\n  {source_name}:")
        print(f"    Frames: {r.get('total_frames', 0):,}  |  Non-monotonic: {r.get('non_monotonic_count', 0)}")
        print(f"    Session gaps >1s: {r.get('session_gaps_count', 0)}  |  Unique IDs: {r.get('unique_ids', 0)}")
        print(f"    DLC inconsistencies: {r.get('id_dlc_inconsistency_count', 0)}")
        print(f"    Labels: {r.get('label_distribution', {})}")

        t = results.get("timing", {})
        if isinstance(t, dict) and "global_iat_stats" in t:
            print(f"    IAT: mean={t['global_iat_stats']['mean_us']:.1f} us, "
                  f"median={t['global_iat_stats']['median_us']:.1f} us")
            bd = t.get("burst_detection", {})
            if bd:
                print(f"    Burst ratio ({bd.get('threshold_us', '?')} us): "
                      f"{bd.get('burst_ratio', 0):.4f} ({bd.get('burst_ratio', 0) * 100:.2f}%)")

        s = results.get("splits", {})
        if isinstance(s, dict) and "split_sizes" in s:
            ss = s["split_sizes"]
            print(f"    Split: train={ss['train_frames']:,}, test={ss['test_frames']:,}, "
                  f"attack_ratio={ss['test_attack_ratio']:.4f}")

    return all_results
