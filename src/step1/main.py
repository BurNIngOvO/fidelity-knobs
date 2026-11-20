"""
Step 1: Dataset Examination for Evaluation Needs
=================================================
Computes dataset readiness checks, traffic fidelity metrics,
and evaluation split strategy for the Car-Hacking dataset.

Processes:
  - All 4 attack CSVs (DoS, Fuzzy, gear, RPM)
  - normal_run_data.txt (clean benign traffic)

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\Conda\envs\Data_eva\python.exe" src/step1/main.py

Memory strategy: Streams data per-ID where possible.
Full-dataset passes use chunked accumulation, not full DataFrame loads.

Expected runtime: ~15-25 minutes depending on disk speed.

Dependencies: numpy, matplotlib, seaborn, scipy
"""

import os
import sys
import json
import collections
import math
import time as time_module
from pathlib import Path

import numpy as np

# Add step1 to path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    PROJECT_ROOT, DATA_ROOT, OUTPUTS_ROOT, STEP1_OUT,
    parse_attack_csv_line, parse_normal_txt_line,
    stream_frames, pad_data_to_8, shannon_entropy,
    jensen_shannon_divergence, sha256_file
)

# Lazy imports for plotting (only when needed)
def get_plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt

def get_sns():
    import seaborn as sns
    return sns

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ATTACK_FILES = {
    "DoS": DATA_ROOT / "DoS_dataset.csv",
    "Fuzzy": DATA_ROOT / "Fuzzy_dataset.csv",
    "gear": DATA_ROOT / "gear_dataset.csv",
    "RPM": DATA_ROOT / "RPM_dataset.csv",
}

NORMAL_FILE = DATA_ROOT / "normal_run_data" / "normal_run_data.txt"

# Primary attack file for detailed analysis (longest recording = most benign data)
PRIMARY_ATTACK = "RPM"

# Burst detection threshold (microseconds)
BURST_THRESHOLD_US = 500


# ---------------------------------------------------------------------------
# Generic readiness check (works for both parsers)
# ---------------------------------------------------------------------------
def compute_readiness(source_name, filepath, parser_fn):
    """
    Stream through a data file, compute readiness checks.
    Works with both attack CSV and normal TXT parsers.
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

    for frame in stream_frames(filepath, parser_fn):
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
        "top_20_ids_by_count": {hex(k): v for k, v in id_counts.most_common(20)},
        "first_ts": first_ts,
        "last_ts": last_ts,
        "duration_s": round(last_ts - first_ts, 4) if first_ts and last_ts else 0,
    }


# ---------------------------------------------------------------------------
# Generic timing metrics
# ---------------------------------------------------------------------------
def compute_timing(source_name, filepath, parser_fn, benign_only=True):
    """
    Compute timing metrics: IAT distribution, burst detection, periodicity.
    """
    print(f"  [1.3] Timing metrics for {source_name}...")

    id_timestamps = collections.defaultdict(list)
    global_timestamps = []

    for frame in stream_frames(filepath, parser_fn):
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
            hist_counts, hist_edges = np.histogram(iat_us, bins=np.arange(0, np.percentile(iat_us, 99) + 10, 10))
            if len(hist_counts) > 0:
                dominant_bin = np.argmax(hist_counts)
                dominant_period_us = (hist_edges[dominant_bin] + hist_edges[dominant_bin + 1]) / 2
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
    burst_mask = global_iat_us < BURST_THRESHOLD_US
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

    # IAT sample for plotting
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
            "threshold_us": BURST_THRESHOLD_US,
            "burst_ratio": burst_ratio,
            "total_bursts": len(burst_sizes),
            "burst_size_mean": float(np.mean(burst_sizes_arr)),
            "burst_size_max": int(np.max(burst_sizes_arr)),
            "burst_size_median": float(np.median(burst_sizes_arr)),
            "inter_burst_gap_mean_us": float(np.mean(non_burst_iats)) if len(non_burst_iats) > 0 else None,
            "inter_burst_gap_median_us": float(np.median(non_burst_iats)) if len(non_burst_iats) > 0 else None,
        },
        "periodicity": {
            "n_periodic_ids_cv_lt_0.3": n_periodic,
            "n_total_ids": len(per_id_timing),
        },
        "per_id_timing_summary": per_id_timing,
        "_iat_sample_us": iat_sample.tolist(),
    }


# ---------------------------------------------------------------------------
# Generic payload metrics
# ---------------------------------------------------------------------------
def compute_payload(source_name, filepath, parser_fn, benign_only=True):
    """
    Compute payload metrics: byte entropy, constant-byte ratio,
    byte-position constancy map, counter detection, n-gram stats.
    """
    print(f"  [1.3] Payload metrics for {source_name}...")

    id_byte_values = collections.defaultdict(lambda: [[] for _ in range(8)])
    id_frame_count = collections.Counter()
    id_dlc = {}

    for frame in stream_frames(filepath, parser_fn):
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
                    if i < len(byte_vals[pos]) and i < len(byte_vals[pos+1]):
                        bigram = (byte_vals[pos][i], byte_vals[pos+1][i])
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
# Generic structural metrics
# ---------------------------------------------------------------------------
def compute_structural(source_name, filepath, parser_fn, benign_only=True):
    """
    Compute structural metrics: ID frequency, frequency stability (JSD),
    ID transition matrix.
    """
    print(f"  [1.3] Structural metrics for {source_name}...")

    id_sequence = []
    id_counts = collections.Counter()

    for frame in stream_frames(filepath, parser_fn):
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
            jsd = jensen_shannon_divergence(chunk_freqs[i], chunk_freqs[i+1])
            jsd_values.append(float(jsd))
    else:
        jsd_values = []

    # Transition matrix
    n_ids = len(all_ids)
    transition_matrix = np.zeros((n_ids, n_ids), dtype=np.int64)
    for i in range(len(id_sequence) - 1):
        src = id_to_idx[id_sequence[i]]
        dst = id_to_idx[id_sequence[i+1]]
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
        "_transition_matrix": transition_matrix.tolist() if n_ids <= 50 else "OMITTED_TOO_LARGE",
    }


# ---------------------------------------------------------------------------
# Task 1.4: Evaluation Split Strategy (attack CSVs only)
# ---------------------------------------------------------------------------
def compute_splits(attack_type, filepath):
    """
    Identify attack onset/offset, create train/test splits.
    Optimized: uses numpy array for efficient masking.
    """
    print(f"  [1.4] Evaluation splits for {attack_type}...")

    timestamps = []
    labels = []

    for frame in stream_frames(filepath, parse_attack_csv_line):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        timestamps.append(ts)
        labels.append(label)

    ts_arr = np.array(timestamps)
    label_arr = np.array(labels)
    n = len(ts_arr)

    # Find attack intervals: contiguous blocks of 'T' labels
    is_attack = (label_arr == 'T')
    # Find transitions
    diff = np.diff(is_attack.astype(int))
    onsets = np.where(diff == 1)[0] + 1   # index where attack starts
    offsets = np.where(diff == -1)[0]       # index where attack ends

    # Handle edge cases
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

    # Buffer window
    BUFFER_S = 2.0

    # Efficient masking: for each attack interval, mark buffer zone
    train_mask = np.ones(n, dtype=bool)
    for iv in attack_intervals:
        onset_ts = iv["onset_ts"]
        offset_ts = iv["offset_ts"]
        # Binary search for buffer boundaries
        buf_start = np.searchsorted(ts_arr, onset_ts - BUFFER_S, side='left')
        buf_end = np.searchsorted(ts_arr, offset_ts + BUFFER_S, side='right')
        train_mask[buf_start:buf_end] = False

    train_count = int(np.sum(train_mask))
    test_count = n - train_count
    test_attack = int(np.sum(is_attack & ~train_mask))
    test_benign = test_count - test_attack

    return {
        "attack_type": attack_type,
        "attack_intervals": attack_intervals[:50],
        "n_attack_intervals": len(attack_intervals),
        "attack_duration_stats": {
            "mean_s": round(mean_dur, 4),
            "max_s": round(max_dur, 4),
            "min_s": round(min_dur, 4),
        },
        "buffer_window_s": BUFFER_S,
        "buffer_justification": (
            f"2.0s buffer chosen: at ~240us IAT, this covers ~8000 frames. "
            f"Mean attack duration is {mean_dur:.2f}s. Buffer ensures no "
            f"frames adjacent to attacks contaminate training data."
        ),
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
def plot_iat_distribution(timing_results, source_name):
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
    ax.axvline(x=BURST_THRESHOLD_US, color='red', linestyle='--', label=f'Burst threshold ({BURST_THRESHOLD_US} us)')
    ax.set_xlabel('Inter-arrival time (us)')
    ax.set_ylabel('Density')
    ax.set_title(f'{source_name} - Global IAT Distribution (0-5000 us)')
    ax.legend()

    ax = axes[1]
    iat_zoomed = iat_arr[iat_arr < 1000]
    if len(iat_zoomed) > 0:
        ax.hist(iat_zoomed, bins=200, density=True, alpha=0.7, color='steelblue')
        ax.axvline(x=BURST_THRESHOLD_US, color='red', linestyle='--', label=f'Burst threshold ({BURST_THRESHOLD_US} us)')
        ax.set_xlabel('Inter-arrival time (us)')
        ax.set_ylabel('Density')
        ax.set_title(f'{source_name} - IAT Distribution (0-1000 us, zoomed)')
        ax.legend()

    plt.tight_layout()
    path = STEP1_OUT / f"iat_distribution_{source_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


def plot_id_frequency(structural_results, source_name):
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
    path = STEP1_OUT / f"id_frequency_{source_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


def plot_byte_constancy(payload_results, source_name):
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
    path = STEP1_OUT / f"byte_constancy_{source_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


def plot_transition_matrix(structural_results, source_name):
    """Plot ID transition matrix as heatmap."""
    plt = get_plt()
    sns = get_sns()

    matrix = structural_results.get("_transition_matrix")
    if matrix == "OMITTED_TOO_LARGE" or matrix is None:
        print(f"    Skipping transition matrix plot for {source_name} (too many IDs)")
        return

    ids = structural_results["_transition_matrix_ids"]
    mat = np.array(matrix, dtype=np.float64)

    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    mat_prob = mat / row_sums

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(mat_prob, ax=ax, cmap='YlOrRd',
                xticklabels=ids, yticklabels=ids,
                cbar_kws={'label': 'Transition probability'})
    ax.set_xlabel('To CAN ID')
    ax.set_ylabel('From CAN ID')
    ax.set_title(f'{source_name} - ID Transition Probability Matrix (benign)')

    plt.tight_layout()
    path = STEP1_OUT / f"transition_matrix_{source_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Step 1: Dataset Examination for Evaluation Needs")
    print("=" * 70)
    t_start = time_module.time()

    os.makedirs(STEP1_OUT, exist_ok=True)

    all_results = {}

    # ========================================
    # Part A: Benign traffic (normal_run_data)
    # ========================================
    print(f"\n{'='*60}")
    print(f"Processing: BENIGN (normal_run_data.txt)")
    print(f"{'='*60}")

    benign_results = {}
    benign_results["readiness"] = compute_readiness("benign", NORMAL_FILE, parse_normal_txt_line)
    benign_results["timing"] = compute_timing("benign", NORMAL_FILE, parse_normal_txt_line, benign_only=False)
    benign_results["payload"] = compute_payload("benign", NORMAL_FILE, parse_normal_txt_line, benign_only=False)
    benign_results["structural"] = compute_structural("benign", NORMAL_FILE, parse_normal_txt_line, benign_only=False)
    all_results["benign"] = benign_results

    # ========================================
    # Part B: Attack datasets
    # ========================================
    for attack_type, filepath in ATTACK_FILES.items():
        print(f"\n{'='*60}")
        print(f"Processing: {attack_type} ({filepath.name})")
        print(f"{'='*60}")

        results = {}
        results["readiness"] = compute_readiness(attack_type, filepath, parse_attack_csv_line)

        # Timing for all attack types (useful for comparing DoS flooding vs others)
        results["timing"] = compute_timing(attack_type, filepath, parse_attack_csv_line)

        # Payload & structural: compute for RPM (longest/most benign) and benign
        # Other attack CSVs are subsets of the same recording
        if attack_type == PRIMARY_ATTACK:
            results["payload"] = compute_payload(attack_type, filepath, parse_attack_csv_line)
            results["structural"] = compute_structural(attack_type, filepath, parse_attack_csv_line)
        else:
            results["payload"] = f"SEE_{PRIMARY_ATTACK}_OR_benign"
            results["structural"] = f"SEE_{PRIMARY_ATTACK}_OR_benign"

        # Splits for all attack types
        results["splits"] = compute_splits(attack_type, filepath)

        all_results[attack_type] = results

    # ========================================
    # Plots
    # ========================================
    print(f"\n{'='*60}")
    print("Generating plots...")
    print(f"{'='*60}")

    # Benign plots (clean baseline)
    plot_iat_distribution(all_results["benign"]["timing"], "benign")
    plot_id_frequency(all_results["benign"]["structural"], "benign")
    plot_byte_constancy(all_results["benign"]["payload"], "benign")
    plot_transition_matrix(all_results["benign"]["structural"], "benign")

    # RPM (primary attack file) plots
    plot_iat_distribution(all_results[PRIMARY_ATTACK]["timing"], PRIMARY_ATTACK)
    plot_id_frequency(all_results[PRIMARY_ATTACK]["structural"], PRIMARY_ATTACK)
    plot_byte_constancy(all_results[PRIMARY_ATTACK]["payload"], PRIMARY_ATTACK)
    plot_transition_matrix(all_results[PRIMARY_ATTACK]["structural"], PRIMARY_ATTACK)

    # DoS IAT (distinct flooding signature)
    plot_iat_distribution(all_results["DoS"]["timing"], "DoS")

    # ========================================
    # Save results
    # ========================================
    def clean_for_json(obj):
        if isinstance(obj, dict):
            return {k: clean_for_json(v) for k, v in obj.items()
                    if not k.startswith('_')}
        elif isinstance(obj, list):
            return [clean_for_json(v) for v in obj]
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    results_clean = clean_for_json(all_results)

    results_path = STEP1_OUT / "step1_results.json"
    with open(results_path, 'w') as f:
        json.dump(results_clean, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    # Update checksums
    checksums_path = OUTPUTS_ROOT / "checksums.json"
    if checksums_path.exists():
        with open(checksums_path, 'r') as f:
            checksums = json.load(f)
    else:
        checksums = {}

    for fpath in STEP1_OUT.glob("*"):
        if fpath.is_file():
            rel = str(fpath.relative_to(PROJECT_ROOT))
            checksums[rel] = sha256_file(fpath)

    with open(checksums_path, 'w') as f:
        json.dump(checksums, f, indent=2)

    elapsed = time_module.time() - t_start
    print(f"\n{'='*70}")
    print(f"Step 1 complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")

    # Print summary
    for source_name in ["benign"] + list(ATTACK_FILES.keys()):
        r = all_results[source_name]["readiness"]
        print(f"\n  {source_name}:")
        print(f"    Frames: {r['total_frames']:,}  |  Non-monotonic: {r['non_monotonic_count']}")
        print(f"    Session gaps >1s: {r['session_gaps_count']}  |  Unique IDs: {r['unique_ids']}")
        print(f"    DLC inconsistencies: {r['id_dlc_inconsistency_count']}")
        print(f"    Labels: {r['label_distribution']}")
        if "splits" in all_results[source_name] and all_results[source_name]["splits"] != f"SEE_{PRIMARY_ATTACK}_OR_benign":
            s = all_results[source_name]["splits"]
            if isinstance(s, dict):
                print(f"    Split: train={s['split_sizes']['train_frames']:,}, test={s['split_sizes']['test_frames']:,}")

    for src in ["benign", PRIMARY_ATTACK, "DoS"]:
        if "timing" in all_results[src] and isinstance(all_results[src]["timing"], dict):
            t = all_results[src]["timing"]
            if "global_iat_stats" in t:
                print(f"\n  {src} timing:")
                print(f"    Global IAT: mean={t['global_iat_stats']['mean_us']:.1f} us, median={t['global_iat_stats']['median_us']:.1f} us")
                print(f"    Burst ratio: {t['burst_detection']['burst_ratio']:.4f} ({t['burst_detection']['burst_ratio']*100:.2f}%)")

    return all_results


if __name__ == "__main__":
    results = main()
