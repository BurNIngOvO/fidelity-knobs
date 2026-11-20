"""
Step 1 Addendum: Additional analyses before Step 2
===================================================
1. Recompute burst ratio at 50us threshold; sweep thresholds to characterize timing regime
2. Buffer zone coverage as % of total recording per attack type
3. Complete counter field detection table with evidence
4. Per-ID dominant period table with CV

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step1/step1_addendum.py
"""

import os
import sys
import json
import collections
import time as time_module
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    PROJECT_ROOT, DATA_ROOT, OUTPUTS_ROOT, STEP1_OUT,
    parse_attack_csv_line, parse_normal_txt_line,
    stream_frames, pad_data_to_8, sha256_file
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ATTACK_FILES = {
    "DoS": DATA_ROOT / "DoS_dataset.csv",
    "Fuzzy": DATA_ROOT / "Fuzzy_dataset.csv",
    "gear": DATA_ROOT / "gear_dataset.csv",
    "RPM": DATA_ROOT / "RPM_dataset.csv",
}
NORMAL_FILE = DATA_ROOT / "normal_run_data" / "normal_run_data.txt"
BUFFER_S = 2.0


# ============================================================================
# 1. Burst ratio sweep + 50us threshold
# ============================================================================
def burst_analysis(source_name, filepath, parser_fn, benign_only=True):
    """
    Compute burst ratio at multiple thresholds.
    Also characterise whether timing is single-regime or bimodal.
    """
    print(f"  [Burst] Collecting IATs for {source_name}...")

    global_timestamps = []
    for frame in stream_frames(filepath, parser_fn):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        if benign_only and label != 'R':
            continue
        global_timestamps.append(ts)

    global_ts = np.array(global_timestamps)
    global_iat = np.diff(global_ts)
    global_iat_us = global_iat * 1e6

    # Sweep thresholds
    thresholds_us = [10, 20, 50, 100, 200, 300, 500, 1000, 2000, 5000]
    sweep = {}
    for th in thresholds_us:
        ratio = float(np.mean(global_iat_us < th))
        sweep[th] = round(ratio, 6)

    # At 50us specifically
    burst_50 = float(np.mean(global_iat_us < 50))

    # Characterise distribution shape
    # Histogram with fine bins to detect multimodality
    p1 = float(np.percentile(global_iat_us, 1))
    p5 = float(np.percentile(global_iat_us, 5))
    p10 = float(np.percentile(global_iat_us, 10))
    p25 = float(np.percentile(global_iat_us, 25))
    p50 = float(np.percentile(global_iat_us, 50))
    p75 = float(np.percentile(global_iat_us, 75))
    p90 = float(np.percentile(global_iat_us, 90))
    p95 = float(np.percentile(global_iat_us, 95))
    p99 = float(np.percentile(global_iat_us, 99))

    # Check for bimodality: compute histogram and find valleys
    # Use 0-3000us range with 1us bins
    hist_counts, hist_edges = np.histogram(global_iat_us, bins=np.arange(0, 3001, 1))
    bin_centers = (hist_edges[:-1] + hist_edges[1:]) / 2

    # Smooth histogram for mode detection
    from scipy.ndimage import uniform_filter1d
    smoothed = uniform_filter1d(hist_counts.astype(float), size=20)

    # Find local maxima (modes)
    modes = []
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] > smoothed[i-1] and smoothed[i] > smoothed[i+1]:
            if smoothed[i] > np.max(smoothed) * 0.01:  # at least 1% of max
                modes.append({
                    "center_us": float(bin_centers[i]),
                    "height": float(smoothed[i]),
                    "raw_height": int(hist_counts[i]),
                })

    # Find valleys between modes
    valleys = []
    for j in range(len(modes) - 1):
        m1_idx = int(modes[j]["center_us"])
        m2_idx = int(modes[j+1]["center_us"])
        if m2_idx <= m1_idx:
            continue
        valley_region = smoothed[m1_idx:m2_idx]
        if len(valley_region) > 0:
            valley_idx = m1_idx + np.argmin(valley_region)
            valleys.append({
                "location_us": float(bin_centers[valley_idx]),
                "depth": float(smoothed[valley_idx]),
                "between_modes": (modes[j]["center_us"], modes[j+1]["center_us"]),
            })

    # Single-regime determination
    # If the ratio at 50us is very low (<5%), timing is effectively single-regime
    # (no sub-50us burst clustering)
    is_single_regime = burst_50 < 0.05

    result = {
        "source": source_name,
        "total_iats": len(global_iat_us),
        "threshold_sweep": sweep,
        "burst_ratio_at_50us": round(burst_50, 6),
        "percentiles": {
            "p1": p1, "p5": p5, "p10": p10, "p25": p25,
            "p50": p50, "p75": p75, "p90": p90, "p95": p95, "p99": p99,
        },
        "detected_modes": modes[:10],
        "detected_valleys": valleys[:10],
        "n_modes": len(modes),
        "is_single_regime_at_50us": is_single_regime,
        "regime_assessment": (
            f"At 50us threshold: burst_ratio={burst_50:.4f} ({burst_50*100:.2f}%). "
            f"{'SINGLE REGIME' if is_single_regime else 'MULTI-REGIME'}: "
            f"{'No significant sub-50us clustering. The ~240us median IAT reflects ' if is_single_regime else 'Significant sub-50us clustering detected. '}"
            f"{'a single dominant timing mode (per-ID periods of ~10ms interleaved across ~26 IDs).' if is_single_regime else ''}"
        ),
    }

    return result, global_iat_us


def plot_burst_sweep(results_dict, iat_samples):
    """Plot burst ratio sweep and IAT distribution with multiple thresholds."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Threshold sweep comparison
    ax = axes[0, 0]
    for source_name, result in results_dict.items():
        sweep = result["threshold_sweep"]
        ths = sorted(sweep.keys())
        ratios = [sweep[t] for t in ths]
        ax.plot(ths, ratios, 'o-', label=source_name)
    ax.set_xlabel('Threshold (us)')
    ax.set_ylabel('Burst ratio (fraction < threshold)')
    ax.set_title('Burst Ratio vs Threshold')
    ax.legend()
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    ax.axvline(x=50, color='red', linestyle='--', alpha=0.5, label='50us')
    ax.axvline(x=500, color='orange', linestyle='--', alpha=0.5, label='500us')

    # Panel 2: IAT distribution 0-500us (zoomed in to test for sub-50us modes)
    ax = axes[0, 1]
    for source_name, iat_us in iat_samples.items():
        iat_zoomed = iat_us[iat_us < 500]
        if len(iat_zoomed) > 0:
            ax.hist(iat_zoomed, bins=200, density=True, alpha=0.5, label=source_name)
    ax.axvline(x=50, color='red', linestyle='--', label='50us threshold')
    ax.set_xlabel('Inter-arrival time (us)')
    ax.set_ylabel('Density')
    ax.set_title('IAT Distribution 0-500us (sub-burst inspection)')
    ax.legend()

    # Panel 3: Full IAT distribution 0-3000us with mode annotations
    ax = axes[1, 0]
    # Use benign sample
    if "benign" in iat_samples:
        iat_us = iat_samples["benign"]
        iat_clipped = iat_us[iat_us < 3000]
        ax.hist(iat_clipped, bins=300, density=True, alpha=0.7, color='steelblue')
        ax.axvline(x=50, color='red', linestyle='--', alpha=0.7, label='50us')
        ax.axvline(x=500, color='orange', linestyle='--', alpha=0.7, label='500us')

        # Annotate modes
        if "benign" in results_dict:
            for mode in results_dict["benign"]["detected_modes"][:5]:
                ax.axvline(x=mode["center_us"], color='green', linestyle=':',
                          alpha=0.5)
                ax.annotate(f'{mode["center_us"]:.0f}us',
                           xy=(mode["center_us"], 0),
                           fontsize=7, rotation=90, va='bottom')

    ax.set_xlabel('Inter-arrival time (us)')
    ax.set_ylabel('Density')
    ax.set_title('Benign IAT Distribution 0-3000us with detected modes')
    ax.legend()

    # Panel 4: Log-scale IAT distribution
    ax = axes[1, 1]
    for source_name, iat_us in iat_samples.items():
        # Sample for efficiency
        rng = np.random.default_rng(42)
        sample = rng.choice(iat_us, size=min(200000, len(iat_us)), replace=False)
        sample_log = np.log10(np.maximum(sample, 1))
        ax.hist(sample_log, bins=200, density=True, alpha=0.5, label=source_name)
    ax.axvline(x=np.log10(50), color='red', linestyle='--', alpha=0.7, label='50us')
    ax.axvline(x=np.log10(500), color='orange', linestyle='--', alpha=0.7, label='500us')
    ax.set_xlabel('log10(IAT in us)')
    ax.set_ylabel('Density')
    ax.set_title('IAT Distribution (log scale)')
    ax.legend()

    plt.tight_layout()
    path = STEP1_OUT / "burst_threshold_sweep.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


# ============================================================================
# 2. Buffer zone coverage
# ============================================================================
def buffer_coverage(attack_type, filepath):
    """Compute buffer zone coverage as % of total recording."""
    print(f"  [Buffer] Computing for {attack_type}...")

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

    total_duration = float(ts_arr[-1] - ts_arr[0])

    # Find attack intervals
    is_attack = (label_arr == 'T')
    diff = np.diff(is_attack.astype(int))
    onsets = np.where(diff == 1)[0] + 1
    offsets = np.where(diff == -1)[0]
    if is_attack[0]:
        onsets = np.concatenate([[0], onsets])
    if is_attack[-1]:
        offsets = np.concatenate([offsets, [n - 1]])

    # Compute buffer zone spans (merge overlapping)
    buffer_spans = []
    for on_idx, off_idx in zip(onsets, offsets):
        buf_start = ts_arr[on_idx] - BUFFER_S
        buf_end = ts_arr[off_idx] + BUFFER_S
        buffer_spans.append((buf_start, buf_end))

    # Merge overlapping spans
    merged = []
    for span in sorted(buffer_spans):
        if merged and span[0] <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], span[1]))
        else:
            merged.append(span)

    # Total buffer time
    buffer_time = sum(end - start for start, end in merged)

    # Attack-only time
    attack_spans = []
    for on_idx, off_idx in zip(onsets, offsets):
        attack_spans.append((float(ts_arr[on_idx]), float(ts_arr[off_idx])))
    attack_merged = []
    for span in sorted(attack_spans):
        if attack_merged and span[0] <= attack_merged[-1][1]:
            attack_merged[-1] = (attack_merged[-1][0], max(attack_merged[-1][1], span[1]))
        else:
            attack_merged.append(span)
    attack_time = sum(end - start for start, end in attack_merged)

    # Train mask (same as step1)
    train_mask = np.ones(n, dtype=bool)
    for on_idx, off_idx in zip(onsets, offsets):
        onset_ts = ts_arr[on_idx]
        offset_ts = ts_arr[off_idx]
        buf_start = np.searchsorted(ts_arr, onset_ts - BUFFER_S, side='left')
        buf_end = np.searchsorted(ts_arr, offset_ts + BUFFER_S, side='right')
        train_mask[buf_start:buf_end] = False

    train_frames = int(np.sum(train_mask))
    test_frames = n - train_frames
    train_benign = int(np.sum(train_mask & ~is_attack))
    test_attack = int(np.sum(~train_mask & is_attack))
    test_benign = int(np.sum(~train_mask & ~is_attack))

    return {
        "attack_type": attack_type,
        "total_frames": n,
        "total_duration_s": round(total_duration, 2),
        "n_attack_intervals_raw": len(onsets),
        "n_attack_intervals_merged": len(attack_merged),
        "attack_time_s": round(attack_time, 2),
        "attack_time_pct": round(100 * attack_time / total_duration, 2),
        "n_buffer_zones_merged": len(merged),
        "buffer_time_s": round(buffer_time, 2),
        "buffer_time_pct": round(100 * buffer_time / total_duration, 2),
        "clean_benign_time_s": round(total_duration - buffer_time, 2),
        "clean_benign_time_pct": round(100 * (total_duration - buffer_time) / total_duration, 2),
        "train_frames": train_frames,
        "train_frames_pct": round(100 * train_frames / n, 2),
        "test_frames": test_frames,
        "test_frames_pct": round(100 * test_frames / n, 2),
        "test_attack_frames": test_attack,
        "test_benign_frames": test_benign,
    }


# ============================================================================
# 3. Counter field detection with evidence
# ============================================================================
def counter_detection(source_name, filepath, parser_fn, benign_only=True):
    """
    Complete counter field detection with evidence for each suspected counter.
    """
    print(f"  [Counter] Analyzing {source_name}...")

    # Collect per-ID, per-byte value sequences
    id_byte_seqs = collections.defaultdict(lambda: [[] for _ in range(8)])
    id_dlc = {}
    id_count = collections.Counter()

    for frame in stream_frames(filepath, parser_fn):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        if benign_only and label != 'R':
            continue
        id_count[can_id] += 1
        id_dlc[can_id] = dlc
        for pos in range(min(dlc, 8)):
            if pos < len(data):
                id_byte_seqs[can_id][pos].append(data[pos])

    results = []

    for can_id in sorted(id_byte_seqs.keys()):
        dlc = id_dlc.get(can_id, 8)
        for pos in range(dlc):
            vals = id_byte_seqs[can_id][pos]
            if len(vals) < 200:
                continue

            arr = np.array(vals, dtype=np.int16)
            diffs = np.diff(arr)

            # Metrics for counter detection
            n_diffs = len(diffs)

            # Positive diffs (incrementing)
            n_positive = int(np.sum(diffs > 0))
            # Wrap diffs (255->0 or similar large negative)
            n_wrap = int(np.sum(diffs < -200))
            # Zero diffs (no change)
            n_zero = int(np.sum(diffs == 0))
            # Negative (non-wrap, genuine decrease)
            n_negative = int(np.sum((diffs < 0) & (diffs >= -200)))

            pct_positive = n_positive / n_diffs
            pct_wrap = n_wrap / n_diffs
            pct_zero = n_zero / n_diffs
            pct_counter = (n_positive + n_wrap) / n_diffs

            # Counter criteria: >80% positive-or-wrap
            is_counter = pct_counter > 0.80

            # Unique values
            unique_vals = len(set(vals))

            # Most common step sizes
            positive_diffs = diffs[diffs > 0]
            if len(positive_diffs) > 0:
                step_counts = collections.Counter(positive_diffs.tolist())
                top_steps = step_counts.most_common(3)
            else:
                top_steps = []

            # Wrap count
            wrap_values = diffs[diffs < -200]
            wrap_counter = collections.Counter(wrap_values.tolist())
            top_wraps = wrap_counter.most_common(3)

            # Sample sequence (first 20 values)
            sample = vals[:20]

            if is_counter:
                results.append({
                    "can_id": hex(can_id),
                    "byte_position": pos,
                    "dlc": dlc,
                    "frame_count": id_count[can_id],
                    "unique_values": unique_vals,
                    "pct_positive": round(pct_positive, 4),
                    "pct_wrap": round(pct_wrap, 4),
                    "pct_zero": round(pct_zero, 4),
                    "pct_negative_non_wrap": round(n_negative / n_diffs, 4),
                    "pct_counter_total": round(pct_counter, 4),
                    "is_counter": True,
                    "common_step_sizes": [{"step": int(s), "count": int(c)} for s, c in top_steps],
                    "wrap_values": [{"value": int(s), "count": int(c)} for s, c in top_wraps],
                    "sample_first_20": [int(v) for v in sample],
                    "sample_hex": [f"{v:02x}" for v in sample],
                })

    return results


# ============================================================================
# 4. Per-ID dominant period table
# ============================================================================
def per_id_period_table(source_name, filepath, parser_fn, benign_only=True):
    """
    Complete per-ID period table with dominant period, CV, and evidence.
    """
    print(f"  [Period] Computing per-ID periods for {source_name}...")

    id_timestamps = collections.defaultdict(list)

    for frame in stream_frames(filepath, parser_fn):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        if benign_only and label != 'R':
            continue
        id_timestamps[can_id].append(ts)

    results = []
    for can_id in sorted(id_timestamps.keys()):
        ts_list = id_timestamps[can_id]
        if len(ts_list) < 10:
            continue

        ts_arr = np.array(ts_list)
        iats = np.diff(ts_arr)
        iat_us = iats * 1e6

        mean_us = float(np.mean(iat_us))
        std_us = float(np.std(iat_us))
        median_us = float(np.median(iat_us))
        cv = std_us / mean_us if mean_us > 0 else float('inf')

        # Dominant period via histogram mode
        if len(iat_us) > 10:
            p99 = np.percentile(iat_us, 99)
            bin_width = 10  # 10us bins
            hist_counts, hist_edges = np.histogram(
                iat_us, bins=np.arange(0, min(p99, 50000) + bin_width, bin_width)
            )
            if len(hist_counts) > 0:
                mode_idx = np.argmax(hist_counts)
                dominant_us = float((hist_edges[mode_idx] + hist_edges[mode_idx + 1]) / 2)
                mode_fraction = float(hist_counts[mode_idx]) / len(iat_us)
            else:
                dominant_us = median_us
                mode_fraction = 0
        else:
            dominant_us = median_us
            mode_fraction = 0

        # Expected period (nearest standard CAN period)
        standard_periods_ms = [1, 2, 5, 10, 20, 50, 100]
        dominant_ms = dominant_us / 1000
        closest_std_ms = min(standard_periods_ms, key=lambda p: abs(p - dominant_ms))

        results.append({
            "can_id": hex(can_id),
            "frame_count": len(ts_list),
            "iat_mean_us": round(mean_us, 1),
            "iat_std_us": round(std_us, 1),
            "iat_median_us": round(median_us, 1),
            "cv": round(cv, 6),
            "dominant_period_us": round(dominant_us, 1),
            "dominant_period_ms": round(dominant_us / 1000, 2),
            "mode_fraction": round(mode_fraction, 4),
            "closest_standard_period_ms": closest_std_ms,
            "period_error_pct": round(100 * abs(dominant_us/1000 - closest_std_ms) / closest_std_ms, 2),
            "min_iat_us": round(float(np.min(iat_us)), 1),
            "max_iat_us": round(float(np.max(iat_us)), 1),
            "p5_us": round(float(np.percentile(iat_us, 5)), 1),
            "p95_us": round(float(np.percentile(iat_us, 95)), 1),
        })

    return results


# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 70)
    print("Step 1 Addendum: Pre-Step-2 Analysis")
    print("=" * 70)
    t_start = time_module.time()

    os.makedirs(STEP1_OUT, exist_ok=True)
    addendum = {}

    # ===== 1. Burst analysis =====
    print(f"\n{'='*60}")
    print("1. Burst Ratio Sweep & Regime Assessment")
    print(f"{'='*60}")

    burst_results = {}
    iat_samples = {}

    # Benign
    result, iat_us = burst_analysis("benign", NORMAL_FILE, parse_normal_txt_line, benign_only=False)
    burst_results["benign"] = result
    iat_samples["benign"] = iat_us

    # RPM (primary attack, benign frames only)
    result, iat_us = burst_analysis("RPM", ATTACK_FILES["RPM"], parse_attack_csv_line, benign_only=True)
    burst_results["RPM"] = result
    iat_samples["RPM"] = iat_us

    # DoS (benign frames only)
    result, iat_us = burst_analysis("DoS", ATTACK_FILES["DoS"], parse_attack_csv_line, benign_only=True)
    burst_results["DoS"] = result
    iat_samples["DoS"] = iat_us

    addendum["burst_analysis"] = burst_results

    # Print summary table
    print(f"\n  Burst Ratio Threshold Sweep:")
    print(f"  {'Threshold':>10s} | {'benign':>10s} | {'RPM':>10s} | {'DoS':>10s}")
    print(f"  {'-'*10} | {'-'*10} | {'-'*10} | {'-'*10}")
    for th in [10, 20, 50, 100, 200, 300, 500, 1000, 2000]:
        b = burst_results["benign"]["threshold_sweep"].get(th, 0)
        r = burst_results["RPM"]["threshold_sweep"].get(th, 0)
        d = burst_results["DoS"]["threshold_sweep"].get(th, 0)
        marker = " <-- 50us" if th == 50 else ""
        print(f"  {th:>10d} | {b:>10.4f} | {r:>10.4f} | {d:>10.4f}{marker}")

    for src in ["benign", "RPM", "DoS"]:
        r = burst_results[src]
        print(f"\n  {src}: {r['regime_assessment']}")

    # Plot
    plot_burst_sweep(burst_results, iat_samples)

    # ===== 2. Buffer zone coverage =====
    print(f"\n{'='*60}")
    print("2. Buffer Zone Coverage")
    print(f"{'='*60}")

    buffer_results = {}
    for attack_type, filepath in ATTACK_FILES.items():
        buffer_results[attack_type] = buffer_coverage(attack_type, filepath)

    addendum["buffer_coverage"] = buffer_results

    print(f"\n  {'Attack':>8s} | {'Total(s)':>10s} | {'Attack(s)':>10s} | {'Atk%':>6s} | {'Buffer(s)':>10s} | {'Buf%':>6s} | {'Clean(s)':>10s} | {'Clean%':>6s} | {'Train#':>10s} | {'Train%':>6s}")
    print(f"  {'-'*8} | {'-'*10} | {'-'*10} | {'-'*6} | {'-'*10} | {'-'*6} | {'-'*10} | {'-'*6} | {'-'*10} | {'-'*6}")
    for at, r in buffer_results.items():
        print(f"  {at:>8s} | {r['total_duration_s']:>10.1f} | {r['attack_time_s']:>10.1f} | {r['attack_time_pct']:>5.1f}% | {r['buffer_time_s']:>10.1f} | {r['buffer_time_pct']:>5.1f}% | {r['clean_benign_time_s']:>10.1f} | {r['clean_benign_time_pct']:>5.1f}% | {r['train_frames']:>10,d} | {r['train_frames_pct']:>5.1f}%")

    # ===== 3. Counter field detection =====
    print(f"\n{'='*60}")
    print("3. Counter Field Detection (benign data)")
    print(f"{'='*60}")

    # Use benign file for clean counter detection
    counter_results_benign = counter_detection("benign", NORMAL_FILE, parse_normal_txt_line, benign_only=False)
    # Also check RPM benign frames
    counter_results_rpm = counter_detection("RPM", ATTACK_FILES["RPM"], parse_attack_csv_line, benign_only=True)

    addendum["counter_detection"] = {
        "benign": counter_results_benign,
        "RPM": counter_results_rpm,
    }

    print(f"\n  Counter fields detected in benign data: {len(counter_results_benign)}")
    print(f"  Counter fields detected in RPM (benign frames): {len(counter_results_rpm)}")

    if counter_results_benign:
        print(f"\n  {'ID':>8s} | {'Pos':>3s} | {'%Pos':>6s} | {'%Wrap':>6s} | {'%Zero':>6s} | {'%Ctr':>6s} | {'Uniq':>5s} | {'Steps':>20s} | {'First 10 (hex)'}")
        print(f"  {'-'*8} | {'-'*3} | {'-'*6} | {'-'*6} | {'-'*6} | {'-'*6} | {'-'*5} | {'-'*20} | {'-'*30}")
        for c in counter_results_benign:
            steps_str = ", ".join(f"{s['step']}({s['count']})" for s in c["common_step_sizes"][:3])
            hex_str = " ".join(c["sample_hex"][:10])
            print(f"  {c['can_id']:>8s} | {c['byte_position']:>3d} | {c['pct_positive']:>5.2f}% | {c['pct_wrap']:>5.3f}% | {c['pct_zero']:>5.2f}% | {c['pct_counter_total']:>5.2f}% | {c['unique_values']:>5d} | {steps_str:>20s} | {hex_str}")

    # ===== 4. Per-ID period table =====
    print(f"\n{'='*60}")
    print("4. Per-ID Dominant Period Table (benign data)")
    print(f"{'='*60}")

    period_benign = per_id_period_table("benign", NORMAL_FILE, parse_normal_txt_line, benign_only=False)
    period_rpm = per_id_period_table("RPM", ATTACK_FILES["RPM"], parse_attack_csv_line, benign_only=True)

    addendum["per_id_periods"] = {
        "benign": period_benign,
        "RPM": period_rpm,
    }

    print(f"\n  Per-ID Period Table (benign):")
    print(f"  {'ID':>8s} | {'Count':>8s} | {'Period(us)':>10s} | {'Period(ms)':>10s} | {'Std(ms)':>8s} | {'CV':>8s} | {'StdPer(ms)':>10s} | {'Err%':>6s} | {'P5(us)':>10s} | {'P95(us)':>10s}")
    print(f"  {'-'*8} | {'-'*8} | {'-'*10} | {'-'*10} | {'-'*8} | {'-'*8} | {'-'*10} | {'-'*6} | {'-'*10} | {'-'*10}")
    for p in period_benign:
        std_ms = p["iat_std_us"] / 1000
        print(f"  {p['can_id']:>8s} | {p['frame_count']:>8d} | {p['dominant_period_us']:>10.1f} | {p['dominant_period_ms']:>10.2f} | {std_ms:>8.3f} | {p['cv']:>8.4f} | {p['closest_standard_period_ms']:>10d} | {p['period_error_pct']:>5.2f}% | {p['p5_us']:>10.1f} | {p['p95_us']:>10.1f}")

    # Save all results
    def clean_json(obj):
        import math
        if isinstance(obj, dict):
            return {str(k): clean_json(v) for k, v in obj.items()
                    if not (isinstance(k, str) and k.startswith('_'))}
        elif isinstance(obj, list):
            return [clean_json(v) for v in obj]
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            if math.isnan(obj) or math.isinf(obj):
                return str(obj)
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    addendum_path = STEP1_OUT / "step1_addendum.json"
    with open(addendum_path, 'w') as f:
        json.dump(clean_json(addendum), f, indent=2)
    print(f"\n  Addendum results saved to: {addendum_path}")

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
    print(f"Step 1 Addendum complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")

    return addendum


if __name__ == "__main__":
    addendum = main()
