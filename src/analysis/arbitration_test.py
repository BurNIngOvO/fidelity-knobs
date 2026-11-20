#!/usr/bin/env python3
"""
CAN Bus Arbitration & Burst Ordering Analysis
==============================================

Segments benign CAN traffic into bursts (consecutive frames with IAT below
a threshold) and tests two properties of CAN arbitration:

1. **Intra-burst ascending order**: Within each burst, are CAN IDs in
   ascending (priority) order?  CAN arbitration resolves simultaneous
   contention by priority — lower numerical ID wins.

2. **Burst composition consistency**: For bursts with the same set of IDs,
   is the ordering consistent across occurrences?

Also reports burst size distribution, partial ascending analysis (first N
frames), and rolling arbitration effects.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    python src/analysis/arbitration_test.py                     # all datasets
    python src/analysis/arbitration_test.py --dataset car_hacking
    python src/analysis/arbitration_test.py --dataset mirgu --threshold 50

Writes arbitration_results.json to --out-dir (default: a new
outputs/runs/arbitration_test_<timestamp>/ run folder; audit 2026-09-24, Phase 1.3).
"""

import argparse
import io
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Force UTF-8 output on Windows.
# IMPORTANT: Only wrap stdout/stderr when this file is executed directly as a
# script. The filename matches pytest's default ``*_test.py`` discovery
# pattern, so pytest imports this module during collection. Swapping the
# streams at import time closes pytest's capture file objects, and the whole
# run later dies with ``ValueError: I/O operation on closed file``.
def _enable_utf8_console() -> None:
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from configs.car_hacking import CarHackingConfig
from configs.mirgu import MirguConfig
from configs.road import RoadConfig
from step2.utils import load_file_arrays, load_benign_arrays
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3


# ---------------------------------------------------------------------------
# Output directory: --out-dir (default: new outputs/runs/arbitration_test_<ts>/)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Core analysis functions
# ---------------------------------------------------------------------------
def segment_bursts(timestamps, can_ids, threshold_us=50.0):
    """Segment frames into bursts based on IAT threshold.

    A burst is a maximal contiguous run of frames where every consecutive
    pair has IAT < threshold.

    Parameters
    ----------
    timestamps : ndarray[float64]  sorted ascending
    can_ids    : ndarray[int32]
    threshold_us : float  burst boundary threshold in microseconds

    Returns
    -------
    bursts : list of dict
        Each dict has: 'start', 'end' (indices), 'ids' (ndarray), 'iats' (ndarray)
    """
    threshold_s = threshold_us * 1e-6
    n = len(timestamps)
    if n < 2:
        return []

    iats = np.diff(timestamps)
    # Find burst boundaries (IAT >= threshold)
    breaks = np.where(iats >= threshold_s)[0] + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])

    bursts = []
    for s, e in zip(starts, ends):
        size = e - s
        if size < 2:
            continue
        bursts.append({
            "start": int(s),
            "end": int(e),
            "size": size,
            "ids": can_ids[s:e],
            "iats_us": iats[s:e-1] * 1e6,  # convert to microseconds
        })
    return bursts


def analyse_burst_ordering(bursts):
    """Analyse intra-burst ID ordering for CAN arbitration compliance.

    Returns a dict with:
    - n_bursts: total bursts (size >= 2)
    - n_ascending: bursts where IDs are in ascending (non-decreasing) order
    - ascending_pct: percentage
    - size_distribution: {size: count}
    - partial_ascending: {prefix_len: pct ascending for first N frames}
    - mean/median/max burst size
    """
    if not bursts:
        return {"n_bursts": 0, "note": "no bursts found"}

    n_bursts = len(bursts)
    n_ascending = 0
    sizes = []

    # Track partial ascending (first N frames)
    max_prefix = min(10, max(b["size"] for b in bursts))
    prefix_ascending = {k: 0 for k in range(2, max_prefix + 1)}
    prefix_total = {k: 0 for k in range(2, max_prefix + 1)}

    for b in bursts:
        ids = b["ids"]
        size = b["size"]
        sizes.append(size)

        # Full ascending check
        if np.all(np.diff(ids) >= 0):
            n_ascending += 1

        # Partial ascending: check first N frames
        for prefix_len in range(2, min(size, max_prefix) + 1):
            prefix_total[prefix_len] += 1
            if np.all(np.diff(ids[:prefix_len]) >= 0):
                prefix_ascending[prefix_len] += 1

    sizes_arr = np.array(sizes)
    size_counter = Counter(sizes)

    partial_pct = {}
    for k in sorted(prefix_ascending.keys()):
        if prefix_total[k] > 0:
            partial_pct[k] = round(prefix_ascending[k] / prefix_total[k] * 100, 1)

    return {
        "n_bursts": n_bursts,
        "n_ascending": n_ascending,
        "ascending_pct": round(n_ascending / n_bursts * 100, 1),
        "mean_burst_size": round(float(sizes_arr.mean()), 2),
        "median_burst_size": int(np.median(sizes_arr)),
        "max_burst_size": int(sizes_arr.max()),
        "p95_burst_size": int(np.percentile(sizes_arr, 95)),
        "size_distribution": {int(k): int(v) for k, v in sorted(size_counter.items())},
        "partial_ascending_pct": partial_pct,
    }


def analyse_burst_composition(bursts):
    """Analyse burst composition consistency.

    For bursts containing the same set of CAN IDs (regardless of order),
    check whether the ordering is consistent across occurrences.

    Returns a dict with:
    - n_unique_compositions: number of distinct ID-set compositions
    - top_compositions: most common compositions with consistency stats
    """
    if not bursts:
        return {"n_unique_compositions": 0}

    # Group bursts by their ID set (frozenset)
    composition_groups = defaultdict(list)
    for b in bursts:
        id_set = frozenset(b["ids"].tolist())
        id_sequence = tuple(b["ids"].tolist())
        composition_groups[id_set].append(id_sequence)

    n_unique = len(composition_groups)

    # Analyse top compositions (most frequent ID sets)
    top_compositions = []
    for id_set, sequences in sorted(composition_groups.items(),
                                      key=lambda x: -len(x[1])):
        n_occurrences = len(sequences)
        if n_occurrences < 3:
            continue  # Skip rare compositions

        # Check ordering consistency
        seq_counter = Counter(sequences)
        most_common_seq, most_common_count = seq_counter.most_common(1)[0]
        consistency_pct = round(most_common_count / n_occurrences * 100, 1)
        n_distinct_orderings = len(seq_counter)

        # Check ascending compliance
        n_ascending = sum(1 for seq in sequences
                         if all(seq[i] <= seq[i+1] for i in range(len(seq)-1)))
        ascending_pct = round(n_ascending / n_occurrences * 100, 1)

        top_compositions.append({
            "id_set": sorted(id_set),
            "id_set_hex": [f"0x{x:03X}" for x in sorted(id_set)],
            "n_occurrences": n_occurrences,
            "n_distinct_orderings": n_distinct_orderings,
            "most_common_ordering": [f"0x{x:03X}" for x in most_common_seq],
            "most_common_count": most_common_count,
            "consistency_pct": consistency_pct,
            "ascending_pct": ascending_pct,
        })

        if len(top_compositions) >= 20:
            break

    return {
        "n_unique_compositions": n_unique,
        "n_compositions_with_3plus_occurrences": sum(
            1 for seqs in composition_groups.values() if len(seqs) >= 3),
        "top_compositions": top_compositions,
    }


def analyse_rolling_arbitration(bursts):
    """Analyse the rolling arbitration effect.

    For longer bursts, check whether the first few frames are more reliably
    ascending than later frames. This would indicate that initial contention
    follows strict priority, but as frames transmit and new ECUs enter
    contention, ordering becomes less deterministic.

    Returns position-wise ascending compliance rates.
    """
    if not bursts:
        return {}

    max_pos = min(10, max(b["size"] for b in bursts))

    # For each position i, count how often id[i] <= id[i+1]
    pos_ascending = {i: 0 for i in range(max_pos - 1)}
    pos_total = {i: 0 for i in range(max_pos - 1)}

    for b in bursts:
        ids = b["ids"]
        for i in range(min(len(ids) - 1, max_pos - 1)):
            pos_total[i] += 1
            if ids[i] <= ids[i + 1]:
                pos_ascending[i] += 1

    position_rates = {}
    for i in sorted(pos_ascending.keys()):
        if pos_total[i] > 0:
            position_rates[f"pos_{i}_to_{i+1}"] = {
                "ascending_pct": round(pos_ascending[i] / pos_total[i] * 100, 1),
                "n_samples": pos_total[i],
            }

    return position_rates


def analyse_iat_distribution(bursts):
    """Summarise intra-burst IAT distribution."""
    if not bursts:
        return {}

    all_iats = np.concatenate([b["iats_us"] for b in bursts])

    return {
        "n_iats": len(all_iats),
        "mean_us": round(float(all_iats.mean()), 2),
        "median_us": round(float(np.median(all_iats)), 2),
        "std_us": round(float(all_iats.std()), 2),
        "min_us": round(float(all_iats.min()), 2),
        "max_us": round(float(all_iats.max()), 2),
        "p5_us": round(float(np.percentile(all_iats, 5)), 2),
        "p95_us": round(float(np.percentile(all_iats, 95)), 2),
    }


# ---------------------------------------------------------------------------
# Dataset runners
# ---------------------------------------------------------------------------
def get_dataset_config(name):
    """Instantiate dataset config by name."""
    if name == "car_hacking":
        return CarHackingConfig()
    elif name == "mirgu":
        return MirguConfig()
    elif name == "road":
        return RoadConfig()
    else:
        raise ValueError(f"Unknown dataset: {name}")


def run_analysis(dataset_name, threshold_us=50.0, max_frames=None):
    """Run full arbitration analysis on one dataset's benign data.

    Loads all benign files (concatenated) and analyses burst structure.
    """
    print(f"\n{'='*70}")
    print(f"  ARBITRATION ANALYSIS: {dataset_name.upper()}")
    print(f"  Burst threshold: {threshold_us} us")
    print(f"{'='*70}")

    t0 = time.time()
    config = get_dataset_config(dataset_name)

    # Load ALL benign files (not just the first one)
    benign_files = config.get_benign_files()
    print(f"  Benign files: {len(benign_files)}")

    # Process each file separately to avoid cross-file timestamp artifacts
    all_bursts = []
    total_frames = 0
    all_unique_ids = set()
    total_duration = 0.0

    for i, fe in enumerate(benign_files):
        ts, ids, _, _, _ = load_file_arrays(config, fe, max_frames=max_frames)
        n = len(ts)
        total_frames += n
        all_unique_ids.update(np.unique(ids).tolist())
        if n > 1:
            total_duration += float(ts[-1] - ts[0])
        print(f"    [{i+1}/{len(benign_files)}] {fe.path.name}: {n:,} frames")

        # Segment bursts per file (avoids inter-file IAT artifacts)
        file_bursts = segment_bursts(ts, ids, threshold_us=threshold_us)
        all_bursts.extend(file_bursts)

    load_time = time.time() - t0
    bursts = all_bursts
    n_frames = total_frames
    n_unique_ids = len(all_unique_ids)

    print(f"\n  Total frames: {n_frames:,}")
    print(f"  Unique CAN IDs: {n_unique_ids}")
    print(f"  Total duration: {total_duration:.1f}s ({total_duration/60:.1f} min)")
    print(f"  Load time: {load_time:.1f}s")
    print(f"\n  Burst segmentation: {len(bursts):,} bursts (size >= 2)")

    # Run analyses
    print("\n  Analysing burst ordering...")
    ordering = analyse_burst_ordering(bursts)

    print("  Analysing burst composition consistency...")
    composition = analyse_burst_composition(bursts)

    print("  Analysing rolling arbitration...")
    rolling = analyse_rolling_arbitration(bursts)

    print("  Analysing intra-burst IAT distribution...")
    iat_dist = analyse_iat_distribution(bursts)

    total_time = time.time() - t0

    # Print summary
    print(f"\n  --- RESULTS ---")
    print(f"  Bursts (size >= 2):     {ordering['n_bursts']:,}")
    if ordering["n_bursts"] > 0:
        print(f"  Fully ascending order:  {ordering['n_ascending']:,} "
              f"({ordering['ascending_pct']:.1f}%)")
        print(f"  Mean burst size:        {ordering['mean_burst_size']:.1f}")
        print(f"  Median burst size:      {ordering['median_burst_size']}")
        print(f"  Max burst size:         {ordering['max_burst_size']}")
        print(f"  P95 burst size:         {ordering['p95_burst_size']}")

        print(f"\n  Partial ascending compliance (first N frames of each burst):")
        for k, v in sorted(ordering["partial_ascending_pct"].items()):
            print(f"    First {k} frames: {v:.1f}%")

        print(f"\n  Position-wise ascending rates (rolling arbitration):")
        for pos, info in sorted(rolling.items()):
            print(f"    {pos}: {info['ascending_pct']:.1f}% "
                  f"(n={info['n_samples']:,})")

        print(f"\n  Intra-burst IAT distribution:")
        for k, v in iat_dist.items():
            print(f"    {k}: {v}")

        print(f"\n  Burst composition consistency:")
        print(f"    Unique ID-set compositions:     {composition['n_unique_compositions']:,}")
        print(f"    With 3+ occurrences:            "
              f"{composition['n_compositions_with_3plus_occurrences']:,}")
        if composition.get("top_compositions"):
            print(f"\n    Top compositions (by frequency):")
            for comp in composition["top_compositions"][:10]:
                ids_str = " ".join(comp["id_set_hex"])
                print(f"      [{ids_str}] x{comp['n_occurrences']:,}: "
                      f"consistency={comp['consistency_pct']:.1f}%, "
                      f"ascending={comp['ascending_pct']:.1f}%, "
                      f"distinct_orderings={comp['n_distinct_orderings']}")

    print(f"\n  Total analysis time: {total_time:.1f}s")

    # Compile results
    results = {
        "dataset": dataset_name,
        "threshold_us": threshold_us,
        "n_frames": n_frames,
        "n_unique_ids": n_unique_ids,
        "n_benign_files": len(benign_files),
        "duration_s": round(total_duration, 2),
        "ordering": ordering,
        "composition": {
            k: v for k, v in composition.items()
            if k != "top_compositions"
        },
        "top_compositions": composition.get("top_compositions", []),
        "rolling_arbitration": rolling,
        "iat_distribution": iat_dist,
        "elapsed_s": round(total_time, 2),
    }

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="CAN bus arbitration & burst ordering analysis")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=["car_hacking", "mirgu", "road"],
                        help="Run on a single dataset (default: all)")
    parser.add_argument("--threshold", type=float, default=50.0,
                        help="Burst IAT threshold in microseconds (default: 50)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Limit frames per file (for quick testing)")
    parser.add_argument("--out-dir", default=None,
                        help="Output folder (default: new outputs/runs/arbitration_test_<ts>/)")
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else ["car_hacking", "mirgu", "road"]

    out_dir = default_out_dir("arbitration_test", args.out_dir)
    all_results = {}

    for ds_name in datasets:
        try:
            results = run_analysis(ds_name, threshold_us=args.threshold,
                                   max_frames=args.max_frames)
            all_results[ds_name] = results
        except Exception as e:
            print(f"\n  ERROR on {ds_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results[ds_name] = {"error": str(e)}

    # Save results
    results_path = out_path(out_dir, "arbitration_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n{'='*70}")
    print(f"  Results saved to: {results_path}")
    print(f"{'='*70}")

    # Print cross-dataset comparison if multiple datasets
    if len(all_results) > 1:
        print(f"\n{'='*70}")
        print(f"  CROSS-DATASET COMPARISON")
        print(f"{'='*70}")
        print(f"  {'Dataset':<15s}  {'Bursts':>10s}  {'Ascending%':>11s}  "
              f"{'MeanSize':>10s}  {'Compositions':>13s}")
        print(f"  {'---'*5}  {'---'*4}  {'---'*4}  {'---'*4}  {'---'*5}")
        for ds_name, res in all_results.items():
            if "error" in res:
                print(f"  {ds_name:<15s}  ERROR: {res['error']}")
                continue
            o = res["ordering"]
            c = res.get("composition", {})
            n_bursts = o.get("n_bursts", 0)
            if n_bursts == 0:
                print(f"  {ds_name:<15s}  {0:>10,}  {'N/A':>11s}  "
                      f"{'N/A':>10s}  {'N/A':>13s}")
                continue
            print(f"  {ds_name:<15s}  {n_bursts:>10,}  "
                  f"{o['ascending_pct']:>10.1f}%  "
                  f"{o['mean_burst_size']:>10.1f}  "
                  f"{c.get('n_unique_compositions', 0):>13,}")


if __name__ == "__main__":
    _enable_utf8_console()
    main()
