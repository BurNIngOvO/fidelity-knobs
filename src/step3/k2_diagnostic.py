"""
K2 Shuffleability Diagnostic
=============================

Measures how many frames share exact (or near-exact) timestamps in each
dataset's training data. This determines the feasibility of a "same-timestamp
only" K2 variant versus the current window-based approach.

Key question: on a serial CAN bus, can we shuffle ID scheduling without
perturbing per-ID inter-arrival times?

Output (audit 2026-09-24, Phase 1.3): k2_shuffleability_diagnostic.json in the run folder
(--out-dir, default outputs/runs/k2_diagnostic_<ts>/); outputs/paper_figures is frozen.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/k2_diagnostic.py
"""

import sys
import json
import time as time_module
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path setup  (same as main.py)
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.utils import load_benign_arrays
from step2.main import TRAIN_BENIGN_FRACTION
from step3.utils import clean_json
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)


def get_config(dataset_name):
    if dataset_name == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig()
    elif dataset_name == "mirgu":
        from configs.mirgu import MirguConfig
        return MirguConfig()
    elif dataset_name == "road":
        from configs.road import RoadConfig
        return RoadConfig()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def analyze_shuffleability(timestamps, tolerance_s=0.0):
    """Compute timestamp-grouping statistics for K2 feasibility.

    Parameters
    ----------
    timestamps : ndarray[float64], sorted ascending
    tolerance_s : float
        0.0 = exact match only; >0 = group frames within this tolerance.

    Returns
    -------
    dict with group statistics
    """
    N = len(timestamps)

    if tolerance_s == 0.0:
        _, starts, sizes = np.unique(
            timestamps, return_index=True, return_counts=True
        )
    else:
        if N < 2:
            starts = np.array([0])
            sizes = np.array([N])
        else:
            diffs = np.diff(timestamps)
            boundaries = np.where(diffs > tolerance_s)[0] + 1
            starts = np.concatenate([[0], boundaries])
            ends = np.concatenate([boundaries, [N]])
            sizes = ends - starts

    mask = sizes >= 2
    n_groups_ge2 = int(mask.sum())
    frames_in_groups = int(sizes[mask].sum()) if n_groups_ge2 > 0 else 0

    return {
        "total_frames": N,
        "total_groups": len(sizes),
        "singleton_groups": int((sizes == 1).sum()),
        "shuffleable_groups": n_groups_ge2,
        "frames_in_shuffleable": frames_in_groups,
        "pct_shuffleable": round(100.0 * frames_in_groups / N, 2) if N > 0 else 0.0,
        "max_group_size": int(sizes.max()) if len(sizes) > 0 else 0,
        "mean_group_size": round(float(sizes[mask].mean()), 2) if n_groups_ge2 > 0 else 0.0,
        "group_size_distribution": {
            str(s): int(c) for s, c in
            zip(*np.unique(sizes[mask], return_counts=True))
        } if n_groups_ge2 > 0 else {},
    }


def analyze_window_comparison(timestamps, window_s=0.05):
    """Compute current K2 window statistics for comparison."""
    N = len(timestamps)
    win_sizes = []
    win_start = 0
    while win_start < N:
        win_end_ts = timestamps[win_start] + window_s
        win_end = int(np.searchsorted(timestamps, win_end_ts, side="right"))
        win_end = max(win_end, win_start + 1)
        win_sizes.append(win_end - win_start)
        win_start = win_end

    win_sizes = np.array(win_sizes)
    return {
        "window_s": window_s,
        "n_windows": len(win_sizes),
        "mean_window_size": round(float(win_sizes.mean()), 1),
        "median_window_size": int(np.median(win_sizes)),
        "max_window_size": int(win_sizes.max()),
        "min_window_size": int(win_sizes.min()),
        "frames_in_windows_ge2": int(win_sizes[win_sizes >= 2].sum()),
        "pct_in_windows_ge2": round(100.0 * win_sizes[win_sizes >= 2].sum() / N, 2),
    }


def run_diagnostic(out_dir=None):
    out_dir = default_out_dir("k2_diagnostic", out_dir)
    datasets = ["car_hacking", "mirgu", "road"]
    tolerances_us = [0, 1, 5, 10, 50]  # in microseconds

    results = {}

    for ds_name in datasets:
        print(f"\n{'='*60}")
        print(f"  Dataset: {ds_name}")
        print(f"{'='*60}")

        t0 = time_module.time()
        config = get_config(ds_name)

        print("  Loading benign data...")
        b_ts, b_ids, b_dlcs, b_pay, b_labels = load_benign_arrays(
            config, max_frames=1_000_000
        )
        n_benign = len(b_ts)
        n_train = int(n_benign * TRAIN_BENIGN_FRACTION)
        train_ts = b_ts[:n_train]

        print(f"  Training frames: {n_train:,}")
        dt_load = time_module.time() - t0
        print(f"  Load time: {dt_load:.1f}s")

        # Basic timestamp stats
        if n_train >= 2:
            iats = np.diff(train_ts) * 1e6  # convert to microseconds
            ts_stats = {
                "min_iat_us": round(float(iats.min()), 3),
                "median_iat_us": round(float(np.median(iats)), 3),
                "mean_iat_us": round(float(iats.mean()), 3),
                "zero_iat_count": int((iats == 0.0).sum()),
                "zero_iat_pct": round(100.0 * (iats == 0.0).sum() / len(iats), 4),
                "sub_1us_count": int((iats < 1.0).sum()),
                "sub_1us_pct": round(100.0 * (iats < 1.0).sum() / len(iats), 4),
            }
        else:
            ts_stats = {}

        print(f"\n  Timestamp stats:")
        print(f"    Min IAT:  {ts_stats.get('min_iat_us', 'N/A')} us")
        print(f"    Median IAT: {ts_stats.get('median_iat_us', 'N/A')} us")
        print(f"    Zero-IAT frames: {ts_stats.get('zero_iat_count', 0):,} "
              f"({ts_stats.get('zero_iat_pct', 0):.2f}%)")
        print(f"    Sub-1us frames: {ts_stats.get('sub_1us_count', 0):,} "
              f"({ts_stats.get('sub_1us_pct', 0):.2f}%)")

        # Shuffleability at each tolerance
        tolerance_results = {}
        for tol_us in tolerances_us:
            tol_s = tol_us * 1e-6
            label = f"{tol_us}us" if tol_us > 0 else "exact"
            result = analyze_shuffleability(train_ts, tolerance_s=tol_s)
            tolerance_results[label] = result

            print(f"\n  Tolerance = {label}:")
            print(f"    Shuffleable groups: {result['shuffleable_groups']:,}")
            print(f"    Frames in groups:   {result['frames_in_shuffleable']:,} "
                  f"({result['pct_shuffleable']:.2f}%)")
            print(f"    Max group size:     {result['max_group_size']}")
            if result['shuffleable_groups'] > 0:
                print(f"    Mean group size:    {result['mean_group_size']:.1f}")

        # Current window-based K2 stats for comparison
        window_stats = analyze_window_comparison(train_ts, window_s=0.05)
        print(f"\n  Current K2 (50ms windows) for comparison:")
        print(f"    Windows:            {window_stats['n_windows']:,}")
        print(f"    Mean window size:   {window_stats['mean_window_size']:.0f} frames")
        print(f"    Max window size:    {window_stats['max_window_size']} frames")
        print(f"    Shuffleable frames: {window_stats['pct_in_windows_ge2']:.1f}%")

        results[ds_name] = {
            "n_training_frames": n_train,
            "timestamp_stats": ts_stats,
            "tolerance_analysis": tolerance_results,
            "current_window_stats": window_stats,
        }

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print(f"\n\n{'='*80}")
    print("  SUMMARY: K2 Shuffleability Across Datasets")
    print(f"{'='*80}")
    print(f"\n  {'':20s} {'Car-Hacking':>14s} {'MIRGU':>14s} {'ROAD':>14s}")
    print(f"  {'-'*62}")

    # Exact match row
    for label in ["exact", "1us", "5us", "10us", "50us"]:
        vals = []
        for ds in datasets:
            r = results[ds]["tolerance_analysis"].get(label, {})
            pct = r.get("pct_shuffleable", 0.0)
            n_groups = r.get("shuffleable_groups", 0)
            vals.append(f"{pct:5.1f}% ({n_groups:,}g)")
        print(f"  tol={label:6s}        {vals[0]:>14s} {vals[1]:>14s} {vals[2]:>14s}")

    # Current window row
    vals = []
    for ds in datasets:
        pct = results[ds]["current_window_stats"]["pct_in_windows_ge2"]
        vals.append(f"{pct:5.1f}%")
    print(f"  {'50ms window':20s} {vals[0]:>14s} {vals[1]:>14s} {vals[2]:>14s}")

    # Conclusion
    print(f"\n  CONCLUSION:")
    ch_exact = results["car_hacking"]["tolerance_analysis"]["exact"]["shuffleable_groups"]
    if ch_exact == 0:
        print("  - Car-Hacking: ZERO exact-match groups — corrected K2 would be a NO-OP")
    else:
        print(f"  - Car-Hacking: {ch_exact} exact-match groups found (unexpected!)")

    for ds in ["mirgu", "road"]:
        exact = results[ds]["tolerance_analysis"]["exact"]
        print(f"  - {ds.upper()}: {exact['shuffleable_groups']:,} exact-match groups, "
              f"{exact['pct_shuffleable']:.1f}% frames shuffleable")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    out_file = out_path(out_dir, "k2_shuffleability_diagnostic.json")
    with open(out_file, "w") as f:
        json.dump(clean_json(results), f, indent=2)
    print(f"\n  Results saved to: {out_file}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="K2 shuffleability diagnostic")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/k2_diagnostic_<ts>/)")
    a = ap.parse_args()
    run_diagnostic(out_dir=a.out_dir)
