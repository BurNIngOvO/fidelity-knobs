"""
K1 Ecological Validity — Absolute IAT Reporting
================================================

Computes the absolute IAT standard deviation (in microseconds) at each
K1 degradation level, so readers can compare against known CAN simulator
specifications. Requires no new experiments — just loads benign data and
applies the K1 formula.

Output (audit 2026-09-24, Phase 1.3): k1_absolute_iat_stats.json in the run folder
(--out-dir, default outputs/runs/report_iat_absolute_<ts>/); outputs/paper_figures is frozen.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/report_iat_absolute.py
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.utils import load_benign_arrays
from step3.constants import DEFAULT_LEVELS
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)


def compute_absolute_iat_stats(config, levels=None):
    """Compute absolute IAT statistics per K1 level.

    For each CAN ID, computes:
      - Baseline sigma_IAT (from original benign data)
      - At each K1 level ℓ: sigma_noise = ℓ × 30 × sigma_IAT
      - Resulting effective sigma = sqrt(sigma_IAT² + sigma_noise²)

    Returns dict with per-ID and aggregate statistics in microseconds.
    """
    if levels is None:
        levels = DEFAULT_LEVELS

    print(f"  Loading benign data for {config.display_name}...")
    b_ts, b_ids, b_dlcs, b_pay, b_labels = load_benign_arrays(
        config, max_frames=1_000_000)
    print(f"    {len(b_ts):,} frames loaded")

    # Compute per-ID IAT statistics
    id_stats = {}
    unique_ids = np.unique(b_ids)

    for cid in unique_ids:
        mask = b_ids == cid
        ts_id = b_ts[mask]
        if len(ts_id) < 10:
            continue
        iats = np.diff(ts_id)
        if len(iats) == 0:
            continue

        mean_iat = float(np.mean(iats))
        std_iat = float(np.std(iats))
        median_iat = float(np.median(iats))
        n_frames = int(len(ts_id))

        id_stats[int(cid)] = {
            "n_frames": n_frames,
            "mean_iat_us": mean_iat * 1e6,      # convert to microseconds
            "std_iat_us": std_iat * 1e6,
            "median_iat_us": median_iat * 1e6,
        }

    # Aggregate across IDs (weighted by frame count)
    all_std_us = [s["std_iat_us"] for s in id_stats.values()]
    all_mean_us = [s["mean_iat_us"] for s in id_stats.values()]
    weights = [s["n_frames"] for s in id_stats.values()]

    weighted_mean_std = float(np.average(all_std_us, weights=weights))
    weighted_mean_iat = float(np.average(all_mean_us, weights=weights))

    # Compute per-level absolute noise
    level_stats = {}
    for level in levels:
        # K1 formula: sigma_noise = ℓ × 30 × sigma_IAT (per-ID)
        noise_per_id = {}
        for cid, stats in id_stats.items():
            sigma_iat = stats["std_iat_us"]
            sigma_noise = level * 30.0 * sigma_iat
            sigma_effective = np.sqrt(sigma_iat**2 + sigma_noise**2)
            noise_per_id[cid] = {
                "sigma_noise_us": sigma_noise,
                "sigma_effective_us": sigma_effective,
            }

        # Aggregate
        all_noise = [v["sigma_noise_us"] for v in noise_per_id.values()]
        all_effective = [v["sigma_effective_us"] for v in noise_per_id.values()]

        level_stats[str(level)] = {
            "sigma_noise_weighted_mean_us": float(np.average(all_noise, weights=weights)),
            "sigma_noise_max_us": float(max(all_noise)) if all_noise else 0,
            "sigma_effective_weighted_mean_us": float(np.average(all_effective, weights=weights)),
            "sigma_effective_max_us": float(max(all_effective)) if all_effective else 0,
        }

    return {
        "dataset": config.display_name,
        "n_ids": len(id_stats),
        "n_frames": int(len(b_ts)),
        "baseline_weighted_mean_iat_us": weighted_mean_iat,
        "baseline_weighted_mean_std_us": weighted_mean_std,
        "baseline_min_std_us": float(min(all_std_us)),
        "baseline_max_std_us": float(max(all_std_us)),
        "multiplier": 30.0,
        "levels": {k: v for k, v in level_stats.items()},
        "per_id_baseline": {str(k): v for k, v in id_stats.items()},
    }


def main(out_dir=None):
    from configs.car_hacking import CarHackingConfig
    from configs.mirgu import MirguConfig
    from configs.road import RoadConfig

    out_dir = default_out_dir("report_iat_absolute", out_dir)

    all_results = {}
    for ConfigCls, name in [
        (CarHackingConfig, "car_hacking"),
        (MirguConfig, "mirgu"),
        (RoadConfig, "road"),
    ]:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        config = ConfigCls()
        result = compute_absolute_iat_stats(config)
        all_results[name] = result

        # Print summary
        print(f"\n  Baseline IAT stats:")
        print(f"    Weighted mean IAT: {result['baseline_weighted_mean_iat_us']:.1f} us")
        print(f"    Weighted mean sigma:   {result['baseline_weighted_mean_std_us']:.1f} us")
        print(f"    Min sigma across IDs:  {result['baseline_min_std_us']:.1f} us")
        print(f"    Max sigma across IDs:  {result['baseline_max_std_us']:.1f} us")
        print(f"\n  K1 noise at each level:")
        for lvl, stats in result["levels"].items():
            print(f"    l={lvl}: noise={stats['sigma_noise_weighted_mean_us']:.1f} us, "
                  f"eff={stats['sigma_effective_weighted_mean_us']:.1f} us")

    # Save (strip per-ID detail for the summary file)
    summary = {}
    for name, result in all_results.items():
        r = {k: v for k, v in result.items() if k != "per_id_baseline"}
        summary[name] = r

    out_file = out_path(out_dir, "k1_absolute_iat_stats.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved to {out_file}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="K1 absolute IAT statistics per degradation level")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/report_iat_absolute_<ts>/)")
    a = ap.parse_args()
    main(out_dir=a.out_dir)
