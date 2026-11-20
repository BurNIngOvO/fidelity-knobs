"""
Historical add-on (audit 2026-09-24 A-05/CORE-03): kept for provenance; result_v4 is frozen, outputs go to a run folder.

Run TimingKSIDS and TimingGMMIDS on all 3 datasets (Step 2 only).

Reads the existing result_v4/step2_results.json (frozen, read-only reference) and
writes the merged step2_results.json to --out-dir (default: a new
outputs/runs/run_timing_alternatives_<timestamp>/<dataset>/ folder) rather than
rerunning all 10 baselines from scratch.

Usage:
    python src/step2/run_timing_alternatives.py --dataset car_hacking
    python src/step2/run_timing_alternatives.py --dataset mirgu
    python src/step2/run_timing_alternatives.py --dataset road
    python src/step2/run_timing_alternatives.py --all
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.main import (
    run_baselines_on_attack,
    detect_recording_gaps, build_gap_exclusion_mask,
    V4_BASELINE_DEFS,
)
from step2.utils import load_benign_arrays
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3


# Only the 2 new timing baselines
NEW_TIMING_BASELINES = {
    "timing_ks": V4_BASELINE_DEFS["timing_ks"],
    "timing_gmm": V4_BASELINE_DEFS["timing_gmm"],
}


def load_config(ds_key):
    if ds_key == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig()
    elif ds_key == "mirgu":
        from configs.mirgu import MirguConfig
        return MirguConfig()
    elif ds_key == "road":
        from configs.road import RoadConfig
        return RoadConfig()
    else:
        raise ValueError(f"Unknown dataset: {ds_key}")


def run_timing_alternatives(ds_key, out_dir=None):
    config = load_config(ds_key)
    results_path = config.output_root / "result_v4" / "step2_results.json"  # frozen: read-only reference
    out_dir = default_out_dir("run_timing_alternatives", out_dir, dataset=ds_key)

    print(f"\n{'='*60}")
    print(f"Running timing alternatives for {config.display_name}")
    print(f"{'='*60}")

    # Load existing results
    existing = {}
    if results_path.exists():
        with open(results_path) as f:
            existing = json.load(f)
        n_atk = len(existing.get("results", {}))
        print(f"  Loaded existing results: {n_atk} attack types")

    # Ensure structure
    if "results" not in existing:
        existing["results"] = {}

    # Load benign data
    print(f"\n  Loading benign data...")
    benign_data = load_benign_arrays(config)
    b_ts = benign_data[0]
    print(f"  Benign data: {len(b_ts):,} frames")

    # Gap detection
    timing_gap_mask = None
    gap_info = None
    gaps = detect_recording_gaps(b_ts)
    if gaps:
        print(f"  Recording gaps detected: {len(gaps)}")
        timing_gap_mask, gap_info = build_gap_exclusion_mask(len(b_ts), gaps, margin=500)

    # Get attack files grouped by type
    attack_files = config.get_attack_files()
    files_by_type = {}
    for fe in attack_files:
        files_by_type.setdefault(fe.attack_type, []).append(fe)
    print(f"  Attack types: {sorted(files_by_type.keys())}")

    t_start = time.time()

    for atk_type in sorted(files_by_type.keys()):
        file_entries = files_by_type[atk_type]
        print(f"\n{'='*60}")
        print(f"Attack type: {atk_type} ({len(file_entries)} file(s))")
        print(f"{'='*60}")

        # Use the first file per attack type (same as main pipeline)
        fe = file_entries[0]

        # Run the standard pipeline but with only the 2 new baselines
        result = run_baselines_on_attack(
            config, fe, benign_data=benign_data,
            timing_gap_mask=timing_gap_mask, gap_info=gap_info,
            baseline_defs=NEW_TIMING_BASELINES,
        )

        if result.get("skipped"):
            print(f"  SKIPPED: {result.get('skip_reason', 'unknown')}")
            continue

        # Merge into existing results
        atk_key = atk_type
        if atk_key not in existing["results"]:
            # Create entry (shouldn't normally happen since we're merging)
            existing["results"][atk_key] = {
                "attack_type": atk_type,
                "file": result.get("file", ""),
                "total_frames": result.get("total_frames", 0),
                "n_attack": result.get("n_attack", 0),
                "n_benign": result.get("n_benign", 0),
                "n_unknown": result.get("n_unknown", 0),
                "baselines": {},
            }

        if "baselines" not in existing["results"][atk_key]:
            existing["results"][atk_key]["baselines"] = {}

        # Merge the new baseline results
        for bl_name, bl_result in result.get("baselines", {}).items():
            existing["results"][atk_key]["baselines"][bl_name] = bl_result
            agg = bl_result.get("aggregated", {})
            roc = agg.get("roc_auc_mean", "N/A")
            ki_roc = agg.get("known_id_roc_auc_mean", "N/A")
            print(f"  -> {bl_name}: ROC-AUC={roc}, known_id_ROC-AUC={ki_roc}")

    elapsed = time.time() - t_start
    print(f"\n  Total elapsed: {elapsed:.1f}s")

    # Update metadata
    if "_metadata" in existing:
        bl_list = existing["_metadata"].get("baselines", [])
        for new_bl in ["timing_ks", "timing_gmm"]:
            if new_bl not in bl_list:
                bl_list.append(new_bl)
        existing["_metadata"]["baselines"] = bl_list

    # Save merged results (run folder; result_v4 is frozen)
    merged_path = out_path(out_dir, "step2_results.json")
    with open(merged_path, "w") as f:
        json.dump(existing, f, indent=2, default=str)
    print(f"  Results saved to: {merged_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["car_hacking", "mirgu", "road"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/run_timing_alternatives_<ts>/<dataset>/)")
    args = parser.parse_args()

    if args.all:
        for ds in ["car_hacking", "mirgu", "road"]:
            run_timing_alternatives(ds, args.out_dir)
    elif args.dataset:
        run_timing_alternatives(args.dataset, args.out_dir)
    else:
        parser.print_help()
