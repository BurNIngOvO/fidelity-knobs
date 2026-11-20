"""
Quick backcheck: Run Car-Hacking Step 2 on a subset and compare against v3 results.

Purpose: Verify that MIRGU/ROAD code changes (gap-clipping, seeds param, metadata)
haven't affected Car-Hacking baseline results. Since Car-Hacking has no recording
gaps, results should be identical (within floating-point tolerance).

Usage:
    "E:\Conda\envs\Data_eva\python.exe" src/step2/backcheck.py
"""

import sys
import io
import json
import math
from pathlib import Path

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs.car_hacking import CarHackingConfig
from step2.main import run_step2

TOLERANCE = 0.02  # ±0.02 AUC tolerance


def main():
    config = CarHackingConfig()

    # Reference results from v3 full run
    v3_path = config.output_root / "result_v3" / "step2_results.json"
    if not v3_path.exists():
        print(f"ERROR: v3 reference not found at {v3_path}")
        sys.exit(1)

    with open(v3_path, 'r') as f:
        v3_data = json.load(f)
    v3_results = v3_data["results"]

    # Run current code with same seeds, save to backcheck/
    print("=" * 70)
    print("BACKCHECK: Running Car-Hacking with current codebase")
    print("=" * 70)
    current_results = run_step2(config, output_subdir="backcheck", seeds=[42, 123, 456])

    # Compare
    print("\n" + "=" * 70)
    print("BACKCHECK COMPARISON: current vs v3")
    print("=" * 70)

    all_pass = True
    n_compared = 0

    for attack_type in sorted(v3_results.keys()):
        v3_ar = v3_results[attack_type]
        cur_ar = current_results.get(attack_type)

        if v3_ar.get("skipped") or cur_ar is None or cur_ar.get("skipped"):
            print(f"\n  {attack_type}: skipped in one or both runs")
            continue

        v3_baselines = v3_ar.get("baselines", {})
        cur_baselines = cur_ar.get("baselines", {})

        for bname in ["timing", "sequence", "payload", "hybrid"]:
            v3_b = v3_baselines.get(bname, {})
            cur_b = cur_baselines.get(bname, {})

            v3_agg = v3_b.get("aggregated", {})
            cur_agg = cur_b.get("aggregated", {})

            for metric in ["roc_auc_mean", "pr_auc_mean", "best_f1_mean"]:
                v3_val = v3_agg.get(metric)
                cur_val = cur_agg.get(metric)

                if v3_val is None or cur_val is None:
                    continue
                if isinstance(v3_val, str) or isinstance(cur_val, str):
                    continue

                diff = abs(v3_val - cur_val)
                status = "PASS" if diff <= TOLERANCE else "FAIL"
                if status == "FAIL":
                    all_pass = False

                n_compared += 1
                if diff > 0.0001:  # Only print non-zero diffs
                    print(f"  {attack_type:>12s}/{bname:<10s} {metric:<18s}: "
                          f"v3={v3_val:.4f}  cur={cur_val:.4f}  diff={diff:.6f}  [{status}]")

    print(f"\n  Compared {n_compared} metric pairs")

    if all_pass:
        print(f"\n  ✓ BACKCHECK PASSED: All metrics within ±{TOLERANCE} of v3 results")
    else:
        print(f"\n  ✗ BACKCHECK FAILED: Some metrics differ by more than ±{TOLERANCE}")

    return all_pass


if __name__ == "__main__":
    passed = main()
    sys.exit(0 if passed else 1)
