"""
Quick comparison: Step 2 AUC0 before and after timestamp rebasing.
Reads both the backup and current step2_results.json, prints delta per baseline.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_mean_auc(path):
    """Load step2_results.json and return {baseline: mean_auc} across attacks."""
    with open(path) as f:
        data = json.load(f)

    results = data["results"]
    baselines = {}
    for atk_name, atk_data in results.items():
        bl_data = atk_data.get("baselines", {})
        for bl_name, bl_info in bl_data.items():
            seeds = bl_info.get("per_seed", [])
            for s in seeds:
                auc = s.get("roc_auc")
                if auc is not None and not isinstance(auc, str):
                    baselines.setdefault(bl_name, []).append(auc)

    return {bl: sum(v) / len(v) for bl, v in baselines.items() if v}


def main():
    root = Path(__file__).resolve().parents[2] / "outputs/car_hacking/result_v4"
    old = root / "step2_results.json.bak_pre_rebase"
    new = root / "step2_results.json"

    if not old.exists():
        print(f"ERROR: backup not found: {old}")
        return
    if not new.exists():
        print(f"ERROR: new results not found: {new}")
        return

    old_auc = load_mean_auc(old)
    new_auc = load_mean_auc(new)

    all_baselines = sorted(set(old_auc.keys()) | set(new_auc.keys()))

    print(f"{'Baseline':<25s} {'Old AUC0':>10s} {'New AUC0':>10s} {'Delta':>10s} {'Rel %':>8s}")
    print("-" * 70)

    for bl in all_baselines:
        o = old_auc.get(bl, float("nan"))
        n = new_auc.get(bl, float("nan"))
        d = n - o
        rel = (d / o * 100) if o != 0 else float("nan")
        flag = " ***" if abs(d) > 0.01 else ""
        print(f"{bl:<25s} {o:10.4f} {n:10.4f} {d:+10.4f} {rel:+7.2f}%{flag}")

    print()
    timing_bls = ["timing", "timing_ks", "timing_gmm",
                   "hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"]   # audit 2026-09-24 B-16: was 'hybrid_freq' (no such probe; HybridFrequencyIDS was silently skipped)
    max_delta = max(abs(new_auc.get(bl, 0) - old_auc.get(bl, 0))
                    for bl in timing_bls if bl in old_auc)
    print(f"Max timing-related delta: {max_delta:.4f}")
    if max_delta < 0.01:
        print("GO: Delta < 0.01 — narrative survives")
    else:
        print("FLAG: Delta >= 0.01 — check narrative impact")


if __name__ == "__main__":
    main()
