"""
Step 3 — 4-Probe DR with v4 Data (5 Seeds)
============================================

Computes Diagonal Ratio using only the 4 primary baselines
(timing, sequence, payload, hybrid) but from v4 results (5 seeds).

This fills the gap between:
  - diagonal_ratio_summary.json (4 probes, 3 seeds — v3)
  - diagonal_ratio_summary_v4.json (10 probes, 5 seeds — v4)

Output (written to the run folder ``--out-dir``, default: a new
outputs/runs/compute_4probe_dr_<timestamp>/; the archived copies under
outputs/paper_figures/ are frozen — audit 2026-09-24, Phase 1.3):
  diagonal_ratio_4probe_v4.json, degradation_curves_4probe_v4.json

Usage:
    python src/step3/compute_4probe_dr.py [--out-dir DIR]
"""

import json
import sys
import io
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.compute_v4_dr import delta_from_curve, per_seed_deltas  # shared delta contract (audit 2026-09-24)
from step3.constants import (
    PANELS,
    PROJECT_ROOT,
    BASELINE_NAMES_V3,
    NEAR_RANDOM_THRESHOLD,
    DEFAULT_LEVELS,
    DATASET_NAMES,
)
from step3.data_utils import (
    load_all_results,
    extract_curves,
    extract_per_seed_curves,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# 4 primary baselines
BASELINES_4 = list(BASELINE_NAMES_V3)  # ["timing", "sequence", "payload", "hybrid"]

# Target mapping (single target per knob for 4-probe DR) — constants.PANELS["four_probe"]
KNOB_TARGET = PANELS["four_probe"]["targets"]
ROUND_PER_SEED_DP = 4   # this panel rounds each per-seed DR to 4 dp before averaging (its archived contract)

DATASETS_ORDERED = ["car_hacking", "mirgu", "road"]
MIN_DELTA_THRESHOLD = 0.005


def compute_nr_map(curves):
    """Compute near-random map from level-0 AUC values."""
    nr_map = {}
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves:
            continue
        # Use any knob's level-0 (all identical at level 0)
        for knob_id in sorted(curves[ds_key].keys(), key=int):
            for bl in BASELINES_4:
                if (ds_key, bl) in nr_map:
                    continue
                c = curves[ds_key][knob_id].get(bl, {})
                vals = c.get("mean_auc", [])
                if vals:
                    auc0 = vals[0]
                    nr_map[(ds_key, bl)] = auc0 < NEAR_RANDOM_THRESHOLD
                else:
                    nr_map[(ds_key, bl)] = True
    return nr_map


def compute_aggregate_dr(curves, nr_map):
    """Compute aggregate DR (mean across seeds then attacks)."""
    dr_table = {}
    for knob_id, target_bl in KNOB_TARGET.items():
        dr_table[knob_id] = {}
        for ds_key in DATASETS_ORDERED:
            if ds_key not in curves or knob_id not in curves[ds_key]:
                dr_table[knob_id][ds_key] = {"dr": None, "note": "no data"}
                continue
            if target_bl is None:
                dr_table[knob_id][ds_key] = {"dr": None, "note": "no target baseline"}
                continue
            if nr_map.get((ds_key, target_bl), False):
                dr_table[knob_id][ds_key] = {"dr": None, "note": f"target near-random"}
                continue

            # Max-deviation deltas (shared helper, max_over_grid)
            deltas = {}
            for bl in BASELINES_4:
                c = curves[ds_key][knob_id].get(bl, {})
                deltas[bl] = delta_from_curve(c.get("mean_auc", []), c.get("levels"))[0]

            delta_target = deltas.get(target_bl, 0.0)
            off_target_bls = [
                bl for bl in BASELINES_4
                if bl != target_bl and not nr_map.get((ds_key, bl), False)
            ]
            if not off_target_bls:
                dr_table[knob_id][ds_key] = {
                    "dr": None, "delta_target": delta_target,
                    "note": "no valid off-target baselines",
                }
                continue

            delta_off_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
            denom = delta_target + delta_off_sum

            if denom < 1e-6:
                dr_table[knob_id][ds_key] = {
                    "dr": None, "delta_target": delta_target,
                    "deltas_off": {bl: round(deltas[bl], 4) for bl in off_target_bls},
                    "note": "all deltas near zero",
                }
            else:
                dr_table[knob_id][ds_key] = {
                    "dr": round(delta_target / denom, 4),
                    "delta_target": round(delta_target, 4),
                    "deltas_off": {bl: round(deltas[bl], 4) for bl in off_target_bls},
                    "n_valid_off_target": len(off_target_bls),
                    "note": "",
                }
    return dr_table


def compute_dr_with_ci(per_seed_curves, nr_map):
    """Compute per-seed DR with Student's t confidence intervals."""
    dr_ci = {}
    for knob_id, target_bl in KNOB_TARGET.items():
        dr_ci[knob_id] = {}
        for ds_key in DATASETS_ORDERED:
            if ds_key not in per_seed_curves or knob_id not in per_seed_curves[ds_key]:
                dr_ci[knob_id][ds_key] = {"note": "no data"}
                continue
            if target_bl is None:
                dr_ci[knob_id][ds_key] = {"note": "no target baseline"}
                continue
            if nr_map.get((ds_key, target_bl), False):
                dr_ci[knob_id][ds_key] = {"note": "target near-random"}
                continue

            off_target_bls = [
                bl for bl in BASELINES_4
                if bl != target_bl and not nr_map.get((ds_key, bl), False)
            ]
            if not off_target_bls:
                dr_ci[knob_id][ds_key] = {"note": "no valid off-target baselines"}
                continue

            # Discover seed keys
            target_seed_data = per_seed_curves[ds_key][knob_id].get(target_bl, {})
            all_seed_keys = sorted(target_seed_data.keys())

            per_seed_drs = []
            excluded = 0
            for sk in all_seed_keys:
                deltas, _, _bad = per_seed_deltas(per_seed_curves[ds_key][knob_id], BASELINES_4, sk)

                dt = deltas.get(target_bl, 0.0)
                do_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
                total = dt + do_sum

                if total < MIN_DELTA_THRESHOLD:
                    excluded += 1
                    continue
                per_seed_drs.append(round(dt / total, ROUND_PER_SEED_DP))

            n = len(per_seed_drs)
            if n < 2:
                dr_ci[knob_id][ds_key] = {
                    "note": f"too few valid seeds ({n})",
                    "per_seed_dr": per_seed_drs,
                    "n_excluded": excluded,
                }
                continue

            dr_mean = float(np.mean(per_seed_drs))
            dr_se = float(np.std(per_seed_drs, ddof=1) / np.sqrt(n))
            df = n - 1
            t_crit = float(t_dist.ppf(0.975, df))
            margin = t_crit * dr_se

            dr_ci[knob_id][ds_key] = {
                "dr_mean": round(dr_mean, 4),
                "dr_se": round(dr_se, 4),
                "dr_ci_lo": round(dr_mean - margin, 4),
                "dr_ci_hi": round(dr_mean + margin, 4),
                "t_crit": round(t_crit, 3),
                "df": df,
                "n_seeds": n,
                "n_excluded": excluded,
                "per_seed_dr": per_seed_drs,
                "note": "",
            }
    return dr_ci


def main(out_dir=None):
    """4-probe DR from the archived v4 grids; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    print("=" * 70)
    print("4-PROBE DIAGONAL RATIO — v4 DATA (5 SEEDS)")
    print("=" * 70)
    out_dir = default_out_dir("compute_4probe_dr", out_dir)
    print(f"Baselines: {BASELINES_4}")
    print(f"Target mapping: {KNOB_TARGET}")
    print(f"NR threshold: {NEAR_RANDOM_THRESHOLD}")

    # Load v4 data
    data = load_all_results(v4=True)
    print(f"\nLoaded datasets: {list(data.keys())}")

    # Extract curves (4 probes only)
    curves = extract_curves(data, baselines=BASELINES_4)
    per_seed = extract_per_seed_curves(data, baselines=BASELINES_4)

    # Near-random map
    nr_map = compute_nr_map(curves)
    print("\nNear-random map:")
    for (ds, bl), is_nr in sorted(nr_map.items()):
        if is_nr:
            print(f"  {ds}|{bl}: NEAR-RANDOM")

    # AUC₀ summary
    print("\nAUC₀ (level-0 baseline):")
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves:
            continue
        print(f"\n  {DATASET_NAMES[ds_key]}:")
        for bl in BASELINES_4:
            knob_id = list(curves[ds_key].keys())[0]
            vals = curves[ds_key][knob_id].get(bl, {}).get("mean_auc", [])
            auc0 = vals[0] if vals else "N/A"
            marker = " ⚠" if nr_map.get((ds_key, bl), False) else ""
            print(f"    {bl:>12s}: {auc0:.4f}{marker}" if isinstance(auc0, float) else f"    {bl:>12s}: {auc0}")

    # Aggregate DR
    dr_agg = compute_aggregate_dr(curves, nr_map)
    print("\nAggregate DR (4 probes):")
    for knob_id in sorted(dr_agg.keys(), key=int):
        print(f"  K{knob_id}:", end="")
        for ds_key in DATASETS_ORDERED:
            entry = dr_agg[knob_id].get(ds_key, {})
            dr = entry.get("dr")
            note = entry.get("note", "")
            if dr is not None:
                print(f"  {ds_key}={dr:.4f}", end="")
            else:
                print(f"  {ds_key}=—({note})", end="")
        print()

    # DR with CIs
    dr_ci = compute_dr_with_ci(per_seed, nr_map)
    print("\nDR with 95% CI:")
    for knob_id in sorted(dr_ci.keys(), key=int):
        for ds_key in DATASETS_ORDERED:
            entry = dr_ci[knob_id].get(ds_key, {})
            if "dr_mean" in entry:
                print(f"  K{knob_id}×{ds_key}: {entry['dr_mean']:.4f} "
                      f"[{entry['dr_ci_lo']:.4f}, {entry['dr_ci_hi']:.4f}] "
                      f"(df={entry['df']}, n={entry['n_seeds']})")

    # Save output
    output = {
        "_metadata": {
            "version": "v4_4probe",
            "baselines": BASELINES_4,
            "n_baselines": 4,
            "near_random_threshold": NEAR_RANDOM_THRESHOLD,
            "knob_target_mapping": KNOB_TARGET,
            "description": "4-probe DR from v4 data (5 seeds). For paper main body.",
        },
        "near_random_map": {
            f"{ds}|{bl}": bool(is_nr) for (ds, bl), is_nr in sorted(nr_map.items())
        },
        "auc0": {},
        "aggregate_dr": dr_agg,
        "dr_with_ci": dr_ci,
    }

    # Add AUC₀ values
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves:
            continue
        output["auc0"][ds_key] = {}
        for bl in BASELINES_4:
            knob_id = list(curves[ds_key].keys())[0]
            vals = curves[ds_key][knob_id].get(bl, {}).get("mean_auc", [])
            output["auc0"][ds_key][bl] = round(vals[0], 4) if vals else None

    summary_path = out_path(out_dir, "diagonal_ratio_4probe_v4.json")
    with open(summary_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {summary_path}")

    # Also extract degradation curves for paper tables
    print("\n" + "=" * 70)
    print("DEGRADATION CURVES — 4 PRIMARY PROBES")
    print("=" * 70)
    curve_table = {}
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves:
            continue
        curve_table[ds_key] = {}
        for knob_id in sorted(curves[ds_key].keys(), key=int):
            curve_table[ds_key][knob_id] = {}
            for bl in BASELINES_4:
                c = curves[ds_key][knob_id].get(bl, {})
                curve_table[ds_key][knob_id][bl] = {
                    "levels": c.get("levels", []),
                    "mean_auc": [round(v, 4) for v in c.get("mean_auc", [])],
                }
            print(f"  K{knob_id}×{DATASET_NAMES[ds_key]}:")
            for bl in BASELINES_4:
                vals = curve_table[ds_key][knob_id][bl]["mean_auc"]
                print(f"    {bl:>12s}: {vals}")

    curves_path = out_path(out_dir, "degradation_curves_4probe_v4.json")
    with open(curves_path, "w") as f:
        json.dump(curve_table, f, indent=2)
    print(f"\nSaved: {curves_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="4-probe DR from the archived v4 grids (writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/compute_4probe_dr_<ts>/)")
    main(out_dir=ap.parse_args().out_dir)
