"""
Step 3 — v4 Diagonal Ratio Computation (10 baselines)
=====================================================

Computes:
  1. Aggregate DR (mean across seeds then attacks)
  2. Per-seed DR with Student's t confidence intervals
  3. Per-attack DR with per-attack near-random gating
  4. Threshold sensitivity analysis (NR thresholds: 0.50, 0.55, 0.60)

Uses 10 baselines from step3_v4:
  timing, sequence, payload, hybrid,
  hybrid_timing, hybrid_frequency, hybrid_payload, payload_pct,
  timing_ks, timing_gmm

Reads the archived step3_v4 grids (read-only), or only the files supplied with
repeatable ``--results DATASET=PATH``, and writes into the run folder
(``--out-dir``, default: a new outputs/runs/compute_v4_dr_<timestamp>/):
  diagonal_ratio_summary_v4.json, dr_threshold_sensitivity_v4.json,
  dr_bootstrap_ci_v4.json, auc0_baseline_table.{csv,json}
The archived copies under outputs/paper_figures/ are frozen (audit 2026-09-24, Phase 1.3).

Usage:
    python src/step3/compute_v4_dr.py [--out-dir DIR]
    python src/step3/compute_v4_dr.py --results car_hacking=RUN/step3_results.json --out-dir ANALYSIS
"""

import json
import hashlib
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

from step3.constants import (
    PROJECT_ROOT,
    PANELS,
    BASELINE_NAMES_V4,
    BASELINE_DISPLAY,
    KNOB_DISPLAY,
    DEFAULT_LEVELS,
    NEAR_RANDOM_THRESHOLD,
    DATASET_NAMES,
)

from step3.data_utils import (
    load_all_results,
    extract_curves,
    extract_per_seed_curves,
    extract_per_attack_curves,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)


# ---------------------------------------------------------------------------
# v4 baselines (10 baselines in step3_v4)
# ---------------------------------------------------------------------------
V4_BASELINES = list(BASELINE_NAMES_V4)

# Knob → target baseline(s) mapping
# Based on architectural correspondence (see outputs/DESIGN_RATIONALE.md §2):
#   K1 perturbs per-ID IATs → timing baselines score using per-ID IAT distributions
#   K2 perturbs frame ordering → SequenceIDS scores using ID bigram transitions
#   K3 redistributes bursts → timing baselines sensitive to IAT variance changes
#   K4 randomizes payload bytes → PayloadIDS scores using per-ID byte ranges
#   K5 destroys temporal cross-byte correlations → no baseline models this (negative control)
# DR numerator = sum of all valid target deltas (see also dr_normalized for group-size correction).
KNOB_TARGET_BASELINES = PANELS["ten_probe"]["targets"]   # single source (constants.PANELS)
DELTA_RULES = ("max_over_grid", "endpoint")
DEFAULT_DELTA_RULE = "max_over_grid"      # the manuscript estimator (main.tex eq:dr)
GRID_LEVELS = list(DEFAULT_LEVELS)

DATASETS_ORDERED = ["car_hacking", "mirgu", "road"]
DS_LABELS = {ds: DATASET_NAMES[ds] for ds in DATASETS_ORDERED}

# Smooth weighting ramp: weight = clip((auc0 - 0.5) / 0.05, 0, 1)
# Ramps from 0 at AUC₀=0.5 to 1 at AUC₀=0.55+ (replaces hard cutoff)
SMOOTH_RAMP_CENTER = 0.50
SMOOTH_RAMP_WIDTH = 0.05


# ---------------------------------------------------------------------------
# Near-random detection
# ---------------------------------------------------------------------------
def compute_near_random_map(curves, threshold=NEAR_RANDOM_THRESHOLD):
    """Compute near-random flags for each (dataset, baseline) pair.

    A baseline is near-random if its AUC at level=0.0 (undegraded) is below
    `threshold` across ALL knobs (averaged).

    Returns
    -------
    nr_map : dict
        {(ds_key, baseline): bool}
    """
    nr_map = {}
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves:
            continue
        for bl in V4_BASELINES:
            # Collect AUC₀ across all knobs
            auc0_values = []
            for knob_id in curves[ds_key]:
                c = curves[ds_key][knob_id].get(bl, {})
                vals = c.get("mean_auc", [])
                if vals:
                    if not np.all(np.isfinite(np.asarray(vals, dtype=float))):
                        raise ValueError(f"Non-finite AUC curve in near-random screen: {ds_key}/{knob_id}/{bl}")
                    levels = c.get("levels")
                    if levels is not None and (not levels or levels[0] != 0.0):
                        raise ValueError(f"Missing level-zero reference: {ds_key}/{knob_id}/{bl}")
                    auc0_values.append(vals[0])

            if auc0_values:
                mean_auc0 = np.mean(auc0_values)
                nr_map[(ds_key, bl)] = mean_auc0 < threshold
            else:
                nr_map[(ds_key, bl)] = True  # No data → treat as near-random

    return nr_map


def print_near_random_summary(nr_map, threshold):
    """Print near-random baseline summary."""
    print(f"\n  Near-Random Map (threshold={threshold}):")
    header = f"    {'Baseline':<22s}"
    for ds in DATASETS_ORDERED:
        header += f"  {DS_LABELS[ds]:>14s}"
    print(header)
    print(f"    {'─' * 22}" + f"  {'─' * 14}" * len(DATASETS_ORDERED))

    for bl in V4_BASELINES:
        bl_disp = BASELINE_DISPLAY.get(bl, bl)
        row = f"    {bl_disp:<22s}"
        for ds in DATASETS_ORDERED:
            is_nr = nr_map.get((ds, bl), None)
            if is_nr is None:
                row += f"  {'N/A':>14s}"
            elif is_nr:
                row += f"  {'NEAR-RANDOM':>14s}"
            else:
                row += f"  {'valid':>14s}"
        print(row)




# ---------------------------------------------------------------------------
# Shared delta helper with named contracts (audit 2026-09-24, Phase 2.4:
# B-02, B-03, B-04, MG-05). One implementation for the aggregate, per-seed,
# per-attack, sensitivity and bootstrap loops.
# ---------------------------------------------------------------------------
def delta_from_curve(vals, levels=None, delta_rule=DEFAULT_DELTA_RULE, expected_levels=None):
    """Return (delta, auc0, status) for one baseline curve.

    delta_rule "max_over_grid": max_l |AUC(l) - AUC(0)| over every stored level (the archived
    estimator); "endpoint": |AUC(1.0) - AUC(0)|.
    status: "ok" | "missing" (fewer than two points) | "no_level0" (first stored level is
    not 0.0) | "partial_grid" (levels present but not the expected set) | "no_endpoint"
    (endpoint rule without a labelled level-1.0 point), "invalid_values", "invalid_levels"
    or "length_mismatch". The caller decides what a bad status means
    (skip and count); the archived arithmetic for status "ok" is unchanged.
    """
    if delta_rule not in DELTA_RULES:
        raise ValueError(f"delta_rule must be one of {DELTA_RULES}, got {delta_rule!r}")
    vals = list(vals) if vals is not None else []
    if len(vals) < 2:
        return 0.0, 0.5, "missing"
    try:
        values = np.asarray(vals, dtype=float)
    except (TypeError, ValueError):
        return 0.0, 0.5, "invalid_values"
    if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        return 0.0, 0.5, "invalid_values"
    vals = values.tolist()
    status = "ok"
    if levels is not None:
        try:
            levels = [float(x) for x in levels]
        except (TypeError, ValueError):
            return 0.0, vals[0], "invalid_levels"
        if len(levels) != len(vals):
            return 0.0, vals[0], "length_mismatch"
        if (not np.all(np.isfinite(levels)) or any(x < 0 or x > 1 for x in levels)
                or any(b <= a for a, b in zip(levels, levels[1:]))):
            return 0.0, vals[0], "invalid_levels"
        if levels[0] != 0.0:
            status = "no_level0"
        elif expected_levels is not None and levels != [float(x) for x in expected_levels]:
            status = "partial_grid"
    auc0 = vals[0]
    if delta_rule == "endpoint":
        if levels is None or levels[-1] != 1.0:
            return 0.0, auc0, "no_endpoint"
        return abs(vals[-1] - auc0), auc0, status
    return max(abs(v - auc0) for v in vals), auc0, status


def seed_keys_for(per_seed_curves_knob, baselines, policy="intersection"):
    """Seed keys shared by every baseline in *baselines* (or the first baseline's keys)."""
    sets = [set(per_seed_curves_knob.get(bl, {}).keys()) for bl in baselines]
    if not sets:
        return []
    if policy == "first":
        return sorted(sets[0])
    keys = set.intersection(*sets)
    return sorted(keys)


def per_seed_deltas(per_seed_curves_knob, baselines, seed_key, delta_rule=DEFAULT_DELTA_RULE,
                    expected_levels=None):
    """deltas, auc0_map and the bad-status baselines for one seed."""
    deltas, auc0_map, bad = {}, {}, {}
    for bl in baselines:
        sc = per_seed_curves_knob.get(bl, {}).get(seed_key, {})
        d, a0, status = delta_from_curve(sc.get("mean_auc", []), sc.get("levels"), delta_rule,
                                         expected_levels)
        deltas[bl], auc0_map[bl] = d, a0
        if status != "ok":
            bad[bl] = status
    return deltas, auc0_map, bad

# ---------------------------------------------------------------------------
# Helpers for multi-target DR
# ---------------------------------------------------------------------------
def _get_valid_targets(knob_id, ds_key, nr_map):
    """Return list of valid (non-near-random) target baselines for a knob."""
    target_bls = KNOB_TARGET_BASELINES.get(knob_id)
    if target_bls is None:
        return None  # No target defined (K5)
    return [bl for bl in target_bls if not nr_map.get((ds_key, bl), False)]


def _compute_deltas(curves_knob, baselines, delta_rule=DEFAULT_DELTA_RULE):
    """Delta per baseline; incomplete or invalid curves cannot become zero response."""
    deltas = {}
    for bl in baselines:
        c = curves_knob.get(bl, {})
        d, _, status = delta_from_curve(c.get("mean_auc", []), c.get("levels"), delta_rule)
        if status != "ok":
            raise ValueError(f"Cannot compute {delta_rule} DR for {bl}: curve status={status}")
        deltas[bl] = d
    return deltas


def _compute_dr_from_deltas(deltas, valid_targets, off_target_bls):
    """Compute DR from precomputed deltas. Returns (dr, delta_target_sum, note)."""
    delta_target_sum = sum(deltas.get(bl, 0.0) for bl in valid_targets)
    delta_off_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
    denom = delta_target_sum + delta_off_sum

    if denom < 1e-6:
        return None, delta_target_sum, "all deltas near zero"
    return delta_target_sum / denom, delta_target_sum, ""


def _compute_dr_normalized_from_deltas(deltas, valid_targets, off_target_bls):
    """Compute normalized DR using mean delta within each group.

    DR_norm = mean(Δ_target) / (mean(Δ_target) + mean(Δ_off_target))

    This corrects for asymmetric group sizes (e.g. 3 timing targets vs 1
    payload target) by averaging within each group first.

    Returns (dr_norm, mean_target, mean_off, note).
    """
    n_tgt = len(valid_targets)
    n_off = len(off_target_bls)
    if n_tgt == 0:
        return None, 0.0, 0.0, "no valid targets"
    if n_off == 0:
        return None, 0.0, 0.0, "no valid off-targets"

    mean_target = sum(deltas.get(bl, 0.0) for bl in valid_targets) / n_tgt
    mean_off = sum(deltas.get(bl, 0.0) for bl in off_target_bls) / n_off
    denom = mean_target + mean_off

    if denom < 1e-6:
        return None, mean_target, mean_off, "all deltas near zero"
    return mean_target / denom, mean_target, mean_off, ""


def _smooth_auc0_weight(auc0):
    """Continuous weight that ramps from 0 at AUC₀=0.50 to 1 at AUC₀=0.55.

    Replaces the hard binary cutoff for robustness analysis.
    """
    return float(np.clip((auc0 - SMOOTH_RAMP_CENTER) / SMOOTH_RAMP_WIDTH, 0.0, 1.0))


def _compute_dr_weighted_from_deltas(deltas, auc0_map, valid_targets, off_target_bls):
    """Compute DR with smooth AUC₀ weighting (no hard cutoff).

    Each baseline's delta contribution is weighted by its continuous AUC₀ weight.
    Returns (dr_weighted, note).
    """
    w_tgt_sum = 0.0
    w_off_sum = 0.0
    for bl in valid_targets:
        w = _smooth_auc0_weight(auc0_map.get(bl, 0.5))
        w_tgt_sum += w * deltas.get(bl, 0.0)
    for bl in off_target_bls:
        w = _smooth_auc0_weight(auc0_map.get(bl, 0.5))
        w_off_sum += w * deltas.get(bl, 0.0)

    denom = w_tgt_sum + w_off_sum
    if denom < 1e-6:
        return None, "all weighted deltas near zero"
    return w_tgt_sum / denom, ""


def _get_auc0_map(curves_knob, baselines):
    """Extract AUC₀ for each baseline from curves dict."""
    auc0_map = {}
    for bl in baselines:
        c = curves_knob.get(bl, {})
        vals = c.get("mean_auc", [])
        auc0_map[bl] = vals[0] if vals else 0.5
    return auc0_map


# ---------------------------------------------------------------------------
# 1. Aggregate Diagonal Ratio
# ---------------------------------------------------------------------------
def compute_diagonal_ratio_v4(curves, nr_map, delta_rule=DEFAULT_DELTA_RULE):
    """Compute aggregate DR for v4 (10 baselines, multi-target)."""
    print("\n" + "=" * 80)
    print("V4 DIAGONAL RATIO (DR) -- 10 BASELINES")
    print("=" * 80)

    print("\n  Knob -> Target Baseline(s) mapping:")
    for kid in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        targets = KNOB_TARGET_BASELINES[kid]
        knob_label = KNOB_DISPLAY.get(kid, f"Knob {kid}")
        if targets is None:
            print(f"    {knob_label:<28s} -> N/A")
        else:
            names = [BASELINE_DISPLAY.get(t, t) for t in targets]
            print(f"    {knob_label:<28s} -> {', '.join(names)}")

    dr_table = {}
    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        dr_table[knob_id] = {}

        for ds_key in DATASETS_ORDERED:
            if ds_key not in curves or knob_id not in curves[ds_key]:
                dr_table[knob_id][ds_key] = {"dr": None, "note": "no data"}
                continue

            valid_targets = _get_valid_targets(knob_id, ds_key, nr_map)
            if valid_targets is None:
                dr_table[knob_id][ds_key] = {"dr": None, "note": "no target baseline"}
                continue
            if not valid_targets:
                all_targets = KNOB_TARGET_BASELINES[knob_id]
                names = [BASELINE_DISPLAY.get(t, t) for t in all_targets]
                dr_table[knob_id][ds_key] = {
                    "dr": None,
                    "note": f"all targets near-random: {', '.join(names)}",
                }
                continue

            deltas = _compute_deltas(curves[ds_key][knob_id], V4_BASELINES, delta_rule)

            target_set = set(valid_targets)
            off_target_bls = [
                bl for bl in V4_BASELINES
                if bl not in target_set and not nr_map.get((ds_key, bl), False)
            ]

            if len(off_target_bls) < 1:
                dr_table[knob_id][ds_key] = {
                    "dr": None,
                    "delta_target": sum(deltas.get(bl, 0.0) for bl in valid_targets),
                    "note": "fewer than 1 valid off-target baseline",
                }
                continue

            dr, delta_target_sum, note = _compute_dr_from_deltas(
                deltas, valid_targets, off_target_bls
            )

            # Normalized DR (mean within groups — corrects for asymmetric group sizes)
            dr_norm, mean_tgt, mean_off, norm_note = \
                _compute_dr_normalized_from_deltas(deltas, valid_targets, off_target_bls)

            # Weighted DR (smooth AUC₀ ramp instead of hard cutoff)
            auc0_map = _get_auc0_map(curves[ds_key][knob_id], V4_BASELINES)
            # For weighted DR, use ALL baselines (no binary NR exclusion)
            all_targets_knob = KNOB_TARGET_BASELINES.get(knob_id, []) or []
            all_off_bls = [bl for bl in V4_BASELINES if bl not in set(all_targets_knob)]
            dr_weighted, w_note = _compute_dr_weighted_from_deltas(
                deltas, auc0_map, all_targets_knob, all_off_bls
            )

            dr_table[knob_id][ds_key] = {
                "dr": round(dr, 4) if dr is not None else None,
                "dr_normalized": round(dr_norm, 4) if dr_norm is not None else None,
                "dr_weighted": round(dr_weighted, 4) if dr_weighted is not None else None,
                "delta_target_sum": round(delta_target_sum, 4),
                "mean_delta_target": round(mean_tgt, 4),
                "mean_delta_off_target": round(mean_off, 4),
                "deltas_target": {bl: round(deltas[bl], 4) for bl in valid_targets},
                "deltas_off": {bl: round(deltas[bl], 4) for bl in off_target_bls},
                "n_valid_targets": len(valid_targets),
                "n_valid_off_target": len(off_target_bls),
                "note": note,
            }

    # Print summary table — all three DR variants
    for variant, label_suffix, formula in [
        ("dr", "(original)", "sum(Δ_tgt) / (sum(Δ_tgt) + sum(Δ_off))"),
        ("dr_normalized", "(normalized)", "mean(Δ_tgt) / (mean(Δ_tgt) + mean(Δ_off))"),
        ("dr_weighted", "(smooth-weighted)", "wΔ_tgt / (wΔ_tgt + wΔ_off), w=ramp(AUC₀)"),
    ]:
        print(f"\n  DR {label_suffix}: {formula}")
        print(f"  {'Knob':<28s}", end="")
        for ds in DATASETS_ORDERED:
            print(f"  {DS_LABELS[ds]:>14s}", end="")
        print()
        print(f"  {'---' * 10}" + f"  {'---' * 5}" * len(DATASETS_ORDERED))

        for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
            knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
            print(f"  {knob_label:<28s}", end="")
            for ds_key in DATASETS_ORDERED:
                entry = dr_table.get(knob_id, {}).get(ds_key, {})
                val = entry.get(variant)
                note = entry.get("note", "")
                if val is not None:
                    print(f"  {val:>10.3f}    ", end="")
                elif note:
                    short = "N/A+" if "near-random" in note else (
                        "N/A*" if "no target" in note else "N/A")
                    print(f"  {short:>14s}", end="")
                else:
                    print(f"  {'N/A':>14s}", end="")
            print()

    print(f"\n  + = target baseline(s) near-random (AUC0 < {NEAR_RANDOM_THRESHOLD})")
    print(f"  * = no target baseline defined")
    print(f"  Using {len(V4_BASELINES)} baselines: {', '.join(V4_BASELINES)}")

    return dr_table


# ---------------------------------------------------------------------------
# 2. Per-seed DR with CI
# ---------------------------------------------------------------------------
def compute_diagonal_ratio_with_ci_v4(per_seed_curves, nr_map, delta_rule=DEFAULT_DELTA_RULE,
                                      seed_policy="intersection"):
    """Compute per-seed DR with Student's t confidence intervals (v4, 10 baselines).

    Audit 2026-09-24 (B-02/B-03/B-04): the seed set is the intersection over targets and
    off-targets; a seed with a missing probe or without a level-0 point is skipped and
    counted (``n_seeds_missing_probe``, ``n_seeds_no_level0``); undefined normalized /
    weighted variants are ``None`` (not the unweighted value) and their CIs use their own n.
    For the complete archive every counter is 0 and the numbers are unchanged.
    """
    MIN_DELTA_THRESHOLD = 0.005

    print("\n" + "=" * 80)
    print("V4 DIAGONAL RATIO -- PER-SEED CONFIDENCE INTERVALS")
    print("=" * 80)
    print(f"\n  Method: compute DR per-seed, then mean +/- t(0.975,df) x SE")
    print(f"  Seeds with total delta < {MIN_DELTA_THRESHOLD} excluded (noise-dominated)")

    dr_ci_table = {}
    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        dr_ci_table[knob_id] = {}

        for ds_key in DATASETS_ORDERED:
            # Gating
            if ds_key not in per_seed_curves or knob_id not in per_seed_curves[ds_key]:
                dr_ci_table[knob_id][ds_key] = {"note": "no data"}
                continue

            valid_targets = _get_valid_targets(knob_id, ds_key, nr_map)
            if valid_targets is None:
                dr_ci_table[knob_id][ds_key] = {"note": "no target baseline"}
                continue
            if not valid_targets:
                dr_ci_table[knob_id][ds_key] = {"note": "all targets near-random"}
                continue

            target_set = set(valid_targets)
            off_target_bls = [
                bl for bl in V4_BASELINES
                if bl not in target_set and not nr_map.get((ds_key, bl), False)
            ]
            if len(off_target_bls) < 1:
                dr_ci_table[knob_id][ds_key] = {"note": "fewer than 1 valid off-target"}
                continue

            # Seed keys shared by every valid target and off-target (B-02)
            all_seed_keys = seed_keys_for(per_seed_curves[ds_key][knob_id],
                                          list(valid_targets) + list(off_target_bls), seed_policy)

            # All baselines for weighted DR (no binary NR exclusion)
            all_targets_knob = KNOB_TARGET_BASELINES.get(knob_id, []) or []
            all_off_bls = [bl for bl in V4_BASELINES if bl not in set(all_targets_knob)]

            per_seed_drs = []
            per_seed_drs_norm = []
            per_seed_drs_weighted = []
            retained_seeds = []
            excluded_seeds = 0
            n_missing_probe = 0
            n_no_level0 = 0
            n_invalid_curve = 0
            invalid_curve_seeds = {}
            for seed_key in all_seed_keys:
                deltas, auc0_map_seed, bad = per_seed_deltas(
                    per_seed_curves[ds_key][knob_id], V4_BASELINES, seed_key, delta_rule)
                relevant = set(valid_targets) | set(off_target_bls)
                bad_relevant = {bl: st for bl, st in bad.items() if bl in relevant}
                if any(st == "missing" for st in bad_relevant.values()):
                    n_missing_probe += 1          # B-02: never delta 0 / DR 1.0
                    continue
                if any(st == "no_level0" for st in bad_relevant.values()):
                    n_no_level0 += 1              # B-03: never AUC(0.25) as the reference
                    continue
                if bad_relevant:
                    n_invalid_curve += 1
                    invalid_curve_seeds[str(seed_key)] = bad_relevant
                    continue

                delta_target_sum = sum(deltas.get(bl, 0.0) for bl in valid_targets)
                delta_off_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
                denom = delta_target_sum + delta_off_sum

                if denom < MIN_DELTA_THRESHOLD:
                    excluded_seeds += 1
                    continue

                # Original DR
                dr_seed = delta_target_sum / denom
                per_seed_drs.append(dr_seed)
                retained_seeds.append(seed_key)

                # Normalized DR (mean within groups); undefined -> None (B-04)
                dr_norm_seed, _, _, _ = _compute_dr_normalized_from_deltas(
                    deltas, valid_targets, off_target_bls)
                per_seed_drs_norm.append(dr_norm_seed)

                # Weighted DR (smooth AUC₀ ramp); undefined -> None (B-04)
                if bad:  # weighted DR uses every probe, including the near-random ones
                    dr_w_seed = None
                else:
                    dr_w_seed, _ = _compute_dr_weighted_from_deltas(
                        deltas, auc0_map_seed, all_targets_knob, all_off_bls)
                per_seed_drs_weighted.append(dr_w_seed)

            n_seeds = len(per_seed_drs)
            if n_seeds < 2:
                dr_ci_table[knob_id][ds_key] = {
                    "dr_mean": per_seed_drs[0] if n_seeds == 1 else None,
                    "dr_se": None,
                    "dr_ci_lo": None,
                    "dr_ci_hi": None,
                    "n_seeds": n_seeds,
                    "n_excluded": excluded_seeds,
                    "per_seed_dr": [round(d, 4) for d in per_seed_drs],
                    "note": f"too few seeds for CI (n={n_seeds})",
                    "delta_rule": delta_rule,
                    "retained_seeds": retained_seeds,
                    "n_seeds_missing_probe": n_missing_probe,
                    "n_seeds_no_level0": n_no_level0,
                    "n_seeds_invalid_curve": n_invalid_curve,
                    "invalid_curve_seeds": invalid_curve_seeds,
                }
                continue

            # --- Compute CI for all three variants (each over its own defined seeds) ---
            def _ci(values):
                a = np.array([v for v in values if v is not None], dtype=float)
                if len(a) < 2:
                    return None, None, None, None, None, None, len(a)
                m = float(a.mean())
                se = float(a.std(ddof=1) / np.sqrt(len(a)))
                df_ = len(a) - 1
                tc = float(t_dist.ppf(0.975, df=df_))
                return m, se, m - tc * se, m + tc * se, tc, df_, len(a)

            dr_mean, dr_se, ci_lo, ci_hi, t_crit, df, _ = _ci(per_seed_drs)
            drn_mean, drn_se, drn_ci_lo, drn_ci_hi, _, _, n_norm = _ci(per_seed_drs_norm)
            drw_mean, drw_se, drw_ci_lo, drw_ci_hi, _, _, n_weighted = _ci(per_seed_drs_weighted)
            _r = lambda v: round(v, 4) if v is not None else None  # noqa: E731

            dr_ci_table[knob_id][ds_key] = {
                "dr_mean": round(dr_mean, 4),
                "dr_se": round(dr_se, 4),
                "dr_ci_lo": round(ci_lo, 4),
                "dr_ci_hi": round(ci_hi, 4),
                "dr_norm_mean": _r(drn_mean),
                "dr_norm_ci_lo": _r(drn_ci_lo),
                "dr_norm_ci_hi": _r(drn_ci_hi),
                "dr_weighted_mean": _r(drw_mean),
                "dr_weighted_ci_lo": _r(drw_ci_lo),
                "dr_weighted_ci_hi": _r(drw_ci_hi),
                "t_crit": round(t_crit, 3),
                "df": df,
                "n_seeds": n_seeds,
                "n_excluded": excluded_seeds,
                "n_total_seeds": len(all_seed_keys),
                "ci_width": round(ci_hi - ci_lo, 4),
                "per_seed_dr": [round(d, 4) for d in per_seed_drs],
                "per_seed_dr_normalized": [_r(d) for d in per_seed_drs_norm],
                "per_seed_dr_weighted": [_r(d) for d in per_seed_drs_weighted],
                "note": "",
                "delta_rule": delta_rule,
                "retained_seeds": retained_seeds,
                "n_seeds_missing_probe": n_missing_probe,
                "n_seeds_no_level0": n_no_level0,
                "n_seeds_invalid_curve": n_invalid_curve,
                "invalid_curve_seeds": invalid_curve_seeds,
                "n_norm_defined": n_norm,
                "n_weighted_defined": n_weighted,
                "n_norm_undefined": sum(1 for d in per_seed_drs_norm if d is None),
                "n_weighted_undefined": sum(1 for d in per_seed_drs_weighted if d is None),
            }

    # Print summary table — all three variants
    for variant, mean_key, lo_key, hi_key, label_suffix in [
        ("original", "dr_mean", "dr_ci_lo", "dr_ci_hi", "(original)"),
        ("normalized", "dr_norm_mean", "dr_norm_ci_lo", "dr_norm_ci_hi", "(normalized)"),
        ("weighted", "dr_weighted_mean", "dr_weighted_ci_lo", "dr_weighted_ci_hi", "(smooth-weighted)"),
    ]:
        print(f"\n  DR with CI {label_suffix}:")
        print(f"  {'Knob':<28s}", end="")
        for ds in DATASETS_ORDERED:
            print(f"  {DS_LABELS[ds]:>28s}", end="")
        print()
        print(f"  {'---' * 10}" + f"  {'---' * 10}" * len(DATASETS_ORDERED))

        for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
            knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
            print(f"  {knob_label:<28s}", end="")
            for ds_key in DATASETS_ORDERED:
                entry = dr_ci_table.get(knob_id, {}).get(ds_key, {})
                m = entry.get(mean_key)
                lo = entry.get(lo_key)
                hi = entry.get(hi_key)
                note = entry.get("note", "")

                if m is not None and lo is not None:
                    n = entry.get("n_seeds", "?")
                    s = f"{m:.3f} [{lo:.3f}, {hi:.3f}] n={n}"
                    print(f"  {s:>28s}", end="")
                elif m is not None:
                    print(f"  {m:.3f} (no CI){' ':>14s}", end="")
                else:
                    short = "N/A+" if "near-random" in note else (
                        "N/A*" if "no target" in note else "N/A")
                    print(f"  {short:>28s}", end="")
            print()

    # Detail: per-seed values (original DR)
    print(f"\n  DETAIL (per-seed DR values):")
    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
        for ds_key in DATASETS_ORDERED:
            entry = dr_ci_table.get(knob_id, {}).get(ds_key, {})
            if entry.get("dr_mean") is not None and entry.get("per_seed_dr"):
                ds_name = DS_LABELS[ds_key]
                seeds_str = ", ".join(f"{d:.4f}" for d in entry["per_seed_dr"])
                ci_str = ""
                if entry.get("dr_ci_lo") is not None:
                    ci_str = f"  95% CI: [{entry['dr_ci_lo']:.3f}, {entry['dr_ci_hi']:.3f}]"
                    ci_str += f"  (t={entry['t_crit']:.3f}, df={entry['df']})"
                excl_info = ""
                n_excl = entry.get("n_excluded", 0)
                n_total = entry.get("n_total_seeds", "?")
                if n_excl > 0:
                    excl_info = f"  [{n_excl}/{n_total} excluded]"
                print(f"    {knob_label} x {ds_name}: [{seeds_str}]"
                      f"  mean={entry['dr_mean']:.4f}{ci_str}{excl_info}")

    return dr_ci_table


# ---------------------------------------------------------------------------
# 3. Per-attack DR
# ---------------------------------------------------------------------------
def compute_per_attack_dr_v4(per_atk_curves, nr_map, delta_rule=DEFAULT_DELTA_RULE):
    """Compute per-attack DR with per-attack near-random gating (v4, 10 baselines)."""
    print("\n" + "=" * 80)
    print("V4 DIAGONAL RATIO -- PER-ATTACK-TYPE BREAKDOWN")
    print("=" * 80)
    print(f"\n  Near-random gating applied per-attack (AUC0 < {NEAR_RANDOM_THRESHOLD})")

    pa_dr_table = {}
    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        pa_dr_table[knob_id] = {}
        all_targets = KNOB_TARGET_BASELINES[knob_id]

        for ds_key in DATASETS_ORDERED:
            pa_dr_table[knob_id][ds_key] = {}

            if ds_key not in per_atk_curves or knob_id not in per_atk_curves[ds_key]:
                continue
            if all_targets is None:
                continue

            # Collect all attack names from any target baseline's data
            all_attacks = set()
            for tbl in all_targets:
                atk_data = per_atk_curves[ds_key][knob_id].get(tbl, {})
                all_attacks.update(atk_data.keys())
            all_attacks = sorted(all_attacks)

            for atk_name in all_attacks:
                # Per-attack near-random gating for each target baseline
                valid_targets_atk = []
                for tbl in all_targets:
                    tbl_atk = per_atk_curves[ds_key][knob_id].get(tbl, {})
                    tc = tbl_atk.get(atk_name, {})
                    tbl_auc0 = tc.get("auc0", 0.5)
                    if tbl_auc0 >= NEAR_RANDOM_THRESHOLD:
                        valid_targets_atk.append(tbl)

                if not valid_targets_atk:
                    pa_dr_table[knob_id][ds_key][atk_name] = {
                        "dr": None,
                        "note": "all targets near-random for this attack",
                    }
                    continue

                # Compute deltas per baseline for this attack (shared helper)
                deltas = {}
                n_probes_missing = 0
                invalid_probes = {}
                for bl in V4_BASELINES:
                    bl_atk_data = per_atk_curves[ds_key][knob_id].get(bl, {})
                    ac = bl_atk_data.get(atk_name, {})
                    d, _, status = delta_from_curve(ac.get("mean_auc", []), ac.get("levels"), delta_rule)
                    deltas[bl] = d
                    n_probes_missing += int(status == "missing")
                    if status != "ok":
                        invalid_probes[bl] = status

                delta_target_sum = sum(deltas.get(bl, 0.0) for bl in valid_targets_atk)

                # Off-target: gate per-attack
                target_set = set(valid_targets_atk)
                off_target_bls = []
                for bl in V4_BASELINES:
                    if bl in target_set:
                        continue
                    bl_atk_data = per_atk_curves[ds_key][knob_id].get(bl, {})
                    ac = bl_atk_data.get(atk_name, {})
                    bl_auc0 = ac.get("auc0", 0.5)
                    if bl_auc0 >= NEAR_RANDOM_THRESHOLD:
                        off_target_bls.append(bl)

                if len(off_target_bls) < 1:
                    pa_dr_table[knob_id][ds_key][atk_name] = {
                        "dr": None,
                        "delta_target": round(delta_target_sum, 4),
                        "note": "fewer than 1 valid off-target for this attack",
                    }
                    continue

                invalid_relevant = {bl: st for bl, st in invalid_probes.items()
                                    if bl in set(valid_targets_atk) | set(off_target_bls)}
                if invalid_relevant:
                    pa_dr_table[knob_id][ds_key][atk_name] = {
                        "dr": None, "note": "incomplete or invalid response curves",
                        "invalid_probes": invalid_relevant,
                        "n_probes_missing": n_probes_missing,
                    }
                    continue

                delta_off_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
                denom = delta_target_sum + delta_off_sum

                if denom < 1e-6:
                    dr = None
                    note = "all deltas near zero"
                else:
                    dr = delta_target_sum / denom
                    note = ""

                pa_dr_table[knob_id][ds_key][atk_name] = {
                    "dr": round(dr, 4) if dr is not None else None,
                    "delta_target": round(delta_target_sum, 4),
                    "n_valid_targets": len(valid_targets_atk),
                    "n_off_target": len(off_target_bls),
                    "note": note,
                    "n_probes_missing": n_probes_missing,
                }

    # Print results per knob
    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        all_targets = KNOB_TARGET_BASELINES[knob_id]
        if all_targets is None:
            continue

        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
        target_names = [BASELINE_DISPLAY.get(t, t) for t in all_targets]
        print(f"\n  {knob_label} -> {', '.join(target_names)}:")
        print(f"    {'Dataset':<14s}  {'Attack':<30s}  {'d_tgt':>6s}  {'DR':>8s}  {'n_tgt':>5s}  {'n_off':>5s}  Note")
        print(f"    {'---'*5}  {'---'*10}  {'---'*2}  {'---'*3}  {'---'*2}  {'---'*2}  {'---'*10}")

        for ds_key in DATASETS_ORDERED:
            ds_name = DS_LABELS[ds_key]
            atk_entries = pa_dr_table.get(knob_id, {}).get(ds_key, {})
            if not atk_entries:
                print(f"    {ds_name:<14s}  {'(no data)':<30s}")
                continue
            for atk_name in sorted(atk_entries.keys()):
                entry = atk_entries[atk_name]
                dr = entry.get("dr")
                delta = entry.get("delta_target", 0.0)
                n_tgt = entry.get("n_valid_targets", 0)
                n_off = entry.get("n_off_target", 0)
                note = entry.get("note", "")
                dr_str = f"{dr:.4f}" if dr is not None else "N/A"
                print(f"    {ds_name:<14s}  {atk_name:<30s}  {delta:6.4f}  {dr_str:>8s}  {n_tgt:>5d}  {n_off:>5d}  {note}")

    return pa_dr_table


# ---------------------------------------------------------------------------
# 4. Threshold sensitivity analysis
# ---------------------------------------------------------------------------
def threshold_sensitivity_analysis(curves, per_seed_curves, delta_rule=DEFAULT_DELTA_RULE):
    """Run DR computation at multiple near-random thresholds (0.50, 0.55, 0.60).

    Returns {threshold: {"nr_map", "dr_table" (descriptive aggregate-curve DR),
    "dr_ci" (the manuscript per-seed estimator: dr_mean / CI per cell), "note"}}.
    Audit 2026-09-24 (B-12): the per-seed estimator is now evaluated at every threshold.
    """
    thresholds = [0.50, 0.55, 0.60]

    print("\n" + "=" * 80)
    print("THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 80)
    print(f"  Testing NR thresholds: {thresholds}")

    sensitivity = {}
    for thresh in thresholds:
        print(f"\n  --- Threshold = {thresh} ---")
        nr_map = compute_near_random_map(curves, threshold=thresh)

        # Count near-random per dataset
        for ds in DATASETS_ORDERED:
            nr_count = sum(1 for bl in V4_BASELINES if nr_map.get((ds, bl), False))
            valid_count = len(V4_BASELINES) - nr_count
            n_bl = len(V4_BASELINES)
            print(f"    {DS_LABELS[ds]}: {valid_count}/{n_bl} valid, {nr_count}/{n_bl} near-random")

        # Aggregate DR (multi-target aware)
        dr_table = {}
        for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
            dr_table[knob_id] = {}

            for ds_key in DATASETS_ORDERED:
                if ds_key not in curves or knob_id not in curves[ds_key]:
                    dr_table[knob_id][ds_key] = None
                    continue

                valid_targets = _get_valid_targets(knob_id, ds_key, nr_map)
                if valid_targets is None or not valid_targets:
                    dr_table[knob_id][ds_key] = None
                    continue

                deltas = _compute_deltas(curves[ds_key][knob_id], V4_BASELINES, delta_rule)

                target_set = set(valid_targets)
                off_target_bls = [
                    bl for bl in V4_BASELINES
                    if bl not in target_set and not nr_map.get((ds_key, bl), False)
                ]
                if len(off_target_bls) < 1:
                    dr_table[knob_id][ds_key] = None
                    continue

                dr, _, _ = _compute_dr_from_deltas(deltas, valid_targets, off_target_bls)
                dr_table[knob_id][ds_key] = round(dr, 4) if dr is not None else None

        # Per-seed (manuscript) estimator at this threshold, quietly
        import contextlib, io as _io
        with contextlib.redirect_stdout(_io.StringIO()):
            ci_table = compute_diagonal_ratio_with_ci_v4(per_seed_curves, nr_map, delta_rule)
        dr_ci = {kid: {ds: {k: e.get(k) for k in ("dr_mean", "dr_ci_lo", "dr_ci_hi", "n_seeds", "note")}
                       for ds, e in dsd.items()} for kid, dsd in ci_table.items()}

        sensitivity[thresh] = {
            "nr_map": {f"{ds}|{bl}": v for (ds, bl), v in nr_map.items()},
            "dr_table": dr_table,
            "dr_ci": dr_ci,
            "note": "dr_table is the descriptive aggregate-curve DR; dr_ci is the per-seed estimator cited in the manuscript",
        }

    # Print comparison table
    print(f"\n  COMPARISON TABLE:")
    print(f"  {'Knob x Dataset':<36s}", end="")
    for thresh in thresholds:
        print(f"  {'t=' + str(thresh):>10s}", end="")
    print(f"  {'d(max-min)':>10s}")
    print(f"  {'---' * 12}" + f"  {'---' * 4}" * (len(thresholds) + 1))

    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        all_targets = KNOB_TARGET_BASELINES[knob_id]
        if all_targets is None:
            continue
        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")

        for ds_key in DATASETS_ORDERED:
            ds_name = DS_LABELS[ds_key]
            label = f"{knob_label} x {ds_name}"
            print(f"  {label:<36s}", end="")

            dr_vals = []
            for thresh in thresholds:
                dr = sensitivity[thresh]["dr_table"].get(knob_id, {}).get(ds_key)
                if dr is not None:
                    print(f"  {dr:>10.3f}", end="")
                    dr_vals.append(dr)
                else:
                    print(f"  {'N/A':>10s}", end="")

            if len(dr_vals) >= 2:
                spread = max(dr_vals) - min(dr_vals)
                print(f"  {spread:>10.3f}")
            else:
                print(f"  {'---':>10s}")

    return sensitivity


# ---------------------------------------------------------------------------
# 5. Bootstrap CI for key DR values (supplementary)
# ---------------------------------------------------------------------------
def bootstrap_ci_analysis(per_seed_curves, nr_map, n_boot=1000, alpha=0.05, delta_rule=DEFAULT_DELTA_RULE):
    """Bootstrap 95% CI for key DR values as robustness check.

    Resamples the per-seed DR values with replacement `n_boot` times,
    then computes percentile CI. Compares with parametric (Student's t) CI.

    Parameters
    ----------
    per_seed_curves : dict  - per-seed curve data
    nr_map : dict           - near-random flags
    n_boot : int            - number of bootstrap resamples (default: 1000)
    alpha : float           - significance level (default: 0.05)

    Returns
    -------
    boot_results : dict
        {knob_id: {ds_key: {boot_ci_lo, boot_ci_hi, boot_mean, parametric_ci_lo, ...}}}
    """
    MIN_DELTA_THRESHOLD = 0.005

    print("\n" + "=" * 80)
    print(f"BOOTSTRAP CI ANALYSIS (n_boot={n_boot}, alpha={alpha})")
    print("=" * 80)
    print(f"  Method: resample per-seed DR values with replacement, percentile CI")

    rng = np.random.default_rng(42)  # Reproducible bootstrap

    boot_results = {}
    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        boot_results[knob_id] = {}

        for ds_key in DATASETS_ORDERED:
            if ds_key not in per_seed_curves or knob_id not in per_seed_curves[ds_key]:
                boot_results[knob_id][ds_key] = {"note": "no data"}
                continue

            valid_targets = _get_valid_targets(knob_id, ds_key, nr_map)
            if valid_targets is None:
                boot_results[knob_id][ds_key] = {"note": "no target baseline"}
                continue
            if not valid_targets:
                boot_results[knob_id][ds_key] = {"note": "all targets near-random"}
                continue

            target_set = set(valid_targets)
            off_target_bls = [
                bl for bl in V4_BASELINES
                if bl not in target_set and not nr_map.get((ds_key, bl), False)
            ]
            if len(off_target_bls) < 1:
                boot_results[knob_id][ds_key] = {"note": "fewer than 1 valid off-target"}
                continue

            # Compute per-seed DR (same logic as parametric CI; shared helper)
            all_seed_keys = seed_keys_for(per_seed_curves[ds_key][knob_id],
                                          list(valid_targets) + list(off_target_bls))

            per_seed_drs = []
            for seed_key in all_seed_keys:
                deltas, _, bad = per_seed_deltas(per_seed_curves[ds_key][knob_id], V4_BASELINES,
                                                 seed_key, delta_rule)
                if any(bl in bad for bl in list(valid_targets) + list(off_target_bls)):
                    continue

                delta_target_sum = sum(deltas.get(bl, 0.0) for bl in valid_targets)
                delta_off_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
                denom = delta_target_sum + delta_off_sum

                if denom < MIN_DELTA_THRESHOLD:
                    continue

                per_seed_drs.append(delta_target_sum / denom)

            n_seeds = len(per_seed_drs)
            if n_seeds < 2:
                boot_results[knob_id][ds_key] = {
                    "note": f"too few seeds for bootstrap (n={n_seeds})",
                    "n_seeds": n_seeds,
                }
                continue

            arr = np.array(per_seed_drs)

            # Parametric CI (Student's t) for comparison
            dr_mean = float(arr.mean())
            dr_se = float(arr.std(ddof=1) / np.sqrt(n_seeds))
            df = n_seeds - 1
            t_crit = float(t_dist.ppf(1 - alpha / 2, df=df))
            param_ci_lo = dr_mean - t_crit * dr_se
            param_ci_hi = dr_mean + t_crit * dr_se

            # Bootstrap
            boot_means = np.empty(n_boot)
            for b in range(n_boot):
                sample = rng.choice(arr, size=n_seeds, replace=True)
                boot_means[b] = sample.mean()

            lo_pct = alpha / 2 * 100
            hi_pct = (1 - alpha / 2) * 100
            boot_ci_lo = float(np.percentile(boot_means, lo_pct))
            boot_ci_hi = float(np.percentile(boot_means, hi_pct))
            boot_mean = float(boot_means.mean())

            boot_results[knob_id][ds_key] = {
                "n_seeds": n_seeds,
                "dr_mean": round(dr_mean, 4),
                "parametric_ci_lo": round(param_ci_lo, 4),
                "parametric_ci_hi": round(param_ci_hi, 4),
                "parametric_width": round(param_ci_hi - param_ci_lo, 4),
                "boot_mean": round(boot_mean, 4),
                "boot_ci_lo": round(boot_ci_lo, 4),
                "boot_ci_hi": round(boot_ci_hi, 4),
                "boot_width": round(boot_ci_hi - boot_ci_lo, 4),
                "n_boot": n_boot,
                "per_seed_dr": [round(d, 4) for d in per_seed_drs],
                "note": "",
            }

    # Print comparison table
    print(f"\n  {'Knob x Dataset':<36s}  {'DR':>6s}  {'Param CI':>16s}  {'width':>6s}  {'Boot CI':>16s}  {'width':>6s}  {'Match?':>7s}")
    print(f"  {'---' * 12}  {'---' * 2}  {'---' * 6}  {'---' * 2}  {'---' * 6}  {'---' * 2}  {'---' * 3}")

    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        all_targets = KNOB_TARGET_BASELINES[knob_id]
        if all_targets is None:
            continue
        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")

        for ds_key in DATASETS_ORDERED:
            ds_name = DS_LABELS[ds_key]
            label = f"{knob_label} x {ds_name}"

            entry = boot_results.get(knob_id, {}).get(ds_key, {})
            if entry.get("dr_mean") is None:
                note = entry.get("note", "N/A")
                print(f"  {label:<36s}  {'N/A':>6s}  {note}")
                continue

            dr = entry["dr_mean"]
            p_lo = entry["parametric_ci_lo"]
            p_hi = entry["parametric_ci_hi"]
            p_w = entry["parametric_width"]
            b_lo = entry["boot_ci_lo"]
            b_hi = entry["boot_ci_hi"]
            b_w = entry["boot_width"]

            # Check if CIs are consistent (overlap substantially)
            overlap = min(p_hi, b_hi) - max(p_lo, b_lo)
            min_width = min(p_w, b_w)
            match = "YES" if overlap > 0 and overlap > 0.5 * min_width else "NO"

            print(f"  {label:<36s}  {dr:6.3f}"
                  f"  [{p_lo:.3f}, {p_hi:.3f}]  {p_w:6.3f}"
                  f"  [{b_lo:.3f}, {b_hi:.3f}]  {b_w:6.3f}"
                  f"  {match:>7s}")

    return boot_results


# ---------------------------------------------------------------------------
# Save all results
# ---------------------------------------------------------------------------
def save_results(dr_table, dr_ci_table, pa_dr_table, sensitivity, nr_map,
                 boot_results=None, out_dir=None, input_sources=None):
    """Save all v4 DR results to JSON under *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("compute_v4_dr", out_dir)

    # Main v4 DR summary
    output = {
        "_metadata": {
            "version": "v4",
            "baselines": V4_BASELINES,
            "n_baselines": len(V4_BASELINES),
            "near_random_threshold": NEAR_RANDOM_THRESHOLD,
            "delta_rule": DEFAULT_DELTA_RULE,
            "panel": "ten_probe",
            "smooth_ramp_center": SMOOTH_RAMP_CENTER,
            "smooth_ramp_width": SMOOTH_RAMP_WIDTH,
            "knob_target_mapping": KNOB_TARGET_BASELINES,
        },
        "near_random_map": {
            f"{ds}|{bl}": bool(nr_map.get((ds, bl), False))
            for ds in DATASETS_ORDERED
            for bl in V4_BASELINES
            if (ds, bl) in nr_map
        },
        "aggregate_dr": {},
        "dr_with_ci": {},
        "per_attack_dr": {},
    }

    if input_sources is not None:
        output["_metadata"]["input_sources"] = input_sources

    # Aggregate DR
    for kid, ds_dict in dr_table.items():
        output["aggregate_dr"][kid] = {}
        for ds_key, entry in ds_dict.items():
            clean = {}
            for k, v in entry.items():
                if isinstance(v, float):
                    clean[k] = round(v, 4)
                elif v is None:
                    clean[k] = None
                else:
                    clean[k] = v
            output["aggregate_dr"][kid][ds_key] = clean

    # DR with CI
    for kid, ds_dict in dr_ci_table.items():
        output["dr_with_ci"][kid] = {}
        for ds_key, entry in ds_dict.items():
            clean = {}
            for k, v in entry.items():
                if isinstance(v, float):
                    clean[k] = round(v, 4)
                elif v is None:
                    clean[k] = None
                else:
                    clean[k] = v
            output["dr_with_ci"][kid][ds_key] = clean

    # Per-attack DR
    for kid, ds_dict in pa_dr_table.items():
        output["per_attack_dr"][kid] = {}
        for ds_key, atk_dict in ds_dict.items():
            if atk_dict:
                output["per_attack_dr"][kid][ds_key] = {}
                for atk_name, entry in atk_dict.items():
                    clean = {}
                    for k, v in entry.items():
                        if isinstance(v, float):
                            clean[k] = round(v, 4)
                        elif v is None:
                            clean[k] = None
                        else:
                            clean[k] = v
                    output["per_attack_dr"][kid][ds_key][atk_name] = clean

    summary_path = out_path(out_dir, "diagonal_ratio_summary_v4.json")
    with open(summary_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Saved v4 DR summary to: {summary_path}")

    # Threshold sensitivity
    sens_output = {}
    for thresh, data in sensitivity.items():
        sens_output[str(thresh)] = {
            "nr_map": {k: bool(v) for k, v in data["nr_map"].items()},
            "dr_table": {
                kid: {ds: (round(v, 4) if v is not None else None)
                      for ds, v in ds_dict.items()}
                for kid, ds_dict in data["dr_table"].items()
            },
        }

    sens_path = out_path(out_dir, "dr_threshold_sensitivity_v4.json")
    with open(sens_path, "w") as f:
        json.dump(sens_output, f, indent=2, default=str)
    print(f"  Saved threshold sensitivity to: {sens_path}")

    # Bootstrap CI
    if boot_results is not None:
        boot_output = {}
        for kid, ds_dict in boot_results.items():
            boot_output[kid] = {}
            for ds_key, entry in ds_dict.items():
                clean = {}
                for k, v in entry.items():
                    if isinstance(v, float):
                        clean[k] = round(v, 4)
                    elif isinstance(v, np.floating):
                        clean[k] = round(float(v), 4)
                    elif v is None:
                        clean[k] = None
                    else:
                        clean[k] = v
                boot_output[kid][ds_key] = clean

        boot_path = out_path(out_dir, "dr_bootstrap_ci_v4.json")
        with open(boot_path, "w") as f:
            json.dump(boot_output, f, indent=2, default=str)
        print(f"  Saved bootstrap CI to: {boot_path}")


# ---------------------------------------------------------------------------
# Comparison: v3 DR vs v4 DR
# ---------------------------------------------------------------------------
def compare_v3_v4_dr(dr_table_v4):
    """Compare v4 DR with existing v3 DR summary."""
    v3_path = PROJECT_ROOT / "outputs" / "paper_figures" / "diagonal_ratio_summary.json"
    if not v3_path.exists():
        print("\n  [SKIP] v3 DR summary not found for comparison")
        return

    with open(v3_path) as f:
        v3_data = json.load(f)

    print("\n" + "=" * 80)
    print("V3 vs V4 DIAGONAL RATIO COMPARISON")
    print("=" * 80)
    print(f"  v3: 4 baselines (timing, sequence, payload, hybrid)")
    print(f"  v4: 10 baselines (+hybrid variants, payload_pct, timing_ks, timing_gmm)")

    print(f"\n  {'Knob x Dataset':<36s}  {'v3 DR':>8s}  {'v4 DR':>8s}  {'d':>8s}  Note")
    print(f"  {'---' * 12}  {'---' * 3}  {'---' * 3}  {'---' * 3}  {'---' * 10}")

    for knob_id in sorted(KNOB_TARGET_BASELINES.keys(), key=int):
        all_targets = KNOB_TARGET_BASELINES[knob_id]
        if all_targets is None:
            continue
        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")

        for ds_key in DATASETS_ORDERED:
            ds_name = DS_LABELS[ds_key]
            label = f"{knob_label} x {ds_name}"

            # v3 DR
            v3_entry = v3_data.get(knob_id, {}).get(ds_key, {})
            v3_dr = v3_entry.get("dr")

            # v4 DR
            v4_entry = dr_table_v4.get(knob_id, {}).get(ds_key, {})
            v4_dr = v4_entry.get("dr")

            v3_str = f"{v3_dr:.3f}" if v3_dr is not None else "N/A"
            v4_str = f"{v4_dr:.3f}" if v4_dr is not None else "N/A"

            if v3_dr is not None and v4_dr is not None:
                delta = v4_dr - v3_dr
                delta_str = f"{delta:+.3f}"
                note = ""
                if abs(delta) < 0.01:
                    note = "stable"
                elif delta < -0.05:
                    note = "diluted by new baselines"
                elif delta > 0.05:
                    note = "improved"
            else:
                delta_str = "---"
                note = ""
                if v3_dr is None and v4_dr is not None:
                    note = "newly computable"
                elif v3_dr is not None and v4_dr is None:
                    note = "no longer computable"

            print(f"  {label:<36s}  {v3_str:>8s}  {v4_str:>8s}  {delta_str:>8s}  {note}")


# ---------------------------------------------------------------------------
# 7. Level-0 Baseline Performance Table
# ---------------------------------------------------------------------------
def compute_auc0_table(per_atk_curves, out_dir=None):
    """Generate AUC₀ table: baselines × (dataset, attack_type).

    Reports mean AUC₀ across seeds ± std, flags near-random cells.
    Saves CSV and prints summary. Files go to *out_dir* (default: a new outputs/runs/ folder).
    """
    import csv

    out_dir = default_out_dir("compute_v4_dr", out_dir)

    print("\n" + "=" * 80)
    print("LEVEL-0 BASELINE PERFORMANCE TABLE (AUC₀)")
    print("=" * 80)

    # Collect all (dataset, attack) combos
    ds_atk_combos = []
    for ds_key in DATASETS_ORDERED:
        if ds_key not in per_atk_curves:
            continue
        # Get attacks from any knob (they're the same at level 0)
        for knob_id in per_atk_curves[ds_key]:
            for bl in V4_BASELINES:
                atk_data = per_atk_curves[ds_key][knob_id].get(bl, {})
                for atk_name in atk_data:
                    combo = (ds_key, atk_name)
                    if combo not in ds_atk_combos:
                        ds_atk_combos.append(combo)
            break  # One knob is enough to discover attacks

    # Build table: rows = baselines, cols = (ds, atk)
    table = {}  # bl -> [(ds, atk) -> {"mean": float, "std": float, "nr": bool}]
    for bl in V4_BASELINES:
        table[bl] = {}
        for ds_key, atk_name in ds_atk_combos:
            auc0_values = []
            for knob_id in per_atk_curves.get(ds_key, {}):
                atk_data = per_atk_curves[ds_key][knob_id].get(bl, {})
                ac = atk_data.get(atk_name, {})
                auc0 = ac.get("auc0")
                if auc0 is not None:
                    auc0_values.append(auc0)

            if auc0_values:
                # Average across knobs (auc0 should be same for all knobs,
                # but average handles minor floating-point differences)
                mean_val = float(np.mean(auc0_values))
                std_val = float(np.std(auc0_values))
                table[bl][(ds_key, atk_name)] = {
                    "mean": round(mean_val, 4),
                    "std": round(std_val, 4),
                    "nr": mean_val < NEAR_RANDOM_THRESHOLD,
                }
            else:
                table[bl][(ds_key, atk_name)] = {
                    "mean": None, "std": None, "nr": True,
                }

    # Print summary
    nr_count_total = 0
    valid_count_total = 0
    for bl in V4_BASELINES:
        bl_disp = BASELINE_DISPLAY.get(bl, bl)
        nr_cells = sum(1 for v in table[bl].values() if v["nr"])
        valid_cells = sum(1 for v in table[bl].values() if not v["nr"])
        nr_count_total += nr_cells
        valid_count_total += valid_cells
        print(f"  {bl_disp:<22s}: {valid_cells} valid, {nr_cells} near-random"
              f"  (of {len(ds_atk_combos)} attack types)")

    print(f"\n  TOTAL: {valid_count_total} valid cells, {nr_count_total} near-random cells")
    print(f"  Threshold: AUC₀ < {NEAR_RANDOM_THRESHOLD}")

    # Save CSV
    csv_path = out_path(out_dir, "auc0_baseline_table.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        # Header row
        header = ["baseline"]
        for ds_key, atk_name in ds_atk_combos:
            header.append(f"{DS_LABELS[ds_key]}|{atk_name}")
        writer.writerow(header)

        # Data rows
        for bl in V4_BASELINES:
            bl_disp = BASELINE_DISPLAY.get(bl, bl)
            row = [bl_disp]
            for ds_key, atk_name in ds_atk_combos:
                entry = table[bl].get((ds_key, atk_name), {})
                mean_val = entry.get("mean")
                if mean_val is not None:
                    nr_flag = "*" if entry.get("nr") else ""
                    row.append(f"{mean_val:.4f}{nr_flag}")
                else:
                    row.append("N/A")
            writer.writerow(row)

    print(f"  Saved CSV to: {csv_path}")

    # Also save as JSON for programmatic use
    json_path = out_path(out_dir, "auc0_baseline_table.json")
    json_output = {
        "_metadata": {
            "threshold": NEAR_RANDOM_THRESHOLD,
            "baselines": V4_BASELINES,
            "columns": [f"{DS_LABELS[ds]}|{atk}" for ds, atk in ds_atk_combos],
        },
        "table": {},
    }
    for bl in V4_BASELINES:
        bl_disp = BASELINE_DISPLAY.get(bl, bl)
        json_output["table"][bl_disp] = {}
        for ds_key, atk_name in ds_atk_combos:
            col_key = f"{DS_LABELS[ds_key]}|{atk_name}"
            json_output["table"][bl_disp][col_key] = table[bl].get(
                (ds_key, atk_name), {"mean": None, "std": None, "nr": True}
            )

    with open(json_path, "w") as f:
        json.dump(json_output, f, indent=2, default=str)
    print(f"  Saved JSON to: {json_path}")

    return table


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_results_args(values):
    """Parse repeatable DATASET=PATH inputs without implicit archive fallbacks."""
    paths = {}
    for value in values:
        ds, separator, raw_path = value.partition("=")
        if not separator or ds not in DATASETS_ORDERED or not raw_path:
            raise ValueError(f"Expected DATASET=PATH with dataset in {DATASETS_ORDERED}: {value!r}")
        if ds in paths:
            raise ValueError(f"Duplicate --results dataset: {ds}")
        paths[ds] = Path(raw_path)
    if not paths:
        raise ValueError("At least one explicit result input is required")
    return paths


def load_dr_inputs(results_paths=None):
    """Load exactly the requested result files and fingerprint the bytes consumed.

    None retains the archived-review mode. Any explicit mapping is closed: absent
    datasets remain absent and missing paths are errors, never archive fallbacks.
    """
    if results_paths is None:
        candidates = {ds: PROJECT_ROOT / "outputs" / ds / "step3_v4" / "step3_results.json"
                      for ds in DATASETS_ORDERED}
        paths = {ds: path for ds, path in candidates.items() if path.exists()}
        mode = "archived_review"
    else:
        paths = {ds: Path(path) for ds, path in results_paths.items()}
        if not paths or set(paths).difference(DATASETS_ORDERED):
            raise ValueError(f"Explicit results must name one or more datasets in {DATASETS_ORDERED}")
        mode = "explicit_results"
    if not paths:
        raise ValueError("No v4 result inputs found")
    data, sources = {}, {}
    for ds, path in paths.items():
        path = path.resolve()
        payload = path.read_bytes()  # FileNotFoundError is intentional in explicit mode
        result = json.loads(payload.decode("utf-8-sig"))
        if not isinstance(result, dict) or not isinstance(result.get("results"), dict) or not result["results"]:
            raise ValueError(f"Missing nonempty results grid in {ds}: {path}")
        data[ds] = result
        sources[ds] = {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(),
                       "bytes": len(payload)}
    return data, {"mode": mode, "datasets": sources}


def main(out_dir=None, results_paths=None):
    """Run the v4 DR computation; all files go to *out_dir* (default: a new outputs/runs/ folder)."""
    print("=" * 80)
    print("V4 DIAGONAL RATIO COMPUTATION -- 10 BASELINES")
    print("=" * 80)
    out_dir = default_out_dir("compute_v4_dr", out_dir)

    # Load v4 data
    print("\nLoading v4 Step 3 results...")
    all_data, input_sources = load_dr_inputs(results_paths)
    print(f"Loaded: {list(all_data.keys())}")

    # Extract curves with 10 v4 baselines
    print(f"\nExtracting curves ({len(V4_BASELINES)} baselines)...")
    curves = extract_curves(all_data, baselines=V4_BASELINES, metric="roc_auc")
    per_seed_curves = extract_per_seed_curves(all_data, baselines=V4_BASELINES)
    per_atk_curves = extract_per_attack_curves(all_data, baselines=V4_BASELINES)

    # Near-random map
    nr_map = compute_near_random_map(curves)
    print_near_random_summary(nr_map, NEAR_RANDOM_THRESHOLD)

    # 1. Aggregate DR
    dr_table = compute_diagonal_ratio_v4(curves, nr_map)

    # 2. Per-seed DR with CI
    dr_ci_table = compute_diagonal_ratio_with_ci_v4(per_seed_curves, nr_map)

    # 3. Per-attack DR
    pa_dr_table = compute_per_attack_dr_v4(per_atk_curves, nr_map)

    # 4. Threshold sensitivity
    sensitivity = threshold_sensitivity_analysis(curves, per_seed_curves)

    # 5. Bootstrap CI (supplementary robustness check)
    boot_results = bootstrap_ci_analysis(per_seed_curves, nr_map, n_boot=1000)

    # 6. v3 vs v4 comparison
    if results_paths is None:
        compare_v3_v4_dr(dr_table)
    else:
        print("\n  Archived v3 comparison skipped for explicit result inputs.")

    # 7. Level-0 baseline performance table
    compute_auc0_table(per_atk_curves, out_dir=out_dir)

    # Save
    save_results(dr_table, dr_ci_table, pa_dr_table, sensitivity, nr_map,
                 boot_results=boot_results, out_dir=out_dir, input_sources=input_sources)

    artifacts = ("diagonal_ratio_summary_v4.json", "dr_threshold_sensitivity_v4.json",
                 "dr_bootstrap_ci_v4.json", "auc0_baseline_table.csv", "auc0_baseline_table.json")
    analysis_code = ("src/step3/compute_v4_dr.py", "src/step3/data_utils.py",
                     "src/step3/constants.py", "src/core/paths.py")
    receipt = {"input_sources": input_sources,
               "code": {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
                        for name in analysis_code},
               "outputs": {name: hashlib.sha256((Path(out_dir) / name).read_bytes()).hexdigest()
                           for name in artifacts}}
    with open(out_path(out_dir, "analysis_inputs.json"), "w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)

    print("\n" + "=" * 80)
    print("DONE -- v4 DR computation complete (10 baselines)")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="v4 Diagonal Ratio (reads the archived step3_v4 grids, writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/compute_v4_dr_<ts>/)")
    ap.add_argument("--results", action="append", default=None, metavar="DATASET=PATH",
                    help="repeatable explicit Step-3 inputs; provided datasets only, no archive fallback")
    args = ap.parse_args()
    try:
        inputs = parse_results_args(args.results) if args.results is not None else None
    except ValueError as exc:
        ap.error(str(exc))
    main(out_dir=args.out_dir, results_paths=inputs)
