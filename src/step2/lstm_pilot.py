"""
LSTM Supplementary Probe — Multi-Dataset Pilot & Ablation
==========================================================

Phase 1: Baseline pilot on MIRGU/ROAD (no knobs).
  → Checks whether LSTM produces meaningful signal (AUC > 0.60).
  → If floor_effect, ablation is pointless.

Phase 2: Targeted ablation with K1, K2, K4 (only if Phase 1 → proceed).
  → Consistency analysis vs HybridIDS.

Usage:
    python src/step2/lstm_pilot.py --dataset mirgu          # Phase 1
    python src/step2/lstm_pilot.py --dataset road           # Phase 1
    python src/step2/lstm_pilot.py --dataset mirgu --phase 2  # Phase 2

Output (written to --out-dir; default: a new outputs/runs/lstm_pilot_phase<N>_<ts>/{dataset}/ run folder):
    lstm_baseline_pilot.json    (Phase 1)
    lstm_results.json           (Phase 2)
    lstm_consistency.json       (Phase 2)
    lstm_recon_error_ratio.json (Phase 3)
Phase 2 reads the Phase 1 pilot from --pilot-dir (default: the legacy
outputs/{dataset}/lstm_supplement folder). Legacy v1 deep-probe script (audit 2026-09-24).
"""

import argparse
import json
import sys
import io
import time as time_module
from pathlib import Path

import numpy as np

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.lstm_ids import LSTMIDS
from step2.utils import load_benign_arrays, load_file_arrays
from step2.main import (evaluate_scores, rebase_attack_timestamps,
                        TRAIN_BENIGN_FRACTION,
                        detect_recording_gaps, build_gap_exclusion_mask)
from step3.utils import get_representative_attacks
from step3.knobs import (
    apply_timing_jitter,
    apply_id_permutation,
    apply_payload_degradation,
)
from configs.mirgu import MirguConfig
from configs.road import RoadConfig
from configs.car_hacking import CarHackingConfig
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3

# ============================================================================
# Configuration
# ============================================================================
SEEDS = [42, 43, 44]
KNOBS = [1, 2, 4]
LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
KNOB_NAMES = {1: "timing_jitter", 2: "id_scheduling_permutation",
              4: "payload_degradation"}

LSTM_CONFIG = {
    "window_size": 32,
    "hidden_dim": 64,
    "n_epochs": 30,
    "lr": 1e-3,
    "batch_size": 256,
    "max_train_frames": 200_000,
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DECISION_THRESHOLD = 0.60

CONFIG_MAP = {
    "mirgu": MirguConfig,
    "road": RoadConfig,
    "car_hacking": CarHackingConfig,
}


def get_output_dir(dataset_name):
    """Legacy lstm_supplement folder: read-only reference (Phase 1 pilot for Phase 2)."""
    return PROJECT_ROOT / "outputs" / dataset_name / "lstm_supplement"


def apply_knob(knob_id, train_ts, train_ids, train_dlcs, train_pay, level, rng):
    """Apply a single knob to training data. Returns (ts, ids, dlcs, pay)."""
    if knob_id == 1:
        deg_ts = apply_timing_jitter(train_ts, train_ids, level, rng)
        return deg_ts, train_ids.copy(), train_dlcs.copy(), train_pay.copy()
    elif knob_id == 2:
        return apply_id_permutation(train_ts, train_ids, train_dlcs,
                                    train_pay, level, rng)
    elif knob_id == 4:
        deg_pay = apply_payload_degradation(train_pay, level, rng)
        return train_ts.copy(), train_ids.copy(), train_dlcs.copy(), deg_pay
    else:
        raise ValueError(f"Unsupported knob_id: {knob_id}")


def apply_gap_clipping(timestamps, can_ids=None, dlcs=None, payloads=None):
    """Detect and clip recording gaps. Returns clipped arrays and gap info.

    If no gaps detected, returns originals unchanged.
    """
    gaps = detect_recording_gaps(timestamps)
    if not gaps:
        return timestamps, can_ids, dlcs, payloads, None

    print(f"  Recording gaps detected: {len(gaps)}")
    for g_start, g_end, g_dur in gaps:
        print(f"    Gap at frame {g_start:,}-{g_end:,}: {g_dur:.2f}s")

    mask, gap_info = build_gap_exclusion_mask(len(timestamps), gaps, margin=500)
    n_excluded = gap_info["total_excluded"]
    print(f"    Excluding {n_excluded:,} frames from timing training "
          f"({100 * n_excluded / len(timestamps):.1f}%)")

    clipped_ts = timestamps[mask]
    clipped_ids = can_ids[mask] if can_ids is not None else None
    clipped_dlcs = dlcs[mask] if dlcs is not None else None
    clipped_pay = payloads[mask] if payloads is not None else None

    return clipped_ts, clipped_ids, clipped_dlcs, clipped_pay, gap_info


def filter_known_labels(timestamps, can_ids, payloads, labels):
    """Filter out unknown labels (-1). Essential for ROAD."""
    known = labels >= 0
    n_unknown = int(np.sum(~known))
    if n_unknown > 0:
        print(f"    Filtered {n_unknown:,} unknown-label frames")
    return (timestamps[known], can_ids[known], payloads[known], labels[known])


# ============================================================================
# Phase 1: Baseline Pilot
# ============================================================================
def run_phase1(dataset_name, out_dir=None):
    """Run LSTM baseline pilot (no knobs) on a dataset; outputs go to out_dir (default: run folder)."""
    print("=" * 70)
    print(f"LSTM Baseline Pilot — {dataset_name.upper()}")
    print("=" * 70)
    t_start = time_module.time()

    config = CONFIG_MAP[dataset_name]()

    # -----------------------------------------------------------------------
    # 1. Load benign data
    # -----------------------------------------------------------------------
    print("\n[1/3] Loading benign data...")
    ben_ts, ben_ids, ben_dlcs, ben_pay, ben_labels = load_benign_arrays(
        config, max_frames=300_000)
    n_benign = len(ben_ts)
    print(f"  Benign frames loaded: {n_benign:,}")

    # 80/20 temporal split
    n_train = int(n_benign * TRAIN_BENIGN_FRACTION)
    train_ts = ben_ts[:n_train]
    train_ids = ben_ids[:n_train]
    train_dlcs = ben_dlcs[:n_train]
    train_pay = ben_pay[:n_train]

    holdout_ts = ben_ts[n_train:]
    holdout_ids = ben_ids[n_train:]
    holdout_pay = ben_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)
    print(f"  Train: {n_train:,} | Holdout: {n_benign - n_train:,}")

    # Gap-clip training data (critical for MIRGU timing features)
    gc_ts, gc_ids, _, gc_pay, gap_info = apply_gap_clipping(
        train_ts, train_ids, train_dlcs, train_pay)
    if gap_info:
        print(f"  Gap-clipped training: {len(gc_ts):,} frames")
    else:
        print("  No recording gaps detected.")

    # -----------------------------------------------------------------------
    # 2. Load attack files
    # -----------------------------------------------------------------------
    print("\n[2/3] Loading attack files...")
    all_attack_files = [fe for fe in config.get_files() if fe.role == "attack"]
    attack_files = get_representative_attacks(config, all_attack_files)
    attack_cache = {}

    for fe in attack_files:
        atk_name = fe.attack_type
        atk_ts, atk_ids, atk_dlcs, atk_pay, atk_labels = load_file_arrays(
            config, fe)

        n_attack = int(np.sum(atk_labels == 1))
        if n_attack == 0:
            print(f"  SKIPPED {atk_name}: No attack labels (all-U)")
            continue

        attack_cache[atk_name] = {
            "ts": atk_ts, "ids": atk_ids, "pay": atk_pay,
            "labels": atk_labels, "n_attack": n_attack,
        }
        print(f"  {atk_name}: {len(atk_ts):,} frames ({n_attack:,} attack)")

    attack_names = sorted(attack_cache.keys())
    if not attack_names:
        print("ERROR: No usable attack files found!")
        return
    print(f"  Usable attacks: {attack_names}")

    # -----------------------------------------------------------------------
    # 3. Baseline evaluation
    # -----------------------------------------------------------------------
    print(f"\n[3/3] Baseline AUC ({len(SEEDS)} seeds x {len(attack_names)} attacks)")
    seed_results = {}

    for seed in SEEDS:
        print(f"\n  Seed {seed}:")
        seed_results[str(seed)] = {}

        lstm = LSTMIDS(seed=seed, **LSTM_CONFIG)
        lstm.fit(gc_ts, gc_ids, gc_pay)

        for atk_name in attack_names:
            atk_data = attack_cache[atk_name]
            atk_ts_rebased = rebase_attack_timestamps(
                holdout_ts, atk_data["ts"], train_ts)

            test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
            test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
            test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
            test_labels = np.concatenate([holdout_labels, atk_data["labels"]])

            # Filter unknown labels (essential for ROAD)
            test_ts, test_ids, test_pay, test_labels = filter_known_labels(
                test_ts, test_ids, test_pay, test_labels)

            if len(np.unique(test_labels)) < 2:
                print(f"    {atk_name}: SKIPPED (single class after filtering)")
                seed_results[str(seed)][atk_name] = {
                    "roc_auc": None, "pr_auc": None, "best_f1": None}
                continue

            scores = lstm.score(test_ts, test_ids, test_pay)
            metrics = evaluate_scores(test_labels, scores,
                                      timestamps=test_ts,
                                      attack_name=atk_name)
            seed_results[str(seed)][atk_name] = {
                "roc_auc": metrics.get("roc_auc"),
                "pr_auc": metrics.get("pr_auc"),
                "best_f1": metrics.get("best_f1"),
            }
            print(f"    {atk_name}: AUC={metrics.get('roc_auc', 'N/A'):.4f}  "
                  f"PR-AUC={metrics.get('pr_auc', 'N/A'):.4f}  "
                  f"F1={metrics.get('best_f1', 'N/A'):.4f}")

    # -----------------------------------------------------------------------
    # Compute summary statistics
    # -----------------------------------------------------------------------
    mean_auc_per_attack = {}
    for atk_name in attack_names:
        aucs = [seed_results[s][atk_name]["roc_auc"]
                for s in seed_results
                if seed_results[s].get(atk_name, {}).get("roc_auc") is not None]
        mean_auc_per_attack[atk_name] = float(np.mean(aucs)) if aucs else None

    valid_means = [v for v in mean_auc_per_attack.values() if v is not None]
    overall_mean_auc = float(np.mean(valid_means)) if valid_means else 0.0
    verdict = "proceed" if overall_mean_auc > DECISION_THRESHOLD else "floor_effect"

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    out_dir = default_out_dir("lstm_pilot_phase1", out_dir, dataset=dataset_name)

    pilot_output = {
        "dataset": dataset_name,
        "config": {
            **LSTM_CONFIG,
            "seeds": SEEDS,
            "decision_threshold": DECISION_THRESHOLD,
        },
        "seed_results": seed_results,
        "mean_auc_per_attack": mean_auc_per_attack,
        "overall_mean_auc": round(overall_mean_auc, 4),
        "verdict": verdict,
    }
    if gap_info:
        pilot_output["gap_clipping"] = gap_info

    pilot_path = out_path(out_dir, "lstm_baseline_pilot.json")
    with open(pilot_path, "w") as f:
        json.dump(pilot_output, f, indent=2)
    print(f"\n  Saved to {pilot_path}")

    # -----------------------------------------------------------------------
    # Print summary table
    # -----------------------------------------------------------------------
    elapsed = time_module.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"Phase 1 Complete — {dataset_name.upper()}  ({elapsed / 60:.1f} min)")
    print(f"{'=' * 70}")

    best_auc = max(valid_means) if valid_means else 0
    worst_auc = min(valid_means) if valid_means else 0

    print(f"\nDataset  | Overall Mean AUC | Verdict      | Best Attack AUC | Worst Attack AUC")
    print(f"-" * 80)
    print(f"{dataset_name:<8} | {overall_mean_auc:.4f}           | "
          f"{verdict:<12} | {best_auc:.4f}          | {worst_auc:.4f}")

    print(f"\nPer-attack breakdown:")
    for atk_name in attack_names:
        m = mean_auc_per_attack.get(atk_name)
        if m is not None:
            print(f"  {atk_name:<35} {m:.4f}")
        else:
            print(f"  {atk_name:<35} N/A")

    if verdict == "proceed":
        print(f"\nDECISION: PROCEED — LSTM has sufficient signal for ablation.")
    else:
        print(f"\nDECISION: FLOOR_EFFECT — LSTM baseline too weak for meaningful ablation.")

    print(f"\nPhase 1 complete. Do NOT proceed to Phase 2 automatically.")
    return pilot_output


# ============================================================================
# Phase 2: Targeted Ablation
# ============================================================================
def run_phase2(dataset_name, out_dir=None, pilot_dir=None):
    """Run LSTM ablation with K1, K2, K4 on a dataset.

    The Phase 1 pilot is read from pilot_dir (default: legacy lstm_supplement folder);
    results go to out_dir (default: a new run folder).
    """
    # Gate on Phase 1 result
    pilot_path = Path(pilot_dir if pilot_dir is not None else get_output_dir(dataset_name)) / "lstm_baseline_pilot.json"
    if not pilot_path.exists():
        print(f"ERROR: Phase 1 pilot not found at {pilot_path}. Run Phase 1 first.")
        return

    with open(pilot_path) as f:
        pilot = json.load(f)

    if pilot["verdict"] != "proceed":
        print(f"Phase 1 verdict = '{pilot['verdict']}' "
              f"(overall AUC = {pilot['overall_mean_auc']:.4f}). "
              f"Ablation not warranted.")
        return

    print("=" * 70)
    print(f"LSTM Ablation — {dataset_name.upper()}")
    print(f"Phase 1 AUC = {pilot['overall_mean_auc']:.4f} → proceed")
    print("=" * 70)
    t_start = time_module.time()

    config = CONFIG_MAP[dataset_name]()

    # -----------------------------------------------------------------------
    # 1. Load data (same as Phase 1)
    # -----------------------------------------------------------------------
    print("\n[1/4] Loading data...")
    ben_ts, ben_ids, ben_dlcs, ben_pay, _ = load_benign_arrays(
        config, max_frames=300_000)
    n_benign = len(ben_ts)

    n_train = int(n_benign * TRAIN_BENIGN_FRACTION)
    train_ts = ben_ts[:n_train]
    train_ids = ben_ids[:n_train]
    train_dlcs = ben_dlcs[:n_train]
    train_pay = ben_pay[:n_train]

    holdout_ts = ben_ts[n_train:]
    holdout_ids = ben_ids[n_train:]
    holdout_pay = ben_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)
    print(f"  Train: {n_train:,} | Holdout: {n_benign - n_train:,}")

    # Precompute gap mask on original training data
    orig_gaps = detect_recording_gaps(train_ts)
    if orig_gaps:
        orig_gap_mask, _ = build_gap_exclusion_mask(len(train_ts), orig_gaps, margin=500)
        print(f"  Original gap mask: {int(np.sum(~orig_gap_mask)):,} frames excluded")
    else:
        orig_gap_mask = None
        print("  No recording gaps detected.")

    # Load attacks
    print("  Loading attack files...")
    all_attack_files = [fe for fe in config.get_files() if fe.role == "attack"]
    attack_files = get_representative_attacks(config, all_attack_files)
    attack_cache = {}
    for fe in attack_files:
        atk_name = fe.attack_type
        atk_ts, atk_ids, _, atk_pay, atk_labels = load_file_arrays(config, fe)
        n_attack = int(np.sum(atk_labels == 1))
        if n_attack == 0:
            print(f"  SKIPPED {atk_name}: No attack labels")
            continue
        attack_cache[atk_name] = {
            "ts": atk_ts, "ids": atk_ids, "pay": atk_pay,
            "labels": atk_labels, "n_attack": n_attack,
        }
        print(f"    {atk_name}: {len(atk_ts):,} frames ({n_attack:,} attack)")

    attack_names = sorted(attack_cache.keys())

    # -----------------------------------------------------------------------
    # 2. Baseline (level=0) — reuse Phase 1 results
    # -----------------------------------------------------------------------
    print("\n[2/4] Using Phase 1 baseline results for level=0.00")
    baseline_results = {}
    for atk_name in attack_names:
        seeds_data = {}
        for seed_str, seed_attacks in pilot["seed_results"].items():
            if atk_name in seed_attacks:
                seeds_data[seed_str] = seed_attacks[atk_name]
        aucs = [v["roc_auc"] for v in seeds_data.values()
                if v.get("roc_auc") is not None]
        baseline_results[atk_name] = {
            "seeds": seeds_data,
            "mean_auc": float(np.mean(aucs)) if aucs else None,
            "std_auc": float(np.std(aucs)) if aucs else None,
        }

    # -----------------------------------------------------------------------
    # 3. Ablation loop
    # -----------------------------------------------------------------------
    print(f"\n[3/4] Ablation ({len(KNOBS)} knobs x {len(LEVELS)} levels x "
          f"{len(SEEDS)} seeds = {len(KNOBS) * len(LEVELS) * len(SEEDS)} cells)")

    ablation_results = {}
    total_cells = len(KNOBS) * len(LEVELS) * len(SEEDS)
    cell_idx = 0

    for knob_id in KNOBS:
        knob_name = KNOB_NAMES[knob_id]
        ablation_results[str(knob_id)] = {}

        for level in LEVELS:
            level_key = f"{level:.2f}"
            level_data = {}
            for atk_name in attack_names:
                level_data[atk_name] = {"seeds": {}}

            for seed in SEEDS:
                cell_idx += 1
                print(f"\n  [{cell_idx}/{total_cells}] K{knob_id} ({knob_name}) "
                      f"level={level} seed={seed}")

                # Apply knob to original (pre-gap-clipped) training data
                rng = np.random.default_rng((seed, knob_id,
                                             int(round(level * 10000))))
                deg_ts, deg_ids, deg_dlcs, deg_pay = apply_knob(
                    knob_id, train_ts, train_ids, train_dlcs, train_pay,
                    level, rng)

                # Gap-clip degraded data
                # K1 perturbs timestamps → re-detect gaps
                # K2/K4 don't change timestamps → reuse original mask
                if knob_id == 1:
                    gc_ts, gc_ids, _, gc_pay, _ = apply_gap_clipping(
                        deg_ts, deg_ids, deg_dlcs, deg_pay)
                elif orig_gap_mask is not None:
                    gc_ts = deg_ts[orig_gap_mask]
                    gc_ids = deg_ids[orig_gap_mask]
                    gc_pay = deg_pay[orig_gap_mask]
                else:
                    gc_ts, gc_ids, gc_pay = deg_ts, deg_ids, deg_pay

                # Train LSTM on degraded+gap-clipped data
                lstm = LSTMIDS(seed=seed, **LSTM_CONFIG)
                lstm.fit(gc_ts, gc_ids, gc_pay)

                # Evaluate on all attacks (undegraded test set)
                for atk_name in attack_names:
                    atk_data = attack_cache[atk_name]
                    atk_ts_rebased = rebase_attack_timestamps(
                        holdout_ts, atk_data["ts"], train_ts)

                    test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
                    test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
                    test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
                    test_labels = np.concatenate([holdout_labels,
                                                  atk_data["labels"]])

                    # Filter unknown labels
                    test_ts, test_ids, test_pay, test_labels = filter_known_labels(
                        test_ts, test_ids, test_pay, test_labels)

                    if len(np.unique(test_labels)) < 2:
                        level_data[atk_name]["seeds"][str(seed)] = {
                            "roc_auc": None, "pr_auc": None, "best_f1": None}
                        continue

                    scores = lstm.score(test_ts, test_ids, test_pay)
                    metrics = evaluate_scores(test_labels, scores,
                                              timestamps=test_ts,
                                              attack_name=atk_name)
                    level_data[atk_name]["seeds"][str(seed)] = {
                        "roc_auc": metrics.get("roc_auc"),
                        "pr_auc": metrics.get("pr_auc"),
                        "best_f1": metrics.get("best_f1"),
                    }
                    auc_val = metrics.get("roc_auc", 0)
                    print(f"    {atk_name}: AUC={auc_val:.4f}")

            # Compute mean/std for this level
            for atk_name in attack_names:
                aucs = [v["roc_auc"]
                        for v in level_data[atk_name]["seeds"].values()
                        if v.get("roc_auc") is not None]
                level_data[atk_name]["mean_auc"] = (
                    float(np.mean(aucs)) if aucs else None)
                level_data[atk_name]["std_auc"] = (
                    float(np.std(aucs)) if aucs else None)

            ablation_results[str(knob_id)][level_key] = level_data

    # -----------------------------------------------------------------------
    # 4. Save results
    # -----------------------------------------------------------------------
    print("\n[4/4] Saving results...")
    results = {
        "config": {
            **LSTM_CONFIG,
            "seeds": SEEDS,
            "dataset": dataset_name,
            "knobs": KNOBS,
            "levels": LEVELS,
        },
        "baseline": baseline_results,
        "ablation": ablation_results,
    }

    out_dir = default_out_dir("lstm_pilot_phase2", out_dir, dataset=dataset_name)
    results_path = out_path(out_dir, "lstm_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {results_path}")

    # Print ablation summary table
    elapsed = time_module.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"Ablation Complete — {dataset_name.upper()}  ({elapsed / 60:.1f} min)")
    print(f"{'=' * 70}")

    print(f"\n{'Knob':>6} {'Level':>6}", end="")
    for atk in attack_names:
        print(f"  {atk[:10]:>10}", end="")
    print()
    print("-" * (14 + 12 * len(attack_names)))

    for knob_id in KNOBS:
        for level in LEVELS:
            level_key = f"{level:.2f}"
            print(f"  K{knob_id}   {level:.2f}", end="")
            for atk in attack_names:
                val = ablation_results[str(knob_id)][level_key][atk].get("mean_auc")
                if val is not None:
                    print(f"  {val:10.4f}", end="")
                else:
                    print(f"  {'N/A':>10}", end="")
            print()
        print()

    # -----------------------------------------------------------------------
    # Run consistency analysis
    # -----------------------------------------------------------------------
    run_consistency_analysis(dataset_name, results, out_dir)

    return results


# ============================================================================
# Consistency Analysis
# ============================================================================
def run_consistency_analysis(dataset_name, lstm_results, out_dir=None):
    """Compare LSTM vs HybridIDS degradation curves; the JSON goes to out_dir (default: run folder)."""
    from scipy.stats import spearmanr

    print(f"\n{'=' * 70}")
    print(f"Consistency Analysis — LSTM vs HybridIDS ({dataset_name.upper()})")
    print(f"{'=' * 70}")

    # Load Step 3 v4 checkpoint
    ckpt_path = (PROJECT_ROOT / "outputs" / dataset_name /
                 "step3_v4" / "step3_checkpoint.jsonl")
    if not ckpt_path.exists():
        print(f"  WARNING: Step 3 checkpoint not found at {ckpt_path}")
        print(f"  Skipping consistency analysis.")
        return

    records = []
    with open(ckpt_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"  Loaded {len(records)} Step 3 checkpoint records")

    # All knobs compare against the same HybridIDS baseline
    HYBRID_BASELINE = "hybrid"

    attack_names = sorted(lstm_results["baseline"].keys())
    consistency = {}

    print(f"\n{'Knob':<22} {'Attack':<25} {'rho':>6} {'p':>8} "
          f"{'LSTM_d':>8} {'Hybr_d':>8} {'Dir':>5}")
    print("-" * 85)

    for knob_id_str in [str(k) for k in KNOBS]:
        knob_id = int(knob_id_str)
        knob_label = f"K{knob_id}:{KNOB_NAMES[knob_id]}"
        consistency[knob_id_str] = {}

        for atk_name in attack_names:
            # Extract LSTM curve
            lstm_curve = []
            ablation = lstm_results.get("ablation", {})
            knob_data = ablation.get(knob_id_str, {})
            for level in LEVELS:
                level_key = f"{level:.2f}"
                if level_key in knob_data:
                    atk_data = knob_data[level_key].get(atk_name, {})
                    mean_auc = atk_data.get("mean_auc")
                    if mean_auc is not None:
                        lstm_curve.append((level, mean_auc))

            # Extract HybridIDS curve from Step 3 checkpoint
            hybrid_level_aucs = {}
            for rec in records:
                if rec.get("knob_id") != knob_id:
                    continue
                lvl = rec["level"]
                attacks = rec.get("attacks", {})
                if atk_name not in attacks:
                    continue
                baselines = attacks[atk_name]
                if HYBRID_BASELINE not in baselines:
                    continue
                auc_val = baselines[HYBRID_BASELINE].get("roc_auc")
                if auc_val is not None:
                    hybrid_level_aucs.setdefault(lvl, []).append(auc_val)

            hybrid_curve = []
            for lvl in sorted(hybrid_level_aucs.keys()):
                hybrid_curve.append((lvl, float(np.mean(hybrid_level_aucs[lvl]))))

            # Compute consistency
            result = _compute_consistency(lstm_curve, hybrid_curve)
            consistency[knob_id_str][atk_name] = result

            rho = result.get("rho")
            p_val = result.get("p_value")
            lstm_d = result.get("lstm_delta")
            hyb_d = result.get("classical_delta")
            dir_match = result.get("direction_match")

            rho_str = f"{rho:.3f}" if rho is not None else "N/A"
            p_str = f"{p_val:.4f}" if p_val is not None else "N/A"
            ld_str = f"{lstm_d:+.4f}" if lstm_d is not None else "N/A"
            hd_str = f"{hyb_d:+.4f}" if hyb_d is not None else "N/A"
            dir_str = "Y" if dir_match else ("N" if dir_match is not None else "?")

            print(f"{knob_label:<22} {atk_name:<25} {rho_str:>6} {p_str:>8} "
                  f"{ld_str:>8} {hd_str:>8} {dir_str:>5}")

    # Summary
    all_rhos = []
    n_dir_match = 0
    n_total = 0
    for knob_id_str in [str(k) for k in KNOBS]:
        for atk_name in attack_names:
            r = consistency[knob_id_str].get(atk_name, {})
            if r.get("rho") is not None:
                all_rhos.append(r["rho"])
                n_total += 1
                if r.get("direction_match"):
                    n_dir_match += 1

    print(f"\n{'=' * 70}")
    if all_rhos:
        print(f"  Mean Spearman rho: {np.mean(all_rhos):.3f} "
              f"(range: {min(all_rhos):.3f} to {max(all_rhos):.3f})")
        print(f"  Direction match: {n_dir_match}/{n_total}")
    else:
        print("  No valid comparisons found.")

    # Save
    out_dir = default_out_dir("lstm_pilot_consistency", out_dir, dataset=lstm_results["config"]["dataset"])
    consistency_path = out_path(out_dir, "lstm_consistency.json")

    output = {
        "comparison_baseline": HYBRID_BASELINE,
        "note": "All knobs compared against single HybridIDS baseline (not sub-components)",
        "attack_names": attack_names,
        "consistency": consistency,
        "summary": {
            "mean_rho": round(float(np.mean(all_rhos)), 4) if all_rhos else None,
            "min_rho": round(float(min(all_rhos)), 4) if all_rhos else None,
            "max_rho": round(float(max(all_rhos)), 4) if all_rhos else None,
            "direction_match_rate": f"{n_dir_match}/{n_total}" if n_total > 0 else None,
        },
    }

    with open(consistency_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved consistency analysis to {consistency_path}")


def _compute_consistency(lstm_curve, classical_curve):
    """Compute Spearman correlation and direction match between two AUC curves."""
    from scipy.stats import spearmanr

    if len(lstm_curve) < 3 or len(classical_curve) < 3:
        return {
            "rho": None, "p_value": None, "direction_match": None,
            "lstm_delta": None, "classical_delta": None,
            "note": "insufficient data points"
        }

    lstm_dict = dict(lstm_curve)
    classical_dict = dict(classical_curve)
    common_levels = sorted(set(lstm_dict.keys()) & set(classical_dict.keys()))

    if len(common_levels) < 3:
        return {
            "rho": None, "p_value": None, "direction_match": None,
            "lstm_delta": None, "classical_delta": None,
            "note": "fewer than 3 common levels"
        }

    lstm_vals = [lstm_dict[l] for l in common_levels]
    classical_vals = [classical_dict[l] for l in common_levels]

    rho, p_val = spearmanr(lstm_vals, classical_vals)

    lstm_delta = lstm_vals[-1] - lstm_vals[0]
    classical_delta = classical_vals[-1] - classical_vals[0]
    direction_match = (lstm_delta < -0.01 and classical_delta < -0.01) or \
                      (abs(lstm_delta) <= 0.01 and abs(classical_delta) <= 0.01)

    return {
        "rho": round(float(rho), 4),
        "p_value": round(float(p_val), 4),
        "direction_match": bool(direction_match),
        "lstm_delta": round(float(lstm_delta), 4),
        "classical_delta": round(float(classical_delta), 4),
        "common_levels": common_levels,
        "lstm_auc_curve": lstm_vals,
        "classical_auc_curve": classical_vals,
    }


# ============================================================================
# Phase 3: Reconstruction Error Ratio
# ============================================================================
def run_phase3(dataset_name, out_dir=None):
    """Compute reconstruction error ratio (attack/benign) for mechanistic analysis; output to out_dir (default: run folder)."""
    print("=" * 70)
    print(f"LSTM Reconstruction Error Ratio — {dataset_name.upper()}")
    print("=" * 70)

    config = CONFIG_MAP[dataset_name]()

    # Load benign data
    print("\n  Loading benign data...")
    ben_ts, ben_ids, ben_dlcs, ben_pay, _ = load_benign_arrays(
        config, max_frames=300_000)
    n_benign = len(ben_ts)

    n_train = int(n_benign * TRAIN_BENIGN_FRACTION)
    train_ts = ben_ts[:n_train]
    train_ids = ben_ids[:n_train]
    train_pay = ben_pay[:n_train]

    holdout_ts = ben_ts[n_train:]
    holdout_ids = ben_ids[n_train:]
    holdout_pay = ben_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)

    # Gap-clip training data
    gc_ts, gc_ids, _, gc_pay, _ = apply_gap_clipping(
        train_ts, train_ids, ben_dlcs[:n_train], train_pay)

    # Load attacks
    print("  Loading attack files...")
    all_attack_files = [fe for fe in config.get_files() if fe.role == "attack"]
    attack_files = get_representative_attacks(config, all_attack_files)
    attack_cache = {}
    for fe in attack_files:
        atk_name = fe.attack_type
        atk_ts, atk_ids, _, atk_pay, atk_labels = load_file_arrays(config, fe)
        n_attack = int(np.sum(atk_labels == 1))
        if n_attack == 0:
            print(f"  SKIPPED {atk_name}: No attack labels")
            continue
        attack_cache[atk_name] = {
            "ts": atk_ts, "ids": atk_ids, "pay": atk_pay,
            "labels": atk_labels, "n_attack": n_attack,
        }

    attack_names = sorted(attack_cache.keys())
    results = {"dataset": dataset_name, "per_attack": {}}

    print(f"\n{'Seed':>6} {'Attack':<35} {'Ben_err':>10} {'Atk_err':>10} "
          f"{'Ratio':>7} {'Ben_CV':>7} {'Atk_CV':>7}")
    print("-" * 95)

    for seed in SEEDS:
        lstm = LSTMIDS(seed=seed, **LSTM_CONFIG)
        lstm.fit(gc_ts, gc_ids, gc_pay)

        for atk_name in attack_names:
            atk_data = attack_cache[atk_name]
            atk_ts_rebased = rebase_attack_timestamps(
                holdout_ts, atk_data["ts"], train_ts)

            test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
            test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
            test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
            test_labels = np.concatenate([holdout_labels, atk_data["labels"]])

            # Filter unknown labels
            test_ts, test_ids, test_pay, test_labels = filter_known_labels(
                test_ts, test_ids, test_pay, test_labels)

            # Get raw reconstruction errors
            _, raw_scores = lstm.score(test_ts, test_ids, test_pay,
                                       return_raw=True)

            benign_mask = test_labels == 0
            attack_mask = test_labels == 1

            ben_err = float(np.mean(raw_scores[benign_mask]))
            atk_err = float(np.mean(raw_scores[attack_mask]))
            ratio = atk_err / ben_err if ben_err > 1e-12 else float('inf')

            # CV for fallback interpretation
            ben_cv = float(np.std(raw_scores[benign_mask]) /
                           ben_err) if ben_err > 1e-12 else 0.0
            atk_cv = float(np.std(raw_scores[attack_mask]) /
                           atk_err) if atk_err > 1e-12 else 0.0

            key = atk_name
            results["per_attack"].setdefault(key, []).append({
                "seed": seed,
                "benign_mean_err": round(ben_err, 8),
                "attack_mean_err": round(atk_err, 8),
                "ratio": round(ratio, 4),
                "benign_cv": round(ben_cv, 4),
                "attack_cv": round(atk_cv, 4),
            })

            print(f"{seed:>6} {atk_name:<35} {ben_err:>10.6f} {atk_err:>10.6f} "
                  f"{ratio:>7.3f} {ben_cv:>7.3f} {atk_cv:>7.3f}")

    # Compute per-attack summary
    print(f"\n{'=' * 70}")
    print("Summary (mean across seeds):")
    print(f"{'Attack':<35} {'Mean Ratio':>10} {'Interpretation'}")
    print("-" * 70)

    summary = {}
    for atk_name in attack_names:
        entries = results["per_attack"][atk_name]
        ratios = [e["ratio"] for e in entries]
        ben_cvs = [e["benign_cv"] for e in entries]
        mean_ratio = float(np.mean(ratios))
        mean_ben_cv = float(np.mean(ben_cvs))

        if mean_ratio < 1.05:
            interp = "fundamental: attacks = benign in feature space"
        elif mean_ratio < 2.0:
            if mean_ben_cv > 1.0:
                interp = f"variance-dominated (CV={mean_ben_cv:.1f})"
            else:
                interp = "weak signal, moderate variance"
        else:
            interp = "clear separation"

        summary[atk_name] = {
            "mean_ratio": round(mean_ratio, 4),
            "mean_benign_cv": round(mean_ben_cv, 4),
            "interpretation": interp,
        }
        print(f"{atk_name:<35} {mean_ratio:>10.3f} {interp}")

    results["summary"] = summary

    # Save (run folder; outputs/paper_figures is frozen)
    out_dir = default_out_dir("lstm_pilot_phase3", out_dir, dataset=dataset_name)
    per_ds_path = out_path(out_dir, "lstm_recon_error_ratio.json")
    with open(per_ds_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {per_ds_path}")

    return results


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LSTM Pilot & Ablation for MIRGU/ROAD")
    parser.add_argument("--dataset", required=True,
                        choices=["mirgu", "road", "car_hacking"],
                        help="Dataset to run on")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2, 3],
                        help="Phase 1 = baseline pilot, Phase 2 = ablation, "
                             "Phase 3 = recon error ratio")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/lstm_pilot_phase<N>_<ts>/<dataset>/)")
    parser.add_argument("--pilot-dir", default=None,
                        help="Phase 2: folder holding the Phase 1 lstm_baseline_pilot.json "
                             "(default: legacy outputs/<dataset>/lstm_supplement)")
    args = parser.parse_args()

    if args.phase == 3:
        # Phase 3 supports all datasets including car_hacking
        run_phase3(args.dataset, args.out_dir)
    elif args.dataset == "car_hacking" and args.phase in (1, 2):
        print("ERROR: Phase 1/2 for Car-Hacking uses lstm_experiment.py, not this script.")
        sys.exit(1)
    elif args.phase == 1:
        run_phase1(args.dataset, args.out_dir)
    else:
        run_phase2(args.dataset, args.out_dir, args.pilot_dir)
