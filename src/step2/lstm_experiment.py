"""
LSTM Supplementary Probe — Standalone Experiment Runner
=======================================================

Runs the LSTM autoencoder IDS on Car-Hacking dataset only,
with knobs K1, K2, K4 at levels [0.0, 0.25, 0.5, 0.75, 1.0],
3 seeds each.

Completely self-contained — no modifications to existing files.

Usage:
    python src/step2/lstm_experiment.py [--out-dir DIR]

Output:
    lstm_results.json in --out-dir (default: a new outputs/runs/lstm_experiment_<ts>/
    run folder; legacy v1 deep-probe script, audit 2026-09-24)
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
from step2.main import evaluate_scores, rebase_attack_timestamps, TRAIN_BENIGN_FRACTION
from step3.knobs import (
    apply_timing_jitter,
    apply_id_permutation,
    apply_payload_degradation,
)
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

# LSTM hyperparameters
LSTM_CONFIG = {
    "window_size": 32,
    "hidden_dim": 64,
    "n_epochs": 30,
    "lr": 1e-3,
    "batch_size": 256,
    "max_train_frames": 200_000,
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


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


def run_experiment(out_dir=None):
    """Run the full LSTM supplementary experiment; results go to out_dir (default: run folder)."""
    print("=" * 70)
    print("LSTM Supplementary Probe — Car-Hacking Dataset")
    print("=" * 70)
    t_start = time_module.time()

    # -----------------------------------------------------------------------
    # 1. Load data
    # -----------------------------------------------------------------------
    print("\n[1/4] Loading Car-Hacking data...")
    config = CarHackingConfig()

    # Load benign data
    ben_ts, ben_ids, ben_dlcs, ben_pay, ben_labels = load_benign_arrays(config)
    n_benign = len(ben_ts)
    print(f"  Benign frames: {n_benign:,}")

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

    # Load attack files
    print("  Loading attack files...")
    attack_cache = {}
    for fe in config.get_files():
        if fe.role != "attack":
            continue
        atk_name = fe.attack_type
        atk_ts, atk_ids, atk_dlcs, atk_pay, atk_labels = load_file_arrays(
            config, fe)
        # Convert labels: 1 = attack, 0 = benign
        n_attack = int(np.sum(atk_labels == 1))
        attack_cache[atk_name] = {
            "ts": atk_ts, "ids": atk_ids, "pay": atk_pay,
            "labels": atk_labels, "n_attack": n_attack,
        }
        print(f"    {atk_name}: {len(atk_ts):,} frames ({n_attack:,} attack)")

    attack_names = sorted(attack_cache.keys())
    print(f"  Attacks: {attack_names}")

    # -----------------------------------------------------------------------
    # 2. Phase 1 — Baseline AUC (undegraded)
    # -----------------------------------------------------------------------
    print("\n[2/4] Phase 1: Baseline AUC (undegraded training data)")
    baseline_results = {}
    for atk_name in attack_names:
        baseline_results[atk_name] = {"seeds": {}}

    for seed in SEEDS:
        print(f"\n  Seed {seed}:")
        lstm = LSTMIDS(seed=seed, **LSTM_CONFIG)
        lstm.fit(train_ts, train_ids, train_pay)

        for atk_name in attack_names:
            atk_data = attack_cache[atk_name]
            atk_ts_rebased = rebase_attack_timestamps(
                holdout_ts, atk_data["ts"], train_ts)
            test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
            test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
            test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
            test_labels = np.concatenate([holdout_labels, atk_data["labels"]])

            scores = lstm.score(test_ts, test_ids, test_pay)
            metrics = evaluate_scores(test_labels, scores,
                                      timestamps=test_ts,
                                      attack_name=atk_name)
            baseline_results[atk_name]["seeds"][str(seed)] = {
                "roc_auc": metrics.get("roc_auc"),
                "pr_auc": metrics.get("pr_auc"),
                "best_f1": metrics.get("best_f1"),
            }
            print(f"    {atk_name}: AUC={metrics.get('roc_auc', 'N/A'):.4f}  "
                  f"PR-AUC={metrics.get('pr_auc', 'N/A'):.4f}  "
                  f"F1={metrics.get('best_f1', 'N/A'):.4f}")

    # Compute mean/std across seeds
    for atk_name in attack_names:
        aucs = [v["roc_auc"] for v in baseline_results[atk_name]["seeds"].values()
                if v["roc_auc"] is not None]
        baseline_results[atk_name]["mean_auc"] = float(np.mean(aucs)) if aucs else None
        baseline_results[atk_name]["std_auc"] = float(np.std(aucs)) if aucs else None

    print("\n  Baseline Summary:")
    for atk_name in attack_names:
        m = baseline_results[atk_name]
        print(f"    {atk_name}: AUC = {m['mean_auc']:.4f} +/- {m['std_auc']:.4f}")

    # -----------------------------------------------------------------------
    # 3. Phase 2 — Ablation (degraded training data)
    # -----------------------------------------------------------------------
    print("\n[3/4] Phase 2: Ablation (knobs K1, K2, K4)")
    ablation_results = {}  # {knob_id_str: {level_str: {atk: {mean_auc, std_auc, seeds}}}}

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

                # Apply knob
                rng = np.random.default_rng((seed, knob_id,
                                             int(round(level * 10000))))
                deg_ts, deg_ids, deg_dlcs, deg_pay = apply_knob(
                    knob_id, train_ts, train_ids, train_dlcs, train_pay,
                    level, rng)

                # Train LSTM on degraded data
                lstm = LSTMIDS(seed=seed, **LSTM_CONFIG)
                lstm.fit(deg_ts, deg_ids, deg_pay)

                # Evaluate on all attacks
                for atk_name in attack_names:
                    atk_data = attack_cache[atk_name]
                    atk_ts_rebased = rebase_attack_timestamps(
                        holdout_ts, atk_data["ts"], train_ts)
                    test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
                    test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
                    test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
                    test_labels = np.concatenate([holdout_labels,
                                                  atk_data["labels"]])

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
                        if v["roc_auc"] is not None]
                level_data[atk_name]["mean_auc"] = (
                    float(np.mean(aucs)) if aucs else None)
                level_data[atk_name]["std_auc"] = (
                    float(np.std(aucs)) if aucs else None)

            ablation_results[str(knob_id)][level_key] = level_data

    # -----------------------------------------------------------------------
    # 4. Save results
    # -----------------------------------------------------------------------
    print("\n[4/4] Saving results...")
    out_dir = default_out_dir("lstm_experiment", out_dir)

    results = {
        "config": {
            "hidden_dim": LSTM_CONFIG["hidden_dim"],
            "window_size": LSTM_CONFIG["window_size"],
            "n_epochs": LSTM_CONFIG["n_epochs"],
            "lr": LSTM_CONFIG["lr"],
            "batch_size": LSTM_CONFIG["batch_size"],
            "max_train_frames": LSTM_CONFIG["max_train_frames"],
            "seeds": SEEDS,
            "dataset": "car_hacking",
            "knobs": KNOBS,
            "levels": LEVELS,
        },
        "baseline": baseline_results,
        "ablation": ablation_results,
    }

    results_path = out_path(out_dir, "lstm_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {results_path}")

    # Print summary table
    elapsed = time_module.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"LSTM Experiment Complete  ({elapsed/60:.1f} min)")
    print(f"{'=' * 70}")

    print("\nAblation Summary (mean AUC across seeds):")
    print(f"{'Knob':>6} {'Level':>6}", end="")
    for atk in attack_names:
        print(f"  {atk:>8}", end="")
    print()
    print("-" * (14 + 10 * len(attack_names)))

    for knob_id in KNOBS:
        for level in LEVELS:
            level_key = f"{level:.2f}"
            print(f"  K{knob_id}   {level:.2f}", end="")
            for atk in attack_names:
                val = ablation_results[str(knob_id)][level_key][atk]["mean_auc"]
                if val is not None:
                    print(f"  {val:8.4f}", end="")
                else:
                    print(f"  {'N/A':>8}", end="")
            print()
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM supplementary probe (Car-Hacking)")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/lstm_experiment_<ts>/)")
    run_experiment(parser.parse_args().out_dir)
