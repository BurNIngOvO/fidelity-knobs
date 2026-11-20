"""
LSTM Ablation Study — Deep Learning Generalizability Check
==========================================================

Runs the LSTM autoencoder through the K1 (timing) and K4 (payload) knob
degradation framework on Car-Hacking (the only dataset where LSTM achieves
meaningful AUC_0). MIRGU and ROAD exhibit floor effects (AUC ~0.52, ~0.54)
and are excluded from ablation; their pilot results are reported as-is.

This is a SEPARATE runner from main.py because:
  - LSTM training is ~100x slower than sklearn baselines (~3min vs ~2s)
  - Only 2 knobs × 5 levels × 5 seeds = 50 experiments needed
  - Checkpoint is independent to avoid polluting 10-baseline results

Outputs (audit 2026-09-24, Phase 1.3): lstm_ablation_checkpoint.jsonl and
lstm_ablation_results.json are written to the run folder (--out-dir, default
outputs/runs/run_lstm_ablation_<ts>/car_hacking/); the archived step3_v4 copies are
never touched. --resume-from DIR reuses DIR/lstm_ablation_checkpoint.jsonl.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/run_lstm_ablation.py
"""

import json
import sys
import time as time_module
import warnings
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.lstm_ids import LSTMIDS
from step2.main import (
    evaluate_scores, WINDOW_SIZE, TRAIN_BENIGN_FRACTION,
    rebase_attack_timestamps, detect_recording_gaps, build_gap_exclusion_mask,
)
from step2.utils import load_benign_arrays, load_file_arrays
from step3.knobs import apply_timing_jitter, apply_payload_degradation
from step3.rng import make_rng, load_profile  # RNG key rules + provenance profiles (audit 2026-09-24)
RNG_PROFILE = "current"   # the archived (superseded) LSTM grid used (seed, knob, round(level*10000))
from step3.utils import (
    get_representative_attacks, get_attack_category,
    attack_subset_hash, clean_json,
)
from step3.constants import DEFAULT_LEVELS, KNOB_NAMES
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
KNOBS = [1, 4]                                   # K1 (timing) and K4 (payload)
LEVELS = DEFAULT_LEVELS                           # [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [42, 123, 456, 789, 1024]                # Match main 5-seed protocol
DATASET = "car_hacking"                           # Only dataset where LSTM works
LSTM_SAMPLING = "frames"   # the archived (superseded) grid used the legacy frame subsampling;
                           # LSTMIDS now defaults to "windows", so the choice is explicit (audit C-07)

# LSTM hyperparameters (match lstm_pilot.py)
LSTM_CONFIG = dict(
    window_size=32,
    hidden_dim=64,
    n_epochs=30,
    lr=1e-3,
    batch_size=256,
    max_train_frames=200_000,
)


def set_all_seeds(seed):
    """Set random seeds for numpy, torch CPU, and torch CUDA."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def degrade_training_data(knob_id, train_ts, train_ids, train_dlcs, train_pay,
                          level, rng):
    """Apply a single knob. Mirrors main.py's degrade_training_data."""
    if level == 0.0:
        return train_ts.copy(), train_ids.copy(), train_dlcs.copy(), train_pay.copy()
    if knob_id == 1:
        deg_ts = apply_timing_jitter(train_ts, train_ids, level, rng)
        return deg_ts, train_ids.copy(), train_dlcs.copy(), train_pay.copy()
    elif knob_id == 4:
        deg_pay = apply_payload_degradation(train_pay, level, rng)
        return train_ts.copy(), train_ids.copy(), train_dlcs.copy(), deg_pay
    else:
        raise ValueError(f"LSTM ablation only supports knobs 1 and 4, got {knob_id}")


def main(out_dir=None, resume_from=None):
    # Import config dynamically
    from configs.car_hacking import CarHackingConfig
    config = CarHackingConfig()

    out_dir = default_out_dir("run_lstm_ablation", out_dir, dataset=DATASET)
    checkpoint_path = out_path(out_dir, "lstm_ablation_checkpoint.jsonl")
    results_path = out_path(out_dir, "lstm_ablation_results.json")
    resume_ck = Path(resume_from) / checkpoint_path.name if resume_from else None

    print("=" * 70)
    print(f"LSTM Ablation Study — {config.display_name}")
    print(f"  Knobs: {KNOBS}")
    print(f"  Levels: {LEVELS}")
    print(f"  Seeds: {SEEDS}")
    print(f"  Output: {out_dir}")
    print("=" * 70)

    # --- Load checkpoint ---
    done_keys = set()
    done_records = []
    if resume_ck is not None and resume_ck.exists():          # resume only when asked
        with open(resume_ck) as f:
            for line in f:
                rec = json.loads(line.strip())
                key = (rec["knob"], rec["level"], rec["seed"])
                done_keys.add(key)
                done_records.append(rec)
        print(f"  Checkpoint: {len(done_keys)} combos already completed")

    # --- Load benign data ---
    print("\n  Loading benign data...")
    benign_data = load_benign_arrays(config, max_frames=1_000_000)
    b_ts, b_ids, b_dlcs, b_pay, b_labels = benign_data
    print(f"    {len(b_ts):,} benign frames")

    # 80/20 split
    n_train = int(len(b_ts) * TRAIN_BENIGN_FRACTION)
    train_ts, train_ids = b_ts[:n_train], b_ids[:n_train]
    train_dlcs, train_pay = b_dlcs[:n_train], b_pay[:n_train]
    holdout_ts, holdout_ids = b_ts[n_train:], b_ids[n_train:]
    holdout_pay = b_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)

    # --- Load attacks ---
    attack_files = config.get_attack_files()
    rep_attacks = get_representative_attacks(config, attack_files)
    print(f"\n  Representative attacks ({len(rep_attacks)}):")

    attack_cache = {}
    for fe in rep_attacks:
        atk_ts, atk_ids, atk_dlcs, atk_pay, atk_labels = load_file_arrays(config, fe)
        known = atk_labels >= 0
        n_attack = int((atk_labels == 1).sum())
        if n_attack == 0:
            continue
        attack_cache[fe.attack_type] = {
            "ts": atk_ts[known], "ids": atk_ids[known],
            "pay": atk_pay[known], "labels": atk_labels[known],
            "n_attack": n_attack,
        }
        print(f"    - {fe.attack_type}: {n_attack:,} attack frames")

    # --- Build grid ---
    grid = []
    for knob_id in KNOBS:
        for level in LEVELS:
            for seed in SEEDS:
                key = (knob_id, level, seed)
                if key not in done_keys:
                    grid.append(key)

    total = len(grid) + len(done_keys)
    print(f"\n  Grid: {total} total, {len(grid)} remaining")

    # --- Level 0 cache (shared across knobs) ---
    level0_cache = {}

    t_start = time_module.time()
    for idx, (knob_id, level, seed) in enumerate(grid):
        # Reuse level=0 results
        if level == 0.0 and seed in level0_cache:
            attack_results = level0_cache[seed]
            print(f"\n  [{idx+1}/{len(grid)}] K{knob_id} level=0.0 seed={seed}"
                  f" — reused from cache")
        else:
            t0 = time_module.time()
            print(f"\n  [{idx+1}/{len(grid)}] K{knob_id} level={level} seed={seed}")

            # Degrade
            rng = make_rng(seed, knob_id, level, load_profile(RNG_PROFILE).rule_for("car_hacking", knob_id, seed))
            deg_ts, deg_ids, deg_dlcs, deg_pay = degrade_training_data(
                knob_id, train_ts, train_ids, train_dlcs, train_pay, level, rng)

            # Set all seeds for LSTM reproducibility
            set_all_seeds(seed)

            # Train LSTM
            lstm = LSTMIDS(seed=seed, sampling=LSTM_SAMPLING, **LSTM_CONFIG)
            lstm.fit(deg_ts, deg_ids, deg_pay)

            # Evaluate on each attack
            attack_results = {}
            for atk_name, atk_data in attack_cache.items():
                atk_ts_rebased = rebase_attack_timestamps(
                    holdout_ts, atk_data["ts"], train_ts)
                test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
                test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
                test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
                test_labels = np.concatenate([holdout_labels, atk_data["labels"]])

                try:
                    scores = lstm.score(test_ts, test_ids, test_pay)
                    metrics = evaluate_scores(test_labels, scores,
                                              timestamps=test_ts,
                                              attack_name=atk_name)
                    attack_results[atk_name] = {
                        "roc_auc": metrics.get("roc_auc"),
                        "pr_auc": metrics.get("pr_auc"),
                    }
                except Exception as exc:
                    warnings.warn(f"LSTM scoring failed on {atk_name}: {exc}")
                    attack_results[atk_name] = {"roc_auc": None, "pr_auc": None}

                auc = attack_results[atk_name]["roc_auc"]
                print(f"    {atk_name}: AUC = {auc:.4f}" if auc else
                      f"    {atk_name}: FAILED")

            elapsed = time_module.time() - t0
            print(f"    Elapsed: {elapsed:.1f}s")

            if level == 0.0:
                level0_cache[seed] = attack_results

        # Checkpoint
        record = {
            "knob": knob_id,
            "level": level,
            "seed": seed,
            "baseline": "lstm",
            "attack_results": attack_results,
            "dataset": DATASET,
        }
        done_records.append(record)
        with open(checkpoint_path, "a") as f:
            f.write(json.dumps(clean_json(record)) + "\n")

    elapsed_total = time_module.time() - t_start
    print(f"\n{'='*70}")
    print(f"  LSTM Ablation complete. {len(grid)} new + {len(done_keys)} cached"
          f" = {total} total combos")
    print(f"  Total time: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")

    # --- Build summary ---
    summary = {
        "metadata": {
            "rng_profile": RNG_PROFILE,
            "sampling": LSTM_SAMPLING,
            "dataset": DATASET,
            "knobs": KNOBS,
            "levels": LEVELS,
            "seeds": SEEDS,
            "lstm_config": LSTM_CONFIG,
            "n_experiments": total,
            "elapsed_s": elapsed_total,
        },
        "records": done_records,
    }

    # Compute ΔAUC (level=1.0 minus level=0.0) per knob × attack
    delta_auc = {}
    for knob_id in KNOBS:
        delta_auc[knob_id] = {}
        for atk_name in attack_cache:
            auc_0 = []
            auc_1 = []
            for rec in done_records:
                if rec["knob"] != knob_id:
                    continue
                atk_res = rec["attack_results"].get(atk_name, {})
                auc = atk_res.get("roc_auc")
                if auc is None:
                    continue
                if rec["level"] == 0.0:
                    auc_0.append(auc)
                elif rec["level"] == 1.0:
                    auc_1.append(auc)
            if auc_0 and auc_1:
                delta = np.mean(auc_1) - np.mean(auc_0)
                delta_auc[knob_id][atk_name] = {
                    "auc_0_mean": float(np.mean(auc_0)),
                    "auc_1_mean": float(np.mean(auc_1)),
                    "delta_auc": float(delta),
                    "n_seeds": len(auc_0),
                }

    summary["delta_auc"] = delta_auc

    # Overall ΔAUC per knob
    for knob_id in KNOBS:
        deltas = [v["delta_auc"] for v in delta_auc.get(knob_id, {}).values()]
        if deltas:
            summary[f"K{knob_id}_overall_delta"] = float(np.mean(deltas))
            print(f"\n  K{knob_id} LSTM overall ΔAUC: {np.mean(deltas):.4f}")

    with open(results_path, "w") as f:
        json.dump(clean_json(summary), f, indent=2)
    print(f"\n  Results saved to {results_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="LSTM ablation study (K1/K4, Car-Hacking)")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/run_lstm_ablation_<ts>/car_hacking/)")
    ap.add_argument("--resume-from", default=None,
                    help="folder whose lstm_ablation_checkpoint.jsonl is reused (default: fresh run)")
    ap.add_argument("--rng-profile", default=RNG_PROFILE, help="operator RNG rule profile: legacy (int(level*100), archived first-five-seed rows), current (round(level*10000)), reconstruction (per-cell archived rule with evidence) or a profile JSON path")
    a = ap.parse_args()
    RNG_PROFILE = a.rng_profile
    main(out_dir=a.out_dir, resume_from=a.resume_from)
