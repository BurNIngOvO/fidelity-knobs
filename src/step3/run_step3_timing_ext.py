"""
Extend Step 3 v4 results with TimingKSIDS and TimingGMMIDS.

The original v4 experiments ran with 8 baselines (before timing_ks/timing_gmm
were added). This script adds the 2 missing timing baselines to existing
step3_results.json WITHOUT re-running the other 8 baselines.

Approach:
  1. Load existing structured results (step3_results.json)
  2. For each (knob, level, seed) combo:
     - Recreate identical degraded training data (same RNG derivation)
     - Train only TimingKSIDS and TimingGMMIDS
     - Score on representative attacks
     - Inject results into existing structure
  3. Save updated step3_results.json + recompute summary

Outputs (audit 2026-09-24, Phase 1.3): the archived step3_v4/step3_results.json is READ only;
the backup copy (step3_results.json.bak_pre_timing_ext), the extended step3_results.json and
step3_checkpoint_timing_ext.jsonl are written to the run folder (--out-dir, default
outputs/runs/run_step3_timing_ext_<ts>/<dataset>/).

Usage:
    python src/step3/run_step3_timing_ext.py --dataset car_hacking
    python src/step3/run_step3_timing_ext.py --dataset mirgu
    python src/step3/run_step3_timing_ext.py --all
"""

import argparse
import json
import math
import sys
import time as time_module
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.main import (
    TimingKSIDS, TimingGMMIDS,
    evaluate_scores, WINDOW_SIZE,
    detect_recording_gaps, build_gap_exclusion_mask,
    TRAIN_BENIGN_FRACTION,
    rebase_attack_timestamps,
)
from step2.utils import load_benign_arrays, load_file_arrays

from step3.knobs import (
    apply_timing_jitter,
    apply_id_permutation,
    apply_burst_ablation,
    apply_payload_degradation,
    apply_cross_signal_decorrelation,
)
from step3.utils import (
    step3_output_dir, get_representative_attacks,
    clean_json, get_attack_category,
)
from step3.constants import (
    DEFAULT_LEVELS, DEFAULT_SEEDS_V4,
    KNOB_APPLICABILITY, KNOB_NAMES,
    BASELINE_NAMES_V4,
)
from step3.main import degrade_training_data, score_model
from step3.rng import make_rng, load_profile  # RNG key rules + provenance profiles (audit 2026-09-24)
RNG_PROFILE = "legacy"   # archived timing-extension rows used (seed, knob, int(level*100))
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)


# The 2 new baselines to add
NEW_BASELINES = ["timing_ks", "timing_gmm"]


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


def run_timing_extension(ds_key, out_dir=None):
    """Extend existing Step 3 v4 results with timing_ks and timing_gmm; outputs go to out_dir."""

    config = load_config(ds_key)
    grid_dir = step3_output_dir(config, v4=True)          # archived main grid (read-only input)
    results_path = grid_dir / "step3_results.json"
    out_dir = default_out_dir("run_step3_timing_ext", out_dir, dataset=ds_key)

    print(f"\n{'='*70}")
    print(f"Step 3 Timing Extension — {config.display_name}")
    print(f"Adding baselines: {NEW_BASELINES}")
    print(f"{'='*70}")

    # ------------------------------------------------------------------
    # 1. Load existing results
    # ------------------------------------------------------------------
    if not results_path.exists():
        print(f"  ERROR: {results_path} not found. Run Step 3 v4 first.")
        return

    with open(results_path) as f:
        output = json.load(f)

    structured = output["results"]
    metadata = output.get("_metadata", {})

    # Check if timing_ks/timing_gmm already present
    sample_knob = next(iter(structured.values()))
    sample_level = next(iter(sample_knob["levels"].values()))
    sample_seed = next(iter(sample_level["seeds"].values()))
    sample_attack = next(k for k in sample_seed.keys() if not k.startswith("_"))
    existing_baselines = [k for k in sample_seed[sample_attack].keys()
                          if not k.startswith("_")]

    already_present = [b for b in NEW_BASELINES if b in existing_baselines]
    if already_present:
        print(f"  WARNING: {already_present} already in results. Skipping those.")
        baselines_to_add = [b for b in NEW_BASELINES if b not in existing_baselines]
        if not baselines_to_add:
            print(f"  Nothing to add. Exiting.")
            return
    else:
        baselines_to_add = NEW_BASELINES

    print(f"  Existing baselines: {existing_baselines}")
    print(f"  Adding: {baselines_to_add}")

    # ------------------------------------------------------------------
    # 2. Load benign data (same as main pipeline)
    # ------------------------------------------------------------------
    print(f"\n  Loading benign data...")
    benign_data = load_benign_arrays(config, max_frames=1_000_000)
    b_ts, b_ids, b_dlcs, b_pay, b_labels = benign_data
    print(f"    {len(b_ts):,} benign frames")

    # Gap detection
    gaps = detect_recording_gaps(b_ts)
    if gaps:
        print(f"    Recording gaps: {len(gaps)}")

    # 80/20 temporal split
    n_benign = len(b_ts)
    n_train = int(n_benign * TRAIN_BENIGN_FRACTION)

    train_ts = b_ts[:n_train]
    train_ids = b_ids[:n_train]
    train_dlcs = b_dlcs[:n_train]
    train_pay = b_pay[:n_train]

    holdout_ts = b_ts[n_train:]
    holdout_ids = b_ids[n_train:]
    holdout_pay = b_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)

    print(f"    Train: {n_train:,} | Holdout: {len(holdout_ts):,}")

    # ------------------------------------------------------------------
    # 3. Load representative attacks
    # ------------------------------------------------------------------
    attack_files = config.get_attack_files()
    rep_attacks = get_representative_attacks(config, attack_files)
    print(f"\n  Representative attacks ({len(rep_attacks)}):")

    attack_cache = {}
    for fe in rep_attacks:
        atk_ts, atk_ids, atk_dlcs, atk_pay, atk_labels = load_file_arrays(
            config, fe)
        known = atk_labels >= 0
        n_attack = int((atk_labels == 1).sum())
        n_benign_atk = int((atk_labels == 0).sum())
        if n_attack == 0:
            continue
        attack_cache[fe.attack_type] = {
            "ts": atk_ts[known], "ids": atk_ids[known],
            "pay": atk_pay[known], "labels": atk_labels[known],
            "n_attack": n_attack, "n_benign": n_benign_atk,
        }
        print(f"    - {fe.attack_type}: {n_attack:,} attack + {n_benign_atk:,} benign")

    # ------------------------------------------------------------------
    # 4. Build experiment grid from existing results
    # ------------------------------------------------------------------
    grid = []  # (knob_id, level, seed) tuples
    for kid_str, kdata in sorted(structured.items(), key=lambda x: int(x[0])):
        kid = int(kid_str)
        for lv_key in sorted(kdata["levels"].keys(), key=float):
            for seed_key in sorted(kdata["levels"][lv_key]["seeds"].keys()):
                grid.append((kid, float(lv_key), int(seed_key)))

    print(f"\n  Grid: {len(grid)} (knob × level × seed) combos to extend")

    # ------------------------------------------------------------------
    # 5. Run the grid
    # ------------------------------------------------------------------
    t_global = time_module.time()
    level0_cache = {}  # seed -> {atk_name: {bl_name: metrics}}

    for idx, (knob_id, level, seed) in enumerate(grid):
        knob_name = KNOB_NAMES[knob_id]
        t0 = time_module.time()

        # Check for level=0 cache reuse
        if level == 0.0 and seed in level0_cache:
            new_results = level0_cache[seed]
            print(f"  [{idx+1}/{len(grid)}] K{knob_id} lv={level} sd={seed} "
                  f"— reused from cache")
        else:
            # 5a. Recreate degraded training data (same RNG)
            rng = make_rng(seed, knob_id, level, load_profile(RNG_PROFILE).rule_for(ds_key, knob_id, seed))
            deg_ts, deg_ids, deg_dlcs, deg_pay = degrade_training_data(
                knob_id, train_ts, train_ids, train_dlcs, train_pay, level, rng)

            # 5b. Train only the new timing baselines
            models = {}
            if "timing_ks" in baselines_to_add:
                tks = TimingKSIDS()
                tks.fit(deg_ts, deg_ids)
                models["timing_ks"] = tks

            if "timing_gmm" in baselines_to_add:
                tgmm = TimingGMMIDS()
                tgmm.fit(deg_ts, deg_ids)
                models["timing_gmm"] = tgmm

            # 5c. Score on each attack
            new_results = {}
            for atk_name, atk_data in attack_cache.items():
                atk_ts_rebased = rebase_attack_timestamps(
                    holdout_ts, atk_data["ts"], train_ts)
                test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
                test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
                test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
                test_labels = np.concatenate([holdout_labels, atk_data["labels"]])

                atk_bl_metrics = {}
                for bname, model in models.items():
                    scores = score_model(bname, model, test_ts, test_ids, test_pay)
                    metrics = evaluate_scores(test_labels, scores,
                                              timestamps=test_ts,
                                              attack_name=atk_name)
                    atk_bl_metrics[bname] = {
                        "roc_auc": metrics.get("roc_auc"),
                        "pr_auc": metrics.get("pr_auc"),
                        "best_f1": metrics.get("best_f1"),
                    }
                new_results[atk_name] = atk_bl_metrics

            elapsed = time_module.time() - t0
            # Print summary
            for bname in baselines_to_add:
                aucs = [new_results[a][bname]["roc_auc"]
                        for a in new_results
                        if new_results[a].get(bname, {}).get("roc_auc") is not None
                        and not (isinstance(new_results[a].get(bname, {}).get("roc_auc"), float)
                                 and math.isnan(new_results[a][bname]["roc_auc"]))]
                mean_auc = np.mean(aucs) if aucs else float("nan")
                print(f"  [{idx+1}/{len(grid)}] K{knob_id} lv={level:.2f} sd={seed} "
                      f"| {bname}: {mean_auc:.4f}"
                      f"{'  (%.1fs)' % elapsed if bname == baselines_to_add[-1] else ''}")

            if level == 0.0:
                level0_cache[seed] = new_results

        # 5d. Inject into existing structured results
        kid_str = str(knob_id)
        lv_key = str(level)
        sd_key = str(seed)

        for atk_name, bl_metrics in new_results.items():
            if atk_name in structured[kid_str]["levels"][lv_key]["seeds"][sd_key]:
                for bname, metrics in bl_metrics.items():
                    structured[kid_str]["levels"][lv_key]["seeds"][sd_key][atk_name][bname] = metrics

    elapsed_total = time_module.time() - t_global
    print(f"\n  Extension complete in {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")

    # ------------------------------------------------------------------
    # 6. Recompute summary curves and heatmap (with ALL baselines now)
    # ------------------------------------------------------------------
    print(f"\n  Recomputing degradation curves and heatmap...")

    # Use all 10 v4 baselines
    all_baselines = BASELINE_NAMES_V4

    degradation_curves = {}
    for kid_str, kdata in sorted(structured.items(), key=lambda x: int(x[0])):
        kid = int(kid_str)
        kname = KNOB_NAMES[kid]
        curves = {bname: [] for bname in all_baselines}
        sorted_levels = sorted(kdata["levels"].keys(), key=float)

        for lvl_key in sorted_levels:
            seed_data = kdata["levels"][lvl_key]["seeds"]
            for bname in all_baselines:
                seed_means = []
                for sd_key, attacks in seed_data.items():
                    aucs = []
                    for atk_name, bmetrics in attacks.items():
                        if atk_name.startswith("_"):
                            continue
                        v = bmetrics.get(bname, {}).get("roc_auc")
                        if v is not None and isinstance(v, (int, float)) and not math.isnan(v):
                            aucs.append(v)
                    if aucs:
                        seed_means.append(np.mean(aucs))
                if seed_means:
                    curves[bname].append({
                        "level": float(lvl_key),
                        "mean": round(float(np.mean(seed_means)), 4),
                        "std": round(float(np.std(seed_means)), 4),
                    })
        degradation_curves[f"knob_{kid}_{kname}"] = curves

    # Summary heatmap
    summary_heatmap = {}
    for kid_str in sorted(structured.keys(), key=int):
        kid = int(kid_str)
        kname = KNOB_NAMES[kid]
        drops = {}
        for bname in all_baselines:
            curve = degradation_curves.get(f"knob_{kid}_{kname}", {}).get(bname, [])
            if len(curve) >= 2:
                drops[bname] = round(curve[-1]["mean"] - curve[0]["mean"], 4)
            else:
                drops[bname] = None
        summary_heatmap[f"knob_{kid}_{kname}"] = drops

    # ------------------------------------------------------------------
    # 7. Save updated results
    # ------------------------------------------------------------------
    # Back up original (copy goes to the run folder; the archived file is never touched)
    backup_path = out_path(out_dir, results_path.with_suffix(".json.bak_pre_timing_ext").name)
    if not backup_path.exists():
        import shutil
        shutil.copy2(results_path, backup_path)
        print(f"  Backed up original to: {backup_path}")

    output["results"] = structured
    output["degradation_curves"] = degradation_curves
    output["summary_heatmap"] = summary_heatmap

    # Update metadata
    if "_metadata" in output:
        output["_metadata"]["baselines_extended"] = baselines_to_add
        output["_metadata"]["extension_timestamp"] = time_module.strftime("%Y-%m-%d %H:%M:%S")
        output["_metadata"]["rng_profile"] = RNG_PROFILE

    updated_path = out_path(out_dir, results_path.name)
    with open(updated_path, "w") as f:
        json.dump(clean_json(output), f, indent=2)
    print(f"  Saved updated results to: {updated_path}")

    # ------------------------------------------------------------------
    # 8. Print summary table
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"TIMING EXTENSION SUMMARY — {config.display_name}")
    print(f"{'='*70}")

    for kid_str in sorted(structured.keys(), key=int):
        kid = int(kid_str)
        kname = KNOB_NAMES[kid]
        key = f"knob_{kid}_{kname}"

        print(f"\n  Knob {kid}: {kname}")
        for bname in baselines_to_add:
            curve = degradation_curves.get(key, {}).get(bname, [])
            if curve:
                auc_0 = curve[0]["mean"]
                auc_1 = curve[-1]["mean"]
                delta = auc_1 - auc_0
                print(f"    {bname:12s}: AUC0={auc_0:.4f} -> AUC1={auc_1:.4f}  "
                      f"dAUC={delta:+.4f}")

    # Also write the extension records as a JSONL checkpoint (run folder)
    _update_checkpoint(config, structured, baselines_to_add, out_dir)


def _update_checkpoint(config, structured, baselines_to_add, out_dir):
    """Write timing extension records to <out_dir>/step3_checkpoint_timing_ext.jsonl."""
    ext_cp = out_path(out_dir, "step3_checkpoint_timing_ext.jsonl")

    n_written = 0
    with open(ext_cp, "w") as f:
        for kid_str, kdata in sorted(structured.items(), key=lambda x: int(x[0])):
            kid = int(kid_str)
            kname = KNOB_NAMES[kid]

            for lv_key in sorted(kdata["levels"].keys(), key=float):
                for sd_key in sorted(kdata["levels"][lv_key]["seeds"].keys()):
                    attacks = kdata["levels"][lv_key]["seeds"][sd_key]

                    # Build record with only the new baselines
                    attack_results = {}
                    for atk_name, bmetrics in attacks.items():
                        if atk_name.startswith("_"):
                            attack_results[atk_name] = bmetrics
                            continue
                        ext_metrics = {}
                        for bname in baselines_to_add:
                            if bname in bmetrics:
                                ext_metrics[bname] = bmetrics[bname]
                        if ext_metrics:
                            attack_results[atk_name] = ext_metrics

                    record = {
                        "knob_id": kid,
                        "knob_name": kname,
                        "level": float(lv_key),
                        "seed": int(sd_key),
                        "elapsed_s": 0,
                        "attacks": attack_results,
                        "_extension": "timing_alternatives",
                    }
                    f.write(json.dumps(clean_json(record)) + "\n")
                    n_written += 1

    print(f"  Extension checkpoint: {n_written} records → {ext_cp.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extend Step 3 v4 results with TimingKSIDS + TimingGMMIDS")
    parser.add_argument("--dataset", choices=["car_hacking", "mirgu", "road"])
    parser.add_argument("--all", action="store_true",
                        help="Run on car_hacking and mirgu (skip road)")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/run_step3_timing_ext_<ts>/<dataset>/)")
    parser.add_argument("--rng-profile", default=RNG_PROFILE, help="operator RNG rule profile: legacy (int(level*100), archived first-five-seed rows), current (round(level*10000)), reconstruction (per-cell archived rule with evidence) or a profile JSON path")
    args = parser.parse_args()
    RNG_PROFILE = args.rng_profile

    if args.all:
        out_root = default_out_dir("run_step3_timing_ext", args.out_dir)
        for ds in ["car_hacking", "mirgu"]:
            run_timing_extension(ds, out_root / ds)
    elif args.dataset:
        run_timing_extension(args.dataset, args.out_dir)
    else:
        parser.print_help()
