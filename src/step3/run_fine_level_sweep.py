"""
Step 3 -- Fine-Grained Threshold Sweep (HP1)
=============================================

Runs fine-grained degradation levels (0.05, 0.10, 0.15, 0.20) for 3 target
cells with sharp AUC transitions, adding resolution between the existing
0.00 and 0.25 grid points.

Target cells:
  1. K1 x TimingGMMIDS on Car-Hacking  (dAUC = -0.464)
  2. K2 x HybridFrequencyIDS on MIRGU  (dAUC = -0.340)
  3. K4 x HybridPayloadIDS on Car-Hacking (dAUC = -0.486)

Outputs (audit 2026-09-24, Phase 1.3 -- all under the run folder, --out-dir,
default outputs/runs/run_fine_level_sweep_<ts>/):
  - <run>/{dataset}/fine_sweep_results.json  and  <run>/{dataset}/fine_sweep_checkpoint.jsonl
  - <run>/fine_sweep_summary.json
  - <run>/fig13_fine_level_sweep.{png,pdf}
The archived step3_v4 grid is read only for the coarse-level anchors;
--resume-from DIR reuses DIR/{dataset}/fine_sweep_checkpoint.jsonl.

Usage:
    python src/step3/run_fine_level_sweep.py
"""

import json
import sys
import io
import time as time_module
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.main import (
    evaluate_scores, TRAIN_BENIGN_FRACTION,
    detect_recording_gaps,
    rebase_attack_timestamps,
)
from step2.utils import load_benign_arrays, load_file_arrays

from step3.main import degrade_training_data, train_all_baselines, score_model
from step3.rng import make_rng, load_profile  # RNG key rules + provenance profiles (audit 2026-09-24)
RNG_PROFILE = "legacy"   # archived fine-sweep rows (first five seeds) used (seed, knob, int(level*100))
from step3.utils import (
    step3_output_dir, get_representative_attacks,
    get_attack_category, clean_json,
)
from step3.constants import (
    PROJECT_ROOT, OUTPUTS_ROOT,
    DEFAULT_SEEDS_V4, BASELINE_NAMES_V4,
    KNOB_NAMES, NEAR_RANDOM_THRESHOLD,
    BASELINE_DISPLAY, BASELINE_COLORS, BASELINE_MARKERS,
    KNOB_DISPLAY, DATASET_NAMES,
)
from step3.plot_utils import setup_degradation_ax, save_figure
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FINE_LEVELS = [0.05, 0.10, 0.15, 0.20]  # NEW levels only
ANCHOR_LEVELS = [0.0, 0.25]             # Loaded from existing results
ALL_COARSE_LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0]  # Full existing grid
SEEDS = DEFAULT_SEEDS_V4

TARGET_CELLS = [
    {"knob": 1, "dataset": "car_hacking", "focus_baseline": "timing_gmm",
     "label": "K1 x TimingGMMIDS (CH)"},
    {"knob": 2, "dataset": "mirgu", "focus_baseline": "hybrid_frequency",
     "label": "K2 x HybridFreqIDS (MI)"},
    {"knob": 4, "dataset": "car_hacking", "focus_baseline": "hybrid_payload",
     "label": "K4 x HybridPayloadIDS (CH)"},
]

DPI = 300
AUC_TOLERANCE = 0.002  # Anchor validation tolerance


# ---------------------------------------------------------------------------
# Load existing coarse-grid results for anchor validation + merging
# ---------------------------------------------------------------------------
def load_existing_curves(results_path, knob_id, baselines, levels, seeds):
    """Load per-seed, per-attack AUC at specified levels from existing results.

    Returns: {level: {seed: {attack: {baseline: auc}}}}
    """
    with open(results_path) as f:
        data = json.load(f)

    kid_str = str(knob_id)
    structured = data["results"]
    if kid_str not in structured:
        return {}

    out = {}
    for lv in levels:
        lv_key = str(lv)
        lv_data = structured[kid_str].get("levels", {}).get(lv_key, {})
        out[lv] = {}
        for seed in seeds:
            sd_key = str(seed)
            sd_data = lv_data.get("seeds", {}).get(sd_key, {})
            out[lv][seed] = {}
            for atk_name, atk_data in sd_data.items():
                if atk_name.startswith("_"):
                    continue
                out[lv][seed][atk_name] = {}
                for bl in baselines:
                    if bl in atk_data and "roc_auc" in atk_data[bl]:
                        out[lv][seed][atk_name][bl] = atk_data[bl]["roc_auc"]
    return out


def compute_mean_auc(curves, level, baseline, seeds):
    """Compute mean AUC across seeds and attacks for one (level, baseline)."""
    vals = []
    for seed in seeds:
        for atk in curves.get(level, {}).get(seed, {}):
            v = curves[level][seed][atk].get(baseline)
            if v is not None:
                vals.append(v)
    return float(np.mean(vals)) if vals else None


def load_config(ds_key):
    """Load the dataset config for a given dataset key."""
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


# ---------------------------------------------------------------------------
# Run sweep for one target cell
# ---------------------------------------------------------------------------
def run_sweep_for_cell(target, all_results, out_dir, resume_from=None):
    """Run fine-level sweep for one target cell; writes go to out_dir/<dataset>/."""
    knob_id = target["knob"]
    ds_key = target["dataset"]
    focus_bl = target["focus_baseline"]
    label = target["label"]

    print(f"\n{'=' * 70}")
    print(f"  TARGET: {label}")
    print(f"  Knob {knob_id}, Dataset {ds_key}, Focus: {focus_bl}")
    print(f"{'=' * 70}")

    config = load_config(ds_key)
    grid_dir = step3_output_dir(config, v4=True)          # archived main grid (read-only anchors)
    results_path = grid_dir / "step3_results.json"
    checkpoint_path = out_path(out_dir, ds_key, "fine_sweep_checkpoint.jsonl")
    resume_ck = None
    if resume_from:                                        # resume only when asked
        for cand in (Path(resume_from) / ds_key / checkpoint_path.name,
                     Path(resume_from) / checkpoint_path.name):
            if cand.exists():
                resume_ck = cand
                break

    if not results_path.exists():
        print(f"  ERROR: {results_path} not found. Run Step 3 v4 first.")
        return None

    # ----- Load existing coarse-grid data -----
    print(f"  Loading existing coarse-grid results...")
    existing = load_existing_curves(
        results_path, knob_id, BASELINE_NAMES_V4, ALL_COARSE_LEVELS, SEEDS)

    # ----- Anchor validation -----
    for anchor_lv in ANCHOR_LEVELS:
        anchor_auc = compute_mean_auc(existing, anchor_lv, focus_bl, SEEDS)
        if anchor_auc is not None:
            print(f"  Anchor lv={anchor_lv}: {focus_bl} AUC = {anchor_auc:.4f}")

    # ----- Load benign data -----
    print(f"  Loading benign data...")
    benign_data = load_benign_arrays(config, max_frames=1_000_000)
    b_ts, b_ids, b_dlcs, b_pay, b_labels = benign_data
    print(f"    {len(b_ts):,} benign frames")

    gaps = detect_recording_gaps(b_ts)
    if gaps:
        print(f"    Recording gaps: {len(gaps)}")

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

    # ----- Load representative attacks -----
    attack_files = config.get_attack_files()
    rep_attacks = get_representative_attacks(config, attack_files)
    attack_cache = {}
    for fe in rep_attacks:
        atk_ts, atk_ids, atk_dlcs, atk_pay, atk_labels = load_file_arrays(
            config, fe)
        known = atk_labels >= 0
        n_attack = int((atk_labels == 1).sum())
        if n_attack == 0:
            continue
        attack_cache[fe.attack_type] = {
            "ts": atk_ts[known], "ids": atk_ids[known],
            "pay": atk_pay[known], "labels": atk_labels[known],
        }
    print(f"  {len(attack_cache)} representative attacks loaded")

    # ----- Load existing checkpoint -----
    done_keys = set()
    checkpoint_data = {}  # (knob_id, level, seed) -> {attack: {baseline: auc}}
    if resume_ck is not None:
        with open(resume_ck, "r") as _cpf:
            for line in _cpf:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (rec["knob_id"], rec["level"], rec["seed"])
                done_keys.add(key)
                checkpoint_data[key] = rec["attacks"]
        print(f"  Checkpoint: {len(done_keys)} combos already done")

    # ----- Run fine levels -----
    cell_results = {}  # {level: {seed: {attack: {baseline: auc}}}}
    level0_cache = {}

    # First pass: compute level=0 for anchor validation
    for seed in SEEDS:
        np.random.seed(seed)
        models = train_all_baselines(train_ts, train_ids, train_pay, seed, v4=True)

        seed_results = {}
        for atk_name, atk_data in attack_cache.items():
            atk_ts_rebased = rebase_attack_timestamps(
                holdout_ts, atk_data["ts"], train_ts)
            test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
            test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
            test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
            test_labels = np.concatenate([holdout_labels, atk_data["labels"]])

            atk_metrics = {}
            for bname, model in models.items():
                scores = score_model(bname, model, test_ts, test_ids, test_pay)
                metrics = evaluate_scores(test_labels, scores,
                                           timestamps=test_ts,
                                           attack_name=atk_name)
                atk_metrics[bname] = metrics.get("roc_auc")
            seed_results[atk_name] = atk_metrics

        level0_cache[seed] = seed_results

    # Anchor validation: compare level0 with existing
    cell_results[0.0] = level0_cache
    computed_auc0 = compute_mean_auc(cell_results, 0.0, focus_bl, SEEDS)
    existing_auc0 = compute_mean_auc(existing, 0.0, focus_bl, SEEDS)

    if computed_auc0 is not None and existing_auc0 is not None:
        delta = abs(computed_auc0 - existing_auc0)
        print(f"  ANCHOR VALIDATION lv=0.0: computed={computed_auc0:.4f} "
              f"existing={existing_auc0:.4f} delta={delta:.4f}")
        if delta > AUC_TOLERANCE:
            print(f"  WARNING: Anchor mismatch exceeds tolerance ({AUC_TOLERANCE})!")
            print(f"  Proceeding but flagging results (anchor_ok=False is written next to the curve).")

    # Run fine levels
    for level in FINE_LEVELS:
        cell_results[level] = {}
        for seed in SEEDS:
            key = (knob_id, level, seed)
            if key in done_keys:
                # Reload cached results into cell_results
                if key in checkpoint_data:
                    cell_results[level][seed] = checkpoint_data[key]
                print(f"    K{knob_id} lv={level:.2f} sd={seed} -- CACHED")
                continue

            t0 = time_module.time()

            rng = make_rng(seed, knob_id, level, load_profile(RNG_PROFILE).rule_for(ds_key, knob_id, seed))
            deg_ts, deg_ids, deg_dlcs, deg_pay = degrade_training_data(
                knob_id, train_ts, train_ids, train_dlcs, train_pay, level, rng)

            np.random.seed(seed)
            models = train_all_baselines(deg_ts, deg_ids, deg_pay, seed, v4=True)

            seed_results = {}
            for atk_name, atk_data in attack_cache.items():
                atk_ts_rebased = rebase_attack_timestamps(
                    holdout_ts, atk_data["ts"], train_ts)
                test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
                test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
                test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
                test_labels = np.concatenate([holdout_labels, atk_data["labels"]])

                atk_metrics = {}
                for bname, model in models.items():
                    scores = score_model(bname, model, test_ts, test_ids, test_pay)
                    metrics = evaluate_scores(test_labels, scores,
                                               timestamps=test_ts,
                                               attack_name=atk_name)
                    atk_metrics[bname] = metrics.get("roc_auc")
                seed_results[atk_name] = atk_metrics

            cell_results[level][seed] = seed_results
            elapsed = time_module.time() - t0

            focus_auc = np.mean([
                seed_results[a].get(focus_bl, 0.5) for a in seed_results
            ])
            print(f"    K{knob_id} lv={level:.2f} sd={seed} ({elapsed:.1f}s) "
                  f"| {focus_bl}={focus_auc:.4f}")

            # Checkpoint
            record = {
                "knob_id": knob_id,
                "knob_name": KNOB_NAMES[knob_id],
                "level": level,
                "seed": seed,
                "dataset": ds_key,
                "attacks": seed_results,
            }
            with open(checkpoint_path, "a") as _cpf:
                _cpf.write(json.dumps(clean_json(record)) + "\n")

    # Merge with existing coarse data
    merged = {}
    # Add level=0 from computed
    for lv in [0.0] + FINE_LEVELS:
        merged[lv] = cell_results.get(lv, {})
    # Add coarse levels from existing
    for lv in ALL_COARSE_LEVELS:
        if lv not in merged or not merged[lv]:
            merged[lv] = existing.get(lv, {})

    return {
        "knob_id": knob_id,
        "dataset": ds_key,
        "focus_baseline": focus_bl,
        "label": label,
        "merged_curves": merged,
        "anchor_validation": {
            "computed_auc0": computed_auc0,
            "existing_auc0": existing_auc0,
            "delta": abs(computed_auc0 - existing_auc0) if computed_auc0 is not None and existing_auc0 is not None else None,
            "tolerance": AUC_TOLERANCE,
            "anchor_ok": (abs(computed_auc0 - existing_auc0) <= AUC_TOLERANCE)
                         if computed_auc0 is not None and existing_auc0 is not None else None,
            "levels_validated": [0.0],
        },
    }


# ---------------------------------------------------------------------------
# Generate figure
# ---------------------------------------------------------------------------
def generate_figure(all_cell_results, out_dir):
    """Generate 3-panel fine-level sweep figure."""
    n_cells = len(all_cell_results)
    fig, axes = plt.subplots(1, n_cells, figsize=(5 * n_cells, 5))
    if n_cells == 1:
        axes = [axes]

    fig.suptitle("Fine-Grained Degradation Threshold Sweep (0.00-0.25)",
                 fontsize=13, fontweight="bold")

    for idx, cell in enumerate(all_cell_results):
        ax = axes[idx]
        focus_bl = cell["focus_baseline"]
        merged = cell["merged_curves"]
        label = cell["label"]

        # Compute mean AUC per level for focus baseline
        all_levels_sorted = sorted(merged.keys())
        level_aucs = []
        level_stds = []

        for lv in all_levels_sorted:
            vals = []
            for seed in SEEDS:
                seed_data = merged.get(lv, {}).get(seed, {})
                for atk in seed_data:
                    v = seed_data[atk].get(focus_bl)
                    if v is not None:
                        vals.append(v)
            if vals:
                level_aucs.append(np.mean(vals))
                # SE across seeds (mean over attacks per seed first)
                seed_means = []
                for seed in SEEDS:
                    seed_data = merged.get(lv, {}).get(seed, {})
                    sv = [seed_data[a].get(focus_bl) for a in seed_data
                          if seed_data[a].get(focus_bl) is not None]
                    if sv:
                        seed_means.append(np.mean(sv))
                level_stds.append(np.std(seed_means) if len(seed_means) > 1 else 0)
            else:
                level_aucs.append(np.nan)
                level_stds.append(0)

        levels_arr = np.array(all_levels_sorted)
        aucs_arr = np.array(level_aucs)
        stds_arr = np.array(level_stds)

        # Split into fine (new) and coarse (existing) points
        fine_mask = np.isin(levels_arr, FINE_LEVELS)
        coarse_mask = ~fine_mask

        # Plot: filled markers for coarse, open markers for fine
        bl_color = BASELINE_COLORS.get(focus_bl, "#333333")

        # Full curve
        ax.plot(levels_arr, aucs_arr, color=bl_color, linewidth=1.5, alpha=0.8)

        # Error band
        ax.fill_between(levels_arr, aucs_arr - stds_arr, aucs_arr + stds_arr,
                         color=bl_color, alpha=0.15)

        # Coarse points (filled)
        ax.scatter(levels_arr[coarse_mask], aucs_arr[coarse_mask],
                   color=bl_color, s=50, zorder=5, edgecolors="black",
                   linewidth=0.5, label="Existing grid")

        # Fine points (open)
        ax.scatter(levels_arr[fine_mask], aucs_arr[fine_mask],
                   facecolors="white", edgecolors=bl_color, s=50, zorder=5,
                   linewidth=1.5, label="Fine sweep")

        # Find elbow (largest AUC drop between consecutive levels in 0-0.25 range)
        fine_region = [(lv, auc) for lv, auc in zip(levels_arr, aucs_arr)
                       if lv <= 0.25]
        if len(fine_region) >= 2:
            max_drop = 0
            elbow_lv = None
            for i in range(1, len(fine_region)):
                drop = fine_region[i - 1][1] - fine_region[i][1]
                if drop > max_drop:
                    max_drop = drop
                    elbow_lv = fine_region[i][0]
                    elbow_auc = fine_region[i][1]

            if elbow_lv is not None and max_drop > 0.01:
                ax.annotate(f"elbow: {elbow_lv:.2f}\n(drop={max_drop:.3f})",
                            xy=(elbow_lv, elbow_auc),
                            xytext=(elbow_lv + 0.15, elbow_auc + 0.05),
                            fontsize=8, ha="center",
                            arrowprops=dict(arrowstyle="->", color="darkred"),
                            bbox=dict(boxstyle="round,pad=0.2", fc="lightyellow",
                                      ec="gray", alpha=0.8))

        setup_degradation_ax(ax, title=label, ylim=(0.3, 1.0))
        bl_disp = BASELINE_DISPLAY.get(focus_bl, focus_bl)
        ax.set_ylabel(f"ROC-AUC ({bl_disp})")
        ax.legend(fontsize=8, loc="lower left")

    save_figure(fig, out_path(out_dir, "fig13_fine_level_sweep.png"), dpi=DPI)

    # PDF version
    fig2, axes2 = plt.subplots(1, n_cells, figsize=(5 * n_cells, 5))
    if n_cells == 1:
        axes2 = [axes2]
    fig2.suptitle("Fine-Grained Degradation Threshold Sweep (0.00-0.25)",
                  fontsize=13, fontweight="bold")
    for idx, cell in enumerate(all_cell_results):
        ax = axes2[idx]
        focus_bl = cell["focus_baseline"]
        merged = cell["merged_curves"]
        label = cell["label"]
        all_levels_sorted = sorted(merged.keys())
        level_aucs, level_stds = [], []
        for lv in all_levels_sorted:
            vals = []
            for seed in SEEDS:
                for atk in merged.get(lv, {}).get(seed, {}):
                    v = merged[lv][seed][atk].get(focus_bl)
                    if v is not None:
                        vals.append(v)
            level_aucs.append(np.mean(vals) if vals else np.nan)
            seed_means = []
            for seed in SEEDS:
                sd = merged.get(lv, {}).get(seed, {})
                sv = [sd[a].get(focus_bl) for a in sd if sd[a].get(focus_bl) is not None]
                if sv:
                    seed_means.append(np.mean(sv))
            level_stds.append(np.std(seed_means) if len(seed_means) > 1 else 0)
        levels_arr = np.array(all_levels_sorted)
        aucs_arr = np.array(level_aucs)
        stds_arr = np.array(level_stds)
        fine_mask = np.isin(levels_arr, FINE_LEVELS)
        coarse_mask = ~fine_mask
        bl_color = BASELINE_COLORS.get(focus_bl, "#333333")
        ax.plot(levels_arr, aucs_arr, color=bl_color, linewidth=1.5, alpha=0.8)
        ax.fill_between(levels_arr, aucs_arr - stds_arr, aucs_arr + stds_arr,
                         color=bl_color, alpha=0.15)
        ax.scatter(levels_arr[coarse_mask], aucs_arr[coarse_mask],
                   color=bl_color, s=50, zorder=5, edgecolors="black",
                   linewidth=0.5, label="Existing grid")
        ax.scatter(levels_arr[fine_mask], aucs_arr[fine_mask],
                   facecolors="white", edgecolors=bl_color, s=50, zorder=5,
                   linewidth=1.5, label="Fine sweep")
        fine_region = [(lv, auc) for lv, auc in zip(levels_arr, aucs_arr) if lv <= 0.25]
        if len(fine_region) >= 2:
            max_drop = 0
            elbow_lv = None
            for i in range(1, len(fine_region)):
                drop = fine_region[i-1][1] - fine_region[i][1]
                if drop > max_drop:
                    max_drop = drop
                    elbow_lv = fine_region[i][0]
                    elbow_auc = fine_region[i][1]
            if elbow_lv is not None and max_drop > 0.01:
                ax.annotate(f"elbow: {elbow_lv:.2f}\n(drop={max_drop:.3f})",
                            xy=(elbow_lv, elbow_auc),
                            xytext=(elbow_lv + 0.15, elbow_auc + 0.05),
                            fontsize=8, ha="center",
                            arrowprops=dict(arrowstyle="->", color="darkred"),
                            bbox=dict(boxstyle="round,pad=0.2", fc="lightyellow",
                                      ec="gray", alpha=0.8))
        setup_degradation_ax(ax, title=label, ylim=(0.3, 1.0))
        bl_disp = BASELINE_DISPLAY.get(focus_bl, focus_bl)
        ax.set_ylabel(f"ROC-AUC ({bl_disp})")
        ax.legend(fontsize=8, loc="lower left")
    save_figure(fig2, out_path(out_dir, "fig13_fine_level_sweep.pdf"), dpi=DPI)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(out_dir=None, resume_from=None):
    out_dir = default_out_dir("run_fine_level_sweep", out_dir)
    print("=" * 72)
    print("FINE-GRAINED THRESHOLD SWEEP (HP1)")
    print(f"New levels: {FINE_LEVELS}")
    print(f"Seeds: {list(SEEDS)}")
    print(f"Output: {out_dir}")
    print("=" * 72)

    t_global = time_module.time()
    all_cell_results = []

    for target in TARGET_CELLS:
        result = run_sweep_for_cell(target, all_cell_results, out_dir, resume_from)
        if result is not None:
            all_cell_results.append(result)

    elapsed_total = time_module.time() - t_global
    print(f"\n  Total time: {elapsed_total:.1f}s ({elapsed_total / 60:.1f} min)")

    # ----- Save summary JSON -----
    summary_path = out_path(out_dir, "fine_sweep_summary.json")

    summary = {
        "_metadata": {
            "experiment": "fine_grained_threshold_sweep",
            "fine_levels": FINE_LEVELS,
            "anchor_levels": ANCHOR_LEVELS,
            "rng_profile": RNG_PROFILE,
            "seeds": list(SEEDS),
            "n_target_cells": len(all_cell_results),
            "elapsed_s": round(elapsed_total, 1),
        },
        "cells": [],
    }

    for cell in all_cell_results:
        focus_bl = cell["focus_baseline"]
        merged = cell["merged_curves"]

        # Build 9-point dose-response for the focus baseline
        dose_response = []
        for lv in sorted(merged.keys()):
            vals = []
            seed_means = []
            for seed in SEEDS:
                sd = merged.get(lv, {}).get(seed, {})
                sv = [sd[a].get(focus_bl) for a in sd
                      if sd[a].get(focus_bl) is not None]
                if sv:
                    vals.extend(sv)
                    seed_means.append(np.mean(sv))
            dose_response.append({
                "level": lv,
                "mean_auc": round(float(np.mean(vals)), 4) if vals else None,
                "std_seeds": round(float(np.std(seed_means)), 4) if len(seed_means) > 1 else 0,
                "n_seeds": len(seed_means),
                "is_fine": lv in FINE_LEVELS,
            })

        summary["cells"].append({
            "knob_id": cell["knob_id"],
            "dataset": cell["dataset"],
            "focus_baseline": focus_bl,
            "label": cell["label"],
            "anchor_validation": cell["anchor_validation"],
            "dose_response": dose_response,
        })

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved summary: {summary_path}")

    # ----- Per-dataset results -----
    written_files = []
    for cell in all_cell_results:
        ds_key = cell["dataset"]
        # Save merged curves as JSON
        merged_serializable = {}
        for lv, seed_data in cell["merged_curves"].items():
            merged_serializable[str(lv)] = {
                str(seed): {
                    atk: {bl: round(v, 6) for bl, v in bls.items()}
                    for atk, bls in atk_data.items()
                }
                for seed, atk_data in seed_data.items()
            }
        fine_results = {
            "knob_id": cell["knob_id"],
            "dataset": ds_key,
            "focus_baseline": cell["focus_baseline"],
            "merged_curves": merged_serializable,
            "anchor_validation": cell["anchor_validation"],
        }
        # One file per cell (audit C-01): the archived Car-Hacking K1 snapshot was overwritten by
        # K4 because both cells shared "fine_sweep_results.json".
        path = out_path(out_dir, ds_key, f"fine_sweep_results_K{cell['knob_id']}.json")
        with open(path, "w") as f:
            json.dump(fine_results, f, indent=2)
        written_files.append(path)
        print(f"  Saved: {path}")
    assert len(written_files) == len(all_cell_results) == len({str(p) for p in written_files}), \
        f"expected one result file per target cell, wrote {len(written_files)} for {len(all_cell_results)} cells"

    # ----- Generate figure -----
    generate_figure(all_cell_results, out_dir)

    print(f"\n{'=' * 72}")
    print("DONE -- Fine-grained threshold sweep complete")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Fine-grained threshold sweep (HP1)")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/run_fine_level_sweep_<ts>/)")
    ap.add_argument("--resume-from", default=None,
                    help="previous run folder whose <dataset>/fine_sweep_checkpoint.jsonl is reused (default: fresh)")
    ap.add_argument("--rng-profile", default=RNG_PROFILE, help="operator RNG rule profile: legacy (int(level*100), archived first-five-seed rows), current (round(level*10000)), reconstruction (per-cell archived rule with evidence) or a profile JSON path")
    a = ap.parse_args()
    RNG_PROFILE = a.rng_profile
    main(out_dir=a.out_dir, resume_from=a.resume_from)
