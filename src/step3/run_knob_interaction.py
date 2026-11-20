"""
Step 3 -- Knob Interaction Experiment
=====================================

Tests whether applying TWO knobs sequentially produces additive,
super-additive or sub-additive degradation of IDS baseline AUC.

Compares: dAUC(K_a + K_b) vs dAUC(K_a) + dAUC(K_b), with degradation
positive (dAUC = AUC_0 - AUC). Interaction term IT = observed - predicted:
IT > 0 (CI entirely above 0) = super-additive (combined damage exceeds the
sum of the single-knob damages); IT < 0 (CI entirely below 0) = sub-additive
(redundant / overlapping damage). Verdict labels before 2026-09-02 were
inverted relative to this standard convention; see
relabel_interaction_verdicts.py for the audit of the archived JSONs.

Combinations:
  All datasets: K1+K4 (timing+payload), K2+K4 (scheduling+payload)
  MIRGU/ROAD only: K1+K3 (timing+burst, both modify timestamps)

Levels: [0.5, 1.0] (0.5 avoids floor effect, 1.0 for full degradation)
Seeds: 5 (DEFAULT_SEEDS_V4)

Application order: lower knob_id first.

Outputs (audit 2026-09-24, Phase 1.3): knob_interaction_results.json, interaction_checkpoint.jsonl
and fig10/fig14a/fig14b_knob_interaction*.{png,pdf} are written to the run folder
(--out-dir, default outputs/runs/run_knob_interaction_<ts>/<dataset>/). The archived step3_v4
grid is read only for the single-knob references; --resume-from DIR reuses that folder's checkpoint.

Usage:
    python src/step3/run_knob_interaction.py [--dataset car_hacking|mirgu|road]
"""

import json
import sys
import io
import time as time_module
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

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
RNG_PROFILE = "legacy"   # archived interaction rows (first five seeds) used (seed, knob, int(level*100))


def _rng_rule_for(ds_key, knob_a, knob_b, seed):
    """Rule of the pair's stochastic knob under the active profile (K3 draws nothing)."""
    k = knob_a if knob_a != 3 else knob_b
    return load_profile(RNG_PROFILE).rule_for(ds_key, k, seed)
from step3.utils import (
    step3_output_dir, get_representative_attacks, get_attack_category,
)
from step3.constants import (
    PROJECT_ROOT, OUTPUTS_ROOT,
    DEFAULT_SEEDS_V4, BASELINE_NAMES_V4,
    KNOB_NAMES, NEAR_RANDOM_THRESHOLD,
    BASELINE_DISPLAY, BASELINE_COLORS,
    KNOB_DISPLAY, DATASET_NAMES,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INTERACTION_COMBOS_BASE = [
    (1, 4),  # K1 (timing_jitter) + K4 (payload_degradation) -- array-disjoint
    (2, 4),  # K2 (id_scheduling) + K4 (payload_degradation) -- orthogonal targets
]
INTERACTION_COMBOS_BURST = [
    (1, 3),  # K1 (timing_jitter) + K3 (burst_ablation) -- both modify timestamps
]
INTERACTION_LEVELS = [0.5, 1.0]
SEEDS = DEFAULT_SEEDS_V4

DPI = 300


def get_interaction_combos(ds_key):
    """Return dataset-appropriate knob interaction combos."""
    combos = list(INTERACTION_COMBOS_BASE)
    if ds_key in ("mirgu", "road"):
        combos.extend(INTERACTION_COMBOS_BURST)
    return combos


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
# Core: Apply two knobs sequentially
# ---------------------------------------------------------------------------
def degrade_training_data_two_knobs(knob_a, knob_b, train_ts, train_ids,
                                     train_dlcs, train_pay, level, seed,
                                     rng_rule="legacy"):
    """Apply two knobs sequentially to training data.

    Each knob uses its standard single-knob RNG derivation so that
    the degradation applied by each knob individually is identical
    to what it produces in single-knob experiments.

    Order: knob_a first, then knob_b on the result.
    """
    rng_a = make_rng(seed, knob_a, level, rng_rule)
    intermediate = degrade_training_data(
        knob_a, train_ts, train_ids, train_dlcs, train_pay, level, rng_a)

    rng_b = make_rng(seed, knob_b, level, rng_rule)
    result = degrade_training_data(
        knob_b, *intermediate, level, rng_b)

    return result


# ---------------------------------------------------------------------------
# Load single-knob reference data
# ---------------------------------------------------------------------------
def load_single_knob_references(results_path, knob_ids, levels, seeds):
    """Load per-seed, per-attack AUC at specified levels from existing results.

    Returns: {knob_id: {level: {seed: {attack: {baseline: auc}}}}}
    """
    with open(results_path) as f:
        data = json.load(f)

    structured = data["results"]
    refs = {}

    for kid in knob_ids:
        kid_str = str(kid)
        if kid_str not in structured:
            continue
        refs[kid] = {}
        for level in levels:
            lv_key = str(level)
            lv_data = structured[kid_str].get("levels", {}).get(lv_key, {})
            refs[kid][level] = {}
            for seed in seeds:
                sd_key = str(seed)
                sd_data = lv_data.get("seeds", {}).get(sd_key, {})
                refs[kid][level][seed] = {}
                for atk_name, atk_data in sd_data.items():
                    if atk_name.startswith("_"):
                        continue
                    refs[kid][level][seed][atk_name] = {}
                    for bl, metrics in atk_data.items():
                        if bl.startswith("_"):
                            continue
                        refs[kid][level][seed][atk_name][bl] = metrics.get("roc_auc")

    return refs


def load_level0_reference(results_path, seeds):
    """Load per-seed, per-attack AUC at level=0.0 (undegraded baseline).

    Uses knob 1's level=0.0 data (identical across knobs since no degradation).
    Returns: {seed: {attack: {baseline: auc}}}
    """
    with open(results_path) as f:
        data = json.load(f)

    structured = data["results"]
    # Find first available knob
    first_knob = next(iter(sorted(structured.keys(), key=int)))
    lv_data = structured[first_knob].get("levels", {}).get("0.0", {})

    refs = {}
    for seed in seeds:
        sd_key = str(seed)
        sd_data = lv_data.get("seeds", {}).get(sd_key, {})
        refs[seed] = {}
        for atk_name, atk_data in sd_data.items():
            if atk_name.startswith("_"):
                continue
            refs[seed][atk_name] = {}
            for bl, metrics in atk_data.items():
                if bl.startswith("_"):
                    continue
                refs[seed][atk_name][bl] = metrics.get("roc_auc")

    return refs


# ---------------------------------------------------------------------------
# Interaction analysis
# ---------------------------------------------------------------------------
def compute_interaction_analysis(combo_results, single_refs, level0_refs,
                                  knob_a, knob_b, baselines, seeds, nr_map):
    """Compute additivity analysis for one knob combination.

    For each (baseline, seed):
      auc0 = mean across attacks at level=0
      auc_a = mean across attacks for single-knob a at this level
      auc_b = mean across attacks for single-knob b at this level
      auc_combined = mean across attacks for combined at this level

      dAUC_a = auc0 - auc_a (positive = degradation)
      dAUC_b = auc0 - auc_b
      dAUC_combined = auc0 - auc_combined
      interaction_term = dAUC_combined - (dAUC_a + dAUC_b)

    CI-based classification (degradation positive):
      If 95% CI of interaction_term includes 0 -> additive
      If CI entirely > 0 -> super-additive (combined damage worse than predicted)
      If CI entirely < 0 -> sub-additive (combined damage smaller than predicted)
    """
    analysis = {"per_baseline": {}, "per_level": {}}

    for level in sorted(combo_results.keys()):
        level_analysis = {}

        for bl in baselines:
            # Skip near-random baselines
            if nr_map.get(bl, False):
                level_analysis[bl] = {
                    "verdict": "excluded (near-random)",
                    "auc0": None,
                }
                continue

            # Per-seed computation
            interaction_terms = []
            per_seed_detail = []

            for seed in seeds:
                # Level 0 AUC (mean across attacks)
                auc0_vals = []
                for atk in level0_refs.get(seed, {}):
                    v = level0_refs[seed][atk].get(bl)
                    if v is not None:
                        auc0_vals.append(v)
                auc0 = np.mean(auc0_vals) if auc0_vals else None

                # Single-knob A AUC at this level
                auc_a_vals = []
                refs_a = single_refs.get(knob_a, {}).get(level, {}).get(seed, {})
                for atk in refs_a:
                    v = refs_a[atk].get(bl)
                    if v is not None:
                        auc_a_vals.append(v)
                auc_a = np.mean(auc_a_vals) if auc_a_vals else None

                # Single-knob B AUC at this level
                auc_b_vals = []
                refs_b = single_refs.get(knob_b, {}).get(level, {}).get(seed, {})
                for atk in refs_b:
                    v = refs_b[atk].get(bl)
                    if v is not None:
                        auc_b_vals.append(v)
                auc_b = np.mean(auc_b_vals) if auc_b_vals else None

                # Combined AUC at this level
                auc_c_vals = []
                combo_seed = combo_results[level].get(seed, {})
                for atk in combo_seed:
                    v = combo_seed[atk].get(bl)
                    if v is not None:
                        auc_c_vals.append(v)
                auc_c = np.mean(auc_c_vals) if auc_c_vals else None

                if all(v is not None for v in [auc0, auc_a, auc_b, auc_c]):
                    dAUC_a = auc0 - auc_a
                    dAUC_b = auc0 - auc_b
                    dAUC_combined = auc0 - auc_c
                    predicted = dAUC_a + dAUC_b
                    interaction = dAUC_combined - predicted

                    interaction_terms.append(interaction)
                    per_seed_detail.append({
                        "seed": seed,
                        "auc0": round(auc0, 4),
                        "auc_a": round(auc_a, 4),
                        "auc_b": round(auc_b, 4),
                        "auc_combined": round(auc_c, 4),
                        "dAUC_a": round(dAUC_a, 4),
                        "dAUC_b": round(dAUC_b, 4),
                        "dAUC_combined": round(dAUC_combined, 4),
                        "predicted_additive": round(predicted, 4),
                        "interaction_term": round(interaction, 4),
                    })

            if len(interaction_terms) >= 2:
                it_arr = np.array(interaction_terms)
                it_mean = float(np.mean(it_arr))
                it_std = float(np.std(it_arr, ddof=1))
                n = len(it_arr)
                t_crit = float(t_dist.ppf(0.975, df=n - 1))
                se = it_std / np.sqrt(n)
                ci_lo = it_mean - t_crit * se
                ci_hi = it_mean + t_crit * se

                verdict = classify_interaction(ci_lo, ci_hi)

                # Mean single-knob and combined dAUC for the figure
                mean_dAUC_a = float(np.mean([d["dAUC_a"] for d in per_seed_detail]))
                mean_dAUC_b = float(np.mean([d["dAUC_b"] for d in per_seed_detail]))
                mean_dAUC_combined = float(np.mean([d["dAUC_combined"]
                                                     for d in per_seed_detail]))
                mean_predicted = float(np.mean([d["predicted_additive"]
                                                 for d in per_seed_detail]))

                level_analysis[bl] = {
                    "auc0": round(float(np.mean([d["auc0"] for d in per_seed_detail])), 4),
                    "mean_dAUC_a": round(mean_dAUC_a, 4),
                    "mean_dAUC_b": round(mean_dAUC_b, 4),
                    "mean_dAUC_combined": round(mean_dAUC_combined, 4),
                    "mean_predicted_additive": round(mean_predicted, 4),
                    "interaction_mean": round(it_mean, 4),
                    "interaction_ci_lo": round(ci_lo, 4),
                    "interaction_ci_hi": round(ci_hi, 4),
                    "interaction_std": round(it_std, 4),
                    "n_seeds": n,
                    "verdict": verdict,
                    "per_seed": per_seed_detail,
                }
            else:
                level_analysis[bl] = {
                    "verdict": "insufficient data",
                    "n_seeds": len(interaction_terms),
                }

        analysis["per_level"][level] = level_analysis

    analysis["summary"] = summarise_verdicts(analysis["per_level"])
    return analysis


VERDICTS = ("additive", "super-additive", "sub-additive")


def classify_interaction(ci_lo, ci_hi):
    """Standard sign convention with degradation positive (see module doc)."""
    if ci_lo <= 0 <= ci_hi:
        return "additive"
    if ci_lo > 0:
        return "super-additive"
    return "sub-additive"


def summarise_verdicts(per_level):
    verdicts = [data.get("verdict", "")
                for level in per_level
                for data in per_level[level].values()
                if data.get("verdict", "") in VERDICTS]
    return {
        "n_additive": verdicts.count("additive"),
        "n_super_additive": verdicts.count("super-additive"),
        "n_sub_additive": verdicts.count("sub-additive"),
        "n_total_tested": len(verdicts),
        "verdict_convention": "IT = dAUC_combined - (dAUC_a + dAUC_b), degradation positive; "
                              "super-additive = CI > 0, sub-additive = CI < 0",
        "overall_verdict": ("approximately additive"
                            if verdicts.count("additive") > len(verdicts) * 0.7
                            else "interaction effects present"),
    }


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------
def generate_interaction_figure(all_results, out_dir, ds_key="car_hacking", ds_display="Car-Hacking",
                                name_suffix=""):
    """Generate bar chart comparing predicted additive vs observed combined.

    Layout: 2 rows (combos) x 2 cols (levels) = 4 panels.
    Each panel: 2 bars per baseline (predicted gray, observed red/green).
    """
    fig, axes = plt.subplots(len(all_results), 2, figsize=(14, 5 * len(all_results)))
    if len(all_results) == 1:
        axes = axes[np.newaxis, :]

    for row_idx, (combo_key, combo_data) in enumerate(all_results.items()):
        knob_a, knob_b = [int(x) for x in combo_key.split("+")]
        analysis = combo_data["analysis"]
        levels_sorted = sorted(analysis["per_level"].keys())

        for col_idx, level in enumerate(levels_sorted):
            ax = axes[row_idx, col_idx]
            level_data = analysis["per_level"][level]

            # Filter: only non-NR baselines with sufficient data
            valid_bls = []
            for bl in BASELINE_NAMES_V4:
                entry = level_data.get(bl, {})
                verdict = entry.get("verdict", "")
                if verdict in VERDICTS:
                    valid_bls.append(bl)

            if not valid_bls:
                ax.text(0.5, 0.5, "No valid baselines", transform=ax.transAxes,
                        ha="center", va="center")
                ax.set_title(f"K{knob_a}+K{knob_b}, level={level}")
                continue

            x = np.arange(len(valid_bls))
            width = 0.35

            predicted = []
            observed = []
            interactions = []
            ci_los = []
            ci_his = []

            for bl in valid_bls:
                entry = level_data[bl]
                predicted.append(entry["mean_predicted_additive"])
                observed.append(entry["mean_dAUC_combined"])
                interactions.append(entry["interaction_mean"])
                ci_los.append(entry["interaction_ci_lo"])
                ci_his.append(entry["interaction_ci_hi"])

            predicted = np.array(predicted)
            observed = np.array(observed)
            interactions = np.array(interactions)

            # Bars
            ax.bar(x - width / 2, predicted, width, label="Predicted (additive)",
                   color="#AAAAAA", edgecolor="black", linewidth=0.5)

            # Color observed bars: green if closer to predicted, red if diverges
            obs_colors = []
            for i in range(len(valid_bls)):
                entry = level_data[valid_bls[i]]
                v = entry["verdict"]
                if v == "additive":
                    obs_colors.append("#4CAF50")
                elif v == "super-additive":
                    obs_colors.append("#F44336")   # combined damage exceeds prediction
                else:
                    obs_colors.append("#2196F3")   # sub-additive: redundant damage

            ax.bar(x + width / 2, observed, width, label="Observed (combined)",
                   color=obs_colors, edgecolor="black", linewidth=0.5)

            # Annotate interaction term
            for i in range(len(valid_bls)):
                it = interactions[i]
                y_pos = max(predicted[i], observed[i]) + 0.01
                ax.text(x[i], y_pos, f"{it:+.3f}",
                        ha="center", va="bottom", fontsize=7,
                        color="darkred" if abs(it) > 0.02 else "gray")

            bl_labels = [BASELINE_DISPLAY.get(bl, bl)[:12] for bl in valid_bls]
            ax.set_xticks(x)
            ax.set_xticklabels(bl_labels, rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("dAUC (degradation)")
            ax.set_title(f"K{knob_a}+K{knob_b}, level={level}",
                         fontsize=10, fontweight="bold")
            ax.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
            ax.grid(True, axis="y", alpha=0.3)
            if col_idx == 0:
                ax.legend(fontsize=7, loc="upper right")

            # Summary annotation
            n_add = sum(1 for bl in valid_bls
                        if level_data[bl]["verdict"] == "additive")
            n_sup = sum(1 for bl in valid_bls
                        if level_data[bl]["verdict"] == "super-additive")
            n_sub = sum(1 for bl in valid_bls
                        if level_data[bl]["verdict"] == "sub-additive")
            ax.annotate(
                f"Additive: {n_add}/{len(valid_bls)}, "
                f"Super-additive: {n_sup}, Sub-additive: {n_sub}",
                xy=(0.5, 0.02), xycoords="axes fraction",
                ha="center", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                          ec="gray", alpha=0.8))

    n_excluded = sum(1 for bl in BASELINE_NAMES_V4
                     if all_results[list(all_results.keys())[0]].get("nr_map", {}).get(bl, False))
    ds_label = ds_display if ds_display else "Car-Hacking"
    fig.suptitle(
        f"Knob Interaction Analysis: Predicted Additive vs Observed Combined ({ds_label})\n"
        f"({n_excluded} near-random baselines excluded; "
        f"values = interaction term = observed - predicted)",
        fontsize=12, fontweight="bold", y=1.02)

    fig.tight_layout()
    # Dataset-aware filenames
    fig_suffix = {"car_hacking": "", "mirgu": "_mirgu", "road": "_road"}.get(ds_key, f"_{ds_key}")
    fig_num = {"car_hacking": "10", "mirgu": "14a", "road": "14b"}.get(ds_key, "14")
    for ext in ["png", "pdf"]:
        path = out_path(out_dir, f"fig{fig_num}_knob_interaction{fig_suffix}{name_suffix}.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved fig{fig_num}_knob_interaction{fig_suffix}{name_suffix}.png + .pdf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global SEEDS, RNG_PROFILE
    import argparse
    parser = argparse.ArgumentParser(description="Knob interaction experiment")
    parser.add_argument("--dataset", default="car_hacking",
                        choices=["car_hacking", "mirgu", "road"],
                        help="Dataset to run on (default: car_hacking)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="override seeds (default: DEFAULT_SEEDS_V4)")
    parser.add_argument("--out-dir", default=None,
                        help="output folder for results, checkpoint and figures "
                             "(default: new outputs/runs/run_knob_interaction_<ts>/<dataset>/)")
    parser.add_argument("--resume-from", default=None,
                        help="folder whose interaction_checkpoint.jsonl is reused (default: fresh run)")
    parser.add_argument("--rng-profile", default=RNG_PROFILE, help="operator RNG rule profile: legacy (int(level*100), archived first-five-seed rows), current (round(level*10000)), reconstruction (per-cell archived rule with evidence) or a profile JSON path")
    args = parser.parse_args()
    RNG_PROFILE = args.rng_profile
    if args.seeds:
        SEEDS = list(args.seeds)

    ds_key = args.dataset
    ds_display = DATASET_NAMES.get(ds_key, ds_key)

    print("=" * 80)
    print(f"KNOB INTERACTION EXPERIMENT ({ds_display})")
    print("=" * 80)

    # Load config
    config = load_config(ds_key)
    INTERACTION_COMBOS = get_interaction_combos(ds_key)

    # Paths
    grid_dir = step3_output_dir(config, v4=True)          # archived single-knob references (read-only)
    out_dir = default_out_dir("run_knob_interaction", args.out_dir, dataset=ds_key)
    results_path = grid_dir / "step3_results.json"
    interaction_path = out_path(out_dir, "knob_interaction_results.json")

    if not results_path.exists():
        print(f"  ERROR: {results_path} not found. Run Step 3 v4 first.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 1. Load benign data
    # ------------------------------------------------------------------
    print(f"\n  Loading benign data...")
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

    print(f"    Train: {n_train:,} | Holdout: {len(holdout_ts):,}")

    # ------------------------------------------------------------------
    # 2. Load representative attacks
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
    # 3. Load single-knob references
    # ------------------------------------------------------------------
    print(f"\n  Loading single-knob references from {results_path.name}...")
    all_knob_ids = list(set(k for combo in INTERACTION_COMBOS for k in combo))
    all_levels = [0.0] + INTERACTION_LEVELS
    single_refs = load_single_knob_references(
        results_path, all_knob_ids, INTERACTION_LEVELS, SEEDS)
    level0_refs = load_level0_reference(results_path, SEEDS)

    # Build NR map from level 0 data
    nr_map = {}
    for bl in BASELINE_NAMES_V4:
        auc0_vals = []
        for seed in SEEDS:
            for atk in level0_refs.get(seed, {}):
                v = level0_refs[seed][atk].get(bl)
                if v is not None:
                    auc0_vals.append(v)
        if auc0_vals:
            nr_map[bl] = np.mean(auc0_vals) < NEAR_RANDOM_THRESHOLD
        else:
            nr_map[bl] = True

    n_nr = sum(1 for v in nr_map.values() if v)
    print(f"  Near-random baselines: {n_nr}/{len(BASELINE_NAMES_V4)}")

    # ------------------------------------------------------------------
    # 4. Run interaction experiments
    # ------------------------------------------------------------------
    all_results = {}
    t_global = time_module.time()
    ck_path = out_path(out_dir, "interaction_checkpoint.jsonl")
    resume_ck = Path(args.resume_from) / ck_path.name if args.resume_from else None
    ck_done = {}
    if resume_ck is not None and resume_ck.exists():          # resume only when asked
        with open(resume_ck, encoding="utf-8") as ckf:
            for line in ckf:
                if line.strip():
                    rec = json.loads(line)
                    ck_done[rec["key"]] = rec["seed_results"]
        print(f"  checkpoint: {len(ck_done)} (combo, level, seed) cells already done")

    for knob_a, knob_b in INTERACTION_COMBOS:
        combo_key = f"{knob_a}+{knob_b}"
        print(f"\n{'='*60}")
        print(f"  COMBO: K{knob_a} ({KNOB_NAMES[knob_a]}) + K{knob_b} ({KNOB_NAMES[knob_b]})")
        print(f"{'='*60}")

        combo_results = {}  # {level: {seed: {attack: {baseline: auc}}}}

        for level in INTERACTION_LEVELS:
            combo_results[level] = {}

            for seed_idx, seed in enumerate(SEEDS):
                t0 = time_module.time()
                ck_key = f"{knob_a}+{knob_b}|{level}|{seed}"
                if ck_key in ck_done:                      # resume from checkpoint
                    combo_results[level][seed] = ck_done[ck_key]
                    print(f"    K{knob_a}+K{knob_b} lv={level:.2f} sd={seed} — cached")
                    continue

                # Apply both knobs
                deg_ts, deg_ids, deg_dlcs, deg_pay = degrade_training_data_two_knobs(
                    knob_a, knob_b,
                    train_ts, train_ids, train_dlcs, train_pay,
                    level, seed, rng_rule=_rng_rule_for(ds_key, knob_a, knob_b, seed))

                # Train all baselines
                np.random.seed(seed)
                models = train_all_baselines(deg_ts, deg_ids, deg_pay, seed, v4=True)

                # Score on attacks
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

                combo_results[level][seed] = seed_results
                elapsed = time_module.time() - t0
                with open(ck_path, "a", encoding="utf-8") as ckf:
                    ckf.write(json.dumps({"key": ck_key, "seed_results": seed_results,
                                          "elapsed_s": round(elapsed, 1)}) + "\n")

                # Quick summary
                mean_aucs = {}
                for bl in BASELINE_NAMES_V4:
                    vals = [seed_results[a].get(bl) for a in seed_results
                            if seed_results[a].get(bl) is not None]
                    mean_aucs[bl] = np.mean(vals) if vals else float("nan")

                print(f"    K{knob_a}+K{knob_b} lv={level:.2f} sd={seed} "
                      f"({elapsed:.1f}s) | "
                      f"hybrid={mean_aucs.get('hybrid', 0):.3f} "
                      f"h_pay={mean_aucs.get('hybrid_payload', 0):.3f} "
                      f"t_gmm={mean_aucs.get('timing_gmm', 0):.3f}")

        # Compute interaction analysis
        analysis = compute_interaction_analysis(
            combo_results, single_refs, level0_refs,
            knob_a, knob_b, BASELINE_NAMES_V4, SEEDS, nr_map)

        all_results[combo_key] = {
            "knob_a": knob_a,
            "knob_b": knob_b,
            "combined_results": {
                str(level): {
                    str(seed): combo_results[level][seed]
                    for seed in combo_results[level]
                }
                for level in combo_results
            },
            "analysis": analysis,
            "nr_map": nr_map,
        }

        # Print analysis summary
        print(f"\n  --- K{knob_a}+K{knob_b} Analysis Summary ---")
        for level in sorted(analysis["per_level"].keys()):
            print(f"    Level {level}:")
            for bl in BASELINE_NAMES_V4:
                entry = analysis["per_level"][level].get(bl, {})
                verdict = entry.get("verdict", "?")
                if verdict in VERDICTS:
                    it = entry.get("interaction_mean", 0)
                    ci_lo = entry.get("interaction_ci_lo", 0)
                    ci_hi = entry.get("interaction_ci_hi", 0)
                    bl_disp = BASELINE_DISPLAY.get(bl, bl)
                    print(f"      {bl_disp:<22s}: {verdict:<14s} "
                          f"IT={it:+.4f} CI=[{ci_lo:+.4f}, {ci_hi:+.4f}]")
                elif "near-random" in verdict:
                    bl_disp = BASELINE_DISPLAY.get(bl, bl)
                    print(f"      {bl_disp:<22s}: {verdict}")

        summary = analysis["summary"]
        print(f"    Overall: {summary['overall_verdict']} "
              f"({summary['n_additive']}/{summary['n_total_tested']} additive)")

    elapsed_total = time_module.time() - t_global
    print(f"\n  Total time: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")

    # ------------------------------------------------------------------
    # 5. Save results
    # ------------------------------------------------------------------
    output = {
        "_metadata": {
            "experiment": "knob_interaction",
            "dataset": ds_display,
            "dataset_key": ds_key,
            "combinations": [[a, b] for a, b in INTERACTION_COMBOS],
            "levels": INTERACTION_LEVELS,
            "seeds": list(SEEDS),
            "n_baselines": len(BASELINE_NAMES_V4),
            "near_random_threshold": NEAR_RANDOM_THRESHOLD,
            "application_order": "lower_knob_id_first",
            "rng_profile": RNG_PROFILE,
            "rng_rule": RNG_PROFILE if RNG_PROFILE in ("legacy", "current") else "per-cell (see profile)",
            "elapsed_s": round(elapsed_total, 1),
        },
    }

    # Save analysis only (not raw per-seed AUC to keep file size reasonable)
    for combo_key, combo_data in all_results.items():
        output[f"combo_{combo_key.replace('+', '_')}"] = {
            "analysis": combo_data["analysis"],
            "nr_map": {bl: bool(v) for bl, v in combo_data["nr_map"].items()},
        }

    with open(interaction_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Saved results to: {interaction_path}")

    # ------------------------------------------------------------------
    # 6. Generate figure
    # ------------------------------------------------------------------
    generate_interaction_figure(all_results, out_dir, ds_key=ds_key, ds_display=ds_display)

    print("\n" + "=" * 80)
    print("DONE -- Knob interaction experiment complete")
    print("=" * 80)


if __name__ == "__main__":
    main()
