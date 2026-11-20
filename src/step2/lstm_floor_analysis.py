"""
LSTM Floor Effect Analysis — Statistical Evidence
===================================================

Computes from existing pilot JSON files (no rerun needed):
  1. One-sample t-test against chance (H₀: μ = 0.50)
  2. Cross-dataset comparison table (Car-Hacking as positive control)
  3. Per-attack 95% CIs (t-distribution, df=2, t_crit=4.303)

Usage:
    python src/step2/lstm_floor_analysis.py [--out-dir DIR]

Output:
    lstm_floor_analysis.json in --out-dir (default: a new
    outputs/runs/lstm_floor_analysis_<ts>/ run folder; outputs/paper_figures is
    frozen). Legacy v1 deep-probe script (audit 2026-09-24).
"""

import argparse
import json
import sys
import io
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUTS = PROJECT_ROOT / "outputs"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# t-critical for 95% CI, df=2 (3 seeds)
T_CRIT = 4.303


def load_pilot(dataset_name):
    """Load pilot results JSON."""
    if dataset_name == "car_hacking":
        path = OUTPUTS / "car_hacking" / "lstm_supplement" / "lstm_results.json"
    else:
        path = OUTPUTS / dataset_name / "lstm_supplement" / "lstm_baseline_pilot.json"

    if not path.exists():
        raise FileNotFoundError(f"Not found: {path}")
    with open(path) as f:
        return json.load(f)


def extract_seed_aucs(data, dataset_name):
    """Extract all per-(seed, attack) AUC values.

    Returns: dict {attack_name: [auc_seed0, auc_seed1, auc_seed2]},
             and flat list of all AUC values.
    """
    per_attack = {}

    if dataset_name == "car_hacking":
        # Car-Hacking has different JSON structure (baseline section)
        baseline = data["baseline"]
        for atk_name, atk_data in baseline.items():
            aucs = []
            for seed_str, seed_metrics in atk_data["seeds"].items():
                auc = seed_metrics.get("roc_auc")
                if auc is not None:
                    aucs.append(auc)
            per_attack[atk_name] = aucs
    else:
        # MIRGU/ROAD pilot format
        for seed_str, attacks in data["seed_results"].items():
            for atk_name, metrics in attacks.items():
                auc = metrics.get("roc_auc")
                if auc is not None:
                    per_attack.setdefault(atk_name, []).append(auc)

    all_aucs = []
    for aucs in per_attack.values():
        all_aucs.extend(aucs)

    return per_attack, all_aucs


def compute_item1(per_dataset_aucs):
    """Item 1: One-sample t-test against H₀: μ = 0.50."""
    print("\n" + "=" * 70)
    print("Item 1: Statistical Test Against Chance (H₀: μ = 0.50)")
    print("=" * 70)

    results = {}
    print(f"\n{'Dataset':<14} {'N':>4} {'Mean':>7} {'Std':>7} "
          f"{'t-stat':>8} {'p-value':>10} {'Cohen d':>8} {'Interpretation'}")
    print("-" * 90)

    for ds_name, all_aucs in per_dataset_aucs.items():
        arr = np.array(all_aucs)
        n = len(arr)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))

        t_stat, p_value = ttest_1samp(arr, 0.50)
        cohens_d = (mean - 0.50) / std if std > 0 else 0.0

        # Interpretation
        if p_value > 0.05:
            interp = "NOT sig. diff from chance"
        elif abs(cohens_d) < 0.2:
            interp = "Sig. but negligible effect"
        elif abs(cohens_d) < 0.5:
            interp = "Sig., small effect"
        elif abs(cohens_d) < 0.8:
            interp = "Sig., medium effect"
        else:
            interp = "Sig., large effect"

        results[ds_name] = {
            "n": n,
            "mean_auc": round(mean, 4),
            "std_auc": round(std, 4),
            "t_statistic": round(float(t_stat), 4),
            "p_value": round(float(p_value), 6),
            "cohens_d": round(float(cohens_d), 4),
            "interpretation": interp,
        }

        print(f"{ds_name:<14} {n:>4} {mean:>7.4f} {std:>7.4f} "
              f"{t_stat:>8.3f} {p_value:>10.6f} {cohens_d:>8.3f} {interp}")

    return results


def compute_item2(datasets):
    """Item 2: Cross-dataset comparison table."""
    print("\n" + "=" * 70)
    print("Item 2: Cross-Dataset Comparison Table")
    print("=" * 70)

    results = {}
    print(f"\n{'Dataset':<14} {'N_atk':>5} {'Overall AUC':>12} "
          f"{'Best Attack':>30} {'AUC':>6} {'Worst Attack':>30} {'AUC':>6} {'Verdict'}")
    print("-" * 120)

    for ds_name, (per_attack, all_aucs) in datasets.items():
        n_attacks = len(per_attack)
        overall_mean = float(np.mean(all_aucs))

        # Per-attack means
        atk_means = {atk: float(np.mean(aucs)) for atk, aucs in per_attack.items()}
        best_atk = max(atk_means, key=atk_means.get)
        worst_atk = min(atk_means, key=atk_means.get)

        verdict = "proceed" if overall_mean > 0.60 else "floor_effect"

        results[ds_name] = {
            "n_attacks": n_attacks,
            "overall_mean_auc": round(overall_mean, 4),
            "best_attack": best_atk,
            "best_attack_auc": round(atk_means[best_atk], 4),
            "worst_attack": worst_atk,
            "worst_attack_auc": round(atk_means[worst_atk], 4),
            "verdict": verdict,
        }

        print(f"{ds_name:<14} {n_attacks:>5} {overall_mean:>12.4f} "
              f"{best_atk:>30} {atk_means[best_atk]:>6.4f} "
              f"{worst_atk:>30} {atk_means[worst_atk]:>6.4f} {verdict}")

    return results


def compute_item3(datasets):
    """Item 3: Per-attack 95% CIs using t-distribution (df=2, t_crit=4.303)."""
    print("\n" + "=" * 70)
    print("Item 3: Per-Attack 95% CIs (t-distribution, df=2)")
    print("=" * 70)

    results = {}
    print(f"\n{'Dataset':<14} {'Attack':<35} {'Mean':>6} {'SE':>7} "
          f"{'CI_lo':>7} {'CI_hi':>7} {'Incl 0.50?':>10}")
    print("-" * 95)

    for ds_name, (per_attack, _) in datasets.items():
        results[ds_name] = {}

        for atk_name in sorted(per_attack.keys()):
            aucs = np.array(per_attack[atk_name])
            n = len(aucs)
            mean = float(np.mean(aucs))
            se = float(np.std(aucs, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

            ci_lo = mean - T_CRIT * se
            ci_hi = mean + T_CRIT * se
            includes_chance = ci_lo <= 0.50 <= ci_hi

            results[ds_name][atk_name] = {
                "mean_auc": round(mean, 4),
                "se": round(se, 4),
                "ci_95_lo": round(ci_lo, 4),
                "ci_95_hi": round(ci_hi, 4),
                "includes_chance": includes_chance,
                "n_seeds": n,
            }

            incl_str = "YES" if includes_chance else "NO"
            print(f"{ds_name:<14} {atk_name:<35} {mean:>6.4f} {se:>7.4f} "
                  f"{ci_lo:>7.4f} {ci_hi:>7.4f} {incl_str:>10}")

    # Summary counts
    print(f"\nSummary:")
    for ds_name in results:
        n_total = len(results[ds_name])
        n_incl = sum(1 for v in results[ds_name].values() if v["includes_chance"])
        print(f"  {ds_name}: {n_incl}/{n_total} attack CIs include 0.50")

    return results


def main(out_dir=None):
    print("=" * 70)
    print("LSTM Floor Effect Statistical Analysis")
    print("=" * 70)

    # Load all three datasets
    datasets = {}
    per_dataset_aucs = {}

    for ds_name in ["car_hacking", "mirgu", "road"]:
        try:
            data = load_pilot(ds_name)
            per_attack, all_aucs = extract_seed_aucs(data, ds_name)
            datasets[ds_name] = (per_attack, all_aucs)
            per_dataset_aucs[ds_name] = all_aucs
            print(f"  Loaded {ds_name}: {len(per_attack)} attacks, "
                  f"{len(all_aucs)} AUC values")
        except FileNotFoundError as e:
            print(f"  WARNING: {e}")

    if not datasets:
        print("ERROR: No dataset results found!")
        return

    # Run analyses
    item1 = compute_item1(per_dataset_aucs)
    item2 = compute_item2(datasets)
    item3 = compute_item3(datasets)

    # Save combined output (run folder; outputs/paper_figures is frozen)
    floor_path = out_path(default_out_dir("lstm_floor_analysis", out_dir), "lstm_floor_analysis.json")

    output = {
        "description": "LSTM floor effect statistical evidence",
        "t_critical": T_CRIT,
        "t_critical_note": "t-distribution, df=2 (3 seeds), two-tailed 95% CI",
        "item1_ttest_vs_chance": item1,
        "item2_cross_dataset_table": item2,
        "item3_per_attack_cis": item3,
    }

    with open(floor_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n\nSaved to {floor_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM floor effect statistical analysis")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/lstm_floor_analysis_<ts>/)")
    main(parser.parse_args().out_dir)
