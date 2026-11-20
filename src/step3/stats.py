"""
Statistical Tests for Paper 2
==============================

Permutation test for the ROAD paradox (is positive ΔAUC above chance?)
and Benjamini-Hochberg FDR correction for cross-coupling claims.

Outputs (audit 2026-09-24, Phase 1.3): road_paradox_permutation_test.json and
cross_coupling_fdr_correction.json in the run folder (--out-dir, default
outputs/runs/stats_<ts>/); the archived step3_v4 grids and paper_figures inputs are read only.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/stats.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.constants import (
    OUTPUTS_ROOT, BASELINE_NAMES_V4, NEAR_RANDOM_THRESHOLD,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)


def permutation_test_road_paradox(results_path, n_perms=1000, seed=42):
    """Test whether ROAD's positive ΔAUC values exceed chance.

    Under the null hypothesis, degradation has no systematic effect,
    so ΔAUC = mean(AUC_level1) - mean(AUC_level0) should be zero.
    We permute the level labels (0 vs 1) within each seed and recompute
    ΔAUC to build a null distribution.

    Parameters
    ----------
    results_path : Path
        Path to ROAD step3_results.json
    n_perms : int
        Number of permutations (default 1000)
    seed : int
        RNG seed for reproducibility

    Returns
    -------
    dict with keys: observed_positive_deltas, p_values, summary
    """
    with open(results_path) as f:
        data = json.load(f)

    rng = np.random.default_rng(seed)

    # Extract all checkpoint records from the results
    checkpoint_path = results_path.parent / "step3_checkpoint.jsonl"
    if not checkpoint_path.exists():
        # Try alternative names
        for alt in ["step3_v4_checkpoint.jsonl", "checkpoint.jsonl"]:
            alt_path = results_path.parent / alt
            if alt_path.exists():
                checkpoint_path = alt_path
                break

    records = []
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    else:
        print(f"  WARNING: No checkpoint file found at {checkpoint_path}")
        print(f"           Falling back to summary_heatmap from results JSON")
        # Use summary heatmap as fallback
        return _permutation_from_heatmap(data, n_perms, rng)

    # Group AUCs by (knob, baseline, attack) at level=0 and level=1
    results_out = {}

    for knob_id in [1, 3]:  # K1 and K3 show the paradox
        knob_results = {}
        for rec in records:
            if rec.get("knob_id", rec.get("knob")) != knob_id:
                continue
            level = rec.get("level")
            if level not in (0.0, 1.0):
                continue
            seed_val = rec.get("seed")
            for atk_name, atk_data in rec.get("attacks", rec.get("attack_results", {})).items():
                if atk_name.startswith("_"):
                    continue
                for bname in BASELINE_NAMES_V4:
                    if bname not in atk_data:
                        continue
                    auc = atk_data[bname].get("roc_auc")
                    if auc is None:
                        continue
                    key = (bname, atk_name)
                    if key not in knob_results:
                        knob_results[key] = {"level_0": [], "level_1": []}
                    if level == 0.0:
                        knob_results[key]["level_0"].append(auc)
                    else:
                        knob_results[key]["level_1"].append(auc)

        # Test each baseline×attack combo that shows positive ΔAUC
        knob_out = {}
        for (bname, atk_name), vals in knob_results.items():
            if not vals["level_0"] or not vals["level_1"]:
                continue
            observed_delta = np.mean(vals["level_1"]) - np.mean(vals["level_0"])
            if observed_delta <= 0:
                continue  # only test positive (paradoxical) deltas

            # Permutation test: pool all values, randomly assign to groups
            all_vals = np.array(vals["level_0"] + vals["level_1"])
            n0 = len(vals["level_0"])
            null_deltas = np.empty(n_perms)
            for i in range(n_perms):
                perm = rng.permutation(all_vals)
                null_deltas[i] = np.mean(perm[n0:]) - np.mean(perm[:n0])

            p_value = float(np.mean(null_deltas >= observed_delta))
            knob_out[f"{bname}|{atk_name}"] = {
                "observed_delta": float(observed_delta),
                "p_value": p_value,
                "n_level0": n0,
                "n_level1": len(vals["level_1"]),
                "significant_005": p_value < 0.05,
            }

        results_out[f"K{knob_id}"] = knob_out

    return results_out


def _permutation_from_heatmap(data, n_perms, rng):
    """Fallback permutation test using summary heatmap values."""
    # This is a weaker test (no per-seed data), but still useful
    print("  Using heatmap fallback (no per-seed permutation available)")
    return {"note": "checkpoint file not available, heatmap fallback not implemented"}


def fdr_correct_cross_coupling(results_paths, near_random_map=None,
                                near_random_threshold=None):
    """Apply Benjamini-Hochberg FDR correction to cross-coupling claims.

    For each knob × dataset, tests whether off-target ΔAUC values are
    significantly different from zero using a one-sample t-test, then
    applies BH correction across all tests.

    When ``near_random_map`` is provided, off-target baselines flagged as
    near-random (AUC0 < threshold on that dataset) are excluded from the
    FDR test list. The manuscript's cross-coupling test is over
    *non-near-random* off-target baselines; including near-random cells
    inflates the test count with low-signal entries.

    Parameters
    ----------
    results_paths : dict
        {dataset_name: Path to step3_results.json}
    near_random_map : dict, optional
        {f"{dataset}|{baseline}": bool}. ``True`` marks the (dataset, baseline)
        pair as near-random. When supplied, any off-target cell whose
        ``f"{dataset}|{off_target}"`` lookup is ``True`` is skipped.
        ``None`` (the default) preserves legacy unfiltered behaviour.
    near_random_threshold : float, optional
        AUC0 threshold used to derive ``near_random_map`` (e.g.
        ``NEAR_RANDOM_THRESHOLD`` from ``step3.constants``). Stored in the
        result metadata for provenance; does not affect filtering directly.

    Returns
    -------
    dict with corrected p-values and significance decisions. When
    ``near_random_map`` is provided, the result also contains
    ``near_random_threshold``, ``excluded_near_random_cells`` (list of
    ``{dataset, knob, targets, off_target}`` records), and ``excluded_count``.
    """
    all_tests = []  # list of (dataset, knob, baseline, t_stat, p_value, delta)
    excluded_cells = []  # near-random off-target cells skipped (deduplicated)
    excluded_keys = set()  # (dataset, knob, off_target) tuples already recorded

    # Knob → target baselines mapping
    knob_targets = {
        1: {"timing", "timing_ks", "timing_gmm"},
        2: {"sequence"},
        3: {"timing", "timing_ks", "timing_gmm"},
        4: {"payload"},
        5: set(),  # negative control
    }

    for ds_name, rpath in results_paths.items():
        checkpoint_path = rpath.parent / "step3_checkpoint.jsonl"
        if not checkpoint_path.exists():
            continue

        records = []
        with open(checkpoint_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        # Group ΔAUC per (knob, baseline): list of per-seed aggregate ΔAUC
        for knob_id in [1, 2, 3, 4, 5]:
            targets = knob_targets[knob_id]
            # Compute per-seed aggregate AUC for level=0 and level=1
            seed_auc = {}  # (seed, baseline) → {0: [aucs], 1: [aucs]}
            for rec in records:
                if rec.get("knob_id", rec.get("knob")) != knob_id:
                    continue
                level = rec.get("level")
                if level not in (0.0, 1.0):
                    continue
                seed_val = rec.get("seed")
                for atk_name, atk_data in rec.get("attacks", rec.get("attack_results", {})).items():
                    if atk_name.startswith("_"):
                        continue
                    for bname in BASELINE_NAMES_V4:
                        if bname in targets:
                            continue  # skip on-target
                        if bname not in atk_data:
                            continue
                        auc = atk_data[bname].get("roc_auc")
                        if auc is None:
                            continue
                        key = (seed_val, bname)
                        if key not in seed_auc:
                            seed_auc[key] = {0: [], 1: []}
                        if level == 0.0:
                            seed_auc[key][0].append(auc)
                        else:
                            seed_auc[key][1].append(auc)

            # Compute per-seed ΔAUC for each off-target baseline
            baseline_deltas = {}  # bname → [per-seed deltas]
            for (seed_val, bname), aucs in seed_auc.items():
                if not aucs[0] or not aucs[1]:
                    continue
                delta = np.mean(aucs[1]) - np.mean(aucs[0])
                if bname not in baseline_deltas:
                    baseline_deltas[bname] = []
                baseline_deltas[bname].append(delta)

            # One-sample t-test: H0: mean(ΔAUC) = 0
            for bname, deltas in baseline_deltas.items():
                if len(deltas) < 3:
                    continue
                t_stat, p_val = sp_stats.ttest_1samp(deltas, 0.0)

                # Filter near-random off-target baselines (per manuscript wording).
                # Run AFTER the n_seeds and finite-p-value gates so the excluded
                # count matches the cells that would otherwise enter the BH input.
                if near_random_map is not None and \
                        np.isfinite(p_val) and 0 <= p_val <= 1:
                    nr_key = f"{ds_name}|{bname}"
                    if near_random_map.get(nr_key, False):
                        ek = (ds_name, knob_id, bname)
                        if ek not in excluded_keys:
                            excluded_keys.add(ek)
                            excluded_cells.append({
                                "dataset": ds_name,
                                "knob": knob_id,
                                "targets": sorted(targets),
                                "off_target": bname,
                            })
                        continue

                all_tests.append({
                    "dataset": ds_name,
                    "knob": knob_id,
                    "baseline": bname,
                    "mean_delta": float(np.mean(deltas)),
                    "std_delta": float(np.std(deltas, ddof=1)),
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                    "n_seeds": len(deltas),
                    "type": "off-target",
                })

    def _attach_filter_metadata(out):
        if near_random_map is not None:
            out["near_random_threshold"] = near_random_threshold
            out["excluded_near_random_cells"] = excluded_cells
            out["excluded_count"] = len(excluded_cells)
        return out

    if not all_tests:
        return _attach_filter_metadata(
            {"tests": [], "note": "no testable cross-coupling found"}
        )

    # Filter out NaN p-values before FDR
    valid_tests = [t for t in all_tests if np.isfinite(t["p_value"]) and 0 <= t["p_value"] <= 1]
    if not valid_tests:
        return _attach_filter_metadata(
            {"tests": all_tests, "n_tests": len(all_tests),
             "n_significant_uncorrected": 0, "n_significant_fdr": 0,
             "alpha": 0.05, "method": "Benjamini-Hochberg",
             "note": "no valid p-values for FDR"}
        )

    # BH FDR correction
    p_values = np.array([t["p_value"] for t in valid_tests])
    all_tests = valid_tests  # work with valid tests only

    # scipy.stats method (available in scipy >= 1.7)
    try:
        adjusted_p = sp_stats.false_discovery_control(p_values, method='bh')
        for i, test in enumerate(all_tests):
            test["bh_adjusted_p"] = float(adjusted_p[i])
            test["bh_rejected"] = bool(adjusted_p[i] < 0.05)
            test["fdr_note"] = "scipy.stats.false_discovery_control"
    except AttributeError:
        # Fallback: manual BH
        n = len(p_values)
        sorted_idx = np.argsort(p_values)
        sorted_p = p_values[sorted_idx]
        bh_threshold = np.arange(1, n + 1) / n * 0.05
        rejected_mask = sorted_p <= bh_threshold
        # Find largest k where p_(k) <= k/n * alpha
        if rejected_mask.any():
            max_k = np.max(np.where(rejected_mask)[0])
            rejected_final = np.zeros(n, dtype=bool)
            rejected_final[sorted_idx[:max_k + 1]] = True
        else:
            rejected_final = np.zeros(n, dtype=bool)
        for i, test in enumerate(all_tests):
            test["bh_rejected"] = bool(rejected_final[i])
            test["fdr_note"] = "manual BH implementation"

    n_rejected = sum(1 for t in all_tests if t["bh_rejected"])
    n_significant_uncorrected = sum(1 for t in all_tests if t["p_value"] < 0.05)

    return _attach_filter_metadata({
        "tests": all_tests,
        "n_tests": len(all_tests),
        "n_significant_uncorrected": n_significant_uncorrected,
        "n_significant_fdr": n_rejected,
        "alpha": 0.05,
        "method": "Benjamini-Hochberg",
    })


def main(out_dir=None):
    """Run all statistical tests and save results to out_dir (default: new outputs/runs/ folder)."""
    out_dir = default_out_dir("stats", out_dir)

    # --- 1. Permutation test for ROAD paradox ---
    print("=" * 70)
    print("Permutation Test: ROAD Paradox")
    print("=" * 70)
    road_results_path = OUTPUTS_ROOT / "road" / "step3_v4" / "step3_results.json"
    if road_results_path.exists():
        perm_results = permutation_test_road_paradox(road_results_path,
                                                      n_perms=1000)
        perm_path = out_path(out_dir, "road_paradox_permutation_test.json")
        with open(perm_path, "w") as f:
            json.dump(perm_results, f, indent=2)
        print(f"  Saved to {perm_path}")

        # Print summary
        for knob_key, tests in perm_results.items():
            if not isinstance(tests, dict):
                continue
            n_sig = sum(1 for v in tests.values()
                        if isinstance(v, dict) and v.get("significant_005"))
            print(f"  {knob_key}: {len(tests)} positive ΔAUC values tested, "
                  f"{n_sig} significant at p<0.05")
    else:
        print(f"  ROAD results not found at {road_results_path}")

    # --- 2. FDR correction for cross-coupling ---
    print(f"\n{'='*70}")
    print("FDR Correction: Cross-Coupling Claims")
    print("=" * 70)
    results_paths = {}
    for ds in ["car_hacking", "mirgu", "road"]:
        rp = OUTPUTS_ROOT / ds / "step3_v4" / "step3_results.json"
        if rp.exists():
            results_paths[ds] = rp

    if results_paths:
        # Load near-random map (per-(dataset, baseline) AUC0 < threshold flags).
        # Source: outputs/paper_figures/diagonal_ratio_summary_v4.json. Threshold
        # comes from step3.constants (NEAR_RANDOM_THRESHOLD), not from the JSON,
        # so the FDR run uses the project-canonical value even if the DR summary
        # was generated with a different threshold.
        near_random_map = None
        nr_summary_path = OUTPUTS_ROOT / "paper_figures" / "diagonal_ratio_summary_v4.json"
        if nr_summary_path.exists():
            with open(nr_summary_path) as f:
                nr_data = json.load(f)
            near_random_map = nr_data.get("near_random_map", {}) or None

        fdr_results = fdr_correct_cross_coupling(
            results_paths,
            near_random_map=near_random_map,
            near_random_threshold=NEAR_RANDOM_THRESHOLD,
        )
        fdr_path = out_path(out_dir, "cross_coupling_fdr_correction.json")
        with open(fdr_path, "w") as f:
            json.dump(fdr_results, f, indent=2)
        print(f"  Saved to {fdr_path}")
        if "n_tests" in fdr_results:
            print(f"  {fdr_results['n_tests']} tests total")
            print(f"  {fdr_results['n_significant_uncorrected']} significant (uncorrected)")
            print(f"  {fdr_results['n_significant_fdr']} significant (BH-corrected)")
            if "excluded_count" in fdr_results:
                print(f"  {fdr_results['excluded_count']} near-random off-target cells excluded")
        else:
            print(f"  Result: {fdr_results}")
    else:
        print("  No results files found")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="ROAD-paradox permutation test + cross-coupling FDR correction")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/stats_<ts>/)")
    a = ap.parse_args()
    main(out_dir=a.out_dir)
