"""
Step 3 — Shared Data Utilities
===============================

Common data loading and curve extraction helpers used by main.py and
analysis.py.  Eliminates the triple-nested loop duplication.

Consumed by: main.py, analysis.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from step3.constants import (
    BASELINE_NAMES_V3, DEFAULT_LEVELS,
    DATASET_NAMES, DATASET_DIRS, DATASET_DIRS_V4,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_all_results(v4=False, paths=None):
    """Load Step 3 results JSON for all three datasets.

    Parameters
    ----------
    v4 : bool
        If True, load from step3_v4/ directories.
    paths : dict or None
        Explicit ``{ds_key: step3_results.json}`` inputs. When supplied, only listed
        datasets are loaded and missing files are errors. ``None`` selects the
        independent archived-review mode; explicit and archived inputs never mix.

    Returns
    -------
    dict : {ds_key: parsed_json, ...}
    """
    dirs = DATASET_DIRS_V4 if v4 else DATASET_DIRS
    explicit = paths is not None
    paths = {k: Path(v) for k, v in (paths or {}).items()}
    if explicit and (not paths or set(paths).difference(DATASET_NAMES)):
        raise ValueError(f"Explicit result paths must name one or more datasets in {list(DATASET_NAMES)}")
    all_data = {}
    for ds_key in DATASET_NAMES:
        if explicit and ds_key not in paths:
            continue
        fpath = paths.get(ds_key, dirs[ds_key] / "step3_results.json")
        if not fpath.exists():
            if explicit:
                raise FileNotFoundError(f"Explicit {ds_key} result input does not exist: {fpath}")
            print(f"  [SKIP] {fpath} not found")
            continue
        with open(fpath, encoding="utf-8") as f:
            all_data[ds_key] = json.load(f)
    return all_data


def seeds_in_results(ds_results):
    """Seeds recorded for one dataset's step3_results.json (``_metadata.random_seeds``; fallback: the
    seed keys present under results/<knob>/levels/<level>/seeds)."""
    meta = ds_results.get("_metadata", {}) or {}
    seeds = meta.get("random_seeds") or meta.get("seeds")
    if seeds:
        return [int(s) for s in seeds]
    found = set()
    for knob_data in ds_results.get("results", {}).values():
        for lv_data in knob_data.get("levels", {}).values():
            found.update(int(s) for s in lv_data.get("seeds", {}))
    return sorted(found)


def level0_auc(curves, ds_key, baseline):
    """Level-0 values of *baseline*'s mean curve on *ds_key*, one per knob that has the curve."""
    vals = []
    for knob_id in curves.get(ds_key, {}):
        c = curves[ds_key][knob_id].get(baseline, {})
        if c.get("mean_auc"):
            vals.append(float(c["mean_auc"][0]))
    return vals


def near_random_map(curves, baselines, datasets=None, threshold=None):
    """``{(ds, baseline): bool}`` -- near-random when the mean over knobs of the level-0 AUC is below
    *threshold* (``NEAR_RANDOM_THRESHOLD``); ``True`` when the probe has no curve (archived rule,
    shared by gen_v4_summary_table / gen_v4_paper_figures / the DR estimator's NR map)."""
    from step3.constants import NEAR_RANDOM_THRESHOLD
    threshold = NEAR_RANDOM_THRESHOLD if threshold is None else threshold
    datasets = list(datasets) if datasets is not None else list(curves)
    nr_map = {}
    for ds_key in datasets:
        if ds_key not in curves:
            continue
        for bl in baselines:
            vals = level0_auc(curves, ds_key, bl)
            nr_map[(ds_key, bl)] = (np.mean(vals) < threshold) if vals else True
    return nr_map


def build_rep_auc0_table(curves, baselines, datasets=None):
    """Representative AUC0 table ``{ds: {baseline: {"mean_auc": 4-dp mean over knobs of the level-0
    value, "n_knobs": count}}}`` -- the Step-3 scope used by the manuscript's AUC0 table and the NR
    map (not the Step-2 all-attack means)."""
    datasets = list(datasets) if datasets is not None else list(curves)
    table = {}
    for ds_key in datasets:
        table[ds_key] = {}
        if ds_key not in curves:
            continue
        for bl in baselines:
            vals = level0_auc(curves, ds_key, bl)
            if vals:
                table[ds_key][bl] = {"mean_auc": round(float(np.mean(vals)), 4), "n_knobs": len(vals)}
            else:
                table[ds_key][bl] = {"mean_auc": None, "n_knobs": 0}
    return table


# ---------------------------------------------------------------------------
# Raw metric collection (shared inner loop)
# ---------------------------------------------------------------------------
def _collect_metric_values(knob_data, bl, levels, metric="roc_auc"):
    """Collect raw (level, seed_key, attack_name, metric_value) tuples.

    This eliminates the triple-nested iteration over levels → seeds →
    attacks that was duplicated across extract_curves, extract_per_seed_curves,
    and extract_per_attack_curves.

    Parameters
    ----------
    knob_data : dict
        From results[knob_id], has key "levels" → {lv_key → {seeds → ...}}.
    bl : str
        Baseline name.
    levels : list[float]
        Degradation levels to iterate.
    metric : str
        Metric key (default "roc_auc").

    Returns
    -------
    list[tuple] : [(level, seed_key, attack_name, value), ...]
    """
    records = []
    for lv in levels:
        lv_key = str(lv)
        if lv_key not in knob_data.get("levels", {}):
            continue
        for seed_key, attacks in knob_data["levels"][lv_key].get("seeds", {}).items():
            for atk_name, bl_scores in attacks.items():
                if bl in bl_scores:
                    v = bl_scores[bl].get(metric)
                    if v is not None:
                        value = float(v)
                        if not np.isfinite(value):
                            raise ValueError(f"Non-finite {metric} at level={lv}, seed={seed_key}, "
                                             f"attack={atk_name}, probe={bl}: {v!r}")
                        records.append((lv, seed_key, atk_name, value))
    return records


# ---------------------------------------------------------------------------
# Curve extraction (three aggregation modes)
# ---------------------------------------------------------------------------
def extract_curves(data, baselines=None, levels=None, metric="roc_auc"):
    """Extract per-dataset per-knob per-baseline mean curves.

    Averages across seeds first (per attack), then across attacks.

    Returns
    -------
    dict : ds → knob_id → baseline → {levels, mean_auc, per_attack}
    """
    baselines = baselines or BASELINE_NAMES_V3
    levels = levels or DEFAULT_LEVELS
    curves = {}
    for ds_key, ds_results in data.items():
        curves[ds_key] = {}
        for knob_id, knob_data in ds_results["results"].items():
            curves[ds_key][knob_id] = {}
            for bl in baselines:
                raw = _collect_metric_values(knob_data, bl, levels, metric)
                if not raw:
                    curves[ds_key][knob_id][bl] = {
                        "levels": [], "mean_auc": [], "per_attack": {},
                    }
                    continue

                # Group by (level, attack) → [values across seeds]
                by_lv_atk = defaultdict(list)
                for lv, sk, atk, val in raw:
                    by_lv_atk[(lv, atk)].append(val)

                # Per-attack: mean across seeds per level
                per_attack = defaultdict(list)
                # Overall: mean across seeds-then-attacks per level
                lv_means = {}
                for (lv, atk), vals in by_lv_atk.items():
                    per_attack[atk].append((lv, np.mean(vals)))
                    lv_means.setdefault(lv, []).append(np.mean(vals))

                sorted_levels = sorted(lv_means.keys())
                mean_auc = [np.mean(lv_means[lv]) for lv in sorted_levels]

                # Sort per-attack by level
                pa_sorted = {
                    atk: [v for _, v in sorted(pts)]
                    for atk, pts in per_attack.items()
                }

                curves[ds_key][knob_id][bl] = {
                    "levels": sorted_levels,
                    "mean_auc": mean_auc,
                    "per_attack": pa_sorted,
                }
    return curves


def extract_per_seed_curves(data, baselines=None, levels=None, metric="roc_auc"):
    """Extract per-seed degradation curves (NOT averaged across seeds).

    Returns
    -------
    dict : ds → knob_id → baseline → seed_key → {levels, mean_auc}
    """
    baselines = baselines or BASELINE_NAMES_V3
    levels = levels or DEFAULT_LEVELS
    per_seed = {}
    for ds_key, ds_results in data.items():
        per_seed[ds_key] = {}
        for knob_id, knob_data in ds_results["results"].items():
            per_seed[ds_key][knob_id] = {}
            for bl in baselines:
                raw = _collect_metric_values(knob_data, bl, levels, metric)
                seed_curves = {}

                # Group by (level, seed) → [attack values]
                by_lv_seed = defaultdict(list)
                for lv, sk, atk, val in raw:
                    by_lv_seed[(lv, sk)].append(val)

                # Group by seed → [(level, mean_across_attacks)]
                seed_points = defaultdict(list)
                for (lv, sk), vals in by_lv_seed.items():
                    seed_points[sk].append((lv, float(np.mean(vals))))

                for sk, pts in seed_points.items():
                    pts.sort()
                    seed_curves[sk] = {
                        "levels": [p[0] for p in pts],
                        "mean_auc": [p[1] for p in pts],
                    }

                per_seed[ds_key][knob_id][bl] = seed_curves
    return per_seed


def extract_per_attack_curves(data, baselines=None, levels=None, metric="roc_auc"):
    """Extract per-attack degradation curves (averaged across seeds).

    Returns
    -------
    dict : ds → knob_id → baseline → attack_name → {levels, mean_auc, auc0}
    """
    baselines = baselines or BASELINE_NAMES_V3
    levels = levels or DEFAULT_LEVELS
    per_atk = {}
    for ds_key, ds_results in data.items():
        per_atk[ds_key] = {}
        for knob_id, knob_data in ds_results["results"].items():
            per_atk[ds_key][knob_id] = {}
            for bl in baselines:
                raw = _collect_metric_values(knob_data, bl, levels, metric)
                atk_curves = {}

                # Group by (level, attack) → [seed values]
                by_lv_atk = defaultdict(list)
                for lv, sk, atk, val in raw:
                    by_lv_atk[(lv, atk)].append(val)

                # Group by attack → [(level, mean_across_seeds)]
                atk_points = defaultdict(list)
                for (lv, atk), vals in by_lv_atk.items():
                    atk_points[atk].append((lv, float(np.mean(vals))))

                for atk, pts in atk_points.items():
                    pts.sort()
                    mean_auc = [p[1] for p in pts]
                    atk_curves[atk] = {
                        "levels": [p[0] for p in pts],
                        "mean_auc": mean_auc,
                        "auc0": mean_auc[0] if mean_auc else float("nan"),
                    }

                per_atk[ds_key][knob_id][bl] = atk_curves
    return per_atk


# ---------------------------------------------------------------------------
# Structured results builder (from flat checkpoint records)
# ---------------------------------------------------------------------------
def build_structured_results(records):
    """Convert flat checkpoint records to nested structure.

    Parameters
    ----------
    records : list[dict]
        Each has knob_id, knob_name, level, seed, attacks.

    Returns
    -------
    dict : knob_id → {knob_name, levels: {lv_key → {seeds: {seed_key → attacks}}}}
    """
    structured = {}
    for rec in records:
        kid = rec["knob_id"]
        kname = rec["knob_name"]
        lvl = rec["level"]
        sd = rec["seed"]

        if kid not in structured:
            structured[kid] = {"knob_name": kname, "levels": {}}
        lvl_key = str(lvl)
        if lvl_key not in structured[kid]["levels"]:
            structured[kid]["levels"][lvl_key] = {"seeds": {}}
        structured[kid]["levels"][lvl_key]["seeds"][str(sd)] = rec["attacks"]

    return structured
