"""
Step 3: Ablation Scaffold — Experiment Runner
==============================================

Systematically degrades CAN bus traffic fidelity along 5 knob dimensions,
trains IDS baselines on degraded benign data, and evaluates on real attack
data.  This is the paper's core contribution: quantifying which fidelity
dimensions matter for IDS evaluation.

Knobs:
    1  timing_jitter               — add Gaussian noise to per-ID IATs
    2  id_scheduling_permutation   — shuffle frame ordering within time windows
    3  burst_ablation              — spread intra-burst IATs (MIRGU/ROAD only)
    4  payload_degradation         — randomise payload bytes
    5  cross_signal_decorrelation  — destroy temporal payload correlations

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/run.py --dataset car_hacking --step 3
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/run.py --dataset car_hacking --step 3 --knobs 1 4 --levels 0.0 0.5 1.0
"""

import os
import sys
import json
import math
import time as time_module
import warnings
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.main import (
    TimingIDS, TimingKSIDS, TimingGMMIDS,
    SequenceIDS, PayloadIDS, HybridIDS,
    HybridTimingIDS, HybridFrequencyIDS, HybridPayloadIDS,
    PayloadPercentileIDS,
    evaluate_scores, WINDOW_SIZE,
    detect_recording_gaps, build_gap_exclusion_mask,
    TRAIN_BENIGN_FRACTION,
    rebase_attack_timestamps,
)
from step2.utils import load_file_arrays, load_benign_arrays, validate_frame_arrays

from step3.knobs import (
    apply_timing_jitter,
    apply_id_permutation,
    apply_burst_ablation,
    apply_payload_degradation,
    apply_cross_signal_decorrelation,
)
from step3.utils import (
    step3_output_dir, get_representative_attacks,
    load_checkpoint, append_checkpoint, clean_json,
    get_attack_category, attack_subset_hash, checkpoint_path,
)
from step3.checkpoint import (  # path-based checkpoint core (audit 2026-09-24)
    load_checkpoint_file, append_checkpoint_file, record_key, compare_records,
)
from core.paths import new_run_dir, guard_write, out_path  # frozen-archive guard + run folders
from step3.rng import load_profile, make_rng  # RNG key rules + provenance profiles (audit 2026-09-24)
from step3.manifest import build_run_manifest, incompatible_fields, load_manifest, parsed_array_identity
from step3.constants import (
    DEFAULT_LEVELS, DEFAULT_SEEDS, DEFAULT_SEEDS_V4, ROAD_SEEDS_V4,
    BASELINE_NAMES_V3, BASELINE_NAMES_V4,
    KNOB_DEFINITIONS, KNOB_APPLICABILITY, KNOB_NAMES,
)
from step3.data_utils import build_structured_results


# ============================================================================
# Core: degrade training data with one knob
# ============================================================================
def degrade_training_data(knob_id, train_ts, train_ids, train_dlcs, train_pay,
                          level, rng):
    """Apply a single knob at a given level to training numpy arrays.

    Returns (deg_ts, deg_ids, deg_dlcs, deg_pay).
    All arrays are *copies* — originals are never mutated.
    """
    if knob_id == 1:
        deg_ts = apply_timing_jitter(train_ts, train_ids, level, rng)
        return deg_ts, train_ids.copy(), train_dlcs.copy(), train_pay.copy()

    elif knob_id == 2:
        return apply_id_permutation(train_ts, train_ids, train_dlcs,
                                    train_pay, level, rng)

    elif knob_id == 3:
        deg_ts = apply_burst_ablation(train_ts, train_ids, level, rng)
        return deg_ts, train_ids.copy(), train_dlcs.copy(), train_pay.copy()

    elif knob_id == 4:
        deg_pay = apply_payload_degradation(train_pay, level, rng)
        return train_ts.copy(), train_ids.copy(), train_dlcs.copy(), deg_pay

    elif knob_id == 5:
        deg_pay = apply_cross_signal_decorrelation(train_pay, train_ids,
                                                    level, rng)
        return train_ts.copy(), train_ids.copy(), train_dlcs.copy(), deg_pay

    else:
        raise ValueError(f"Unknown knob_id: {knob_id}")


# ============================================================================
# Core: train baselines on given data
# ============================================================================
def train_all_baselines(train_ts, train_ids, train_pay, seed, v4=False,
                        baseline_names=None, hybrid_features=None):
    """Fit the existing four/v4 ten probes, optionally a named subset.

    The default order, classes, settings and fit arguments are unchanged.
    Follow-up controls can omit probes whose effective inputs are unchanged.
    """
    hybrid_kwargs = {"window_size": WINDOW_SIZE, "random_state": seed}
    timing_args = (train_ts, train_ids)
    payload_args = (train_ids, train_pay)
    hybrid_args = (train_ts, train_ids, train_pay)
    specifications = {
        "timing": (TimingIDS, {}, timing_args),
        "sequence": (SequenceIDS, {}, (train_ids,)),
        "payload": (PayloadIDS, {}, payload_args),
        "hybrid": (HybridIDS, hybrid_kwargs, hybrid_args),
        "hybrid_timing": (HybridTimingIDS, hybrid_kwargs, hybrid_args),
        "hybrid_frequency": (HybridFrequencyIDS, hybrid_kwargs, hybrid_args),
        "hybrid_payload": (HybridPayloadIDS, hybrid_kwargs, hybrid_args),
        "payload_pct": (PayloadPercentileIDS, {}, payload_args),
        "timing_ks": (TimingKSIDS, {}, timing_args),
        "timing_gmm": (TimingGMMIDS, {}, timing_args),
    }
    available = BASELINE_NAMES_V4 if v4 else BASELINE_NAMES_V3
    selected = set(available if baseline_names is None else baseline_names)
    if selected.difference(available):
        raise ValueError(f"Unavailable baselines: {sorted(selected.difference(available))}")
    models = {}
    for name in available:
        if name in selected:
            model_class, kwargs, fit_args = specifications[name]
            model = model_class(**kwargs)
            if name.startswith("hybrid") and hybrid_features is not None:
                model.fit(*fit_args, window_features=hybrid_features)
            else:
                model.fit(*fit_args)
            models[name] = model
    return models


# ============================================================================
# Core: score with a trained model
# ============================================================================
def score_model(baseline_name, model, test_ts, test_ids, test_pay):
    """Score test data with a trained model."""
    if baseline_name in ("timing", "timing_ks", "timing_gmm"):
        return model.score(test_ts, test_ids)
    elif baseline_name == "sequence":
        return model.score(test_ids)
    elif baseline_name in ("payload", "payload_pct"):
        return model.score(test_ids, test_pay)
    elif baseline_name.startswith("hybrid"):
        return model.score(test_ts, test_ids, test_pay)
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")


# ============================================================================
# v4: category-stratified aggregation
# ============================================================================
def compute_v4_category_aggregates(all_records, baseline_names, weighting="frame"):
    """Category-stratified aggregation for v4 checkpoint records.

    weighting (audit 2026-09-24, ASM-01): "frame" (default, the corrected per-attack frame
    weighting introduced by the 2026-04-17 C1 fix) or "legacy_category" (the even-per-category
    weighting of commit d304479 that produced the archived step3_results.json
    ``v4_aggregates.weighted_mean_curves`` blocks; kept so the archive can be reproduced).

    Reads ``_category`` and ``_n_attack_frames`` metadata injected into each
    attack entry of v4 checkpoint records.

    Returns
    -------
    dict with three keys:
      per_category_curves  : {knob_key: {baseline: {category: [{level, mean, std, n_attacks}]}}}
      weighted_mean_curves : {knob_key: {baseline: [{level, mean, std}]}}
      category_heatmap     : {knob_key: {baseline: {category: delta}}}
    """
    from collections import defaultdict

    # --- 1. Build structured dict: knob -> level -> seed -> attacks ----------
    structured = {}
    for rec in all_records:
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

    # --- 2. Compute per-category and weighted-mean curves --------------------
    per_category_curves = {}
    weighted_mean_curves = {}

    for kid, kdata in sorted(structured.items()):
        kname = kdata["knob_name"]
        knob_key = f"knob_{kid}_{kname}"

        cat_curves = {bname: defaultdict(list) for bname in baseline_names}
        wt_curves = {bname: [] for bname in baseline_names}

        sorted_levels = sorted(kdata["levels"].keys(), key=float)

        for lvl_key in sorted_levels:
            seed_data = kdata["levels"][lvl_key]["seeds"]

            for bname in baseline_names:
                # Collect per-seed data
                cat_seed_means = defaultdict(list)   # category -> [seed_mean]
                weighted_seed_means = []             # [weighted_mean per seed]

                for sd_key, attacks in seed_data.items():
                    # Group AUCs by category within this seed
                    cat_aucs = defaultdict(list)      # category -> [auc]
                    cat_frames = defaultdict(int)      # category -> total_frames
                    atk_auc_frames = []                # [(auc, n_frames)] for weighted mean

                    for atk_name, atk_metrics in attacks.items():
                        cat = atk_metrics.get("_category", "uncategorized")
                        n_frames = atk_metrics.get("_n_attack_frames", 0)
                        v = atk_metrics.get(bname, {})
                        if isinstance(v, dict):
                            auc = v.get("roc_auc")
                        else:
                            continue  # skip metadata keys that aren't dicts
                        if auc is not None and isinstance(auc, (int, float)) and not math.isnan(auc):
                            cat_aucs[cat].append(auc)
                            cat_frames[cat] += n_frames
                            atk_auc_frames.append((auc, n_frames))

                    # Per-category seed mean
                    for cat, aucs in cat_aucs.items():
                        if aucs:
                            cat_seed_means[cat].append(np.mean(aucs))

                    # Weighted seed mean (across all attacks, weighted by
                    # actual per-attack frame counts)
                    if weighting == "legacy_category" and atk_auc_frames:
                        # Verbatim d304479 rule: category frames spread evenly over its attacks
                        total_frames = sum(cat_frames.values())
                        if total_frames > 0:
                            w_sum = 0.0
                            for cat, aucs in cat_aucs.items():
                                for auc_val in aucs:
                                    n_atk_in_cat = len(aucs)
                                    per_atk_frames = cat_frames[cat] / n_atk_in_cat if n_atk_in_cat else 0
                                    w_sum += auc_val * per_atk_frames
                            weighted_seed_means.append(w_sum / total_frames)
                        else:
                            all_aucs = [a for aucs in cat_aucs.values() for a in aucs]
                            if all_aucs:
                                weighted_seed_means.append(np.mean(all_aucs))
                    elif atk_auc_frames:
                        w_sum = sum(auc * nf for auc, nf in atk_auc_frames)
                        total_f = sum(nf for _, nf in atk_auc_frames)
                        if total_f > 0:
                            weighted_seed_means.append(w_sum / total_f)
                        else:
                            all_aucs = [a for a, _ in atk_auc_frames]
                            weighted_seed_means.append(np.mean(all_aucs))
                    else:
                        # Fallback: simple mean if no frame counts
                        all_aucs = [a for aucs in cat_aucs.values() for a in aucs]
                        if all_aucs:
                            weighted_seed_means.append(np.mean(all_aucs))

                # Aggregate across seeds — per category
                for cat, seed_vals in cat_seed_means.items():
                    if seed_vals:
                        cat_curves[bname][cat].append({
                            "level": float(lvl_key),
                            "mean": round(float(np.mean(seed_vals)), 4),
                            "std": round(float(np.std(seed_vals)), 4),
                            "n_attacks": len(cat_aucs.get(cat, [])),
                        })

                # Aggregate across seeds — weighted mean
                if weighted_seed_means:
                    wt_curves[bname].append({
                        "level": float(lvl_key),
                        "mean": round(float(np.mean(weighted_seed_means)), 4),
                        "std": round(float(np.std(weighted_seed_means)), 4),
                    })

        # Convert defaultdicts to regular dicts for JSON
        per_category_curves[knob_key] = {
            bname: dict(cat_curves[bname]) for bname in baseline_names
        }
        weighted_mean_curves[knob_key] = wt_curves

    # --- 3. Category heatmap: delta from level=0 to level=max ---------------
    category_heatmap = {}
    for knob_key in per_category_curves:
        cat_drops = {}
        for bname in baseline_names:
            bname_cats = per_category_curves[knob_key].get(bname, {})
            cat_drops[bname] = {}
            for cat, curve in bname_cats.items():
                if len(curve) >= 2:
                    cat_drops[bname][cat] = round(curve[-1]["mean"] - curve[0]["mean"], 4)
                else:
                    cat_drops[bname][cat] = None
        category_heatmap[knob_key] = cat_drops

    return {
        "per_category_curves": per_category_curves,
        "weighted_mean_curves": weighted_mean_curves,
        "category_heatmap": category_heatmap,
    }


# ============================================================================
# Seeds (single source of truth for run.py and run_step3; audit 2026-09-24, CORE-01/V-01)
# ============================================================================
def resolve_seeds(config, v4, seeds=None):
    """Explicit seeds win; otherwise the dataset-aware defaults from step3/constants.py.

    v4: Car-Hacking / CAN-MIRGU use DEFAULT_SEEDS_V4 (ten seeds); ROAD uses ROAD_SEEDS_V4
    (five) because 7 of 10 baselines are near-random there (manuscript §3.5).
    """
    if seeds is not None:
        return list(seeds)
    if v4 and config.name == "road":
        return list(ROAD_SEEDS_V4)
    if v4:
        return list(DEFAULT_SEEDS_V4)
    return list(DEFAULT_SEEDS)


def _checkpoint_source(path):
    """Accept a run dir, an archived step3_v4 dir, or a checkpoint JSONL path."""
    p = Path(path)
    return p / "step3_checkpoint.jsonl" if p.is_dir() else p


# ============================================================================
# Assembly (shared by the sequential run, the parallel parent and assemble mode)
# ============================================================================
def assemble_results(config, all_records, v4, out_dir, requested, provenance, elapsed_total=0.0,
                     weighting="frame"):
    """Assemble step3_results.json from checkpoint records; writes into *out_dir*.

    ``_metadata`` describes the assembled records (levels, seeds, knobs, attacks, row counts),
    not the invocation; the invocation's arguments are kept under ``_metadata.requested``
    (audit 2026-09-24, A-06).
    """
    baseline_names = BASELINE_NAMES_V4 if v4 else BASELINE_NAMES_V3

    print(f"\n{'='*70}")
    print("Assembling final results...")

    # Structure: knob -> level -> seed -> {attacks}
    structured = build_structured_results(all_records)

    # Compute degradation curves (mean AUC across attacks, per baseline, per level)
    degradation_curves = {}
    n_attempted_total = 0
    n_valid_total = 0
    for kid, kdata in sorted(structured.items()):
        kname = kdata["knob_name"]
        curves = {bname: [] for bname in baseline_names}
        sorted_levels = sorted(kdata["levels"].keys(), key=float)
        for lvl_key in sorted_levels:
            seed_data = kdata["levels"][lvl_key]["seeds"]
            for bname in curves:
                # average across seeds, then across attacks
                seed_means = []
                for sd_key, attacks in seed_data.items():
                    aucs = []
                    for atk_name, bmetrics in attacks.items():
                        n_attempted_total += 1
                        v = bmetrics.get(bname, {}).get("roc_auc")
                        if v is not None and isinstance(v, (int, float)) and not math.isnan(v):
                            aucs.append(v)
                            n_valid_total += 1
                    if aucs:
                        seed_means.append(np.mean(aucs))
                if seed_means:
                    curves[bname].append({
                        "level": float(lvl_key),
                        "mean": round(float(np.mean(seed_means)), 4),
                        "std": round(float(np.std(seed_means)), 4),
                    })
        degradation_curves[f"knob_{kid}_{kname}"] = curves
    print(f"  Aggregation: {n_valid_total}/{n_attempted_total} AUC values valid")

    # Summary heatmap: AUC drop from level=0 to level=max
    summary_heatmap = {}
    for kid, kdata in sorted(structured.items()):
        kname = kdata["knob_name"]
        drops = {}
        for bname in baseline_names:
            curve = degradation_curves.get(f"knob_{kid}_{kname}", {}).get(bname, [])
            if len(curve) >= 2:
                auc_0 = curve[0]["mean"]
                auc_1 = curve[-1]["mean"]
                drops[bname] = round(auc_1 - auc_0, 4)
            else:
                drops[bname] = None
        summary_heatmap[f"knob_{kid}_{kname}"] = drops

    # v4: category-stratified aggregation
    v4_agg = None
    if v4:
        v4_agg = compute_v4_category_aggregates(all_records, baseline_names, weighting=weighting)

    # Metadata from the assembled records (not from the invocation)
    keys = {record_key(r) for r in all_records}
    attacks_seen = sorted({a for r in all_records for a in r.get("attacks", {}) if not a.startswith("_")})
    output = {
        "_metadata": {
            "dataset": config.display_name,
            "step": 3,
            "code_version": "v4.1 -- timestamp rebasing + CI fix",
            "degradation_levels": sorted({r["level"] for r in all_records}),
            "random_seeds": sorted({r["seed"] for r in all_records}),
            "knobs_run": sorted({r["knob_id"] for r in all_records}),
            "representative_attacks": attacks_seen,
            "elapsed_s": round(elapsed_total, 1),
            "n_combos": len(keys),
            "n_unique_keys": len(keys),
            "n_rows": len(all_records),
            "n_duplicate_rows": len(all_records) - len(keys),
            "requested": requested,
            "v4_aggregates_weighting": weighting if v4 else None,
            **provenance,
        },
        "knob_definitions": KNOB_DEFINITIONS,
        "results": structured,
        "degradation_curves": degradation_curves,
        "summary_heatmap": summary_heatmap,
    }

    if v4 and v4_agg is not None:
        output["v4_aggregates"] = v4_agg

    # Save results
    results_path = out_path(out_dir, "step3_results.json")
    with open(results_path, "w") as f:
        json.dump(clean_json(output), f, indent=2)
    print(f"  Results saved to: {results_path}")

    # ------------------------------------------------------------------
    # 7. Print summary tables
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"DEGRADATION CURVES -- {config.display_name}")
    print(f"{'='*70}")

    for kid in sorted(structured.keys()):
        kname = KNOB_NAMES[kid]
        print(f"\n  Knob {kid}: {kname}")
        curves = degradation_curves.get(f"knob_{kid}_{kname}", {})
        if not curves:
            continue
        # header
        first_bname = next((b for b in baseline_names
                            if curves.get(b)), None)
        if not first_bname:
            continue
        levels_str = [f"{c['level']:.2f}" for c in curves[first_bname]]
        bw = max(len(b) for b in baseline_names)  # column width
        print(f"    {'Baseline':{bw}s}  " + "  ".join(f"{l:>7s}" for l in levels_str))
        print(f"    {'-'*bw}  " + "  ".join("-" * 7 for _ in levels_str))
        for bname in baseline_names:
            vals = curves.get(bname, [])
            vals_str = [f"{v['mean']:.4f}" for v in vals]
            print(f"    {bname:{bw}s}  " + "  ".join(f"{v:>7s}" for v in vals_str))

    print(f"\n{'='*70}")
    print("SUMMARY HEATMAP (AUC drop: level=0 -> level=max)")
    print(f"{'='*70}")
    bw = max(len(b) for b in baseline_names)
    header = "  ".join(f"{b:>{bw}s}" for b in baseline_names)
    print(f"    {'Knob':35s}  {header}")
    print(f"    {'-'*35}  " + "  ".join("-" * bw for _ in baseline_names))
    for key in sorted(summary_heatmap.keys()):
        drops = summary_heatmap[key]
        vals = []
        for bname in baseline_names:
            v = drops.get(bname)
            vals.append(f"{v:+.4f}" if v is not None else "N/A".center(bw))
        print(f"    {key:35s}  " + "  ".join(f"{v:>{bw}s}" for v in vals))

    return output


# ============================================================================
# Main entry point
# ============================================================================
def run_step3(config, knobs=None, levels=None, seeds=None,
              attack_subset=None, output_subdir="step3", v4=False,
              checkpoint_seed=None, mode="fresh", run_dir=None,
              resume_from=None, compare_to=None, rng_profile="current"):
    """
    Run Step 3 ablation experiment for a dataset.

    Parameters
    ----------
    config         : DatasetConfig
    knobs          : list[int] or None   -- knob IDs to run (default: all applicable)
    levels         : list[float] or None -- degradation levels (default: [0,.25,.5,.75,1])
    seeds          : list[int] or None   -- random seeds (default: resolve_seeds(config, v4))
    attack_subset  : list[str] or None   -- attack type names (default: representative)
    output_subdir  : str                 -- kept for API compatibility (unused; see run_dir)
    v4             : bool -- include hybrid feature-group ablation variants
    checkpoint_seed : int or None -- write to per-seed checkpoint file (parallel mode)
    mode           : "fresh" | "resume" | "assemble"   (audit 2026-09-24, plan v2 §1.4)
        fresh    -- compute every requested cell; no checkpoint reuse; results, the checkpoint
                    and plots go to run_dir. With compare_to, every computed cell is diffed
                    against the reference checkpoint -> replay_report.json.
        resume   -- rows from resume_from (run dir or checkpoint file) count as done; the
                    archive is never reused implicitly.
        assemble -- no fits; assemble step3_results.json from resume_from (default: the
                    archived checkpoint, read-only) and from rows already in run_dir.
    run_dir        : Path or None -- output folder (default: new outputs/runs/... folder).
                    Writing into the frozen archive is refused by core.paths.
    resume_from    : Path or None -- run dir / checkpoint whose rows are reused or assembled
    compare_to     : Path or None -- reference checkpoint (file or step3_v4 dir) for fresh mode
    rng_profile    : "current" (default, new experiments) | "legacy" | "reconstruction" (per-cell
                    rule with evidence from configs/rng_reconstruction_2026-09.json) | a JSON path.
                    The rule and its evidence status are written into every checkpoint record.
    """
    if mode not in ("fresh", "resume", "assemble"):
        raise ValueError(f"mode must be fresh, resume or assemble; got {mode!r}")
    baseline_names = BASELINE_NAMES_V4 if v4 else BASELINE_NAMES_V3
    n_baselines = len(baseline_names)
    assert n_baselines == (10 if v4 else 4), (
        f"Expected {'10' if v4 else '4'} baselines, got {n_baselines}"
    )

    print("=" * 70)
    print(f"Step 3: Ablation -- {config.display_name}"
          f"{' [v4: ' + str(n_baselines) + ' baselines]' if v4 else ''}"
          f"  [mode={mode}]")
    print("=" * 70)
    t_global_start = time_module.time()

    # --- output folder: never the archived step3_v4 folder ---
    if run_dir is not None:
        out_dir = guard_write(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = new_run_dir("step3_v4" if v4 else "step3", dataset=config.name)
    archived_cp = checkpoint_path(config, v4=v4)          # read-only reference
    own_cp = out_dir / "step3_checkpoint.jsonl"
    write_cp = (out_dir / f"step3_checkpoint_seed{checkpoint_seed}.jsonl"
                if checkpoint_seed is not None else own_cp)
    resume_src = _checkpoint_source(resume_from) if resume_from else None
    compare_src = _checkpoint_source(compare_to) if compare_to else None
    if mode == "resume" and resume_src is not None and not Path(resume_src).is_file():
        raise FileNotFoundError(f"mode='resume': checkpoint source does not exist: {resume_src}")
    if mode == "fresh":
        # Reject before writing definitions or a new producer manifest. Otherwise
        # a failed fresh attempt could relabel old rows as the new implementation.
        candidates = dict.fromkeys((own_cp, write_cp) if checkpoint_seed is not None
                                   else out_dir.glob("step3_checkpoint*.jsonl"))
        for checkpoint in candidates:
            if checkpoint.exists() and checkpoint.stat().st_size:
                raise ValueError(f"mode='fresh' but {checkpoint} already holds checkpoint data; "
                                 f"use a new run directory or mode='resume' with its original identity")
    print(f"  Run dir: {out_dir}")

    # --- resolve parameters ---
    all_levels = levels if levels is not None else DEFAULT_LEVELS
    all_seeds = resolve_seeds(config, v4, seeds)

    # applicable knobs for this dataset
    applicable = [k for k in sorted(KNOB_APPLICABILITY.keys())
                  if config.name in KNOB_APPLICABILITY[k]]
    if knobs is not None:
        requested = [k for k in knobs if k in applicable]
        skipped_knobs = [k for k in knobs if k not in applicable]
        if skipped_knobs:
            print(f"  Knobs skipped (not applicable to {config.name}): {skipped_knobs}")
        all_knobs = requested
    else:
        all_knobs = applicable

    print(f"\n  Knobs:  {all_knobs}")
    print(f"  Levels: {all_levels}")
    print(f"  Seeds:  {all_seeds}")

    requested_args = {"knobs": knobs, "levels": levels, "seeds": seeds,
                      "attack_subset": attack_subset, "v4": v4}
    profile = load_profile(rng_profile)
    provenance = {"mode": mode, "run_dir": str(out_dir), "rng_profile": profile.name,
                  "resume_from": str(resume_src) if resume_src else None,
                  "compare_to": str(compare_src) if compare_src else None,
                  # Step 3 trains on the raw chronological split; the Step-2 timing_gap_mask is not
                  # applied here (see the gap-detection note below and src/step2/PROBES.md; CORE-05)
                  "gap_policy": "none",
                  "checkpoint_sources": []}

    # --- save knob definitions ---
    defs_path = out_path(out_dir, "knob_definitions.json")
    with open(defs_path, "w") as f:
        json.dump(clean_json(KNOB_DEFINITIONS), f, indent=2)

    # ------------------------------------------------------------------
    # assemble mode: no data loading, no fits
    # ------------------------------------------------------------------
    if mode == "assemble":
        sources = []
        if resume_src is not None:
            sources.append(resume_src)
        if own_cp.exists() and own_cp != resume_src:
            sources.append(own_cp)
        if not sources:
            sources.append(archived_cp)
        all_records = []
        for src in sources:
            _, recs, stats = load_checkpoint_file(src)
            all_records.extend(recs)
            provenance["checkpoint_sources"].append(stats)
            print(f"  Assembling from {src} ({stats['n_rows']} rows)")
        if not all_records:
            raise FileNotFoundError(f"assemble mode: no checkpoint rows in {sources}")
        return assemble_results(config, all_records, v4, out_dir, requested_args, provenance,
                                elapsed_total=time_module.time() - t_global_start)

    # ------------------------------------------------------------------
    # 1. Load benign data  (same as Step 2)
    # ------------------------------------------------------------------
    print("\n  Loading benign data...")
    benign_data = load_benign_arrays(config, max_frames=1_000_000)
    validate_frame_arrays(benign_data, require_benign=True, context="primary benign input")
    b_ts, b_ids, b_dlcs, b_pay, b_labels = benign_data
    print(f"    {len(b_ts):,} benign frames from "
          f"{config.get_benign_files()[0].path.name}")

    # --- gap detection (informational only) ---
    # Note: gap exclusion mask is intentionally NOT applied in Step 3.
    # Step 3 measures knob effects on degraded benign data; applying gap
    # masking would confound the degradation signal.  Gap info is logged
    # for diagnostic purposes only. This protocol choice is recorded as
    # gap_policy = "none" in the run manifest and in _metadata (Step 2 applies
    # timing_gap_mask to its timing-sensitive baselines; audit 2026-09-24, CORE-05).
    gaps = detect_recording_gaps(b_ts)
    if gaps:
        print(f"    Recording gaps: {len(gaps)}")
        _, gap_info = build_gap_exclusion_mask(len(b_ts), gaps)
        print(f"    Gap-adjacent frames (not excluded in Step 3): "
              f"{gap_info['total_excluded']:,}")
    else:
        print("    No recording gaps detected.")

    # ------------------------------------------------------------------
    # 2. 80/20 temporal split on benign data
    # ------------------------------------------------------------------
    n_benign = len(b_ts)
    n_train = int(n_benign * TRAIN_BENIGN_FRACTION)

    train_ts = b_ts[:n_train]
    train_ids = b_ids[:n_train]
    train_dlcs = b_dlcs[:n_train]
    train_pay = b_pay[:n_train]

    holdout_ts = b_ts[n_train:]
    holdout_ids = b_ids[n_train:]
    holdout_dlcs = b_dlcs[n_train:]  # noqa: F841  (DLC is carried for provenance only; no probe consumes it)
    holdout_pay = b_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)

    print(f"    Train: {n_train:,} | Holdout: {len(holdout_ts):,}")

    # ------------------------------------------------------------------
    # 3. Load representative attack files
    # ------------------------------------------------------------------
    attack_files = config.get_attack_files()
    rep_attacks = get_representative_attacks(config, attack_files,
                                            override=attack_subset)
    print(f"\n  Representative attacks ({len(rep_attacks)}):")
    for fe in rep_attacks:
        print(f"    - {fe.attack_type}")

    # pre-load attack data  (avoids re-reading from disk for each knob/level)
    attack_cache = {}
    for fe in rep_attacks:
        print(f"    Loading {fe.attack_type}...", end=" ")
        atk_ts, atk_ids, atk_dlcs, atk_pay, atk_labels = load_file_arrays(
            config, fe)
        # filter to known labels only
        known = atk_labels >= 0
        n_attack = int((atk_labels == 1).sum())
        n_benign_atk = int((atk_labels == 0).sum())
        if n_attack == 0:
            print("SKIPPED (no attack labels)")
            continue
        attack_cache[fe.attack_type] = {
            "ts": atk_ts[known], "ids": atk_ids[known],
            "pay": atk_pay[known], "labels": atk_labels[known],
            "n_attack": n_attack, "n_benign": n_benign_atk,
            "file": fe.path.name,
        }
        print(f"{n_attack:,} attack + {n_benign_atk:,} benign frames")

    if not attack_cache:
        print("  ERROR: No attack files with valid labels.  Aborting.")
        return {}

    # ------------------------------------------------------------------
    # 3b. Run manifest = scientific identity of this run (plan v2 §2.2)
    # ------------------------------------------------------------------
    benign_file = config.get_benign_files()[0].path
    attack_paths = {fe.attack_type: fe.path for fe in rep_attacks if fe.attack_type in attack_cache}
    manifest = build_run_manifest(config, v4=v4, attack_names=list(attack_cache.keys()),
                                  benign_file=benign_file, attack_files=attack_paths,
                                  rng_profile=profile, window_size=WINDOW_SIZE,
                                  split_fraction=TRAIN_BENIGN_FRACTION,
                                  label_definitions={
                                      "benign": {"source": config.get_benign_files()[0].label_source},
                                      "attacks": {fe.attack_type: {"source": fe.label_source,
                                                                  "intervals": fe.attack_intervals}
                                                  for fe in rep_attacks if fe.attack_type in attack_cache}},
                                  parsed_inputs={"benign": parsed_array_identity(benign_data),
                                                 "attacks": {name: parsed_array_identity(
                                                     (data["ts"], data["ids"], data["pay"], data["labels"]))
                                                     for name, data in attack_cache.items()}})
    populated_destination = [p for p in out_dir.glob("step3_checkpoint*.jsonl") if p.stat().st_size]
    if populated_destination:
        # Parallel children may share their new producer identity, but an old
        # per-seed file must never be relabelled by overwriting its parent manifest.
        destination_manifest = load_manifest(out_dir)
        if destination_manifest is None:
            raise ValueError(f"Existing destination checkpoints have no schema-{manifest['schema_version']} identity: {out_dir}")
        differences = incompatible_fields(destination_manifest, manifest)
        if differences:
            raise ValueError(f"Existing destination run manifest differs on {differences}: {out_dir}")
    if mode == "resume":
        if resume_src is None:
            raise ValueError("mode='resume' needs resume_from (a run dir or checkpoint file)")
        # Every reused checkpoint must have its own compatible producer, not
        # only the explicitly named resume source. Otherwise an already-filled
        # destination could silently contribute rows from a different run.
        reuse_sources = dict.fromkeys(Path(p).resolve() for p in (resume_src, own_cp, write_cp)
                                      if p is not None and Path(p).exists())
        for checkpoint in reuse_sources:
            src_manifest = load_manifest(checkpoint.parent)
            if src_manifest is None:
                raise ValueError(f"mode='resume': {checkpoint} has no schema-{manifest['schema_version']} "
                                 f"run_manifest.json; rows of unknown identity are not reused "
                                 f"(use mode='fresh' with compare_to to replay them)")
            diffs = incompatible_fields(src_manifest, manifest)
            if diffs:
                raise ValueError(f"mode='resume': run manifest of {checkpoint} differs on {diffs}; "
                                 f"start a fresh run instead")
    with open(out_path(out_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)

    # ------------------------------------------------------------------
    # 4. Reusable rows (mode-dependent), build experiment grid
    # ------------------------------------------------------------------
    done_keys = set()
    if mode == "resume":
        for src in (resume_src, own_cp, write_cp):
            if src is not None and Path(src).exists():
                keys, _, stats = load_checkpoint_file(src)
                done_keys |= keys
                provenance["checkpoint_sources"].append(stats)
    else:  # fresh: no reuse; refuse to append onto an already-populated run checkpoint
        for src in (own_cp, write_cp):
            if Path(src).exists():
                keys, _, _ = load_checkpoint_file(src)
                if keys:
                    raise ValueError(f"mode='fresh' but {src} already holds {len(keys)} rows; "
                                     f"use mode='resume' with resume_from={out_dir}")
    if done_keys:
        print(f"\n  Checkpoint: {len(done_keys)} combos already completed (resume)")

    ref_by_key = {}
    if compare_src is not None:
        _, ref_records, ref_stats = load_checkpoint_file(compare_src)
        ref_by_key = {record_key(r): r for r in ref_records}   # last record per key wins
        provenance["compare_to_stats"] = ref_stats
        print(f"  Comparing every computed cell against {compare_src} ({len(ref_by_key)} keys)")
    replay = {"reference": str(compare_src) if compare_src else None, "cells": [],
              "n_values": 0, "n_equal": 0, "n_cells": 0, "n_cells_identical": 0,
              "n_cells_missing_reference": 0}

    atk_hash = attack_subset_hash(list(attack_cache.keys()))

    grid = []
    for knob_id in all_knobs:
        for level in all_levels:
            for seed in all_seeds:
                key = (knob_id, level, seed, atk_hash)
                if key not in done_keys:
                    grid.append(key)
    total_combos = len(grid) + len(done_keys)
    print(f"\n  Experiment grid: {total_combos} total combos, "
          f"{len(grid)} remaining")

    # ------------------------------------------------------------------
    # 5. Run the grid
    # ------------------------------------------------------------------
    # Cache for level=0 results: at level=0.0 all knobs produce identical
    # output (no degradation applied), so we only need to compute once per
    # seed and reuse for the remaining knobs.
    level0_cache = {}   # seed -> (attack_results, attacks_unrounded)
    n_fits = 0
    scoring_errors = []          # MG-29: persisted in _metadata, never only warned
    n_nonfinite_total = 0        # A-12: non-finite scores seen by evaluate_scores

    for idx, (knob_id, level, seed, _atk_hash) in enumerate(grid):
        knob_name = KNOB_NAMES[knob_id]
        t0 = time_module.time()

        # --- Optimization: reuse cached level=0 results ---
        if level == 0.0 and seed in level0_cache:
            attack_results, attacks_unrounded = level0_cache[seed]
            elapsed = 0.0
            rng_res = profile.resolve(config.name, knob_id, seed)
            print(f"\n  [{idx+1}/{len(grid)}] Knob {knob_id} ({knob_name}) "
                  f"level=0.0 seed={seed} -- reused from cache")
        else:
            print(f"\n  [{idx+1}/{len(grid)}] Knob {knob_id} ({knob_name}) "
                  f"level={level} seed={seed}")

            # 5a. Create RNG (collision-free tuple seed) under the profile's rule for this
            # cell: 'current' = (seed, knob, round(level*10000)) [sub-percent level precision;
            # levels < 0.0001 would collide with level 0], 'legacy' = (seed, knob, int(level*100))
            # as archived for the first five seeds. K3 draws nothing.
            rng_res = profile.resolve(config.name, knob_id, seed)
            rng = make_rng(seed, knob_id, level, profile.rule_for(config.name, knob_id, seed))

            # 5b. Degrade training data
            deg_ts, deg_ids, deg_dlcs, deg_pay = degrade_training_data(
                knob_id, train_ts, train_ids, train_dlcs, train_pay, level, rng)

            # 5c. Train baselines
            print(f"    Training {n_baselines} baselines on {len(deg_ts):,} degraded frames...")
            np.random.seed(seed)   # for HybridIDS sklearn compatibility
            models = train_all_baselines(deg_ts, deg_ids, deg_pay, seed, v4=v4)
            n_fits += 1

            # 5d. Evaluate on each attack file
            attack_results = {}
            attacks_unrounded = {}   # A-11 sidecar: full-precision AUCs, outside the archive-comparable block
            for atk_name, atk_data in attack_cache.items():
                # Build test set: holdout benign + attack
                atk_ts_rebased = rebase_attack_timestamps(
                    holdout_ts, atk_data["ts"], train_ts)
                test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
                test_ids = np.concatenate([holdout_ids, atk_data["ids"]])
                test_pay = np.concatenate([holdout_pay, atk_data["pay"]])
                test_labels = np.concatenate([holdout_labels, atk_data["labels"]])

                baseline_metrics = {}
                unrounded = {}
                for bname, model in models.items():
                    try:
                        scores = score_model(bname, model, test_ts, test_ids, test_pay)
                        metrics = evaluate_scores(test_labels, scores,
                                                  timestamps=test_ts,
                                                  attack_name=atk_name)
                        baseline_metrics[bname] = {
                            "roc_auc": metrics.get("roc_auc"),
                            "pr_auc": metrics.get("pr_auc"),
                            "best_f1": metrics.get("best_f1"),
                        }
                        unrounded[bname] = metrics.get("roc_auc_unrounded")
                        n_nonfinite_total += int(metrics.get("n_nonfinite_scores", 0) or 0)
                    except Exception as exc:
                        failure = {"status": "FAILED_NO_COMPLETED_CHECKPOINT_FOR_CELL",
                                   "knob_id": knob_id, "level": level, "seed": seed,
                                   "attack": atk_name, "probe": bname,
                                   "error": f"{type(exc).__name__}: {exc}"[:1000]}
                        with open(out_path(out_dir, "scoring_failure.json"), "w", encoding="utf-8") as handle:
                            json.dump(failure, handle, indent=2)
                        raise RuntimeError(
                            f"Scoring failed for {bname} on {atk_name} "
                            f"(knob={knob_id}, level={level}, seed={seed}); "
                            f"the cell was not checkpointed: {exc}"
                        ) from exc

                attack_results[atk_name] = baseline_metrics
                attacks_unrounded[atk_name] = unrounded

                # v4: attach category + frame-count metadata (underscore-prefixed
                # to avoid collision with baseline names like "timing", "payload")
                if v4:
                    attack_results[atk_name]["_category"] = get_attack_category(atk_name)
                    attack_results[atk_name]["_n_attack_frames"] = attack_cache[atk_name]["n_attack"]

            elapsed = time_module.time() - t0

            # Cache level=0 for reuse by subsequent knobs
            if level == 0.0:
                level0_cache[seed] = (attack_results, attacks_unrounded)

        # 5e. Print compact summary
        for bname in baseline_names:
            aucs = [attack_results[a][bname]["roc_auc"]
                    for a in attack_results
                    if attack_results[a].get(bname, {}).get("roc_auc") is not None
                    and not (isinstance(attack_results[a].get(bname, {}).get("roc_auc"), float)
                             and math.isnan(attack_results[a][bname]["roc_auc"]))]
            mean_auc = np.mean(aucs) if aucs else float("nan")
            print(f"    {bname:12s}: mean ROC-AUC = {mean_auc:.4f}")

        # 5f. Write checkpoint record
        record = {
            "knob_id": knob_id,
            "knob_name": knob_name,
            "level": level,
            "seed": seed,
            "attack_hash": atk_hash,
            "elapsed_s": round(elapsed, 1),
            "attacks": attack_results,
            "attacks_unrounded": attacks_unrounded,
            "rng_rule": rng_res.rule,
            "rng_evidence": rng_res.evidence,
            "rng_profile": profile.name,
        }
        append_checkpoint_file(write_cp, record)
        print(f"    Done in {elapsed:.1f}s -- checkpointed")

        # 5g. Optional comparison against a reference checkpoint (replay)
        if compare_src is not None:
            ref = ref_by_key.get((knob_id, level, seed, atk_hash))
            replay["n_cells"] += 1
            if ref is None:
                replay["n_cells_missing_reference"] += 1
                replay["cells"].append({"key": [knob_id, level, seed, atk_hash],
                                        "reference": "missing"})
            else:
                cmp = compare_records(clean_json(record), ref)
                replay["n_values"] += cmp["n_values"]
                replay["n_equal"] += cmp["n_equal"]
                replay["n_cells_identical"] += int(cmp["identical"])
                replay["cells"].append(cmp)
                print(f"    Replay check: {cmp['n_equal']}/{cmp['n_values']} stored values identical")
            with open(out_path(out_dir, "replay_report.json"), "w") as f:
                json.dump(replay, f, indent=1)

    provenance["n_fits"] = n_fits
    provenance["scoring_errors"] = {"count": len(scoring_errors), "cells": scoring_errors[:20]}
    provenance["n_nonfinite_scores"] = n_nonfinite_total
    provenance["n_cells_requested"] = total_combos
    provenance["n_cells_reused"] = len(done_keys)

    # ------------------------------------------------------------------
    # 6. Assemble final results
    # ------------------------------------------------------------------
    # In parallel-seed mode, subprocesses skip assembly (parent handles it)
    if checkpoint_seed is not None:
        print(f"\n  Seed-{checkpoint_seed} subprocess complete "
              f"({len(grid)} records). Skipping assembly.")
        return {}

    all_records = []
    for src in ([resume_src] if resume_src else []) + [own_cp]:
        if src is not None and Path(src).exists():
            _, recs, stats = load_checkpoint_file(src)
            all_records.extend(recs)
    output = assemble_results(config, all_records, v4, out_dir, requested_args, provenance,
                              elapsed_total=time_module.time() - t_global_start)
    elapsed_total = time_module.time() - t_global_start
    print(f"\n{'='*70}")
    print(f"Step 3 complete in {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"{'='*70}")
    return output
