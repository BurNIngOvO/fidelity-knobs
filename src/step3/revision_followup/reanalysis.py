"""Stored-result checks for the revision; reuse archived estimators, never train IDS.

Run from the repository root:
    python -B -m src.step3.revision_followup.reanalysis
See the output directory's protocol.md for estimator definitions and limitations.

Outputs go to --output (default: a new outputs/runs/reanalysis_<timestamp>/ folder);
the archived campaign folder DEFAULT_OUTPUT is a read-only reference input. The
protocol.md gate is kept: --protocol (default: the archived protocol) is copied into
the run folder when it is not already there.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from core.paths import default_out_dir, guard_write, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

DEFAULT_OUTPUT = ROOT / "outputs/reviewer/13_followup_2026-09-07/01_reanalysis"  # archived campaign: read-only
DATASETS = ("car_hacking", "mirgu", "road")
THRESHOLDS = (0.02, 0.05, 0.10)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    guard_write(path).write_text(json.dumps(value, indent=2, allow_nan=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with guard_write(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def endpoint_view(tree):
    """Copy a nested extracted-curve tree, keeping only levels 0 and 1."""
    result = copy.deepcopy(tree)

    def crop(node):
        if not isinstance(node, dict):
            return
        if isinstance(node.get("levels"), list) and "mean_auc" in node:
            if node["levels"]:
                positions = [node["levels"].index(level) for level in (0.0, 1.0)]
                node["mean_auc"] = [node["mean_auc"][i] for i in positions]
                node["levels"] = [0.0, 1.0]
        for child in node.values():
            crop(child)

    crop(result)
    return result


def analyze_dr(raw, dr, output, bootstrap):
    """Call the same DR estimators with full-grid and endpoint-only views."""
    curves = dr.extract_curves(raw, baselines=dr.V4_BASELINES)
    seeds = dr.extract_per_seed_curves(raw, baselines=dr.V4_BASELINES)
    attacks = dr.extract_per_attack_curves(raw, baselines=dr.V4_BASELINES)
    near_random = dr.compute_near_random_map(curves)
    result = {"near_random_map": {f"{ds}|{p}": bool(v) for (ds, p), v in near_random.items()}}
    with out_path(output, "dr_estimator_log.txt").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        for label, views in (("max_over_grid", (curves, seeds, attacks)),
                             ("endpoint", tuple(endpoint_view(v) for v in (curves, seeds, attacks)))):
            aggregate, by_seed, by_attack = views
            result[label] = {
                "aggregate_curve_dr": dr.compute_diagonal_ratio_v4(aggregate, near_random),
                "per_seed_dr": dr.compute_diagonal_ratio_with_ci_v4(by_seed, near_random),
                "per_attack_dr": dr.compute_per_attack_dr_v4(by_attack, near_random),
                "aggregate_gate_sensitivity": dr.threshold_sensitivity_analysis(aggregate, by_seed),
                "bootstrap": dr.bootstrap_ci_analysis(by_seed, near_random, n_boot=bootstrap),
            }
    canonical = read_json(ROOT / "outputs/paper_figures/diagonal_ratio_summary_v4.json")
    fields = ("dr_mean", "dr_norm_mean", "dr_weighted_mean", "dr_ci_lo", "dr_ci_hi", "per_seed_dr", "n_seeds")
    matches, comparisons = {}, []
    for knob, datasets in result["max_over_grid"]["per_seed_dr"].items():
        for dataset, full in datasets.items():
            end = result["endpoint"]["per_seed_dr"][knob][dataset]
            matches[f"{dataset}/K{knob}"] = all(full.get(k) == canonical["dr_with_ci"][knob][dataset].get(k) for k in fields)
            for variant, mean, low, high in (
                ("original", "dr_mean", "dr_ci_lo", "dr_ci_hi"),
                ("normalized", "dr_norm_mean", "dr_norm_ci_lo", "dr_norm_ci_hi"),
                ("weighted", "dr_weighted_mean", "dr_weighted_ci_lo", "dr_weighted_ci_hi"),
            ):
                comparisons.append({"dataset": dataset, "knob": int(knob), "variant": variant,
                    "max_mean": full.get(mean), "max_ci_low": full.get(low), "max_ci_high": full.get(high),
                    "endpoint_mean": end.get(mean), "endpoint_ci_low": end.get(low), "endpoint_ci_high": end.get(high),
                    "endpoint_minus_max": end[mean] - full[mean] if end.get(mean) is not None and full.get(mean) is not None else None,
                    "max_n_seeds": full.get("n_seeds"), "endpoint_n_seeds": end.get("n_seeds"),
                    "max_excluded": full.get("n_excluded"), "endpoint_excluded": end.get("n_excluded"),
                    "note": full.get("note", "") or end.get("note", "")})
    assert all(matches.values()), "Recomputed DR differs from canonical values; investigate before reporting."
    result["canonical_match"] = matches
    result["comparison"] = comparisons
    write_json(output / "dr_comparison.json", result)
    write_csv(output / "dr_comparison.csv", comparisons)
    return result, seeds


def analyze_predictive(near_random, output, effect_cutoff):
    """Keep the archived model/split fixed; add training-only baselines."""
    import step3.compute_predictive_validation as _predictive   # ported producer (audit D-01)
    predictor = vars(_predictive)
    rows = list(predictor["load_cells"]())
    training = [r for r in rows if r[1] not in predictor["HELD_OUT"]]
    held_out = [r for r in rows if r[1] in predictor["HELD_OUT"]]
    x_train, y_train = predictor["build_features"](training)
    x_test, y_test = predictor["build_features"](held_out)
    ridge, _ = predictor["linreg_fit_predict"](x_train, y_train, x_test)
    predictions = {
        "archived_ridge": ridge,
        "zero": np.zeros_like(y_test),
        "training_median": np.full_like(y_test, np.median(y_train)),
        "training_context_mean": np.array([np.mean([r[4] for r in training if (r[0], r[2], r[3]) == (t[0], t[2], t[3])]) for t in held_out]),
    }
    cell_rows = []
    for i, (dataset, probe, knob, level, observed) in enumerate(held_out):
        cell_rows.append({"dataset": dataset, "probe": probe, "knob": knob, "level": level,
            "observed_delta_auc": observed, "near_random": near_random[f"{dataset}|{probe}"],
            **{f"prediction_{model}": float(values[i]) for model, values in predictions.items()}})
    groups = {("overall", "all"): np.arange(len(held_out))}
    for field in ("dataset", "probe", "knob", "level", "near_random"):
        for value in sorted({r[field] for r in cell_rows}):
            groups[field, str(value)] = np.array([i for i, r in enumerate(cell_rows) if r[field] == value])
    for large in (False, True):
        groups["observed_effect", f"abs_delta_{'gt' if large else 'le'}_{effect_cutoff}"] = np.flatnonzero((np.abs(y_test) > effect_cutoff) == large)
    metrics = []
    for (group, label), indices in groups.items():
        if len(indices) == 0:
            continue
        zero_mae = float(np.abs(y_test[indices]).mean())
        for model, values in predictions.items():
            mae = float(np.abs(y_test[indices] - values[indices]).mean())
            metrics.append({"group": group, "stratum": label, "model": model, "n_cells": len(indices),
                "mae": mae, "zero_mae": zero_mae, "mae_minus_zero": mae - zero_mae,
                "skill_vs_zero": 1 - mae / zero_mae if zero_mae > 0 else None})
    overall = next(r for r in metrics if r["group"] == "overall" and r["model"] == "archived_ridge")
    archived_mae = read_json(ROOT / "outputs/paper_figures/predictive_validation_metrics.json")["overall_mae"]
    assert np.isclose(overall["mae"], archived_mae, rtol=0, atol=1e-12)
    result = {"training_n": len(training), "held_out_n": len(held_out), "training_probes": sorted({r[1] for r in training}),
        "held_out_probes": sorted(predictor["HELD_OUT"]), "effect_cutoff": effect_cutoff,
        "canonical_mae_match": True, "metrics": metrics, "cells": cell_rows,
        "inference_limit": "Descriptive held-out probe cells; correlated cells, seen datasets and contexts; no unseen-vehicle inference or iid significance test."}
    write_json(output / "predictive_comparison.json", result)
    write_csv(output / "predictive_metrics.csv", metrics)
    write_csv(output / "predictive_cells.csv", cell_rows)
    return result


def absolute_envelope(points, threshold, archived_function=None):
    """Exact first contiguous absolute band; also expose later accepted intervals.

    Linear interpolation only. Equality is accepted. Neither sampled nor
    interpolated acceptance establishes a safe range between real observations.
    """
    ordered = sorted(points, key=lambda p: p["level"])
    levels = np.array([p["level"] for p in ordered], dtype=float)
    auc = np.array([p["mean"] for p in ordered], dtype=float)
    if not np.isfinite(threshold) or threshold <= 0 or len(levels) < 2 or levels[0] != 0 or not np.isfinite(levels).all() or np.any(np.diff(levels) <= 0) or not np.isfinite(auc).all():
        raise ValueError("Require a positive tolerance and finite, unique increasing levels starting at 0.")
    delta = auc - auc[0]
    intervals = []
    for left, right, dl, dr in zip(levels[:-1], levels[1:], delta[:-1], delta[1:]):
        if dl == dr:
            if abs(dl) > threshold:
                continue
            start, end = left, right
        else:
            cuts = sorted(((threshold - dl) / (dr - dl), (-threshold - dl) / (dr - dl)))
            lo, hi = max(0, cuts[0]), min(1, cuts[1])
            if lo > hi:
                continue
            start, end = left + lo * (right - left), left + hi * (right - left)
        if intervals and np.isclose(intervals[-1][1], start, atol=1e-12, rtol=0):
            intervals[-1][1] = float(end)
        else:
            intervals.append([float(start), float(end)])
    boundary = intervals[0][1]
    outside = np.flatnonzero(np.abs(delta) > threshold)
    bracket = [float(levels[outside[0] - 1]), float(levels[outside[0]])] if len(outside) else None
    legacy = archived_function(ordered, threshold) if archived_function else None
    if legacy is not None:
        expected = "<=1.0" if not len(outside) else f"{boundary:.3f}"
        assert legacy == expected, (legacy, expected)
    return {"threshold": threshold, "boundary_level": boundary, "crossing_bracket": bracket,
        "reaches_grid_end": len(outside) == 0, "accepted_intervals": intervals,
        "crossing_direction": "positive" if len(outside) and delta[outside[0]] > 0 else "negative" if len(outside) else "none",
        "legacy_display": legacy, "interpretation": "piecewise-linear descriptive boundary; no safety guarantee"}


def archived_fine_curves(raw, dr):
    """Restore all three five-seed sweeps from checkpoints and matching anchors.

    The CH result snapshot was overwritten by K4; K1 remains in the checkpoint.
    Use checkpoint last-record-wins semantics, as the original runner does.
    """
    summary = read_json(ROOT / "outputs/paper_figures/fine_sweep_summary.json")
    expected_seeds = {str(s) for s in summary["_metadata"]["seeds"]}
    fine_raw, coverage = {}, []
    for dataset in ("car_hacking", "mirgu"):
        checkpoint = ROOT / f"outputs/{dataset}/step3_v4/fine_sweep_checkpoint.jsonl"
        rows = [json.loads(line) for line in checkpoint.read_text().splitlines() if line.strip()]
        selected = {(str(r["knob_id"]), str(r["level"]), str(r["seed"])): r for r in rows}
        fine_raw[dataset] = {"results": {}}
        for knob in sorted({key[0] for key in selected}):
            restored = copy.deepcopy(raw[dataset]["results"][knob])
            for level in restored["levels"].values():
                level["seeds"] = {s: a for s, a in level["seeds"].items() if s in expected_seeds}
            for (kid, level, seed), row in selected.items():
                if kid != knob or seed not in expected_seeds:
                    continue
                attacks = {attack: {probe: {"roc_auc": auc} for probe, auc in probes.items()}
                    for attack, probes in row["attacks"].items() if not attack.startswith("_")}
                restored["levels"].setdefault(level, {"seeds": {}})["seeds"][seed] = attacks
            fine_raw[dataset]["results"][knob] = restored
            coverage.append({"dataset": dataset, "knob": int(knob), "checkpoint": str(checkpoint.relative_to(ROOT)),
                "seed_ids": sorted(expected_seeds, key=int), "raw_records": sum(str(r["knob_id"]) == knob for r in rows),
                "unique_fine_cells": sum(key[0] == knob for key in selected),
                "levels": {level: sorted(value["seeds"], key=int) for level, value in restored["levels"].items()},
                "anchors_source": f"outputs/{dataset}/step3_v4/step3_results.json (same five seed IDs)"})
    levels = sorted(set(dr.DEFAULT_LEVELS) | set(summary["_metadata"]["fine_levels"]))
    extracted = dr.extract_per_seed_curves(fine_raw, baselines=dr.V4_BASELINES, levels=levels)
    # Verify reconstruction against the rounded archived focus-curve summary.
    for cell in summary["cells"]:
        curve = extracted[cell["dataset"]][str(cell["knob_id"])][cell["focus_baseline"]]
        for point in cell["dose_response"]:
            values = [c["mean_auc"][c["levels"].index(point["level"])] for c in curve.values()]
            assert len(values) == point["n_seeds"] == 5
            assert np.isclose(np.mean(values), point["mean_auc"], rtol=0, atol=0.000051), (cell["label"], point, values)
    return extracted, coverage


def analyze_envelopes(raw, seed_curves, near_random, dr, output, thresholds):
    import step3.compute_fidelity_envelopes as _envelopes   # ported producer (audit D-01)
    archived = vars(_envelopes)
    fine, coverage = archived_fine_curves(raw, dr)
    curve_rows, envelope_rows, full_curves = [], [], []
    for source, tree in (("main_grid", seed_curves), ("archived_five_seed_fine_sweep", fine)):
        for dataset, knobs in tree.items():
            for knob, probes in knobs.items():
                canonical_targets = dr.KNOB_TARGET_BASELINES[knob] or []
                for probe, seeds in probes.items():
                    if not seeds:
                        continue
                    levels = next(iter(seeds.values()))["levels"]
                    assert all(s["levels"] == levels for s in seeds.values()), "Unbalanced level coverage"
                    points = [{"level": level, "mean": float(np.mean([s["mean_auc"][i] for s in seeds.values()]))} for i, level in enumerate(levels)]
                    base = points[0]["mean"]
                    meta = {"source": source, "dataset": dataset, "knob": int(knob), "probe": probe,
                        "n_seeds": len(seeds), "seed_ids": ";".join(sorted(seeds, key=int)),
                        "near_random": near_random[f"{dataset}|{probe}"], "canonical_target": probe in canonical_targets,
                        "paper_reference_row": probe in canonical_targets or (knob == "5" and probe == "hybrid")}
                    full_curves.append({**meta, "points": points})
                    for i, point in enumerate(points):
                        delta_seeds = np.array([s["mean_auc"][i] - s["mean_auc"][0] for s in seeds.values()])
                        curve_rows.append({**meta, "level": point["level"], "mean_auc": point["mean"], "delta_auc": point["mean"] - base,
                            "delta_seed_sd": float(delta_seeds.std(ddof=1)) if len(seeds) > 1 else None})
                    for threshold in thresholds:
                        detail = absolute_envelope(points, threshold, archived["envelope_for_curve"])
                        envelope_rows.append({**meta, **detail})
    result = {"definition": "First contiguous interval containing zero, |macro mean delta AUC| <= threshold, piecewise-linear interpolation",
        "no_safety_guarantee": True, "fine_sweep_provenance": coverage,
        "fine_sweep_summary_reproduced": True, "curves": full_curves, "envelopes": envelope_rows}
    write_json(output / "envelope_reanalysis.json", result)
    write_csv(output / "envelope_boundaries.csv", envelope_rows)
    write_csv(output / "envelope_curves.csv", curve_rows)
    return result


def analyze_side_effect_flags(output):
    """Reclassify archived pooled flags with same-metric owner ratios only."""
    source = ROOT / "outputs/reviewer/08_confounds/knob_side_effects_v4.json"
    archived = read_json(source)
    cutoff = archived["_metadata"]["flag_ratio"]
    rows = []
    for level, data in archived["levels"].items():
        for knob, entry in data["pooled"].items():
            for metric, cell in entry["metrics"].items():
                ratio = cell["ratio_to_metric_owner_knob"]
                target = cell["is_target_dimension"]
                flag = None if target or ratio is None else ratio >= cutoff
                rows.append({"level": float(level), "knob": knob, "metric": metric,
                    "mean": cell["mean"], "deviation": cell["deviation"],
                    "sd_across_datasets": cell["sd_across_datasets"], "n_datasets": cell["n_datasets"],
                    "is_target_dimension": target, "metric_owner_knobs": ";".join(cell["metric_owner_knobs"]),
                    "same_metric_owner_ratio": ratio, "archived_flag": cell["flag_off_target"],
                    "same_metric_flag": flag,
                    "status": "target_dimension" if target else "undefined_owner_reference" if ratio is None else "flagged" if flag else "below_cutoff"})
    result = {"source": str(source.relative_to(ROOT)), "source_metadata": archived["_metadata"],
        "flag_rule": f"off-target same-metric deviation / strongest stored metric-owner deviation >= {cutoff}",
        "population_repaired": False,
        "limitations": ["Preserves original pooled means, deviations, dataset populations, and owner mappings.",
            "Does not restore zero-gap observations, undefined ID-level values, or excluded populations; see new global diagnostics.",
            "Missing owner reference is NA, not evidence of no side effect. Ratios and cutoff are descriptive, not a statistical test.",
            "The original mapping assigns K3 to timing, leaving burst metrics without an owner; those flags remain undefined."],
        "rows": rows, "archived_flag_count": sum(r["archived_flag"] for r in rows),
        "same_metric_flag_count": sum(r["same_metric_flag"] is True for r in rows),
        "undefined_off_target_count": sum(r["status"] == "undefined_owner_reference" for r in rows)}
    write_json(output / "side_effect_flag_reanalysis.json", result)
    write_csv(output / "side_effect_flag_reanalysis.csv", rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None,
                        help="output folder (default: new outputs/runs/reanalysis_<ts>/; the archived campaign is read-only)")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_OUTPUT / "protocol.md",
                        help="local protocol.md copied into the output folder when absent there (default: archived protocol)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    parser.add_argument("--effect-cutoff", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    output = default_out_dir("reanalysis", args.output)
    if not (output / "protocol.md").exists():
        if not args.protocol.is_file():
            parser.error("Write the local protocol.md before generating outputs.")
        shutil.copyfile(args.protocol, out_path(output, "protocol.md"))
    if args.bootstrap < 1 or args.effect_cutoff <= 0:
        parser.error("bootstrap and effect-cutoff must be positive")
    os.chdir(ROOT)  # The archived entry scripts use repository-relative paths.
    from step3 import compute_v4_dr as dr
    import scipy

    inputs = [ROOT / f"outputs/{ds}/step3_v4/step3_results.json" for ds in DATASETS]
    inputs += [ROOT / f"outputs/{ds}/step3_v4/fine_sweep_checkpoint.jsonl" for ds in DATASETS[:2]]
    inputs += [ROOT / "outputs/paper_figures" / name for name in ("diagonal_ratio_summary_v4.json", "predictive_validation_metrics.json", "fine_sweep_summary.json")]
    inputs += [ROOT / path for path in ("src/step3/compute_v4_dr.py", "src/step3/data_utils.py", "src/step3/constants.py", "src/step3/compute_predictive_validation.py", "src/step3/compute_fidelity_envelopes.py")]
    inputs.append(ROOT / "outputs/reviewer/08_confounds/knob_side_effects_v4.json")
    checksum = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    hashes = {str(path.relative_to(ROOT)): checksum(path) for path in inputs}
    raw = {ds: read_json(ROOT / f"outputs/{ds}/step3_v4/step3_results.json") for ds in DATASETS}
    result_dr, seeds = analyze_dr(raw, dr, output, args.bootstrap)
    predictive = analyze_predictive(result_dr["near_random_map"], output, args.effect_cutoff)
    envelopes = analyze_envelopes(raw, seeds, result_dr["near_random_map"], dr, output, args.thresholds)
    analyze_side_effect_flags(output)
    assert hashes == {str(path.relative_to(ROOT)): checksum(path) for path in inputs}, "Input mutation detected"
    manifest = {"status": "complete", "input_sha256": hashes, "code_sha256": checksum(Path(__file__)),
        "protocol_sha256": checksum(output / "protocol.md"), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "executable": sys.executable,
        "parameters": {"thresholds": args.thresholds, "effect_cutoff": args.effect_cutoff, "bootstrap": args.bootstrap},
        "checks": {"inputs_unchanged": True, "canonical_dr_reproduced": all(result_dr["canonical_match"].values()),
            "canonical_predictive_mae_reproduced": predictive["canonical_mae_match"],
            "archived_five_seed_summary_reproduced": envelopes["fine_sweep_summary_reproduced"],
            "all_envelope_boundaries_match_legacy_at_3dp": True},
        "actual_seed_coverage": {ds: {knob: {level: sorted(value["seeds"], key=int) for level, value in kd["levels"].items()} for knob, kd in data["results"].items()} for ds, data in raw.items()}}
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "checks": manifest["checks"],
        "predictive_overall": [m for m in predictive["metrics"] if m["group"] == "overall"]}, indent=2))


if __name__ == "__main__":
    main()
