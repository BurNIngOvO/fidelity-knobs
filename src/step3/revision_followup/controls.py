"""Duration controls and matched-RNG interactions around the existing pipeline.

Run: python -B src/step3/revision_followup/controls.py --stage duration
All choices live in control_config.json. Each dataset freezes before fitting;
JSONL checkpoints resume only with identical code, inputs and configuration.

Outputs go to --output (default: a new outputs/runs/controls_<timestamp>/<stage>/
folder); the archived campaign under CAMPAIGN_ROOT is a read-only reference input.
A previous run's checkpoint is reused only via --resume-from DIR (identical freeze).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from step3.main import degrade_training_data
from step3.revision_followup.common import (
    CAMPAIGN_ROOT, Evaluator, adjust_family, append_record, array_hash,
    freeze, load_dataset, paired_summary, read_records, resume_records, write_json,
)
from core.paths import default_out_dir, guard_write  # audit 2026-09-24, Phase 1.3
from step3.rng import make_rng  # RNG key rules (audit 2026-09-24, Phase 2.3)

DEFAULT_CONFIG = Path(__file__).with_name("control_config.json")
STAGE_DIR = {"duration": "02_duration", "interaction": "03_interaction"}


def transform(train, knob, level, seed, rng_rule="current"):
    """Canonical main-grid random draws, restarted for each knob in a pair."""
    rng = make_rng(seed, knob, level, rng_rule)
    return degrade_training_data(knob, *train, level, rng)


def duration_controls(original, degraded):
    """Match the operator's endpoint duration; separately restore duration.

    These are diagnostic controls, not replacement knobs. Both retain the
    original ID/DLC/payload sequence and original timestamp origin.
    """
    start = original[0][0]
    duration = original[0][-1] - start
    changed = degraded[0][-1] - degraded[0][0]
    if duration <= 0 or changed <= 0:
        raise ValueError("Duration control requires positive endpoint spans")
    if not all(np.array_equal(a, b) for a, b in zip(original[1:], degraded[1:])):
        raise ValueError("Duration controls apply only to timestamp-only knobs")
    ratio = changed / duration
    stretch = (start + (original[0] - start) * ratio, *original[1:])
    normalized = (start + (degraded[0] - degraded[0][0]) / ratio, *original[1:])
    return {"operator": degraded, "duration_only": stretch,
            "duration_normalized": normalized}


def diagnostics(train, original):
    """Global adjacent-gap metrics INCLUDE zero gaps; no epsilon ratios."""
    gaps = np.diff(train[0])
    base_span = original[0][-1] - original[0][0]
    if len(gaps) == 0 or np.any(gaps < 0):
        raise ValueError("Non-monotonic or empty training stream")
    original_gaps = np.diff(original[0])
    eligible_ratios, excluded = [], 0
    for cid in np.unique(original[1]):
        idx = np.flatnonzero(original[1] == cid)
        if len(idx) < 3:
            excluded += 1
            continue
        denominator = float(np.std(np.diff(original[0][idx])))
        if denominator == 0:
            excluded += 1
            continue
        eligible_ratios.append(float(np.std(np.diff(train[0][idx]))) / denominator)
    return {"duration_ratio": float((train[0][-1] - train[0][0]) / base_span),
            "zero_gap_fraction": float(np.mean(gaps == 0)),
            "negative_gap_count": int(np.sum(gaps < 0)),
            "below_50us_fraction": float(np.mean(gaps < 50e-6)),
            "positive_below_50us_fraction": float(np.mean((gaps > 0) & (gaps < 50e-6))),
            "mean_global_gap_s": float(np.mean(gaps)),
            "std_global_gap_s": float(np.std(gaps)),
            "original_zero_gap_fraction": float(np.mean(original_gaps == 0)),
            "median_per_id_std_ratio": float(np.median(eligible_ratios)) if eligible_ratios else None,
            "per_id_ratio_eligible": len(eligible_ratios), "per_id_ratio_excluded": excluded,
            "per_id_ratio_zero_rule": "zero denominator or <3 frames => excluded, no epsilon"}


def trial_key(seed, level, condition):
    return f"{seed}|{level:.4f}|{condition}"


def summarize(rows, stage, dataset, spec, levels, seeds):
    lookup = {r["key"]: r for r in rows}
    cells = []
    def values(condition, level, probe):
        return np.array([lookup[trial_key(seed, level, condition)]["results"][probe]["auc"]
                         for seed in seeds])
    for probe in spec["probes"]:
        zero = values("original", 0, probe)
        for level in levels:
            if stage == "duration":
                for knob in spec["knobs"]:
                    op, stretch, norm = [values(f"K{knob}_{v}", level, probe)
                                        for v in ("operator", "duration_only", "duration_normalized")]
                    comparisons = {"operator-original": (op, zero),
                        "duration_only-original": (stretch, zero),
                        "duration_normalized-original": (norm, zero),
                        "operator-duration_only": (op, stretch),
                        "duration_normalized-operator": (norm, op)}
                    for contrast, (x, y) in comparisons.items():
                        cells.append(paired_summary(x, y, dataset=dataset, probe=probe,
                            knob=knob, level=level, contrast=contrast,
                            auc0_mean=float(np.mean(zero)), x_mean=float(np.mean(x)), y_mean=float(np.mean(y))))
            else:
                a, b = spec["pair"]
                av, bv = values(f"K{a}", level, probe), values(f"K{b}", level, probe)
                ab, ba = values(f"K{a}_then_K{b}", level, probe), values(f"K{b}_then_K{a}", level, probe)
                # I_D = D_AB-D_A-D_B = AUC_A+AUC_B-AUC_AB-AUC_0.
                comparisons = {"interaction_AB": (av + bv - ab - zero, np.zeros(len(seeds))),
                               "interaction_BA": (av + bv - ba - zero, np.zeros(len(seeds))),
                               "order_AB-minus-BA": (ab, ba)}
                for contrast, (x, y) in comparisons.items():
                    cells.append(paired_summary(x, y, dataset=dataset, probe=probe,
                        pair=f"K{a}+K{b}", level=level, contrast=contrast,
                        auc0_mean=float(np.mean(zero)), single_a_mean=float(np.mean(av)),
                        single_b_mean=float(np.mean(bv)), ab_mean=float(np.mean(ab)), ba_mean=float(np.mean(ba))))
    adjust_family(cells)
    return {"stage": stage, "dataset": dataset, "completed": True,
            "logical_trials": len(rows), "seeds": seeds, "cells": cells,
            "family": "All declared probes, levels and contrasts within this stage and dataset",
            "inference": "Paired t + BH; Wilcoxon robustness; TOST delta=.005 + Holm; constant effects descriptive",
            "scope": "Sequential exploratory follow-up on previously evaluated captures; fixed choices before this run"}


def export_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(guard_write(path), "w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, keys)
        writer.writeheader()
        writer.writerows(rows)


def check_archived_baseline(name, seed, results):
    """Compare rounded per-attack AUCs without reusing archived scores."""
    path = SRC.parent / f"outputs/{name}/step3_v4/step3_checkpoint.jsonl"
    archived = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    candidates = [r for r in archived if r["seed"] == seed and r["level"] == 0]
    if not candidates:
        return {"status": "no_archived_seed", "path": str(path)}
    differences = []
    for probe, result in results.items():
        for attack, value in result["per_attack"].items():
            old = candidates[0]["attacks"][attack][probe]["roc_auc"]
            differences.append(abs(round(value, 4) - old))
    maximum = max(differences)
    if maximum > 0.00010001:
        raise ValueError(f"Baseline differs from archived grid by {maximum}: {name}/{seed}")
    return {"status": "matched_4dp_within_one_rounding_unit", "max_abs_difference": maximum,
            "comparisons": len(differences), "path": str(path)}


def run_dataset(config, config_path, stage, name, output, resume_from=None):
    spec = config[stage]["datasets"][name]
    levels = config[stage]["levels"]
    seeds = config["seeds"][:spec["n_seeds"]]
    print(f"Loading {stage}/{name}", flush=True)
    data = load_dataset(name, config["max_benign_frames"])
    directory = output / name
    sources = [Path(__file__), Path(__file__).with_name("common.py"), config_path,
               SRC / "step3/main.py", SRC / "step3/knobs.py", SRC / "step2/main.py",
               SRC / "step2/utils.py", SRC / "step3/utils.py", SRC / "step3/constants.py",
               SRC / "step3/compute_significance_grid.py", SRC / f"configs/{name}.py"]
    sources += list((SRC / "core").rglob("*.py"))
    sources += list((SRC / "configs").glob("base*.py"))
    protocol = {"stage": stage, "dataset": name, "config": config,
                "test": "Archived primary grid: 80/20 benign split, all known-label frames in representative attacks, original rebase",
                "score": "Unrounded per-attack ROC AUC, equal attack macro average; original score cleaning",
                "rng": "Canonical (seed, knob, round(level*10000)); same per-knob RNG reset in both orders",
                "duration": "Endpoint-matched affine stretch and restored-duration operator; not pure causal identification",
                "levels_reason": "Duration first original nonzero dose and endpoint; interactions middle and endpoint; fixed before fitting",
                "zeros": "Adjacent zero gaps counted explicitly; per-ID std ratios exclude exactly-zero denominators",
                "stats": "BH differences/Holm equivalence within stage x dataset; delta=.005; numerical constant spread<1e-12 descriptive"}
    signature = freeze(directory, protocol, data.manifest, sources)
    checkpoint = directory / "checkpoint.jsonl"
    if resume_from is not None and not checkpoint.exists():
        rows = resume_records(Path(resume_from) / name, signature, checkpoint)
    else:
        rows = read_records(checkpoint)
    done = {r["key"] for r in rows}
    evaluator = None
    def evaluate(train, seed, level, condition):
        nonlocal evaluator
        key = trial_key(seed, level, condition)
        if key in done:
            return
        if evaluator is None:
            evaluator = Evaluator(data, spec["probes"])
        started = time.monotonic()
        results = evaluator.run(train, seed, key)
        row = {"key": key, "seed": seed, "level": level, "condition": condition,
               "freeze": signature, "training_sha256": array_hash(*train),
               "diagnostics": diagnostics(train, data.train), "results": results,
               "elapsed_s": time.monotonic() - started}
        if condition == "original":
            row["archived_parity"] = check_archived_baseline(name, seed, results)
        append_record(checkpoint, row)
        rows.append(row)
        done.add(key)
        aucs = ", ".join(f"{p}={r['auc']:.4f}" for p, r in results.items())
        print(f"{stage}/{name} [{len(rows)}] {key}: {aucs} ({row['elapsed_s']:.1f}s)", flush=True)
    for seed in seeds:
        evaluate(data.train, seed, 0, "original")
        for level in levels:
            if stage == "duration":
                for knob in spec["knobs"]:
                    variants = duration_controls(data.train, transform(data.train, knob, level, seed))
                    for variant, arrays in variants.items():
                        evaluate(arrays, seed, level, f"K{knob}_{variant}")
            else:
                a, b = spec["pair"]
                av, bv = transform(data.train, a, level, seed), transform(data.train, b, level, seed)
                ab, ba = transform(av, b, level, seed), transform(bv, a, level, seed)
                for condition, arrays in [(f"K{a}", av), (f"K{b}", bv),
                    (f"K{a}_then_K{b}", ab), (f"K{b}_then_K{a}", ba)]:
                    evaluate(arrays, seed, level, condition)
    expected = len(seeds) * (1 + len(levels) * (len(spec["knobs"]) * 3 if stage == "duration" else 4))
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} logical trials, found {len(rows)}")
    if stage == "duration":
        diagnostic_rows = []
        for seed in seeds:
            for knob in spec["knobs"]:
                for level in config[stage]["diagnostic_levels"]:
                    diagnostic_rows.append({"seed": seed, "knob": knob, "level": level,
                        **diagnostics(transform(data.train, knob, level, seed), data.train)})
        export_csv(directory / "full_grid_diagnostics.csv", diagnostic_rows)
    summary = summarize(rows, stage, name, spec, levels, seeds)
    summary["freeze"] = signature
    summary["fits_this_invocation"] = evaluator.total_fits if evaluator else 0
    summary["cache_hits_this_invocation"] = evaluator.total_hits if evaluator else 0
    write_json(directory / "results.json", summary)
    export_csv(directory / "contrasts.csv", summary["cells"])
    flat = [{"seed": r["seed"], "level": r["level"], "condition": r["condition"],
             "probe": p, "auc": v["auc"], "cache_hit": v["cache_hit"],
             **r["diagnostics"]} for r in rows for p, v in r["results"].items()]
    export_csv(directory / "trial_metrics.csv", flat)
    print(f"COMPLETE {stage}/{name}: {expected} trials", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGE_DIR, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--output", type=Path, default=None,
                        help="stage output folder (default: new outputs/runs/controls_<ts>/<stage>/; the archived campaign is read-only)")
    parser.add_argument("--resume-from", type=Path, default=None,
                        help="previous stage folder whose <dataset>/checkpoint.jsonl seeds this run (identical freeze required; default: fresh)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = default_out_dir("controls", args.output)
    if args.output is None:
        output = output / STAGE_DIR[args.stage]  # mirror the campaign layout inside the run folder
    names = args.datasets or list(config[args.stage]["datasets"])
    for name in names:
        run_dataset(config, args.config, args.stage, name, output, args.resume_from)


if __name__ == "__main__":
    main()
