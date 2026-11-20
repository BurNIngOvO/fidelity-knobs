"""Post-hoc numerical sensitivity of duration normalization at epoch origins.

Reuse the completed current-campaign duration controls as paired references;
fit only relative-origin normalized streams. Historical main-grid AUCs are not
used. This isolates additional rounding when an epoch origin is added back,
not rounding already present in the original knob implementation.

--root is the completed duration campaign to read (default: the archived one,
read-only). Outputs go to --output (default: a new
outputs/runs/precision_controls_<timestamp>/<dataset>/ folder); a previous run's
checkpoint is reused only via --resume-from DIR (identical freeze). --verify-only
verifies --output (a completed run) or, without --output, the archived results
with the receipt written to a new run folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from step3.revision_followup.common import (
    CAMPAIGN_ROOT, Evaluator, adjust_family, append_record, array_hash,
    file_hash, freeze, hybrid_features, load_dataset, paired_summary,
    read_records, resume_records, write_json,
)
from step3.revision_followup.controls import (
    diagnostics, duration_controls, export_csv, transform, trial_key,
)
from step3.revision_followup.verify_controls import verify as verify_parent
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3


def relative_duration_control(original, degraded):
    if not all(np.array_equal(a, b) for a, b in zip(original[1:], degraded[1:])):
        raise ValueError("Expected timestamp-only knob")
    original_span = original[0][-1] - original[0][0]
    changed_span = degraded[0][-1] - degraded[0][0]
    if min(original_span, changed_span) <= 0:
        raise ValueError("Positive endpoint spans required")
    ts = (degraded[0] - degraded[0][0]) / (changed_span / original_span)
    if not np.array_equal(np.diff(ts) == 0, np.diff(degraded[0]) == 0):
        raise ValueError("Relative normalization changed the zero-gap mask")
    if np.any(np.diff(ts) < 0) or not np.isclose(ts[-1], original_span, rtol=1e-12):
        raise ValueError("Normalization span/order mismatch")
    return (ts, *original[1:])


def origin_invariance(train):
    """The configured probes depend on gaps, not timestamp origin."""
    ts, ids, _, payload = train
    relative = ts - ts[0]
    assert np.array_equal(np.diff(ts), np.diff(relative))
    for cid in np.unique(ids):
        index = np.flatnonzero(ids == cid)
        assert np.array_equal(np.diff(ts[index]), np.diff(relative[index]))
    original_features = hybrid_features(ts, ids, payload)
    relative_features = hybrid_features(relative, ids, payload)
    assert np.array_equal(original_features, relative_features)
    return {"global_and_per_id_gaps": "bitwise_identical",
            "all_22_hybrid_features": "bitwise_identical",
            "feature_sha256": array_hash(original_features)}


def summarize(rows, references, dataset, spec, levels, seeds):
    lookup = {row["key"]: row for row in rows}
    cells = []
    for probe in spec["probes"]:
        baseline = np.array([references[trial_key(s, 0, "original")]["results"][probe]["auc"] for s in seeds])
        for knob in spec["knobs"]:
            for level in levels:
                current = np.array([lookup[trial_key(s, level, f"K{knob}_relative_normalized")]["results"][probe]["auc"] for s in seeds])
                op, epoch = [np.array([references[trial_key(s, level, f"K{knob}_{v}")]["results"][probe]["auc"] for s in seeds])
                             for v in ("operator", "duration_normalized")]
                for contrast, ref in (("relative-original", baseline),
                                      ("relative-operator", op), ("relative-epoch", epoch)):
                    cells.append(paired_summary(current, ref, dataset=dataset, probe=probe,
                        knob=knob, level=level, contrast=contrast,
                        auc0_mean=float(baseline.mean()), x_mean=float(current.mean()),
                        y_mean=float(ref.mean())))
    adjust_family(cells)
    return cells


def verify(directory, out_dir=None):
    """Verify a completed dataset folder; the receipt goes to out_dir (default: directory)."""
    frozen = json.loads((directory / "FREEZE.json").read_text(encoding="utf-8"))
    assert all(file_hash(path) == sha for path, sha in frozen["sources"].items())
    parent = Path(frozen["protocol"]["reference_directory"])
    verify_parent(parent)
    references = {r["key"]: r for r in read_records(parent / "checkpoint.jsonl")}
    rows = read_records(directory / "checkpoint.jsonl")
    result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    spec, seeds, levels = [frozen["protocol"][k] for k in ("spec", "seeds", "levels")]
    expected = {trial_key(s, level, f"K{k}_relative_normalized") for s in seeds for level in levels for k in spec["knobs"]}
    assert {r["key"] for r in rows} == expected
    lookup = {r["key"]: r for r in rows}
    macro_checks = cache_checks = 0
    for row in rows:
        assert row["freeze"] == result["freeze"] == frozen["signature"]
        assert row["checks"]["operator_zero_mask_preserved"]
        assert np.isclose(row["diagnostics"]["duration_ratio"], 1, rtol=1e-12)
        op = references[row["references"]["operator_key"]]
        assert row["checks"]["regenerated_operator_sha256"] == op["training_sha256"]
        assert row["diagnostics"]["zero_gap_fraction"] == op["diagnostics"]["zero_gap_fraction"]
        assert set(row["results"]) == set(spec["probes"])
        for probe, values in row["results"].items():
            assert set(values["per_attack"]) == set(frozen["inputs"]["tests"])
            assert all(0 <= v <= 1 for v in values["per_attack"].values())
            assert values["auc"] == float(np.mean(list(values["per_attack"].values())))
            macro_checks += 1
            if values["cache_hit"]:
                origin = lookup[values["source_key"]]["results"][probe]
                assert all(values[k] == origin[k] for k in ("auc", "per_attack", "score_sha256", "training_dependency_sha256"))
                cache_checks += 1
    assert result["cells"] == summarize(rows, references, result["dataset"], spec, levels, seeds)
    receipt = {"status": "pass", "dataset": result["dataset"], "logical_trials": len(rows),
               "macro_auc_checks": macro_checks, "cache_checks": cache_checks,
               "paired_contrasts_recomputed": len(result["cells"]),
               "source_hashes_verified": len(frozen["sources"]),
               "result_sha256": file_hash(directory / "results.json"),
               "checkpoint_sha256": file_hash(directory / "checkpoint.jsonl")}
    write_json(out_path(directory if out_dir is None else out_dir, "verification.json"), receipt)
    return receipt


def run_dataset(root, name, output, resume_from=None):
    parent = root / "02_duration" / name
    verify_parent(parent)
    parent_freeze = json.loads((parent / "FREEZE.json").read_text(encoding="utf-8"))
    config = parent_freeze["protocol"]["config"]
    spec = config["duration"]["datasets"][name]
    seeds, levels = config["seeds"][:spec["n_seeds"]], config["duration"]["levels"]
    print(f"Loading precision/{name}", flush=True)
    data = load_dataset(name, config["max_benign_frames"])
    assert data.manifest == parent_freeze["inputs"], "Paired reference inputs differ"
    origin_check = origin_invariance(data.train)
    directory = output / name
    protocol = {"stage": "precision_sensitivity", "dataset": name, "spec": spec,
        "seeds": seeds, "levels": levels, "reference_directory": str(parent.resolve()),
        "reference_freeze": parent_freeze["signature"],
        "timestamp_formula": "(operator_ts - operator_ts[0]) / (operator_span / original_span)",
        "origin_check": origin_check,
        "reference_reuse": "Only this campaign's completed duration stage, identical source/input/test hashes; regenerated operator and epoch-normalized input hashes checked per trial",
        "inference": "3 contrasts x all probes/knobs/levels within dataset: paired t BH; TOST delta=.005 Holm; constant spread<1e-12 descriptive",
        "scope": "Post-hoc numerical sensitivity prompted by additional zero gaps in epoch-origin normalization; preserves rounding already present in the original operator"}
    sources = [Path(p) for p in parent_freeze["sources"]] + [Path(__file__),
        Path(__file__).with_name("verify_controls.py"), parent / "FREEZE.json",
        parent / "checkpoint.jsonl", parent / "results.json"]
    signature = freeze(directory, protocol, data.manifest, sources)
    references = {r["key"]: r for r in read_records(parent / "checkpoint.jsonl")}
    checkpoint = directory / "checkpoint.jsonl"
    if resume_from is not None and not checkpoint.exists():
        rows = resume_records(Path(resume_from) / name, signature, checkpoint)
    else:
        rows = read_records(checkpoint)
    done = {r["key"] for r in rows}
    evaluator = None
    for seed in seeds:
        for level in levels:
            for knob in spec["knobs"]:
                condition = f"K{knob}_relative_normalized"
                key = trial_key(seed, level, condition)
                if key in done:
                    continue
                started = time.monotonic()
                degraded = transform(data.train, knob, level, seed)
                variants = duration_controls(data.train, degraded)
                op_key = trial_key(seed, level, f"K{knob}_operator")
                epoch_key = trial_key(seed, level, f"K{knob}_duration_normalized")
                op_hash, epoch_hash = array_hash(*degraded), array_hash(*variants["duration_normalized"])
                assert op_hash == references[op_key]["training_sha256"]
                assert epoch_hash == references[epoch_key]["training_sha256"]
                train = relative_duration_control(data.train, degraded)
                if evaluator is None:
                    evaluator = Evaluator(data, spec["probes"])
                results = evaluator.run(train, seed, key)
                row = {"key": key, "seed": seed, "level": level, "knob": knob,
                    "condition": condition, "freeze": signature,
                    "training_sha256": array_hash(*train), "results": results,
                    "diagnostics": diagnostics(train, data.train),
                    "references": {"original_key": trial_key(seed, 0, "original"),
                                   "operator_key": op_key, "epoch_key": epoch_key},
                    "checks": {"operator_zero_mask_preserved": True,
                               "regenerated_operator_sha256": op_hash,
                               "regenerated_epoch_normalized_sha256": epoch_hash},
                    "elapsed_s": time.monotonic() - started}
                append_record(checkpoint, row)
                rows.append(row)
                print(f"precision/{name} [{len(rows)}] {key}: " + ", ".join(f"{p}={v['auc']:.5f}" for p, v in results.items()), flush=True)
    result = {"stage": "precision_sensitivity", "dataset": name, "completed": True,
        "logical_trials": len(rows), "seeds": seeds, "freeze": signature,
        "cells": summarize(rows, references, name, spec, levels, seeds),
        "family": protocol["inference"], "scope": protocol["scope"]}
    write_json(directory / "results.json", result)
    export_csv(directory / "contrasts.csv", result["cells"])
    export_csv(directory / "trial_metrics.csv", [{"seed": r["seed"], "knob": r["knob"], "level": r["level"],
        "probe": p, "auc": v["auc"], **r["diagnostics"]} for r in rows for p, v in r["results"].items()])
    print("COMPLETE " + json.dumps(verify(directory)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT,
                        help="completed duration campaign to read (default: archived campaign, read-only)")
    parser.add_argument("--output", type=Path, default=None,
                        help="output folder (default: new outputs/runs/precision_controls_<ts>/); with --verify-only, the completed run to verify")
    parser.add_argument("--resume-from", type=Path, default=None,
                        help="previous output folder whose <dataset>/checkpoint.jsonl seeds this run (identical freeze required; default: fresh)")
    parser.add_argument("--datasets", nargs="+", default=["road", "car_hacking", "mirgu"])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        if args.output is not None:
            source_root = receipt_root = Path(args.output)
        else:  # archived results are read-only: the receipt goes to a fresh run folder
            source_root = args.root / "02_duration/precision_sensitivity"
            receipt_root = default_out_dir("precision_controls_verify")
        for name in args.datasets:
            print(json.dumps(verify(source_root / name, receipt_root / name)))
        return
    output = default_out_dir("precision_controls", args.output)
    for name in args.datasets:
        run_dataset(args.root, name, output, args.resume_from)


if __name__ == "__main__":
    main()
