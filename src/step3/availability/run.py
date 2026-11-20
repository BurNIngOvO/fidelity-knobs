"""Run supplementary matched-count random / per-ID contiguous record omission.

Usage (PYTHONPATH=src): python -m step3.availability.run --output outputs/runs/availability_DATE
One parent writes each dataset checkpoint; optional workers evaluate independent trials.
The original Step-3 loaders, feature extractors, probes and statistics are reused.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
from joblib import cpu_count

from core.paths import default_out_dir, guard_write
from step3.constants import PROJECT_ROOT, BASELINE_NAMES_V4
from step3.compute_significance_grid import bh_adjust
from step3.revision_followup.common import (
    Evaluator, adjust_family, array_hash, freeze, load_dataset,
    paired_summary, read_records, write_json,
)
from .transform import apply_mask, diagnostics, omission_masks

DEFAULT_CONFIG = Path(__file__).with_name("config.json")
MODES = ("random", "contiguous")
CONTRASTS = (("contiguous", "random"), ("random", "baseline"),
             ("contiguous", "baseline"))


def export_csv(path, rows):
    """Write a flat, auditable table without adding a dataframe dependency."""
    path = guard_write(path)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, rows):
    """Atomically replace this small checkpoint; preserve the last complete trial."""
    path = guard_write(path)
    temporary = guard_write(path.with_suffix(".jsonl.tmp"))
    with temporary.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def validate_config(config):
    levels, seeds = config["levels"], config["seeds"]
    if not levels or len(set(levels)) != len(levels) or any(not 0 < x < 1 for x in levels):
        raise ValueError("Levels must be distinct fractions strictly between zero and one")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("At least two distinct seeds are required")
    if any(not isinstance(x, int) or x < 0 for x in seeds):
        raise ValueError("Seeds must be nonnegative integers")
    probes = config["probes"]
    if not probes or len(set(probes)) != len(probes) or set(probes) - set(BASELINE_NAMES_V4):
        raise ValueError("Probes must be distinct existing Step-3 probes")


def trial_key(seed, level, mode):
    return f"s{seed}_{mode}_p{level:g}"


def expected_keys(config):
    return {trial_key(s, p, m) for s in config["seeds"]
            for p, m in [(0.0, "baseline")] + [(p, m) for p in config["levels"] for m in MODES]}


def validate_pairs(train, masks):
    """Verify equal per-ID supports and protected spans before fitting any model."""
    if set(masks) != set(MODES):
        raise ValueError("Both omission modes are required")
    ids = train[1]
    for can_id in np.unique(ids):
        positions = np.flatnonzero(ids == can_id)
        supports = [int(masks[mode][positions].sum()) for mode in MODES]
        if supports[0] != supports[1]:
            raise ValueError(f"Unmatched deletion counts for ID {can_id}")
        if any(not np.all(masks[mode][positions[[0, -1]]]) for mode in MODES):
            raise ValueError(f"Lost endpoint for ID {can_id}")


def summarize(rows, config, dataset):
    """Pair seeds, then adjust the declared macro and per-attack families separately."""
    if len(rows) != len(expected_keys(config)) or {r["key"] for r in rows} != expected_keys(config):
        raise ValueError("Checkpoint does not contain exactly the expected trial grid")
    index = {(r["seed"], r["level"], r["condition"]): r for r in rows}
    seeds, probes = config["seeds"], config["probes"]
    attacks = config["expected_attacks"][dataset]
    for row in rows:
        if set(row["results"]) != set(probes):
            raise ValueError("Incomplete probe coverage")
        for result in row["results"].values():
            if set(result["per_attack"]) != set(attacks):
                raise ValueError("Incomplete attack coverage")
            if not np.isclose(result["auc"], np.mean(list(result["per_attack"].values())), atol=1e-14, rtol=0):
                raise ValueError("Macro AUC is not the equal-weight attack average")

    def values(mode, level, probe, attack=None):
        level = 0.0 if mode == "baseline" else level
        results = [index[s, level, mode]["results"][probe] for s in seeds]
        return [r["per_attack"][attack] if attack else r["auc"] for r in results]

    cells, attack_cells, averages = [], [], []
    for probe in probes:
        baseline = float(np.mean(values("baseline", 0, probe)))
        for level, mode in [(0.0, "baseline")] + [(p, m) for p in config["levels"] for m in MODES]:
            v = values(mode, level, probe)
            averages.append({"dataset": dataset, "probe": probe, "level": level,
                             "condition": mode, "mean_auc": float(np.mean(v)),
                             "sd_auc": float(np.std(v, ddof=1)), "n_seeds": len(v),
                             "baseline_mean_auc": baseline, "near_random_baseline": baseline < .55})
        for level in config["levels"]:
            for left, right in CONTRASTS:
                metadata = dict(dataset=dataset, probe=probe, level=level,
                                contrast=f"{left}_minus_{right}", baseline_mean_auc=baseline,
                                near_random_baseline=baseline < .55)
                for attack in [None] + attacks:
                    cell = paired_summary(values(left, level, probe, attack),
                                          values(right, level, probe, attack), **metadata)
                    cell["contrast_policy"] = "range_1e-12"
                    # A zero-width placeholder is not an inferential confidence interval.
                    if cell["test_status"] != "tested":
                        cell["ci95_lo"] = cell["ci95_hi"] = None
                        cell["note"] = "Constant seed differences; descriptive effect only."
                    if attack is None:
                        cells.append(cell)
                    else:
                        attack_cells.append({**cell, "attack": attack})
    for family in (cells, attack_cells):
        adjust_family(family)
        bh_adjust(family, "p_w", "p_w_bh", "wilcoxon_significant_bh")
    return {"dataset": dataset, "complete": True, "trials": len(rows),
            "probe_evaluations": len(rows) * len(probes), "averages": averages,
            "cells": cells, "per_attack_cells": attack_cells}


def source_files(config_path, dataset):
    src = PROJECT_ROOT / "src"
    paths = [Path(__file__), Path(__file__).with_name("transform.py"), config_path,
             src / "step3/revision_followup/common.py", src / "step3/main.py",
             src / "step3/utils.py", src / "step3/constants.py",
             src / "step3/compute_significance_grid.py", src / "step2/main.py",
             src / "step2/utils.py", src / f"configs/{dataset}.py"]
    return paths + sorted((src / "core").rglob("*.py"))


def _trial(data, evaluator, config, directory, signature, seed, level, mode, keep):
    """Evaluate one prevalidated mask; write only uniquely named trial artifacts."""
    started = time.perf_counter()
    key = trial_key(seed, level, mode)
    changed = apply_mask(data.train, keep)
    diagnostic = diagnostics(data.train, changed, keep)
    if not diagnostic["global_span_preserved"] or any(not d["endpoints_preserved"] for d in diagnostic["per_id"]):
        raise ValueError("Omission violated the fixed-span protocol")
    write_json(directory / "diagnostics" / f"{key}.json", diagnostic)
    np.savez_compressed(directory / "masks" / f"{key}.npz", keep=keep)
    results = evaluator.run(changed, seed, key)
    return {"key": key, "freeze": signature, "dataset": data.name, "seed": seed,
            "level": level, "condition": mode, "training_sha256": array_hash(*changed),
            "mask_sha256": array_hash(keep), "retained_frames": len(changed[0]),
            "removed_fraction": diagnostic["removed_fraction"], "results": results,
            "elapsed_seconds": time.perf_counter() - started}


def _tasks(data, config, done):
    for seed in config["seeds"]:
        if trial_key(seed, 0.0, "baseline") not in done:
            yield seed, 0.0, "baseline", np.ones(len(data.train[0]), dtype=bool)
        for level in config["levels"]:
            if all(trial_key(seed, level, mode) in done for mode in MODES):
                continue
            masks = omission_masks(data.train[1], level, seed)
            validate_pairs(data.train, masks)
            for mode in MODES:
                if trial_key(seed, level, mode) not in done:
                    yield seed, level, mode, masks[mode]


def _init_worker(data, config, directory, signature):
    global _WORKER_STATE, _WORKER_EVALUATOR
    # Spawn copies inputs once per worker; prohibit worker-local input mutations.
    for arrays in [data.train, *data.tests.values()]:
        for array in arrays:
            array.setflags(write=False)
    _WORKER_STATE = data, config, directory, signature
    _WORKER_EVALUATOR = None


def _worker_trial(task):
    global _WORKER_EVALUATOR
    data, config, directory, signature = _WORKER_STATE
    if _WORKER_EVALUATOR is None:
        _WORKER_EVALUATOR = Evaluator(data, config["probes"])
    return _trial(data, _WORKER_EVALUATOR, config, directory, signature, *task)


def evaluate_trials(data, config, directory, signature, done=(), workers=1):
    """Yield completed trials; feature and score caches stay local to each worker."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    tasks = _tasks(data, config, set(done))
    if workers == 1:
        evaluator = None
        for task in tasks:
            if evaluator is None:
                evaluator = Evaluator(data, config["probes"])
            yield _trial(data, evaluator, config, directory, signature, *task)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker,
                                 initargs=(data, config, directory, signature)) as pool:
            futures = []
            try:
                for task in tasks:
                    futures.append(pool.submit(_worker_trial, task))
                for future in as_completed(futures):
                    yield future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise


def run_dataset(config, config_path, name, output, workers=1):
    validate_config(config)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    directory = guard_write(Path(output) / name)
    print(f"LOAD {name}", flush=True)
    data = load_dataset(name, max_frames=config["max_frames"])
    if set(data.tests) != set(config["expected_attacks"][name]):
        raise ValueError(f"Unexpected representative attack coverage: {list(data.tests)}")
    protocol = {
        "experiment": "Supplementary message availability / recording completeness",
        "dataset": name, "config": config,
        "intervention": "Delete whole aligned training rows only; keep original first/last occurrence of every ID. Each ID loses min(floor(p*n), max(n-2,0)) rows in either mode.",
        "random": "Uniform sample without replacement from each ID's interior occurrences.",
        "contiguous": "One contiguous block in each ID's interior occurrence sequence; independent placement per ID. Not a common bus-wide outage or bus-off simulation.",
        "rng": "Independent SeedSequence keys (seed,1096173897,CAN_ID,mode); nested masks across levels, no level in RNG key.",
        "levels_reason": "5%,10%,25% are fixed mild/moderate/stress sensitivity settings, not estimated field loss rates.",
        "test": "Existing chronological benign 80/20 split and representative known-label attack tests, rebased once using complete original training data before deletion.",
        "features": "Existing probe preprocessing and feature extraction on retained rows; missing rows induce observed adjacencies. No new gap exclusion or interpolation.",
        "score": "Unrounded ROC AUC, equal-weight macro over representative attacks; unchanged probe settings.",
        "statistics": "Paired seed t tests and 95% CIs; BH over all probe x level x three contrasts within each dataset. Wilcoxon BH robustness and Holm TOST at +/-0.005. Separate per-attack exploratory family. Constant spread <1e-12 descriptive; near-random baseline <0.55 flagged, not filtered.",
        "primary_contrast": "contiguous_minus_random; other two contrasts compare omission to fresh baseline.",
        "scope": f"{len(config['probes'])} existing primary probes, {len(config['seeds'])} seeds for all datasets. Conditional on these recordings; no generator, TSTR, new neural models or DR mapping.",
    }
    protocol["execution"] = {"workers": workers, "start_method": "spawn" if workers > 1 else "serial",
        "trial_timing": "Excludes one-off evaluator/test-feature initialization in each worker.",
        "joblib_cpu_count": cpu_count(), **{k: os.getenv(k) for k in
        ("LOKY_MAX_CPU_COUNT", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    signature = freeze(directory, protocol, data.manifest, source_files(config_path, name))
    checkpoint = directory / "checkpoint.jsonl"
    rows = read_records(checkpoint)
    if {r["key"] for r in rows} - expected_keys(config):
        raise ValueError("Unexpected keys in checkpoint")
    if any(r.get("freeze") != signature for r in rows):
        raise ValueError("Checkpoint does not match frozen sources/inputs/protocol")
    done = {r["key"] for r in rows}
    fits = hits = 0
    (directory / "diagnostics").mkdir(exist_ok=True)
    (directory / "masks").mkdir(exist_ok=True)
    for row in evaluate_trials(data, config, directory, signature, done, workers):
        save_checkpoint(checkpoint, rows + [row])
        rows.append(row)
        fits += sum(not r["cache_hit"] for r in row["results"].values())
        hits += sum(r["cache_hit"] for r in row["results"].values())
        print(f"DONE {name} {len(rows)}/{len(expected_keys(config))} {row['key']} {row['elapsed_seconds']:.1f}s", flush=True)
    if array_hash(*data.train) != data.manifest["training_sha256"]:
        raise ValueError("Original training data mutated")
    for attack, arrays in data.tests.items():
        if array_hash(*arrays) != data.manifest["tests"][attack]["sha256"]:
            raise ValueError(f"Test data mutated: {attack}")
    summary = summarize(rows, config, name)
    summary.update(freeze=signature, fits_this_invocation=fits,
                   cache_hits_this_invocation=hits,
                   input_integrity_verified=True)
    write_json(directory / "results.json", summary)
    for filename, values in [("contrasts", summary["cells"]), ("per_attack_contrasts", summary["per_attack_cells"]),
                             ("mean_auc", summary["averages"])]:
        export_csv(directory / f"{filename}.csv", values)
    export_csv(directory / "trial_metrics.csv", [
        {"seed": r["seed"], "level": r["level"], "condition": r["condition"],
         "probe": p, "auc": v["auc"], "cache_hit": v["cache_hit"],
         "retained_frames": r["retained_frames"], "removed_fraction": r["removed_fraction"]}
        for r in rows for p, v in r["results"].items()])
    print(f"COMPLETE {name}: {len(rows)} trials, input integrity verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+", choices=["car_hacking", "mirgu", "road"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="independent trial workers per dataset (default: 1)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = default_out_dir("availability", args.output)
    for name in args.datasets or config["datasets"]:
        run_dataset(config, args.config, name, output, workers=args.workers)


if __name__ == "__main__":
    main()
