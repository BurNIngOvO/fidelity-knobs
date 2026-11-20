#!/usr/bin/env python
"""Rebuild step3_results.json from a checkpoint JSONL file.

Used when additional seeds were run but the results file wasn't regenerated.
Reads a checkpoint (default: the archived ``outputs/<ds>/step3_v4/step3_checkpoint.jsonl``,
read-only), assembles structured results, computes degradation curves and heatmaps, and writes
``step3_results.json`` into a run folder (``--out-dir``; default ``outputs/runs/rebuild_step3_<ts>/<ds>``).

Audit 2026-09-24 (B-10, V-02, A-06): never writes into the frozen archive; the rebuild date comes
from the clock; ``n_cells`` (knobs x levels x seeds) and ``n_evaluations`` (x attacks x probes) are
recorded separately; the source checkpoint hash and its duplicate-row count are recorded; NaN/Inf
are serialised through ``step3.utils.clean_json`` (the same encoder as ``step3.main``).
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.paths import default_out_dir, out_path, sha256_file  # noqa: E402
from step3.checkpoint import load_checkpoint_file  # noqa: E402
from step3.data_utils import build_structured_results  # noqa: E402
from step3.utils import checkpoint_path, clean_json  # noqa: E402
from step3.constants import BASELINE_NAMES_V4, KNOB_DEFINITIONS  # noqa: E402
from step3.main import compute_v4_category_aggregates  # noqa: E402


def rebuild_dataset(config, checkpoint=None, out_dir=None):
    """Rebuild step3_results.json from a checkpoint for one dataset; returns the seeds found."""
    print(f"\n{'='*70}")
    print(f"Rebuilding: {config.display_name}")
    print(f"{'='*70}")

    cp = Path(checkpoint) if checkpoint else checkpoint_path(config, v4=True)   # read-only source
    out_dir = default_out_dir("rebuild_step3", out_dir, dataset=config.name)
    baseline_names = BASELINE_NAMES_V4

    _, all_records, cp_stats = load_checkpoint_file(cp)
    print(f"  Loaded {cp_stats['n_rows']} checkpoint records "
          f"({cp_stats['n_unique_keys']} unique keys) from {cp}")

    all_seeds = sorted(set(r["seed"] for r in all_records))
    all_knobs = sorted(set(r["knob_id"] for r in all_records))
    all_levels = sorted(set(r["level"] for r in all_records))
    all_attacks = set()
    for r in all_records:
        all_attacks.update(k for k in r.get("attacks", {}).keys() if not k.startswith("_"))
    all_attacks = sorted(all_attacks)

    print(f"  Seeds: {all_seeds}")
    print(f"  Knobs: {all_knobs}")
    print(f"  Levels: {all_levels}")
    print(f"  Attacks: {all_attacks}")

    structured = build_structured_results(all_records)

    degradation_curves = {}
    n_attempted = 0
    n_valid = 0
    for kid, kdata in sorted(structured.items()):
        kname = kdata["knob_name"]
        curves = {bname: [] for bname in baseline_names}
        sorted_levels = sorted(kdata["levels"].keys(), key=float)
        for lvl_key in sorted_levels:
            seed_data = kdata["levels"][lvl_key]["seeds"]
            for bname in curves:
                seed_means = []
                for sd_key, attacks in seed_data.items():
                    aucs = []
                    for atk_name, bmetrics in attacks.items():
                        n_attempted += 1
                        v = bmetrics.get(bname, {}).get("roc_auc")
                        if v is not None and isinstance(v, (int, float)) and not math.isnan(v):
                            aucs.append(v)
                            n_valid += 1
                    if aucs:
                        seed_means.append(np.mean(aucs))
                if seed_means:
                    curves[bname].append({
                        "level": float(lvl_key),
                        "mean": round(float(np.mean(seed_means)), 4),
                        "std": round(float(np.std(seed_means)), 4),
                    })
        degradation_curves[f"knob_{kid}_{kname}"] = curves
    print(f"  Aggregation: {n_valid}/{n_attempted} AUC values valid")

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

    v4_agg = compute_v4_category_aggregates(all_records, baseline_names)

    n_cells = len(all_knobs) * len(all_levels) * len(all_seeds)
    output = {
        "_metadata": {
            "dataset": config.display_name,
            "step": 3,
            "code_version": "v4.1 -- timestamp rebasing + CI fix",
            "degradation_levels": all_levels,
            "random_seeds": all_seeds,
            "knobs_run": all_knobs,
            "representative_attacks": all_attacks,
            "elapsed_s": 0,  # rebuild, no timing
            "n_cells": n_cells,
            "n_evaluations": n_cells * len(all_attacks) * len(baseline_names),
            "n_unique_keys": cp_stats["n_unique_keys"],
            "n_rows": cp_stats["n_rows"],
            "n_duplicate_rows": cp_stats["n_duplicate_rows"],
            "source_checkpoint": str(cp),
            "source_checkpoint_sha256": sha256_file(cp),
            "rebuild_note": f"Rebuilt from checkpoint on {datetime.now(timezone.utc).date().isoformat()}",
            "nonfinite_encoding": "str (step3.utils.clean_json)",
        },
        "knob_definitions": KNOB_DEFINITIONS,
        "results": structured,
        "degradation_curves": degradation_curves,
        "summary_heatmap": summary_heatmap,
    }
    if v4_agg is not None:
        output["v4_aggregates"] = v4_agg

    results_path = out_path(out_dir, "step3_results.json")
    with open(results_path, "w") as f:
        json.dump(clean_json(output), f, indent=2)
    print(f"  Saved: {results_path}")
    print(f"  Seeds in output: {all_seeds}")
    return all_seeds


if __name__ == "__main__":
    from configs.car_hacking import CarHackingConfig
    from configs.mirgu import MirguConfig
    from configs.road import RoadConfig

    datasets = {
        "car_hacking": CarHackingConfig(),
        "mirgu": MirguConfig(),
        "road": RoadConfig(),
    }
    ap = argparse.ArgumentParser(description="Rebuild step3_results.json from a checkpoint into a run folder")
    ap.add_argument("dataset", nargs="?", default="car_hacking", choices=list(datasets) + ["all"])
    ap.add_argument("--checkpoint", default=None,
                    help="checkpoint JSONL to read (default: the archived step3_v4 checkpoint, read-only)")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: outputs/runs/rebuild_step3_<timestamp>/<dataset>/)")
    args = ap.parse_args()

    if args.dataset == "all":
        if args.checkpoint:
            ap.error("--checkpoint applies to a single dataset")
        for name, cfg in datasets.items():
            rebuild_dataset(cfg, out_dir=(Path(args.out_dir) / name) if args.out_dir else None)
    else:
        rebuild_dataset(datasets[args.dataset], checkpoint=args.checkpoint, out_dir=args.out_dir)
