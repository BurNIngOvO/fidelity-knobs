"""Post-hoc provenance audit: compare archived AUCs and rerun one old-RNG cell.

Uses the unchanged operator, dataset loader and Evaluator. No historical or
ongoing campaign output is altered. Run this file directly with --fit-once.
Outputs go to --output (default: a new outputs/runs/archived_rng_audit_<timestamp>/
folder); the archived audit folder and the campaign checkpoints are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from step3.main import degrade_training_data
from step3.revision_followup.common import (
    CAMPAIGN_ROOT, Evaluator, array_hash, file_hash, freeze, load_dataset, write_json,
)
from step3.revision_followup.reanalysis import write_csv
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3

ROOT = SRC.parent
OUTPUT = CAMPAIGN_ROOT / "01_reanalysis/archived_rng_audit"  # archived audit: read-only reference
FIRST = {42, 123, 456, 789, 1024}
PROBES = ["timing_gmm", "hybrid_timing", "hybrid"]


def snapshot(path):
    """Read a single consistent byte snapshot; tolerate a live final partial row."""
    raw = path.read_bytes()
    lines, rows = raw.decode("utf-8").splitlines(), []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return rows, {"path": path.as_posix(), "bytes": len(raw),
                  "sha256": hashlib.sha256(raw).hexdigest(), "n_records": len(rows),
                  "snapshot_utc": datetime.now(timezone.utc).isoformat()}


def historical_lookup(rows):
    keys = [(r["seed"], r["knob_id"], r["level"]) for r in rows]
    return dict(zip(keys, rows)), {"duplicate_keys": sum(n - 1 for n in Counter(keys).values()),
                                  "selection": "last record per seed/knob/level, matching archive rebuild"}


def compare(rows, archived, dataset, convention):
    out = []
    for row in rows:
        condition = row["condition"]
        if condition == "original":
            knob = 1
        elif condition.endswith("_operator"):
            knob = int(condition.split("_")[0][1:])
        else:
            continue
        old = archived.get((row["seed"], knob, row["level"]))
        if old is None:
            continue
        for probe, metrics in row["results"].items():
            for attack, auc in metrics["per_attack"].items():
                reference = old["attacks"][attack][probe]["roc_auc"]
                new = round(auc, 4)
                out.append({"dataset": dataset, "rng_convention": convention,
                    "condition": condition, "knob": knob, "level": row["level"],
                    "seed": row["seed"], "seed_group": "initial_five" if row["seed"] in FIRST else "added_five",
                    "probe": probe, "attack": attack, "new_auc_unrounded": auc,
                    "new_auc_4dp": new, "archived_auc_4dp": reference,
                    "difference_4dp": round(new - reference, 8),
                    "exact_at_archived_4dp": abs(new - reference) < 1e-12})
    return out


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["rng_convention"], row["condition"], row["seed_group"])].append(row)
    return [{"dataset": key[0], "rng_convention": key[1], "condition": key[2], "seed_group": key[3],
             "seeds": sorted({r["seed"] for r in group}), "comparisons": len(group),
             "exact_4dp": sum(r["exact_at_archived_4dp"] for r in group),
             "max_abs_4dp_difference": max(abs(r["difference_4dp"]) for r in group)}
            for key, group in sorted(groups.items())]


def git_evidence(output):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8")
    evidence = []
    for commit in ("17836ae", "b42e96a", "HEAD"):
        source = git("show", f"{commit}:src/step3/main.py")
        matches = [{"line": i, "text": line} for i, line in enumerate(source.splitlines(), 1)
                   if "default_rng((seed, knob_id" in line]
        evidence.append({"revision": commit, "identity": git("show", "-s", "--format=%H%n%aI%n%s", commit).strip(),
                         "main_source_sha256": hashlib.sha256(source.encode()).hexdigest(), "rng_lines": matches})
    diff = git("diff", "17836ae", "b42e96a", "--", "src/step3/main.py")
    out_path(output, "git_main_rng_change.diff").write_text(diff, encoding="utf-8")
    write_json(output / "git_evidence.json", evidence)
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None,
                        help="output folder (default: new outputs/runs/archived_rng_audit_<ts>/; the archived audit is read-only)")
    parser.add_argument("--fit-once", action="store_true", help="Run only CH seed42/K1/L1 with the historical x100 key")
    args = parser.parse_args(argv)
    output = default_out_dir("archived_rng_audit", args.output)
    protocol = out_path(output, "protocol.md")
    if not protocol.exists():
        protocol.write_text("""# Post-hoc archived RNG audit protocol

Written before the diagnostic fit. The parent observed that current x10000 K1
outputs differ from archived first-five-seed AUCs but reproduce added seeds.
This audit is selected after seeing that pattern, not preregistered inference.

1. Preserve hashes of old inputs and snapshot live new checkpoints once.
2. Compare all available original/operator per-attack AUCs at archived 4dp;
   separate initial seeds 42,123,456,789,1024 from added seeds.
3. Trace the RNG change in Git and archived code, without assuming a commit's
   source was necessarily the source used to generate its bundled outputs.
4. Fit exactly one informative condition: CH seed42, K1 level1, RNG tuple
   (42,1,int(1*100)), with the current unchanged operator and existing loader/
   evaluator, for timing_gmm, hybrid_timing and hybrid (four attacks each).
   Reuse current x10000 output for comparison; do not fit it again.
5. An exact 12-score match supports the old convention for that audited cell,
   not a complete proof of the original environment or every archived cell.
6. Keep all canonical outputs, frozen controls and manuscript unchanged.
""", encoding="utf-8")
    evidence = git_evidence(output)
    comparisons, provenance, old_data = [], {}, {}
    for dataset in ("car_hacking", "mirgu"):
        old_path = ROOT / f"outputs/{dataset}/step3_v4/step3_checkpoint.jsonl"
        old, old_meta = snapshot(old_path)
        lookup, duplicates = historical_lookup(old)
        old_data[dataset] = lookup
        current_path = CAMPAIGN_ROOT / "02_duration" / dataset / "checkpoint.jsonl"
        current, current_meta = snapshot(current_path) if current_path.exists() else ([], None)
        provenance[dataset] = {"archived": {**old_meta, **duplicates}, "current_snapshot": current_meta}
        comparisons += compare(current, lookup, dataset, "current_x10000")
    write_json(output / "comparison_input_snapshots.json", provenance)
    write_csv(output / "current_vs_archived.csv", comparisons)
    write_json(output / "comparison_summary.json", grouped(comparisons))
    fit_path = output / "seed42_k1_level1_x100_result.json"
    if args.fit_once and not fit_path.exists():
        print("Loading CH for exactly one historical-RNG cell", flush=True)
        data = load_dataset("car_hacking")
        config = {"purpose": "Post-hoc historical execution provenance audit", "dataset": "car_hacking",
                  "seed": 42, "knob": 1, "level": 1.0, "rng_tuple": [42, 1, 100], "probes": PROBES}
        sources = [Path(__file__), Path(__file__).with_name("common.py"), SRC / "step3/main.py",
                   SRC / "step3/knobs.py", SRC / "step2/main.py", SRC / "step2/utils.py",
                   SRC / "step3/utils.py", SRC / "configs/car_hacking.py"]
        signature = freeze(output / "diagnostic_fit", config,
                           {"dataset": data.manifest, "archive": provenance["car_hacking"]["archived"]}, sources)
        train = degrade_training_data(1, *data.train, 1.0, np.random.default_rng((42, 1, 100)))
        evaluator = Evaluator(data, PROBES)
        started = time.monotonic()
        result = evaluator.run(train, 42, "historical_x100|42|K1|1.0")
        write_json(fit_path, {"seed": 42, "level": 1.0, "condition": "K1_operator",
                    "rng_tuple": [42, 1, 100], "freeze": signature, "training_sha256": array_hash(*train),
                    "results": result, "fits": evaluator.total_fits, "cache_hits": evaluator.total_hits,
                    "elapsed_seconds_evaluator": time.monotonic() - started})
    fit_comparisons = []
    if fit_path.exists():
        fit_comparisons = compare([json.loads(fit_path.read_text(encoding="utf-8"))],
                                 old_data["car_hacking"], "car_hacking", "diagnostic_x100")
        write_csv(output / "diagnostic_x100_vs_archived.csv", fit_comparisons)
    immutable_checks = {name: file_hash(Path(meta["archived"]["path"])) == meta["archived"]["sha256"]
                        for name, meta in provenance.items()}
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(), "posthoc": True,
               "git_evidence": evidence, "current_comparison_groups": grouped(comparisons),
               "diagnostic_fit_groups": grouped(fit_comparisons), "archived_inputs_unchanged": immutable_checks,
               "scope": "Only one x100 fit; available current checkpoints compared without refitting; 4dp reproduction is not score-array identity"}
    write_json(output / "audit_summary.json", summary)
    print(json.dumps({"comparison_groups": summary["current_comparison_groups"],
                      "diagnostic": summary["diagnostic_fit_groups"], "archive_unchanged": immutable_checks}), flush=True)
    assert all(immutable_checks.values())


if __name__ == "__main__":
    main()
