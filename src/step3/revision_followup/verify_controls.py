"""Independent output coverage, provenance and paired-arithmetic verification.

Reads the completed stage folders under --root (default: the archived campaign,
read-only); receipts go to --output (default: a new
outputs/runs/verify_controls_<timestamp>/ folder, mirroring <stage>/<dataset>/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from step3.revision_followup.common import CAMPAIGN_ROOT, file_hash, read_records, write_json
from step3.revision_followup.controls import summarize, trial_key
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3


def verify(directory):
    result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    frozen = json.loads((directory / "FREEZE.json").read_text(encoding="utf-8"))
    body = {k: frozen[k] for k in ("protocol", "inputs", "sources", "environment")}
    assert frozen["signature"] == hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    assert all(file_hash(path) == checksum for path, checksum in frozen["sources"].items()), "Source changed since freeze"
    config = frozen["protocol"]["config"]
    stage, dataset = result["stage"], result["dataset"]
    spec = config[stage]["datasets"][dataset]
    seeds = config["seeds"][:spec["n_seeds"]]
    levels = config[stage]["levels"]
    rows = read_records(directory / "checkpoint.jsonl")
    lookup = {r["key"]: r for r in rows}
    variants = ([f"K{k}_{v}" for k in spec.get("knobs", []) for v in
                ("operator", "duration_only", "duration_normalized")] if stage == "duration" else
                [f"K{spec['pair'][0]}", f"K{spec['pair'][1]}",
                 f"K{spec['pair'][0]}_then_K{spec['pair'][1]}", f"K{spec['pair'][1]}_then_K{spec['pair'][0]}"])
    expected = {trial_key(s, 0, "original") for s in seeds}
    expected.update(trial_key(s, level, condition) for s in seeds for level in levels for condition in variants)
    assert set(lookup) == expected, "Missing or unexpected trials"
    cache_checks = macro_checks = baseline_comparisons = 0
    for row in rows:
        assert row["freeze"] == frozen["signature"]
        assert set(row["results"]) == set(spec["probes"])
        assert row["diagnostics"]["negative_gap_count"] == 0
        for probe, values in row["results"].items():
            assert set(values["per_attack"]) == set(frozen["inputs"]["tests"])
            assert all(0 <= auc <= 1 for auc in values["per_attack"].values())
            assert values["auc"] == float(np.mean(list(values["per_attack"].values())))
            macro_checks += 1
            if values["cache_hit"]:
                origin = lookup[values["source_key"]]["results"][probe]
                for key in ("auc", "per_attack", "score_sha256", "training_dependency_sha256"):
                    assert values[key] == origin[key], f"Cache mismatch: {row['key']}/{probe}/{key}"
                cache_checks += 1
        if row["condition"] == "original":
            assert row["training_sha256"] == frozen["inputs"]["training_sha256"]
            parity = row["archived_parity"]
            assert parity["status"].startswith("matched"), "Baseline lacks archived comparison"
            assert parity["max_abs_difference"] <= .00010001
            baseline_comparisons += parity["comparisons"]
    controls = []
    for seed in seeds:
        base = lookup[trial_key(seed, 0, "original")]
        for level in levels:
            if stage == "duration":
                for knob in spec["knobs"]:
                    op, stretch, norm = [lookup[trial_key(seed, level, f"K{knob}_{v}")]["diagnostics"]
                        for v in ("operator", "duration_only", "duration_normalized")]
                    assert np.isclose(norm["duration_ratio"], 1., rtol=1e-10)
                    assert np.isclose(stretch["duration_ratio"], op["duration_ratio"], rtol=1e-10)
                    # At epoch-scale timestamp origins, normalization may round
                    # a few small positive gaps to zero. Report this separately;
                    # do not silently call the masks exactly identical.
                    assert norm["zero_gap_fraction"] >= op["zero_gap_fraction"]
                    assert stretch["zero_gap_fraction"] == base["diagnostics"]["zero_gap_fraction"]
                    controls.append({"seed": seed, "knob": knob, "level": level, "span_match": "pass",
                        "normalization_additional_zero_fraction": norm["zero_gap_fraction"] - op["zero_gap_fraction"]})
            else:
                a, b = spec["pair"]
                ab = lookup[trial_key(seed, level, f"K{a}_then_K{b}")]
                ba = lookup[trial_key(seed, level, f"K{b}_then_K{a}")]
                equal = ab["training_sha256"] == ba["training_sha256"]
                if spec["pair"] == [1, 4]:
                    assert equal, "Disjoint K1/K4 operators should commute with matched draws"
                    assert all(ab["results"][p]["score_sha256"] == ba["results"][p]["score_sha256"] for p in spec["probes"])
                controls.append({"seed": seed, "level": level, "AB_BA_input_identical": equal})
    recomputed = summarize(rows, stage, dataset, spec, levels, seeds)
    assert recomputed["cells"] == result["cells"], "Paired statistics differ from checkpoint recomputation"
    return {"status": "pass", "dataset": dataset, "stage": stage, "logical_trials": len(rows),
            "source_hashes_verified": len(frozen["sources"]), "macro_auc_checks": macro_checks,
            "cache_checks": cache_checks, "archived_baseline_attack_comparisons": baseline_comparisons,
            "paired_contrasts_recomputed": len(result["cells"]), "controls": controls,
            "result_sha256": file_hash(directory / "results.json"),
            "checkpoint_sha256": file_hash(directory / "checkpoint.jsonl"),
            "limits": "Post-run output audit; same prior captures, seeds are not independent recordings."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT,
                        help="campaign folder holding <stage>/<dataset>/results.json (default: archived campaign, read-only)")
    parser.add_argument("--output", type=Path, default=None,
                        help="receipt folder (default: new outputs/runs/verify_controls_<ts>/)")
    args = parser.parse_args()
    out_dir = default_out_dir("verify_controls", args.output)
    receipts = []
    for stage in ("02_duration", "03_interaction"):
        for path in sorted((args.root / stage).glob("*/results.json")):
            receipt = verify(path.parent)
            write_json(out_path(out_dir, stage, path.parent.name, "verification.json"), receipt)
            receipts.append(receipt)
    write_json(out_path(out_dir, "control_verification.json"), receipts)
    print(json.dumps([{k: r[k] for k in ("status", "stage", "dataset", "logical_trials", "cache_checks")}
                      for r in receipts], indent=2))


if __name__ == "__main__":
    main()
