"""Read-only audit of exact-constant inference in the archived main grid.

Reuse the original grid loaders, pairing, BH families, TOST margin and summary
logic. Diagnostic corrected reconstructions (audit.json, corrected_diagnostic_grid.json,
audit.md) are written to --out-dir (default: a new
outputs/runs/audit_legacy_significance_guard_<timestamp>/ folder); the archived
follow-up copy is read-only. No training, historical source edit, or historical
output replacement occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from step3 import compute_significance_grid as grid
from step3.revision_followup.tstr_matched import file_hash
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3

OUTPUT = ROOT / "outputs/reviewer/13_followup_2026-09-07/04_tstr/statistical_guard_audit"  # archived: read-only
ARCHIVE = ROOT / "outputs/reviewer/02_significance/significance_grid_v4.json"
OFF_TARGET = ARCHIVE.with_name("off_target_summary_2026-09-03.json")


def cell_key(cell):
    return tuple(cell.get(key) for key in ("dataset", "knob", "level", "baseline", "attack"))


def off_target_counts(blocks):
    counts = {}
    for dataset, block in blocks.items():
        rows = [c for c in block["cells"] if c["level"] == 1 and
                c["test_status"] == "tested" and not c["on_target"] and not c["near_random"]]
        counts[dataset] = {"off_target_tested": len(rows),
                          "off_target_significant_bh": sum(c.get("sig_t_bh_L1", False) for c in rows)}
    return {"datasets": counts, "overall": {key: sum(row[key] for row in counts.values())
            for key in ("off_target_tested", "off_target_significant_bh")}}


def main(out_dir=None):
    out_dir = default_out_dir("audit_legacy_significance_guard", out_dir)
    archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    archived_counts = json.loads(OFF_TARGET.read_text(encoding="utf-8"))
    near_random, near_random_path = grid.load_near_random_map()
    sources = [Path(grid.__file__), ARCHIVE, OFF_TARGET, Path(near_random_path),
               *[Path(block["checkpoint"]) for block in archive["single_knob"].values()]]
    hashes = {str(path): file_hash(path) for path in sources}
    original = grid.paired_tests

    def inspected_tests(x_level, x_zero, *, repair=False):
        differences = np.asarray(x_level, dtype=float) - np.asarray(x_zero, dtype=float)
        exact_constant = bool(len(differences) >= 2 and np.all(differences == differences[0]))
        legacy = original(x_level, x_zero)
        result = legacy
        if repair and exact_constant:
            result = original(np.zeros_like(differences), np.zeros_like(differences))
            result.update(mean_delta=float(differences.mean()), median_delta=float(np.median(differences)),
                          ci95_lo=None, ci95_hi=None,
                          within_delta_descriptive=bool(abs(differences.mean()) < grid.EQUIV_DELTA))
        result["_guard_audit"] = {
            "exact_constant": exact_constant,
            "false_nonzero_variance": exact_constant and legacy["test_status"] == "tested",
            "unique_difference_count": len(np.unique(differences)),
            "difference_range": float(np.ptp(differences)),
            "differences": differences.tolist(),
            "original_sd": legacy["sd_delta"],
        }
        return result

    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        try:
            grid.paired_tests = inspected_tests
            reconstructed = {ds: grid.run_single_knob_grid(ds, near_random) for ds in grid.DATASETS}
            road_original = grid.run_road_exploratory(near_random)
            grid.paired_tests = lambda a, b: inspected_tests(a, b, repair=True)
            corrected = {ds: grid.run_single_knob_grid(ds, near_random) for ds in grid.DATASETS}
            road_corrected = grid.run_road_exploratory(near_random)
        finally:
            grid.paired_tests = original

    parity = []
    bugs, conclusions, adjusted, coverage, constant_counts = [], [], [], {}, {}
    groups = [(f"single_knob.{ds}", archive["single_knob"][ds], reconstructed[ds], corrected[ds])
              for ds in grid.DATASETS]
    groups.append(("road_exploratory", archive["road_exploratory"], road_original, road_corrected))
    for group, stored, old, new in groups:
        for kind in ("cells", "per_attack_cells"):
            archived = {cell_key(cell): cell for cell in stored[kind]}
            rebuilt = {cell_key(cell): cell for cell in old[kind]}
            assert set(archived) == set(rebuilt)
            label = f"{group}.{kind}"
            coverage[label] = len(new[kind])
            constant_counts[label] = {
                "exact_constant": sum(c["_guard_audit"]["exact_constant"] for c in new[kind]),
                "exact_constant_nonzero": sum(c["_guard_audit"]["exact_constant"] and c["mean_delta"] != 0 for c in new[kind]),
                "nonconstant_range_below_1e-12": sum(0 < c["_guard_audit"]["difference_range"] < 1e-12 for c in new[kind]),
            }
            for cell in new[kind]:
                key = cell_key(cell)
                prior, disk = rebuilt[key], archived[key]
                context = {"group": label, **{k: cell[k] for k in
                           ("dataset", "knob", "level", "baseline", "attack") if k in cell}}
                # Reproduction checks establish that this diagnostic uses the archived population.
                fields = ("n_seeds", "mean_delta", "sd_delta", "test_status", "p_t", "p_w",
                          "ci95_lo", "ci95_hi", "tost_p", "conclusion")
                mismatches = {k: {"archive": disk.get(k), "reconstructed": prior.get(k)} for k in fields
                              if disk.get(k) != prior.get(k)}
                if mismatches:
                    parity.append({**context, "mismatches": mismatches})
                assert cell["mean_delta"] == prior["mean_delta"] == disk["mean_delta"]
                if cell["_guard_audit"]["false_nonzero_variance"]:
                    bugs.append({**context, "mean": cell["mean_delta"],
                        "seed_differences": cell["_guard_audit"]["differences"],
                        "old_sd": disk["sd_delta"], "old_p_t": disk["p_t"],
                        "old_ci95": [disk["ci95_lo"], disk["ci95_hi"]],
                        "old_conclusion": disk.get("conclusion"), "new_conclusion": cell.get("conclusion")})
                if prior.get("conclusion") != cell.get("conclusion"):
                    conclusions.append({**context, "old": prior.get("conclusion"), "new": cell.get("conclusion")})
                changed = {k: {"old": prior.get(k), "new": cell.get(k)} for k in prior
                           if ("_bh" in k or k == "tost_p") and prior.get(k) != cell.get(k)}
                if changed:
                    adjusted.append({**context, "changes": changed})
    before, after = off_target_counts(reconstructed), off_target_counts(corrected)
    assert before["datasets"] == archived_counts["datasets"]
    assert before["overall"] == archived_counts["overall"]
    assert hashes == {str(path): file_hash(path) for path in sources}
    result = {
        "scope": "Archived single-knob macro/per-attack grids and ROAD exploratory families; interactions/deep probes are outside this bounded audit.",
        "historical_files_unchanged": True, "source_sha256": hashes,
        "audit_code_sha256": file_hash(__file__), "coverage": coverage,
        "constant_counts": constant_counts,
        "coverage_note": "Counts are family-cell instances; ROAD exploratory includes cells also present in the near-random-filtered main ROAD families.",
        "archive_reproduction_mismatches": parity, "all_point_estimates_exactly_unchanged": True,
        "false_variance_cases": bugs, "false_variance_counts": dict(Counter(x["group"] for x in bugs)),
        "conclusion_changes": conclusions, "adjusted_p_changes": adjusted,
        "off_target_before": before, "off_target_after": after,
        "warnings": dict(Counter(str(w.message) for w in emitted)),
        "minimum_repair": "Use exact equality before std in paired_tests; keep deterministic effects descriptive with no CI/p; rerun whole original dataset L1/ALL BH and ROAD exploratory/per-attack families plus downstream summaries. Preserve original pairing/near-random exclusions/TOST delta=0.005. No training needed. Corrected outputs remain diagnostic here and do not resolve the independent historical mixed K1 operator provenance issue.",
    }
    out_path(out_dir, "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    out_path(out_dir, "corrected_diagnostic_grid.json").write_text(json.dumps(
        {"single_knob": corrected, "road_exploratory": road_corrected}, indent=2) + "\n", encoding="utf-8")
    lines = ["# Archived main-grid exact-constant guard audit", "",
             "Read-only audit: historical files and model outputs are unchanged. This is an independent",
             "statistical reconstruction; it does not resolve historical K1 operator provenance.", "",
             f"Reproduction mismatches: {len(parity)}. All point estimates are unchanged.",
             f"False nonzero-variance cases: {len(bugs)}; conclusion changes: {len(conclusions)}.",
             f"Exactly constant instances: {sum(x['exact_constant'] for x in constant_counts.values())}, including "
             f"{sum(x['exact_constant_nonzero'] for x in constant_counts.values())} nonzero constants. All were already deterministic.",
             f"Nonconstant instances with range below 1e-12: {sum(x['nonconstant_range_below_1e-12'] for x in constant_counts.values())}.",
             result["coverage_note"],
             "", "| Family block | Cells audited | False variance |", "|---|---:|---:|"]
    lines += [f"| {key} | {count} | {result['false_variance_counts'].get(key, 0)} |" for key, count in coverage.items()]
    lines += ["", "| Dataset | Archived off-target significant/tested | Corrected |", "|---|---:|---:|"]
    for ds in grid.DATASETS:
        a, b = before["datasets"][ds], after["datasets"][ds]
        lines.append(f"| {ds} | {a['off_target_significant_bh']}/{a['off_target_tested']} | {b['off_target_significant_bh']}/{b['off_target_tested']} |")
    lines += [f"| Overall | {before['overall']['off_target_significant_bh']}/{before['overall']['off_target_tested']} | {after['overall']['off_target_significant_bh']}/{after['overall']['off_target_tested']} |", "",
              "## Affected entries", "", "| Group | Dataset | Knob | Level | Probe | Attack | Mean | Old SD | Old p | Old conclusion |", "|---|---|---|---|---|---|---:|---:|---:|---|"]
    lines += [f"| {x['group']} | {x.get('dataset')} | K{x['knob']} | {x['level']} | {x['baseline']} | {x.get('attack', '--')} | {x['mean']:+.9g} | {x['old_sd']:.3g} | {x['old_p_t']:.3g} | {x['old_conclusion']} |" for x in bugs]
    lines += ["", "## Minimal correction", "", result["minimum_repair"], "",
              "Full exact seed differences, affected adjusted p values, and corrected diagnostic family",
              "outputs are retained in the JSON files. The strict guard has no tolerance threshold."]
    out_path(out_dir, "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"coverage": coverage, "reproduction_mismatches": len(parity),
                     "false_variance_counts": result["false_variance_counts"],
                     "conclusion_changes": len(conclusions), "off_target_before": before,
                     "off_target_after": after}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output folder (default: new outputs/runs/audit_legacy_significance_guard_<ts>/)")
    main(parser.parse_args().out_dir)
