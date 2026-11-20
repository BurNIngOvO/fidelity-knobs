"""Verify completed matched TSTR receipts and compare with the archived campaign.

This is a reporting step: it does not fit models, select hypotheses or pool runs.
--root is the completed matched run to read (default: the archived campaign,
read-only); analysis_corrected.json, the CSV tables and result_review.{json,md}
go to --output (default: a new outputs/runs/tstr_review_<timestamp>/ folder).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from step3.compute_significance_grid import is_constant_contrast  # named contrast policies (audit 2026-09-24)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from step3.constants import BASELINE_DISPLAY, BASELINE_NAMES_V4
from step3.revision_followup.tstr_matched import file_hash, TEMPORAL_PROBES
from step3 import run_tstr_case_study as runner
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3

DEFAULT_ROOT = ROOT / "outputs/reviewer/13_followup_2026-09-07/04_tstr"  # archived campaign: read-only
LEGACY_MAIN = ROOT / "outputs/reviewer/09_tstr/main_fold4_block4096/results.json"
CONTRASTS = ("E_T", "E_P", "E_TP", "C_coherence")


def export_all_metric_tables(run, root):
    cells, contrasts = [], []
    for metric, probes in run["analysis"].items():
        for probe, entry in probes.items():
            context = {"metric": metric, "probe": probe, "eligibility": entry["eligibility"]}
            cells.extend({**context, "variant": variant, "n_seeds": len(entry["seeds"]), "mean": mean}
                         for variant, mean in entry["cell_means"].items())
            for name, value in entry.items():
                if not isinstance(value, dict) or "mean" not in value:
                    continue
                low, high = value.get("ci95") or (None, None)
                contrasts.append({**context, "contrast": name, "n_seeds": value["n"],
                    "mean": value["mean"], "sd": value["sd"], "ci95_low": low, "ci95_high": high,
                    "p_t": value.get("p_t"), "p_bh": value.get("p_t_bh"),
                    "tost_holm_0.005": value.get("tost_holm", {}).get("0.005"),
                    "status": value.get("conclusion", value["status"])})
    for name, rows in (("tstr_cells_all_metrics.csv", cells), ("tstr_contrasts_all_metrics.csv", contrasts)):
        with out_path(root, name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def correct_statistics(raw_run):
    """Recompute original families with an exact-constant guard; preserve every mean.

    NumPy std can be nonzero (~1e-17) for ten identical nonzero floats. Testing
    exact equality of the seed differences avoids manufactured inference without
    imposing a new tolerance on genuinely varying effects.
    """
    original_one_sample = runner.one_sample
    def exact_constant_summary(values):
        values = np.asarray(values, dtype=float)
        if len(values) >= runner.MIN_SEEDS_INFERENCE and is_constant_contrast(values, "all_equal"):
            summary = original_one_sample(np.zeros_like(values))
            summary.update(mean=float(values.mean()), ci95=None)
            return summary
        return original_one_sample(values)
    result = copy.deepcopy(raw_run)
    try:
        runner.one_sample = exact_constant_summary
        result["analysis"] = {metric: runner.analyse(raw_run["records"], metric,
            raw_run["frozen_probe_eligibility"]) for metric in raw_run["analysis"]}
        result["observed_trtr_auc0"] = runner.observed_trtr_auc0(raw_run["records"])
    finally:
        runner.one_sample = original_one_sample
    for probe, value in result["observed_trtr_auc0"].items():
        if "observed_trtr_auc0" in raw_run:
            assert value["mean"] == raw_run["observed_trtr_auc0"][probe]["mean"]
    corrected_constants, adjusted_p_changes = [], []
    for metric, probes in result["analysis"].items():
        for probe, entry in probes.items():
            previous = raw_run["analysis"][metric][probe]
            assert entry["cell_means"] == previous["cell_means"], "Cell means must remain unchanged"
            for name, value in entry.items():
                if not isinstance(value, dict) or "mean" not in value:
                    continue
                old = previous[name]
                assert value["mean"] == old["mean"], "Contrast means must remain unchanged"
                key = {"metric": metric, "probe": probe, "contrast": name}
                if old["status"] == "tested" and value["status"] == "deterministic":
                    corrected_constants.append({**key, "mean": value["mean"], "old_sd": old["sd"],
                        "old_p_t": old["p_t"], "old_conclusion": old.get("conclusion")})
                if old.get("p_t_bh") != value.get("p_t_bh") or old.get("tost_holm") != value.get("tost_holm"):
                    adjusted_p_changes.append(key)
    result["_statistical_correction"] = {
        "reason": "np.std may be positive for an exactly constant nonzero seed-contrast array",
        "constant_rule": "all seed differences exactly equal; no tolerance is introduced",
        "constant_inference": "sd=0, CI=None, p=None, deterministic/descriptive status",
        "families": "Original analyse recomputed in full: same metrics, hypotheses, BH and Holm/TOST families",
        "all_point_estimates_unchanged": True,
        "corrected_false_nonzero_variance": corrected_constants,
        "adjusted_p_entries_changed": adjusted_p_changes,
        "training_or_scores_changed": False,
        "reporting_code_sha256": file_hash(__file__),
    }
    return result


def review(root, legacy_path=LEGACY_MAIN, out_dir=None):
    out_dir = default_out_dir("tstr_review", out_dir)
    run_path = root / "main_fold4_block4096/results.json"
    raw_run = json.loads(run_path.read_text(encoding="utf-8"))
    run = correct_statistics(raw_run)
    corrected_path = out_path(out_dir, "analysis_corrected.json")
    run["_statistical_correction"]["raw_results_sha256"] = file_hash(run_path)
    corrected_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    export_all_metric_tables(run, out_dir)
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    freeze_path = root / "local_freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    rows = run["records"]
    by_cell = {(r["seed"], r["variant"]): r for r in rows}
    meta = run["_metadata"]
    expected = {(seed, variant) for seed in freeze["parameters"]["seeds"]
                for variant in freeze["parameters"]["variants"]}
    stream_groups = {}
    cache_count = 0
    cache_valid = True
    freeze_valid = all(r["local_freeze_sha256"] == file_hash(freeze_path) for r in rows)
    for row in rows:
        if row["variant"] != "real_trtr":
            temporal = row["variant"].startswith("T1")
            key = (row["seed"], temporal)
            stream_groups.setdefault(key, []).append(row["temporal_fingerprint"])
        for probe, source in row["cached_probe_sources"].items():
            reference = by_cell[(source["seed"], source["variant"])]
            cache_count += 1
            cache_valid &= (probe in TEMPORAL_PROBES and row["seed"] == reference["seed"]
                and row["temporal_fingerprint"] == reference["temporal_fingerprint"]
                and row["probes"][probe] == reference["probes"][probe])
    checks = {
        "all_requested_cells_once": len(rows) == len(expected) and set(by_cell) == expected,
        "ten_probes_every_cell": all(set(r["probes"]) == set(BASELINE_NAMES_V4) for r in rows),
        "record_freezes_match": freeze_valid,
        "current_frozen_file_hashes_match": all(file_hash(path) == digest
            for path, digest in freeze["files"].items()),
        "shared_temporal_streams_exact": all(all(f == values[0] for f in values)
                                              for values in stream_groups.values()),
        "cached_results_equal_named_source": cache_valid,
        "all_point_estimates_unchanged_by_statistical_guard": run["_statistical_correction"]["all_point_estimates_unchanged"],
        "historical_split_counts_preserved": all(meta[key] == legacy["_metadata"][key]
            for key in ("n_real_train", "n_holdout", "fold", "block_size", "attacks")),
        "payload_and_id_multisets_exact": all(r["audit"][key] for r in rows if r["audit"]
            for key in ("payload_multiset_exact", "id_multiset_exact")),
        "gap_multisets_exact_up_to_segment_fill": all(
            r["audit"]["gap_multiset_exact_up_to_segment_fill"] for r in rows if r["audit"]),
        "temporal_probe_payload_and_coherence_contrasts_zero": all(
            run["analysis"]["macro"][name][contrast]["mean"] == 0.0
            for name in TEMPORAL_PROBES for contrast in ("E_P", "E_TP", "C_coherence")),
    }
    differences = {}
    for metric, analysis in run["analysis"].items():
        differences[metric] = {}
        for probe, entry in analysis.items():
            old = legacy["analysis"][metric][probe]
            differences[metric][probe] = {
                contrast: {"legacy_mean": old[contrast]["mean"],
                    "matched_mean": entry[contrast]["mean"],
                    "change": entry[contrast]["mean"] - old[contrast]["mean"],
                    "matched_ci95": entry[contrast]["ci95"],
                    "legacy_conclusion": old[contrast].get("conclusion"),
                    "matched_conclusion": entry[contrast].get("conclusion"),
                    "matched_p_bh": entry[contrast].get("p_t_bh"),
                    "matched_tost_holm": entry[contrast].get("tost_holm", {}).get("0.005")}
                for contrast in CONTRASTS}
    legacy_cells = {(row["seed"], row["variant"]): row for row in legacy["records"]}
    preserved = [row for row in rows if row["variant"] in ("real_trtr", "T0P0", "T1P0")]
    median_roundoff = []
    non_median_equal = 0
    for row in preserved:
        archived = legacy_cells[(row["seed"], row["variant"])]
        for probe, current in row["probes"].items():
            previous = archived["probes"][probe]
            non_median_equal += ({k: v for k, v in current.items() if k != "score_medians"} ==
                                {k: v for k, v in previous.items() if k != "score_medians"})
            for attack, medians in current["score_medians"].items():
                for group, value in medians.items():
                    difference = value - previous["score_medians"][attack][group]
                    if difference:
                        median_roundoff.append({"seed": row["seed"], "variant": row["variant"],
                            "probe": probe, "attack": attack, "group": group,
                            "difference": difference})
    reproduction = {
        "n_freshly_evaluated_unchanged_cells": len(preserved),
        "n_probe_dicts_equal_archived": sum(row["probes"][probe] ==
            legacy_cells[(row["seed"], row["variant"])]["probes"][probe]
            for row in preserved for probe in row["probes"]),
        "max_absolute_macro_auc_difference": max(abs(row["probes"][probe]["macro"] -
            legacy_cells[(row["seed"], row["variant"])]["probes"][probe]["macro"])
            for row in preserved for probe in row["probes"]),
        "n_probe_results_equal_excluding_score_medians": non_median_equal,
        "maximum_score_median_difference": max((abs(x["difference"]) for x in median_roundoff), default=0),
        "score_median_differences": median_roundoff,
        "note": "Fresh evaluation, not archived score reuse. Small TimingGMM median roundoff is disclosed; all AUCs and per-attack results are checked separately.",
    }
    checks["unchanged_cells_all_auc_and_attack_results_exact"] = non_median_equal == len(preserved) * 10
    result = {"checks": checks, "n_cells": len(rows), "n_logical_probe_results":
        sum(len(row["probes"]) for row in rows), "n_current_run_cache_hits": cache_count,
        "n_probe_fit_evaluations": sum(len(row["probes"]) for row in rows) - cache_count,
        "seed_counts": dict(Counter(row["seed"] for row in rows)),
        "cell_elapsed_seconds_sum": sum(row["elapsed_s"] for row in rows),
        "test_feature_preparation_s": meta["test_feature_preparation_s"],
        "statistical_guard_correction": run["_statistical_correction"],
        "scientific_source": str(corrected_path),
        "source_hashes": {str(Path(__file__)): file_hash(__file__), str(corrected_path): file_hash(corrected_path),
                          str(run_path): file_hash(run_path), str(legacy_path): file_hash(legacy_path),
                          str(freeze_path): file_hash(freeze_path)},
        "unchanged_cell_reproduction": reproduction, "contrast_comparison": differences}
    out_path(out_dir, "result_review.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    md = ["# Matched-stream TSTR result review", "",
          f"Verification: **{'PASS' if all(checks.values()) else 'FAILED'}**; "
          f"{len(rows)} logical cells, {result['n_logical_probe_results']} probe results, "
          f"{cache_count} explicitly sourced current-run cache hits.", "",
          f"Fresh evaluation of the {len(preserved)} unchanged TRTR/P0 cells: maximum macro-AUC",
          f"difference from the archive = {reproduction['max_absolute_macro_auc_difference']:.12g};",
          f"{reproduction['n_probe_dicts_equal_archived']} complete probe result dictionaries match.", "",
          f"All {non_median_equal} probe results match after excluding score medians. The remaining",
          f"TimingGMM median differences are at most {reproduction['maximum_score_median_difference']:.3g};",
          "this is not a claim that archived raw scores are bit-identical. All AUC metrics and",
          "per-attack result dictionaries match exactly for these unchanged cells.", "",
          "This follow-up was locally frozen after the archived protocol audit. Comparisons with",
          "the archived estimates below are descriptive; the two campaigns are never pooled.", "",
          "Final scientific source: `analysis_corrected.json`. The frozen raw `results.json` is preserved.",
          "An exact-equality guard removes manufactured inference for constant nonzero seed differences",
          "whose NumPy standard deviation rounds to a tiny positive number. Every original BH/TOST",
          "family is recomputed; every cell and contrast mean is unchanged. No model is retrained.", "",
          "| Verification | Passed |", "|---|---|"]
    md += [f"| {key} | {value} |" for key, value in checks.items()]
    md += ["", "## Exact-constant statistical guard corrections", "",
           "| Metric | Probe | Contrast | Mean | Old numerical SD |", "|---|---|---|---:|---:|"]
    for item in run["_statistical_correction"]["corrected_false_nonzero_variance"]:
        md.append(f"| {item['metric']} | {BASELINE_DISPLAY[item['probe']]} | {item['contrast']} | "
                  f"{item['mean']:+.8f} | {item['old_sd']:.3g} |")
    md += ["", "## Macro-AUC contrasts: archived to matched", "",
           "| Probe | E_T old → new | E_P old → new | E_TP old → new | C old → new |",
           "|---|---:|---:|---:|---:|"]
    for probe in BASELINE_NAMES_V4:
        comparison = differences["macro"][probe]
        cells = [f"{comparison[name]['legacy_mean']:+.6f} → {comparison[name]['matched_mean']:+.6f}"
                 for name in CONTRASTS]
        md.append(f"| {BASELINE_DISPLAY[probe]} | " + " | ".join(cells) + " |")
    md += ["", "## Principal corrected estimates", ""]
    selected = [("macro", "timing_gmm", "E_T"), ("macro", "sequence", "E_T"),
                ("macro", "payload", "E_P"), ("macro_known_id", "payload", "E_P"),
                ("macro_seen_id_only", "payload", "E_P"), ("macro", "hybrid_payload", "E_P"),
                ("macro", "hybrid_payload", "E_TP"),
                ("macro", "hybrid", "C_coherence"), ("macro", "hybrid_payload", "C_coherence")]
    for metric, probe, contrast in selected:
        value = run["analysis"][metric][probe][contrast]
        interval = ("constant across seeds; no inferential CI/test" if value["status"] == "deterministic"
                    else f"95% CI [{value['ci95'][0]:+.6f}, {value['ci95'][1]:+.6f}]")
        p_text = "" if value.get("p_t_bh") is None else f"; BH p={value['p_t_bh']:.6g}"
        md.append(f"- {BASELINE_DISPLAY[probe]} / {metric} / {contrast}: "
                  f"**{value['mean']:+.6f}**, {interval}; {value.get('conclusion', value['status'])}{p_text}.")
    md += ["", "All six temporal/ID-only probes have exact-zero payload, interaction and coherence",
           "contrasts because their effective inputs and seeds are held fixed. This removes the old",
           "temporal-realisation variation; it is an invariance check, not new evidence of practical",
           "equivalence for arbitrary architectures. Full-hybrid and HybridPayload effects remain",
           "empirical and must retain their reported uncertainty. A coherence contrast bundles",
           "payload serial order, timing alignment and cross-ID coherence; it cannot isolate K5."]
    md += ["", "## Manuscript linkage", "",
           "- Describe exact matching at fixed (seed,T,block size), with a separate P1 payload RNG.",
           "- Replace block-bootstrap terminology with moving-block permutation (each block once).",
           "- Regenerate the TSTR cell/contrast table from this follow-up; do not mix old and new cells.",
           "- In the current manuscript, update the effect summaries at line 369 and the protocol at line 434;",
           "  replace the TSTR table from the corrected source. Describe this as a locally frozen follow-up,",
           "  since its design followed the audit of already-observed results.",
           "- Describe exact-zero temporal-probe P/coherence contrasts as invariance by matched inputs;",
           "  they are not new statistical evidence that payload cannot matter to other probes.",
           "- Update effect sizes, CI/p values, significance/equivalence descriptions, coherence conclusions",
           "  and any captions, discussion and reviewer response that quote the archived estimates.",
           "- The block-size/fold robustness at line 436 belongs to the archived protocol. The new matched",
           "  run covers only fold 4 / block 4096 / 10 seeds; alternate matched folds were not rerun.",
           "- Preserve the fixed-split, conditional seed-inference and coherence-bundle limitations.", ""]
    out_path(out_dir, "result_review.md").write_text("\n".join(md), encoding="utf-8")
    if not all(checks.values()):
        raise AssertionError(f"TSTR receipt checks failed: {[key for key, value in checks.items() if not value]}")
    print(json.dumps({key: result[key] for key in ("checks", "n_cells", "n_logical_probe_results",
                    "n_current_run_cache_hits", "n_probe_fit_evaluations", "cell_elapsed_seconds_sum")}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="completed matched TSTR run to read (default: archived campaign, read-only)")
    parser.add_argument("--legacy-main", type=Path, default=LEGACY_MAIN)
    parser.add_argument("--output", type=Path, default=None,
                        help="output folder (default: new outputs/runs/tstr_review_<ts>/)")
    args = parser.parse_args()
    review(args.root, args.legacy_main, args.output)
