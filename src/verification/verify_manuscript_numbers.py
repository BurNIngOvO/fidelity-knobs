"""
Manuscript Number Verification
==============================

Two layers:

1. **Claims registry (2026-09-24, audit Phase 3.3 -- B-11 / MG-19 / MG-03).** A JSON registry
   under ``src/verification/claims/`` lists every numeric assertion of one manuscript snapshot,
   the artifact field it must equal and the tolerance. The registry names the snapshot's
   ``main.tex`` and its SHA-256; when that file is present its hash must match, otherwise the
   run stops (the registry is for one snapshot only). Claims whose artifact is outside the
   repository are listed as ``external`` and reported as not checked, never dropped::

       python src/verification/verify_manuscript_numbers.py                       # default registry
       python src/verification/verify_manuscript_numbers.py --claims src/verification/claims/overleaf_2026-09-23.json
       python src/verification/verify_manuscript_numbers.py --claims src/verification/claims/historical_template_2026-04.json

   Default registry: ``claims/overleaf_2026-09-23.json`` (the Overleaf snapshot of 2026-09-23).
   A later manuscript export gets its own registry file.

2. **Legacy functions (rewrite of 2026-04-28).** The ``verify_*`` functions below validate the
   claims of the April 2026 ``template.tex`` (``MANUSCRIPT_CLAIMS``). Three of them
   (26,750 evaluations; ROAD permutation 10/13 and 11/11; FDR 40/27/25) are no longer made by
   the current manuscript; they run only through the historical registry.

Each legacy function loads its own anchor JSON, reads the actual value, and compares it to the
manuscript value declared in ``MANUSCRIPT_CLAIMS``.

Replaces the 2026-04 archived script (4 of 6 blocks ran zero checks;
tautological ``expected=actual`` comparisons). See
``_archive/verify_manuscript_numbers_2026_04_pre_rewrite.py`` in the historical
checkout documented in ``docs/REPRODUCE.md``.

Hard rules followed throughout:

* Every comparison is ``expected_from_manuscript`` (a literal in
  ``MANUSCRIPT_CLAIMS``) vs ``actual_from_json``. No ``x == x`` pairs.
* JSON shapes are stated explicitly per anchor; iteration is over
  ``.items()`` / ``.keys()`` / ``.values()`` rather than the bare dict.
* If an anchor file is missing or malformed, the verifier raises
  ``ValueError`` — it never silently skips.
* If a section logically performs zero checks (e.g. an empty registry
  for a knob), it raises rather than returning an empty result list.

Usage:
    python src/verification/verify_manuscript_numbers.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import namedtuple
from pathlib import Path
from typing import Any, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------
Result = namedtuple("Result", ["claim_id", "expected", "actual", "passed", "notes"])


# ---------------------------------------------------------------------------
# Single source of truth for manuscript values.
# Update this dict when the manuscript text changes; the verifier reports
# whichever side has drifted.
# ---------------------------------------------------------------------------
MANUSCRIPT_CLAIMS: dict[str, Any] = {
    # template.tex line 239: "26{,}750 individual per-attack AUC evaluations"
    "total_evaluations": 26750,

    # template.tex line 449: "Car-Hacking probes achieve mean AUC0 approx 0.79,
    # CAN-MIRGU approx 0.62, and ROAD approx 0.54"
    "mean_auc0_per_dataset": {
        "car_hacking": 0.79,
        "mirgu":       0.62,
        "road":        0.54,
    },

    # template.tex lines 223, 303, 331, 377 (and tables/per_attack_dr_stratified.tex
    # for the K4xCH cell). Each entry is (knob_str, dataset) -> dr_mean.
    "dr_anchors": {
        ("1", "car_hacking"): 0.497,
        ("1", "mirgu"):       0.337,
        ("2", "car_hacking"): 0.240,
        ("3", "mirgu"):       0.315,
        ("4", "car_hacking"): 0.148,
    },

    # template.tex line 387 (post-2026-04-28 update): 12 floor-AUC off-targets
    # excluded; 40 valid tests, 27 significant uncorrected, 25 survive BH.
    "fdr_counts": {
        "n_tests": 40,
        "n_significant_uncorrected": 27,
        "n_significant_fdr": 25,
    },

    # template.tex line 352: "for K1, 10 of 13 positive deltaAUC values are
    # significant at p < 0.05; for K3, all 11 of 11 are significant"
    "road_paradox": {
        "K1": {"n_significant": 10, "n_total": 13},
        "K3": {"n_significant": 11, "n_total": 11},
    },

    # template.tex line 461: "the LSTM achieves mean AUC = 0.692 across the
    # four Car-Hacking attack types"
    "lstm_mean_auc0": 0.692,

    # template.tex lines 470, 480-486 (table tab:predictive-mae)
    "predictive_validation": {
        "overall_mae":   0.042,
        "in_sample_mae": 0.034,
        "n_held_out":    112,
        "per_knob": {
            "K1": {"mae": 0.019, "n": 24},
            "K2": {"mae": 0.086, "n": 24},
            "K3": {"mae": 0.014, "n": 16},
            "K4": {"mae": 0.067, "n": 24},
            "K5": {"mae": 0.016, "n": 24},
        },
    },

    # template.tex line 504, 510, and 377 (K1/K3 x MIRGU at tau=0.02 specifically).
    # Threshold suffixes are JSON-key formatted ("th0.02", "th0.05", "th0.1").
    "envelope_thresholds": [0.02, 0.05, 0.10],
    "envelope_anchors": {
        "K4|payload|car_hacking|th0.02":   0.035,
        "K4|payload|car_hacking|th0.05":   0.087,
        "K4|payload|car_hacking|th0.1":    0.175,
        "K1|timing_gmm|car_hacking|th0.02": 0.120,
        "K1|timing_gmm|car_hacking|th0.05": 0.506,
        "K1|timing_gmm|car_hacking|th0.1":  0.539,
        "K2|sequence|car_hacking|th0.02":  0.755,
        "K2|sequence|car_hacking|th0.05":  0.828,
        "K2|sequence|car_hacking|th0.1":   0.949,
        "K1|timing_ks|mirgu|th0.02":       0.055,
        "K3|timing_ks|mirgu|th0.02":       0.051,
    },

    # Knob validation: at level=0.0 the knob has not yet been applied, so
    # ratio metrics should sit at 1.0 and delta metrics at 0.0. Source:
    # ported from archived Block C (the only useful block in the prior script).
    "knob_validation_baseline": {
        "ratio_metrics":  ("iat_std_ratio", "byte_range_ratio"),
        "ratio_baseline": 1.0,
        "delta_baseline": 0.0,
    },
}


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------
TOL_AUC = 0.001          # AUCs, DRs, MAEs cited at 3-decimal precision
TOL_AUC0_APPROX = 0.01   # mean AUC0 cited as "approx 0.79" etc.
TOL_KV = 0.001           # knob validation metrics at L=0


# ---------------------------------------------------------------------------
# Anchor loaders
# ---------------------------------------------------------------------------
def _load_json(relpath: str) -> Any:
    """Load a JSON file relative to project root. Raises ValueError on
    missing-file or JSON-decode errors. Never returns ``None`` silently."""
    p = PROJECT_ROOT / relpath
    if not p.exists():
        raise ValueError(f"Anchor file not found: {p}")
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Malformed JSON at {p}: {e}") from e


def _require_dict(value: Any, where: str) -> dict:
    """Assert ``value`` is a dict; raise with a context-bearing message."""
    if not isinstance(value, dict):
        raise ValueError(
            f"Expected dict at {where}, got {type(value).__name__}: "
            f"{repr(value)[:120]}"
        )
    return value


# ---------------------------------------------------------------------------
# Verification: total evaluations
# ---------------------------------------------------------------------------
def verify_total_evaluations() -> List[Result]:
    """26,750 = sum over (CH, MI, RD) of |knobs| x |levels| x |seeds| x 10 x |attacks|.

    Anchor: outputs/{ds}/step3_v4/step3_results.json -> _metadata.{knobs_run,
    degradation_levels, random_seeds, representative_attacks}. Iterates
    ``.items()`` over the 3 dataset names; never iterates the JSON dict bare.
    """
    expected = MANUSCRIPT_CLAIMS["total_evaluations"]
    n_baselines = 10  # fixed by BASELINE_NAMES_V4 in src/step3/constants.py
    per_ds = {}
    actual = 0
    for ds in ("car_hacking", "mirgu", "road"):
        meta = _require_dict(
            _load_json(f"outputs/{ds}/step3_v4/step3_results.json").get("_metadata"),
            f"step3_results.json[_metadata] for {ds}",
        )
        for field in ("knobs_run", "degradation_levels",
                      "random_seeds", "representative_attacks"):
            if field not in meta:
                raise ValueError(f"_metadata.{field} missing for {ds}")
        n = (len(meta["knobs_run"]) *
             len(meta["degradation_levels"]) *
             len(meta["random_seeds"]) *
             n_baselines *
             len(meta["representative_attacks"]))
        per_ds[ds] = n
        actual += n
    passed = (actual == expected)
    notes = " + ".join(f"{ds}={n}" for ds, n in per_ds.items())
    return [Result("total_evaluations", expected, actual, passed, notes)]


# ---------------------------------------------------------------------------
# Verification: mean AUC0 per dataset
# ---------------------------------------------------------------------------
def verify_mean_auc0_per_dataset() -> List[Result]:
    """Manuscript: CH approx 0.79, MI approx 0.62, RD approx 0.54.

    Anchor: outputs/paper_figures/auc0_baseline_table.json. Structure:
    table[probe_display]["{Dataset display}|{attack}"] -> {mean, std, nr}.
    Computes mean over (probe, attack) cells per dataset.
    """
    data = _load_json("outputs/paper_figures/auc0_baseline_table.json")
    table = _require_dict(data.get("table"), "auc0_baseline_table.json[table]")

    # Dataset display names used as JSON column-key prefixes
    ds_display = {"car_hacking": "Car-Hacking",
                  "mirgu": "CAN-MIRGU",
                  "road": "ROAD"}

    results: List[Result] = []
    for ds_key, ds_disp in ds_display.items():
        expected = MANUSCRIPT_CLAIMS["mean_auc0_per_dataset"][ds_key]
        cell_means: list[float] = []
        # Iterate probes via .items() (explicit shape: dict keyed by probe name)
        for probe_name, columns in table.items():
            if not isinstance(columns, dict):
                raise ValueError(
                    f"auc0_baseline_table.json[table][{probe_name!r}] not a dict"
                )
            for col_key, cell in columns.items():
                if not col_key.startswith(f"{ds_disp}|"):
                    continue
                if not isinstance(cell, dict) or "mean" not in cell:
                    raise ValueError(
                        f"auc0_baseline_table.json[table][{probe_name!r}]"
                        f"[{col_key!r}] missing 'mean'"
                    )
                v = cell["mean"]
                if v is None:
                    continue
                cell_means.append(float(v))
        if not cell_means:
            raise ValueError(f"No (probe, attack) cells found for dataset {ds_key!r}")
        actual = sum(cell_means) / len(cell_means)
        passed = abs(actual - expected) <= TOL_AUC0_APPROX
        results.append(Result(
            f"mean_auc0_{ds_key}",
            expected, round(actual, 4), passed,
            f"mean over {len(cell_means)} (probe, attack) cells",
        ))
    return results


# ---------------------------------------------------------------------------
# Verification: DR anchors with CI bracketing
# ---------------------------------------------------------------------------
def verify_dr_anchors() -> List[Result]:
    """Five DR cells (template.tex 223, 303, 331, 377; per_attack_dr_stratified.tex).

    Anchor: outputs/paper_figures/diagonal_ratio_summary_v4.json
    -> dr_with_ci[knob_str][dataset].{dr_mean, dr_ci_lo, dr_ci_hi}.
    Three-level dict (knob_str -> dataset -> field). Verifies dr_mean against
    the manuscript value AND that the 95% CI brackets the mean.
    """
    summary = _load_json("outputs/paper_figures/diagonal_ratio_summary_v4.json")
    drci = _require_dict(summary.get("dr_with_ci"),
                         "diagonal_ratio_summary_v4.json[dr_with_ci]")

    results: List[Result] = []
    for (knob_str, ds), expected in MANUSCRIPT_CLAIMS["dr_anchors"].items():
        if knob_str not in drci:
            raise ValueError(
                f"dr_with_ci[{knob_str!r}] not present "
                f"(available: {sorted(drci.keys())})"
            )
        ds_dict = _require_dict(drci[knob_str], f"dr_with_ci[{knob_str!r}]")
        if ds not in ds_dict:
            raise ValueError(
                f"dr_with_ci[{knob_str!r}][{ds!r}] not present "
                f"(available: {sorted(ds_dict.keys())})"
            )
        cell = _require_dict(ds_dict[ds], f"dr_with_ci[{knob_str!r}][{ds!r}]")
        for field in ("dr_mean", "dr_ci_lo", "dr_ci_hi"):
            if field not in cell:
                raise ValueError(
                    f"dr_with_ci[{knob_str!r}][{ds!r}][{field!r}] missing"
                )
        actual = cell["dr_mean"]
        if actual is None or not isinstance(actual, (int, float)):
            raise ValueError(
                f"dr_with_ci[{knob_str!r}][{ds!r}][dr_mean] not numeric: {actual!r}"
            )
        ci_lo = cell["dr_ci_lo"]
        ci_hi = cell["dr_ci_hi"]
        if ci_lo is None or ci_hi is None:
            raise ValueError(
                f"dr_with_ci[{knob_str!r}][{ds!r}] CI bounds missing"
            )
        mean_passes = abs(actual - expected) <= TOL_AUC
        ci_brackets = (ci_lo <= actual <= ci_hi) and (ci_lo < ci_hi)
        passed = mean_passes and ci_brackets
        bracket_str = "brackets" if ci_brackets else "DOES NOT bracket"
        results.append(Result(
            f"dr_K{knob_str}_x_{ds}",
            expected, round(actual, 4), passed,
            f"CI=[{ci_lo:.3f}, {ci_hi:.3f}] {bracket_str} mean",
        ))
    return results


# ---------------------------------------------------------------------------
# Verification: FDR counts (post-Prompt-1)
# ---------------------------------------------------------------------------
def verify_fdr_counts() -> List[Result]:
    """Manuscript line 387: 49 / 33 / 30. Anchor:
    outputs/paper_figures/cross_coupling_fdr_correction.json
    -> {n_tests, n_significant_uncorrected, n_significant_fdr}.
    """
    fdr = _load_json("outputs/paper_figures/cross_coupling_fdr_correction.json")
    expected = MANUSCRIPT_CLAIMS["fdr_counts"]
    results: List[Result] = []
    for field in ("n_tests", "n_significant_uncorrected", "n_significant_fdr"):
        if field not in fdr:
            raise ValueError(
                f"cross_coupling_fdr_correction.json[{field!r}] missing"
            )
        actual = fdr[field]
        exp_val = expected[field]
        # Counts: exact match required
        passed = (actual == exp_val)
        # Add post-filter excluded_count info to notes if present
        extra = ""
        if "excluded_count" in fdr:
            extra = f" (excluded_count={fdr['excluded_count']} present)"
        results.append(Result(
            f"fdr_{field}", exp_val, actual, passed, f"exact match{extra}",
        ))
    return results


# ---------------------------------------------------------------------------
# Verification: ROAD paradox counts
# ---------------------------------------------------------------------------
def verify_road_paradox() -> List[Result]:
    """Manuscript line 352: K1 = 10 of 13 sig; K3 = 11 of 11 sig.

    Anchor: outputs/paper_figures/road_paradox_permutation_test.json
    -> top-level keys "K1", "K3"; each is dict[cell_id -> {significant_005: bool, ...}].
    Iterates ``.values()`` over the per-knob dict; never iterates bare.
    """
    rp = _load_json("outputs/paper_figures/road_paradox_permutation_test.json")
    results: List[Result] = []
    for knob_key in ("K1", "K3"):
        if knob_key not in rp:
            raise ValueError(
                f"road_paradox_permutation_test.json[{knob_key!r}] missing"
            )
        cells = _require_dict(rp[knob_key], f"road_paradox[{knob_key!r}]")
        n_total_actual = len(cells)
        n_sig_actual = 0
        for cell_id, cell in cells.items():
            if not isinstance(cell, dict):
                raise ValueError(
                    f"road_paradox[{knob_key!r}][{cell_id!r}] not a dict"
                )
            if "significant_005" not in cell:
                raise ValueError(
                    f"road_paradox[{knob_key!r}][{cell_id!r}][significant_005] missing"
                )
            if cell["significant_005"]:
                n_sig_actual += 1
        n_total_expected = MANUSCRIPT_CLAIMS["road_paradox"][knob_key]["n_total"]
        n_sig_expected = MANUSCRIPT_CLAIMS["road_paradox"][knob_key]["n_significant"]
        results.append(Result(
            f"road_paradox_{knob_key}_total",
            n_total_expected, n_total_actual,
            n_total_actual == n_total_expected,
            f"positive deltaAUC cells in {knob_key}",
        ))
        results.append(Result(
            f"road_paradox_{knob_key}_significant",
            n_sig_expected, n_sig_actual,
            n_sig_actual == n_sig_expected,
            f"cells with significant_005=True",
        ))
    return results


# ---------------------------------------------------------------------------
# Verification: LSTM mean AUC at level 0
# ---------------------------------------------------------------------------
def verify_lstm_mean_auc0() -> List[Result]:
    """Manuscript line 461: mean AUC = 0.692 across 4 CH attacks.

    Anchor: outputs/paper_figures/lstm_ablation_summary.json
    -> knobs.K1.levels."0.0".per_attack[atk].mean_auc.
    K1 is used arbitrarily; level 0 AUC is the same regardless of which knob's
    level-0 snapshot is read (knob is not yet applied at L=0).
    """
    expected = MANUSCRIPT_CLAIMS["lstm_mean_auc0"]
    summary = _load_json("outputs/paper_figures/lstm_ablation_summary.json")
    knobs = _require_dict(summary.get("knobs"), "lstm_ablation_summary.json[knobs]")
    if "K1" not in knobs:
        raise ValueError("lstm_ablation_summary.json[knobs][K1] missing")
    levels = _require_dict(knobs["K1"].get("levels"),
                           "lstm_ablation_summary.json[knobs][K1][levels]")
    if "0.0" not in levels:
        raise ValueError("lstm_ablation_summary.json[knobs][K1][levels][0.0] missing")
    per_atk = _require_dict(
        levels["0.0"].get("per_attack"),
        "lstm_ablation_summary.json[knobs][K1][levels][0.0][per_attack]",
    )

    aucs: list[float] = []
    for atk_name, cell in per_atk.items():
        if not isinstance(cell, dict) or "mean_auc" not in cell:
            raise ValueError(
                f"per_attack[{atk_name!r}] missing mean_auc"
            )
        aucs.append(float(cell["mean_auc"]))
    if not aucs:
        raise ValueError("LSTM per_attack at L=0 empty")
    actual = sum(aucs) / len(aucs)
    passed = abs(actual - expected) <= TOL_AUC
    return [Result(
        "lstm_mean_auc0_car_hacking",
        expected, round(actual, 4), passed,
        f"mean over {len(aucs)} attacks: {sorted(per_atk.keys())}",
    )]


# ---------------------------------------------------------------------------
# Verification: predictive validation MAEs
# ---------------------------------------------------------------------------
def verify_predictive_validation() -> List[Result]:
    """Manuscript lines 470, 480-486 (table tab:predictive-mae).

    Anchor: outputs/paper_figures/predictive_validation_metrics.json
    (produced by outputs/_entry13_predictive_validation.py).
    Verifies overall_mae, in_sample_mae, n_held_out, and per-knob (mae, n).
    """
    metrics = _load_json("outputs/paper_figures/predictive_validation_metrics.json")
    expected = MANUSCRIPT_CLAIMS["predictive_validation"]

    results: List[Result] = []

    # Scalar fields
    for field, exp_val, tol, name in [
        ("overall_mae",   expected["overall_mae"],   TOL_AUC, "overall_mae"),
        ("in_sample_mae", expected["in_sample_mae"], TOL_AUC, "in_sample_mae"),
    ]:
        if field not in metrics:
            raise ValueError(
                f"predictive_validation_metrics.json[{field!r}] missing"
            )
        actual = float(metrics[field])
        passed = abs(actual - exp_val) <= tol
        results.append(Result(
            f"predictive_{name}",
            exp_val, round(actual, 4), passed,
            f"tolerance +/-{tol}",
        ))

    # n_held_out: exact integer match
    if "n_held_out" not in metrics:
        raise ValueError("predictive_validation_metrics.json[n_held_out] missing")
    n_actual = int(metrics["n_held_out"])
    n_expected = expected["n_held_out"]
    results.append(Result(
        "predictive_n_held_out",
        n_expected, n_actual, n_actual == n_expected,
        "exact match",
    ))

    # Per-knob: mae and n for K1..K5
    per_knob = _require_dict(
        metrics.get("per_knob"),
        "predictive_validation_metrics.json[per_knob]",
    )
    for knob_key, exp_cell in expected["per_knob"].items():
        if knob_key not in per_knob:
            raise ValueError(f"per_knob[{knob_key!r}] missing")
        cell = _require_dict(per_knob[knob_key], f"per_knob[{knob_key!r}]")
        if "mae" not in cell or "n" not in cell:
            raise ValueError(
                f"per_knob[{knob_key!r}] missing 'mae' or 'n'"
            )
        mae_actual = float(cell["mae"])
        n_actual = int(cell["n"])
        mae_passed = abs(mae_actual - exp_cell["mae"]) <= TOL_AUC
        n_passed = (n_actual == exp_cell["n"])
        results.append(Result(
            f"predictive_{knob_key}_mae",
            exp_cell["mae"], round(mae_actual, 4),
            mae_passed, f"tolerance +/-{TOL_AUC}",
        ))
        results.append(Result(
            f"predictive_{knob_key}_n",
            exp_cell["n"], n_actual, n_passed, "exact match",
        ))
    return results


# ---------------------------------------------------------------------------
# Verification: fidelity envelope thresholds and cell values
# ---------------------------------------------------------------------------
def verify_envelope_anchors() -> List[Result]:
    """Manuscript line 504 (thresholds {0.02, 0.05, 0.10}) and line 510
    (specific cell values), plus line 377 (K1/K3 x MIRGU at tau=0.02).

    Anchor: outputs/_entry15_envelope_values.json — flat dict with keys of the
    form ``"K{n}|{baseline}|{dataset}|th{threshold}"`` mapping to numeric
    envelope levels (``"--"`` strings when N/A).
    """
    env = _load_json("outputs/_entry15_envelope_values.json")
    if not isinstance(env, dict):
        raise ValueError("_entry15_envelope_values.json is not a dict")

    results: List[Result] = []
    for cell_key, expected in MANUSCRIPT_CLAIMS["envelope_anchors"].items():
        if cell_key not in env:
            raise ValueError(f"_entry15_envelope_values.json[{cell_key!r}] missing")
        actual_raw = env[cell_key]
        # The script writes envelope levels as preformatted strings (e.g. "0.035")
        # and "--" for cells filtered out by the near-random or applicability
        # gates. Numeric strings parse fine; "--" must raise — the manuscript
        # should not cite a "--" cell as a numeric anchor.
        if isinstance(actual_raw, str):
            if actual_raw.strip() == "--":
                raise ValueError(
                    f"_entry15_envelope_values.json[{cell_key!r}] is '--' "
                    f"(filtered cell) but manuscript cites it as {expected}"
                )
            try:
                actual = float(actual_raw)
            except ValueError as e:
                raise ValueError(
                    f"_entry15_envelope_values.json[{cell_key!r}] not parseable "
                    f"as float: {actual_raw!r}"
                ) from e
        else:
            actual = float(actual_raw)
        passed = abs(actual - expected) <= TOL_AUC
        results.append(Result(
            f"envelope_{cell_key}", expected, actual, passed,
            f"tolerance +/-{TOL_AUC}",
        ))
    return results


# ---------------------------------------------------------------------------
# Verification: knob-validation baseline at level 0
# ---------------------------------------------------------------------------
def verify_knob_validation_baselines_at_l0() -> List[Result]:
    """At level=0.0 the knob has not been applied, so:
       - ratio metrics (iat_std_ratio, byte_range_ratio) must equal 1.0
       - all other (delta) metrics must equal 0.0
    Tolerance +/-0.001 for both.

    Anchor: outputs/paper_figures/knob_validation_metrics.json
    -> results[ds][knob_id]["0.0"][metric_name].mean (4-level nested dict).

    Ported from archived Block C (the only useful block in the prior script).
    Aggregates 140 individual cell checks into a single Result; the ``actual``
    field summarises the failure count, and ``notes`` lists up to the first
    five offending cells when any failure is present.
    """
    kv = _load_json("outputs/paper_figures/knob_validation_metrics.json")
    results_root = _require_dict(kv.get("results"),
                                 "knob_validation_metrics.json[results]")
    bsl = MANUSCRIPT_CLAIMS["knob_validation_baseline"]
    ratio_metrics = set(bsl["ratio_metrics"])
    ratio_baseline = bsl["ratio_baseline"]
    delta_baseline = bsl["delta_baseline"]

    n_checks = 0
    failures: list[tuple[str, str, str, float, float]] = []  # (ds, knob, metric, actual, expected)

    # Iterate datasets explicitly via .items()
    for ds, by_knob in results_root.items():
        if not isinstance(by_knob, dict):
            raise ValueError(
                f"knob_validation_metrics.json[results][{ds!r}] not a dict"
            )
        for knob_id, by_level in by_knob.items():
            if not isinstance(by_level, dict):
                raise ValueError(
                    f"knob_validation_metrics.json[results][{ds!r}][{knob_id!r}] not a dict"
                )
            if "0.0" not in by_level:
                continue
            level0 = _require_dict(
                by_level["0.0"],
                f"results[{ds!r}][{knob_id!r}][\"0.0\"]",
            )
            for metric_name, vals in level0.items():
                if not isinstance(vals, dict) or "mean" not in vals:
                    raise ValueError(
                        f"results[{ds!r}][{knob_id!r}][\"0.0\"][{metric_name!r}] "
                        f"missing 'mean'"
                    )
                expected = ratio_baseline if metric_name in ratio_metrics else delta_baseline
                actual = float(vals["mean"])
                n_checks += 1
                if abs(actual - expected) > TOL_KV:
                    failures.append((ds, knob_id, metric_name, actual, expected))

    if n_checks == 0:
        raise ValueError(
            "knob_validation_metrics.json yielded zero checks at level 0.0 — "
            "either the JSON is empty or the level-0 entries are missing."
        )

    n_failed = len(failures)
    passed = (n_failed == 0)
    if passed:
        notes = f"all {n_checks} L=0 metric cells at baseline"
    else:
        head = "; ".join(
            f"{ds}/K{kid}/{m}={a:.4f}!={e}"
            for ds, kid, m, a, e in failures[:5]
        )
        more = f" (+{n_failed - 5} more)" if n_failed > 5 else ""
        notes = f"{n_failed}/{n_checks} cells off baseline: {head}{more}"
    return [Result(
        "knob_validation_baselines_at_l0",
        f"all {n_checks} cells at baseline",
        f"{n_checks - n_failed}/{n_checks} at baseline",
        passed, notes,
    )]


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
VERIFICATIONS = (
    verify_total_evaluations,
    verify_mean_auc0_per_dataset,
    verify_dr_anchors,
    verify_fdr_counts,
    verify_road_paradox,
    verify_lstm_mean_auc0,
    verify_predictive_validation,
    verify_envelope_anchors,
    verify_knob_validation_baselines_at_l0,
)


def run_all() -> List[Result]:
    """Run every verification function and return the flat list of Results."""
    out: List[Result] = []
    for fn in VERIFICATIONS:
        items = fn()
        if not items:
            raise ValueError(
                f"Verification function {fn.__name__} returned no results — "
                "logically a zero-check section, which the spec forbids."
            )
        out.extend(items)
    return out


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def run_legacy_report() -> int:
    """The April-2026 report: every legacy function against the archived JSONs (kept for reference)."""
    print(f"{'='*100}")
    print("MANUSCRIPT NUMBER VERIFICATION (legacy April-2026 claims)")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"{'='*100}\n")
    results = run_all()
    _print_results(results)
    return 0 if all(r.passed for r in results) else 1


# ===========================================================================
# Claims registry engine (audit 2026-09-24, Phase 3.3)
# ===========================================================================
import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import statistics  # noqa: E402

CLAIMS_DIR = Path(__file__).resolve().parent / "claims"
DEFAULT_REGISTRY = CLAIMS_DIR / "overleaf_2026-09-23.json"
_SRC = PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

SKIP = None   # Result.passed value for "registered, not checked" (external / unwired claims)


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _walk(obj, path, where):
    cur = obj
    for k in path:
        if isinstance(cur, list):
            cur = cur[int(k)]
        elif isinstance(cur, dict):
            if k not in cur:
                raise ValueError(f"{where}: key {k!r} missing (available: {sorted(map(str, cur))[:12]})")
            cur = cur[k]
        else:
            raise ValueError(f"{where}: cannot descend into {type(cur).__name__} with key {k!r}")
    return cur


def _num(v, where):
    if isinstance(v, bool) or v is None:
        raise ValueError(f"{where}: not numeric: {v!r}")
    if isinstance(v, str):
        if v.strip() == "--":
            raise ValueError(f"{where}: is '--' (filtered cell)")
        return float(v)
    return float(v)


def _tol(claim):
    if "tol" in claim:
        return float(claim["tol"])
    if "dp" in claim:
        return 0.5 * 10 ** (-int(claim["dp"])) + 1e-12
    raise ValueError(f"claim {claim.get('id')!r} needs 'tol' or 'dp'")


def _flatten(x):
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flatten(y)
    else:
        yield x


def _compare(claim, actual):
    expected = claim["expected"]
    if claim.get("exact") or isinstance(expected, (bool, str)) or (isinstance(expected, int) and isinstance(actual, int)):
        return actual == expected, "exact"
    tol = _tol(claim)
    if isinstance(expected, (list, tuple)):
        e, a = list(_flatten(expected)), list(_flatten(actual))
        ok = len(e) == len(a) and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, e))
        return ok, f"elementwise tol +/-{tol:g}"
    return abs(float(actual) - float(expected)) <= tol, f"tol +/-{tol:g}"


class _Cache:
    data = curves = per_attack = None


def _grid():
    """Archived step3_v4 grids -> (data, ten-probe mean curves, per-attack curves); loaded once."""
    if _Cache.curves is None:
        from step3.constants import BASELINE_NAMES_V4
        from step3.data_utils import load_all_results, extract_curves, extract_per_attack_curves
        data = load_all_results(v4=True)
        if not data:
            raise ValueError("archived step3_v4 grids not found under outputs/")
        _Cache.data = data
        _Cache.curves = extract_curves(data, baselines=list(BASELINE_NAMES_V4), metric="roc_auc")
        _Cache.per_attack = extract_per_attack_curves(data, baselines=list(BASELINE_NAMES_V4))
    return _Cache.data, _Cache.curves, _Cache.per_attack


def _curve(args):
    _, curves, _ = _grid()
    ds, knob, bl = args["dataset"], str(args["knob"]), args["baseline"]
    c = curves.get(ds, {}).get(knob, {}).get(bl)
    if not c or not c.get("mean_auc"):
        raise ValueError(f"no curve for {ds}/K{knob}/{bl}")
    return list(map(float, c["levels"])), list(map(float, c["mean_auc"]))


def _rows(path, where):
    with open(PROJECT_ROOT / path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        ok = True
        for col, val in (where or {}).items():
            cell = r.get(col)
            if cell is None:
                raise ValueError(f"{path}: column {col!r} missing")
            try:
                ok = abs(float(cell) - float(val)) < 1e-9
            except (TypeError, ValueError):
                ok = str(cell).strip() == str(val)
            if not ok:
                break
        if ok:
            out.append(r)
    return out


def _json_rows(obj, where):
    out = []
    for r in obj:
        if not isinstance(r, dict):
            continue
        if all((abs(float(r.get(k)) - float(v)) < 1e-9 if isinstance(v, (int, float)) and not isinstance(v, bool)
                and isinstance(r.get(k), (int, float)) else r.get(k) == v) for k, v in where.items()):
            out.append(r)
    return out


# ---- check kinds ----------------------------------------------------------
def chk_json_value(claim):
    a = claim["args"]
    obj = _load_json(a["file"])
    v = _walk(obj, a["path"], a["file"])
    if a.get("transform") == "len":
        v = len(v)
    elif a.get("transform") == "abs":
        v = abs(_num(v, a["file"]))
    elif a.get("transform") == "pct":
        v = 100.0 * _num(v, a["file"])
    elif a.get("transform") == "neg":
        v = -_num(v, a["file"])
    elif not isinstance(v, (bool, str, int, list)):
        v = _num(v, a["file"])
    return v, f"{a['file']}:{'/'.join(map(str, a['path']))}"


def chk_json_row(claim):
    a = claim["args"]
    obj = _walk(_load_json(a["file"]), a.get("path", []), a["file"])
    rows = _json_rows(obj, a["where"])
    if len(rows) != 1:
        raise ValueError(f"{a['file']}: {len(rows)} rows match {a['where']} (need exactly 1)")
    v = rows[0][a["field"]]
    if a.get("transform") == "pct":
        v = 100.0 * _num(v, a["file"])
    elif a.get("transform") == "abs":
        v = abs(_num(v, a["file"]))
    elif not isinstance(v, (bool, str, int, list)):
        v = _num(v, a["file"])
    return v, f"{a['file']} row {a['where']} -> {a['field']}"


def chk_curve_endpoint_delta(claim):
    lv, va = _curve(claim["args"])
    return va[-1] - va[0], f"mean curve {claim['args']['dataset']}/K{claim['args']['knob']}/{claim['args']['baseline']}: AUC({lv[-1]}) - AUC({lv[0]})"


def chk_curve_value(claim):
    lv, va = _curve(claim["args"])
    level = float(claim["args"]["level"])
    for l_, v in zip(lv, va):
        if abs(l_ - level) < 1e-9:
            return v, f"mean curve at level {level}"
    raise ValueError(f"level {level} not in {lv}")


def chk_curve_relative_loss_pct(claim):
    lv, va = _curve(claim["args"])
    return 100.0 * abs(va[-1] - va[0]) / va[0], "100*|AUC(1)-AUC(0)|/AUC(0)"


def chk_curve_max_below(claim):
    """The mean curve stays below the bound at every sampled level (e.g. 'below the eligibility threshold')."""
    lv, va = _curve(claim["args"])
    bound = float(claim["args"]["bound"])
    return max(va) < bound, f"max over levels {lv} = {max(va):.4f}; bound {bound}"


def chk_curve_abs_delta_below(claim):
    """Every listed (dataset, baseline) pair has |endpoint delta| below the bound for the knob."""
    _, curves, _ = _grid()
    a = claim["args"]
    worst, worst_key = -1.0, None
    n = 0
    for ds in a["datasets"]:
        for bl, c in curves.get(ds, {}).get(str(a["knob"]), {}).items():
            if bl in a.get("exclude", []) or not c.get("mean_auc"):
                continue
            d = abs(c["mean_auc"][-1] - c["mean_auc"][0])
            n += 1
            if d > worst:
                worst, worst_key = d, f"{ds}/{bl}"
    if n == 0:
        raise ValueError("no curves matched")
    return worst < float(a["bound"]), f"max |delta| = {worst:.5f} at {worst_key} over {n} curves; bound {a['bound']}"


def chk_per_attack_group_delta(claim):
    _, _, per_atk = _grid()
    a = claim["args"]
    bl_atk = per_atk[a["dataset"]][str(a["knob"])][a["baseline"]]
    vals = []
    for atk in a["attacks"]:
        if atk not in bl_atk:
            raise ValueError(f"attack {atk!r} missing for {a['dataset']}/K{a['knob']}/{a['baseline']}")
        m = bl_atk[atk]["mean_auc"]
        vals.append(m[-1] - m[0])
    return statistics.fmean(vals), f"mean endpoint delta over {a['attacks']}"


def chk_n_seeds(claim):
    data, _, _ = _grid()
    from step3.data_utils import seeds_in_results
    ds = claim["args"]["dataset"]
    return len(seeds_in_results(data[ds])), f"_metadata.random_seeds of {ds}"


def chk_rep_auc0_mean(claim):
    _, curves, _ = _grid()
    from step3.constants import BASELINE_NAMES_V4
    from step3.data_utils import build_rep_auc0_table
    ds = claim["args"]["dataset"]
    rep = build_rep_auc0_table(curves, list(BASELINE_NAMES_V4), [ds])[ds]
    vals = [v["mean_auc"] for v in rep.values() if v["mean_auc"] is not None]
    return statistics.fmean(vals), f"mean of the {len(vals)} representative AUC0 values (Step-3 level 0, mean over knobs)"


def chk_dr_cells_retain_seeds(claim):
    a = claim["args"]
    drci = _load_json(a["file"])["dr_with_ci"]
    cells = [(k, ds, v) for k in drci for ds, v in drci[k].items() if isinstance(v, dict) and v.get("dr_mean") is not None]
    n_ok = sum(1 for _, _, v in cells if v.get("n_seeds") == a["seeds"] and v.get("n_excluded", 0) == 0)
    actual = {"n_cells": len(cells), "n_cells_with_all_seeds": n_ok}
    passed = len(cells) == claim["expected"]["n_cells"] and n_ok == len(cells)
    return passed, f"{actual}; expected {claim['expected']}"


def chk_csv_value(claim):
    a = claim["args"]
    rows = _rows(a["file"], a["where"])
    if len(rows) != 1:
        raise ValueError(f"{a['file']}: {len(rows)} rows match {a['where']} (need exactly 1)")
    raw = rows[0][a["column"]]
    if a.get("as_text"):
        return str(raw).strip(), f"{a['file']} {a['where']} -> {a['column']} (text)"
    v = _num(raw, a["file"])
    if a.get("transform") == "pct":
        v *= 100.0
    return v, f"{a['file']} {a['where']} -> {a['column']}"


def chk_csv_count(claim):
    a = claim["args"]
    return len(_rows(a["file"], a.get("where"))), f"rows of {a['file']} matching {a.get('where')}"


def chk_csv_median(claim):
    a = claim["args"]
    rows = _rows(a["file"], a["where"])
    if not rows:
        raise ValueError(f"{a['file']}: no rows match {a['where']}")
    v = statistics.median(_num(r[a["column"]], a["file"]) for r in rows)
    if a.get("transform") == "pct":
        v *= 100.0
    return v, f"median of {a['column']} over {len(rows)} rows {a['where']}"


def chk_table_snapshot(claim):
    """Generated manuscript table (in memory) vs the snapshot copy: every tabular cell must match."""
    from verification.tex_tables import compare_rows, caption_of
    a = claim["args"]
    ref = (PROJECT_ROOT / a["reference"]).read_text(encoding="utf-8")
    if a["table"] in ("cross_dataset", "auc0"):
        import contextlib
        import io
        from step3 import gen_v4_summary_table as gst
        from step3.constants import BASELINE_NAMES_V4
        from step3.data_utils import near_random_map, build_rep_auc0_table, seeds_in_results, extract_curves
        data, _, _ = _grid()
        curves = extract_curves(data, baselines=list(BASELINE_NAMES_V4), metric="roc_auc")
        nr = near_random_map(curves, gst.STEP3_BASELINES, gst.DATASETS_ORDERED)
        rep = build_rep_auc0_table(curves, gst.STEP3_BASELINES, gst.DATASETS_ORDERED)
        if a["table"] == "cross_dataset":
            with contextlib.redirect_stdout(io.StringIO()):
                delta = gst.build_delta_auc_matrix(curves)
            seeds = {ds: len(seeds_in_results(data[ds])) for ds in gst.DATASETS_ORDERED if ds in data}
            tgt = gst.compute_target_relative(delta, nr, curves, rep)
            gen = gst.generate_latex_table(delta, nr, rep, curves=curves, seeds_per_ds=seeds, tgt_rel=tgt)
        else:
            gen = gst.generate_auc0_latex_table(rep, nr)
    elif a["table"] == "knob_validation":
        from step3.compute_knob_validation import build_knob_validation_table
        kv = _load_json(a["metrics_json"])
        gen = build_knob_validation_table(kv["results"], list(kv["results"]), kv["seeds_used"])
    else:
        raise ValueError(f"unknown table {a['table']!r}")
    mism = compare_rows(gen, ref)
    cap_same = caption_of(gen) == caption_of(ref)
    note = f"{len(mism)} cell mismatches vs {a['reference']}; caption identical: {cap_same}"
    if mism:
        note += "; first: " + "; ".join(f"r{i}c{j} {g!r}!={r!r}" for i, j, g, r in mism[:3])
    return len(mism), note


def chk_legacy(claim):
    fn = globals()[claim["args"]["function"]]
    return fn()   # list of Result


CHECKS = {
    "json_value": chk_json_value, "json_row": chk_json_row,
    "curve_endpoint_delta": chk_curve_endpoint_delta, "curve_value": chk_curve_value,
    "curve_relative_loss_pct": chk_curve_relative_loss_pct, "curve_abs_delta_below": chk_curve_abs_delta_below,
    "curve_max_below": chk_curve_max_below,
    "per_attack_group_delta": chk_per_attack_group_delta, "n_seeds": chk_n_seeds,
    "rep_auc0_mean": chk_rep_auc0_mean, "dr_cells_retain_seeds": chk_dr_cells_retain_seeds,
    "csv_value": chk_csv_value, "csv_count": chk_csv_count, "csv_median": chk_csv_median,
    "table_snapshot": chk_table_snapshot, "legacy": chk_legacy,
}
BOOL_CHECKS = {"curve_abs_delta_below", "dr_cells_retain_seeds", "curve_max_below"}


def run_claim(claim) -> List[Result]:
    cid = claim["id"]
    status = claim.get("status", "checked")
    if status != "checked":
        return [Result(cid, claim.get("expected"), "not checked", SKIP,
                       f"{status}: {claim.get('reason', '')} [{claim.get('tex', '')}]")]
    kind = claim["check"]
    try:
        if kind == "legacy":
            return chk_legacy(claim)
        out, where = CHECKS[kind](claim)
        if kind in BOOL_CHECKS:
            return [Result(cid, claim["expected"], out, bool(out), f"{where} [{claim.get('tex', '')}]")]
        passed, how = _compare(claim, out)
        actual = round(out, 6) if isinstance(out, float) else out
        return [Result(cid, claim["expected"], actual, passed, f"{how}; {where} [{claim.get('tex', '')}]")]
    except Exception as exc:  # noqa: BLE001 -- an unreadable artifact is a failed check, never a skip
        return [Result(cid, claim.get("expected"), "ERROR", False, f"{type(exc).__name__}: {exc} [{claim.get('tex', '')}]")]


def load_registry(path) -> dict:
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("registry", "manuscript", "claims"):
        if key not in reg:
            raise ValueError(f"registry {path}: missing {key!r}")
    ids = [c["id"] for c in reg["claims"]]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"registry {path}: duplicate claim ids {sorted(dup)}")
    return reg


def run_registry(reg, tex_override=None, allow_hash_mismatch=False):
    """-> (results, gate) with gate in {'ok', 'hash_mismatch', 'tex_missing'}."""
    results: List[Result] = []
    man = reg["manuscript"]
    tex_path = Path(tex_override) if tex_override else Path(man.get("path", ""))
    gate = "ok"
    if man.get("sha256"):
        if tex_path.is_file():
            actual = sha256_of(tex_path)
            ok = actual == man["sha256"]
            results.append(Result("manuscript_sha256", man["sha256"][:16], actual[:16], ok,
                                  f"{tex_path}{'' if ok else ' -- registry belongs to another snapshot'}"))
            if not ok:
                gate = "hash_mismatch"
                if not allow_hash_mismatch:
                    return results, gate
        else:
            gate = "tex_missing"
            results.append(Result("manuscript_sha256", man["sha256"][:16], "tex not present", SKIP,
                                  f"{tex_path} missing on this machine: hash gate not evaluated; claims run against the artifacts"))
    for claim in reg["claims"]:
        results.extend(run_claim(claim))
    return results, gate


def _print_results(results):
    print(f"{'STATUS':<6}  {'CLAIM':<48}  {'EXPECTED':>16}  {'ACTUAL':>16}  NOTES")
    print("-" * 130)
    for r in results:
        status = "SKIP" if r.passed is SKIP else ("PASS" if r.passed else "FAIL")
        print(f"{status:<6}  {r.claim_id:<48}  {_fmt(r.expected):>16}  {_fmt(r.actual):>16}  {r.notes}")
    n_pass = sum(1 for r in results if r.passed is True)
    n_fail = sum(1 for r in results if r.passed is False)
    n_skip = sum(1 for r in results if r.passed is SKIP)
    print("-" * 130)
    print(f"Total: {len(results)}  Passed: {n_pass}  Failed: {n_fail}  Not checked: {n_skip}")
    if n_fail:
        print(f"\nFAIL summary ({n_fail}):")
        for r in results:
            if r.passed is False:
                print(f"  {r.claim_id}: expected {_fmt(r.expected)}, got {_fmt(r.actual)}  ({r.notes})")
    if n_skip:
        print(f"\nNot checked ({n_skip}) -- listed, not dropped:")
        for r in results:
            if r.passed is SKIP:
                print(f"  {r.claim_id}: {r.notes}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify the numeric claims of one manuscript snapshot against the archived artifacts")
    ap.add_argument("--claims", default=str(DEFAULT_REGISTRY), help="claims registry JSON (default: the current snapshot's)")
    ap.add_argument("--tex", default=None, help="override the manuscript path named in the registry (hash gate)")
    ap.add_argument("--allow-hash-mismatch", action="store_true", help="run the claims even if the tex hash differs (reported as FAIL)")
    ap.add_argument("--json", default=None, help="write the results to this JSON file")
    ap.add_argument("--legacy-report", action="store_true", help="run the April-2026 legacy functions directly")
    a = ap.parse_args(argv)
    if a.legacy_report:
        return run_legacy_report()
    reg = load_registry(a.claims)
    print(f"{'='*100}")
    print(f"MANUSCRIPT NUMBER VERIFICATION -- registry {reg['registry']} ({a.claims})")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"{'='*100}\n")
    results, gate = run_registry(reg, tex_override=a.tex, allow_hash_mismatch=a.allow_hash_mismatch)
    _print_results(results)
    if gate == "hash_mismatch" and not a.allow_hash_mismatch:
        print("\nSTOP: the manuscript file's hash differs from the registry's -- build a registry for that snapshot "
              "or pass --allow-hash-mismatch to see which claims still hold.")
    if a.json:
        out = {"registry": reg["registry"], "claims_file": str(a.claims), "gate": gate,
               "results": [dict(r._asdict(), passed={True: True, False: False, SKIP: None}[r.passed]) for r in results]}
        Path(a.json).write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
        print("results:", a.json)
    n_fail = sum(1 for r in results if r.passed is False)
    if gate == "hash_mismatch" and not a.allow_hash_mismatch:
        return 2
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
