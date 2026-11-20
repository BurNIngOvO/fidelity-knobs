"""
Step 3 -- Cross-Dataset v4 Summary Table
========================================

Generates a comprehensive summary table consolidating:
  1. Step 2 baseline AUC0 (10 baselines x 3 datasets)
  2. Step 3 delta-AUC matrix (10 baselines x 5 knobs x 3 datasets)
  3. Diagonal Ratio (DR) with CI
  4. Key findings

Outputs (written to the run folder ``--out-dir``, default: a new
outputs/runs/gen_v4_summary_table_<timestamp>/; the archived copies under
outputs/paper_figures/ are frozen — audit 2026-09-24, Phase 1.3):
  - v4_cross_dataset_summary.json  (machine-readable)
  - v4_cross_dataset_summary.tex   (LaTeX table)
  - v4_baseline_auc0_table.tex     (LaTeX table)
  - Console output for review
Reads the archived DR summary from outputs/paper_figures/ (read-only reference input).

Usage:
    python src/step3/gen_v4_summary_table.py [--out-dir DIR]
"""

import json
import sys
import io
from pathlib import Path

import numpy as np

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.constants import (
    PROJECT_ROOT, OUTPUTS_ROOT,
    BASELINE_NAMES_V3, BASELINE_NAMES_V4, BASELINE_NAMES_V4_ONLY,
    BASELINE_DISPLAY, BASELINE_SHORT_V4,
    KNOB_DISPLAY, KNOB_SHORT,
    DATASET_NAMES, NEAR_RANDOM_THRESHOLD,
)
from step3.data_utils import load_all_results, extract_curves
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)
from step3.data_utils import near_random_map, build_rep_auc0_table, seeds_in_results  # noqa: E402  (Phase 3.2)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASETS_ORDERED = ["car_hacking", "mirgu", "road"]

# Step 3 v4 now has 10 baselines (including timing_ks/timing_gmm)
STEP3_BASELINES = list(BASELINE_NAMES_V4)  # All 10

# Step 2 also has 10 baselines
STEP2_BASELINES = list(BASELINE_NAMES_V4)  # All 10

# Multi-target knob mapping (K1/K3 target all timing baselines)
KNOB_TARGET_BASELINES = {
    "1": ["timing", "timing_ks", "timing_gmm"],
    "2": ["sequence"],
    "3": ["timing", "timing_ks", "timing_gmm"],
    "4": ["payload"],
    "5": None,
}

OUT_DIR = PROJECT_ROOT / "outputs" / "paper_figures"   # archived DR summary: read-only reference input


# ---------------------------------------------------------------------------
# 1. Step 2 Baseline Performance (AUC0)
# ---------------------------------------------------------------------------
def load_step2_results():
    """Load step2_results.json for all 3 datasets (v4)."""
    results = {}
    for ds in DATASETS_ORDERED:
        path = OUTPUTS_ROOT / ds / "result_v4" / "step2_results.json"
        if not path.exists():
            print(f"  [SKIP] {path} not found")
            continue
        with open(path) as f:
            results[ds] = json.load(f)
    return results


def build_step2_auc_table(step2_data):
    """Build AUC0 table: {ds: {baseline: {mean, per_attack: {atk: auc}}}}."""
    table = {}
    for ds, data in step2_data.items():
        table[ds] = {}
        for bl in STEP2_BASELINES:
            auc_values = []
            per_attack = {}
            for atk_type, atk_data in data.get("results", {}).items():
                bl_data = atk_data.get("baselines", {}).get(bl, {})
                agg = bl_data.get("aggregated", {})
                auc = agg.get("roc_auc_mean")
                if auc is not None:
                    auc_values.append(float(auc))
                    per_attack[atk_type] = round(float(auc), 4)

                # Also try known_id variant
                ki_auc = agg.get("known_id_roc_auc_mean")
                if ki_auc is not None:
                    per_attack[f"{atk_type}_known_id"] = round(float(ki_auc), 4)

            if auc_values:
                table[ds][bl] = {
                    "mean_auc": round(float(np.mean(auc_values)), 4),
                    "n_attacks": len(auc_values),
                    "per_attack": per_attack,
                }
            else:
                table[ds][bl] = {"mean_auc": None, "n_attacks": 0, "per_attack": {}}

    return table


def print_step2_table(auc_table):
    """Print Step 2 AUC0 summary."""
    print("\n" + "=" * 80)
    print("TABLE 1: STEP 2 BASELINE PERFORMANCE (AUC0) -- 10 BASELINES x 3 DATASETS")
    print("=" * 80)

    header = f"  {'Baseline':<22s}"
    for ds in DATASETS_ORDERED:
        header += f"  {DATASET_NAMES[ds]:>14s}"
    print(header)
    print(f"  {'-' * 22}" + f"  {'-' * 14}" * len(DATASETS_ORDERED))

    for bl in STEP2_BASELINES:
        bl_disp = BASELINE_DISPLAY.get(bl, bl)
        row = f"  {bl_disp:<22s}"
        for ds in DATASETS_ORDERED:
            entry = auc_table.get(ds, {}).get(bl, {})
            auc = entry.get("mean_auc")
            if auc is None:
                row += f"  {'--':>14s}"
            elif auc < NEAR_RANDOM_THRESHOLD:
                row += f"  {auc:.3f}+{' ':>8s}"
            else:
                row += f"  {auc:>10.3f}    "
        print(row)

    print(f"\n  + = near-random (mean AUC < {NEAR_RANDOM_THRESHOLD})")
    print(f"  AUC values are mean across attack types per dataset.")


# ---------------------------------------------------------------------------
# 2. Step 3 Delta-AUC Matrix
# ---------------------------------------------------------------------------
def build_delta_auc_matrix(curves):
    """Build delta-AUC table: {ds: {knob_id: {bl: delta_auc}}}."""
    matrix = {}
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves:
            continue
        matrix[ds_key] = {}
        for knob_id in sorted(curves[ds_key].keys(), key=int):
            matrix[ds_key][knob_id] = {}
            for bl in STEP3_BASELINES:
                c = curves[ds_key][knob_id].get(bl, {})
                vals = c.get("mean_auc", [])
                if len(vals) >= 2:
                    delta = vals[-1] - vals[0]  # level 1.0 - level 0.0
                    matrix[ds_key][knob_id][bl] = round(delta, 4)
                else:
                    matrix[ds_key][knob_id][bl] = None

    return matrix


def print_delta_matrix(delta_matrix, nr_map):
    """Print Step 3 delta-AUC matrix for each dataset."""
    print("\n" + "=" * 80)
    print("TABLE 2: STEP 3 DELTA-AUC (LEVEL 0->1) -- 10 BASELINES x 5 KNOBS x 3 DATASETS")
    print("=" * 80)

    for ds in DATASETS_ORDERED:
        if ds not in delta_matrix:
            continue
        ds_name = DATASET_NAMES[ds]
        print(f"\n  {ds_name}:")
        print(f"  {' ' * 12}", end="")
        for bl in STEP3_BASELINES:
            short = BASELINE_DISPLAY.get(bl, bl)[:8]
            print(f"  {short:>8s}", end="")
        print()
        print(f"  {'-' * 12}" + f"  {'-' * 8}" * len(STEP3_BASELINES))

        for knob_id in sorted(delta_matrix[ds].keys(), key=int):
            knob_label = KNOB_DISPLAY.get(knob_id, f"K{knob_id}")[:12]
            print(f"  {knob_label:<12s}", end="")
            for bl in STEP3_BASELINES:
                delta = delta_matrix[ds][knob_id].get(bl)
                target_bls = KNOB_TARGET_BASELINES.get(knob_id)
                is_target = target_bls is not None and bl in target_bls
                is_nr = nr_map.get((ds, bl), False)

                if delta is None:
                    print(f"  {'--':>8s}", end="")
                elif is_nr:
                    print(f"  {delta:>7.3f}+", end="")
                elif is_target and abs(delta) > 0.05:
                    print(f"  {delta:>7.3f}*", end="")
                elif abs(delta) > 0.05:
                    print(f"  {delta:>7.3f}!", end="")
                else:
                    print(f"  {delta:>8.3f}", end="")
            print()

    print(f"\n  * = target baseline (diagonal), |delta| > 0.05")
    print(f"  ! = off-target, |delta| > 0.05 (cross-coupling)")
    print(f"  + = near-random baseline")


# ---------------------------------------------------------------------------
# 3. Load existing v4 DR
# ---------------------------------------------------------------------------
def load_v4_dr():
    """Load pre-computed v4 DR results."""
    dr_path = OUT_DIR / "diagonal_ratio_summary_v4.json"
    if not dr_path.exists():
        print(f"  [WARN] {dr_path} not found -- run compute_v4_dr.py first")
        return None
    with open(dr_path) as f:
        return json.load(f)


def print_dr_summary(dr_data):
    """Print compact DR summary from pre-computed results."""
    if dr_data is None:
        return

    print("\n" + "=" * 80)
    print("TABLE 3: v4 DIAGONAL RATIO (DR) WITH 95% CI")
    print("=" * 80)

    header = f"  {'Knob':<24s}"
    for ds in DATASETS_ORDERED:
        header += f"  {DATASET_NAMES[ds]:>28s}"
    print(header)
    print(f"  {'-' * 24}" + f"  {'-' * 28}" * len(DATASETS_ORDERED))

    for kid in ["1", "2", "3", "4", "5"]:
        knob_label = KNOB_DISPLAY.get(kid, f"K{kid}")
        print(f"  {knob_label:<24s}", end="")
        for ds in DATASETS_ORDERED:
            ci_entry = dr_data.get("dr_with_ci", {}).get(kid, {}).get(ds, {})
            dr_mean = ci_entry.get("dr_mean")
            ci_lo = ci_entry.get("dr_ci_lo")
            ci_hi = ci_entry.get("dr_ci_hi")
            note = ci_entry.get("note", "")

            if dr_mean is not None and ci_lo is not None:
                n = ci_entry.get("n_seeds", "?")
                s = f"{dr_mean:.3f} [{ci_lo:.3f},{ci_hi:.3f}]"
                print(f"  {s:>28s}", end="")
            elif dr_mean is not None:
                s = f"{dr_mean:.3f} (no CI)"
                print(f"  {s:>28s}", end="")
            else:
                if "near-random" in note:
                    print(f"  {'N/A (NR target)':>28s}", end="")
                elif "no target" in note:
                    print(f"  {'N/A (no target)':>28s}", end="")
                else:
                    print(f"  {'N/A':>28s}", end="")
        print()


# ---------------------------------------------------------------------------
# 4. Key findings summary
# ---------------------------------------------------------------------------
def print_key_findings(delta_matrix, auc_table, nr_map, dr_data):
    """Print key v4 findings across all 3 datasets."""
    print("\n" + "=" * 80)
    print("KEY v4 FINDINGS ACROSS 3 DATASETS")
    print("=" * 80)

    # Finding 1: Feature masking
    print("\n  F1. FEATURE MASKING (K1 x Hybrid variants, Car-Hacking):")
    ch_k1 = delta_matrix.get("car_hacking", {}).get("1", {})
    for bl in ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"]:
        delta = ch_k1.get(bl)
        if delta is not None:
            bl_disp = BASELINE_DISPLAY.get(bl, bl)
            marker = " <- MASKED" if bl == "hybrid" and abs(delta) < 0.01 else ""
            marker = " <- EXPOSED" if bl == "hybrid_timing" and delta < -0.1 else marker
            print(f"      K1 x {bl_disp:<22s} = {delta:+.3f}{marker}")

    # Finding 2: Payload sensitivity spectrum (K4)
    print("\n  F2. PAYLOAD SENSITIVITY SPECTRUM (K4, Car-Hacking):")
    ch_k4 = delta_matrix.get("car_hacking", {}).get("4", {})
    payload_bls = ["hybrid_payload", "payload", "payload_pct", "hybrid"]
    for bl in sorted(payload_bls, key=lambda b: abs(ch_k4.get(b, 0)), reverse=True):
        delta = ch_k4.get(bl)
        if delta is not None:
            bl_disp = BASELINE_DISPLAY.get(bl, bl)
            print(f"      K4 x {bl_disp:<22s} = {delta:+.3f}")

    # Finding 3: K2 x hybrid_frequency (MIRGU strongest)
    print("\n  F3. K2 x HYBRID FREQUENCY EFFECTS:")
    for ds in DATASETS_ORDERED:
        k2_hf = delta_matrix.get(ds, {}).get("2", {}).get("hybrid_frequency")
        if k2_hf is not None:
            ds_name = DATASET_NAMES[ds]
            print(f"      {ds_name:<14s}: K2 x HybridFrequencyIDS = {k2_hf:+.3f}")

    # Finding 4: ROAD paradox
    print("\n  F4. ROAD PARADOX (degradation INCREASES detection):")
    for kid in ["1", "3"]:
        road_data = delta_matrix.get("road", {}).get(kid, {})
        knob_label = KNOB_DISPLAY.get(kid, f"K{kid}")
        for bl in ["hybrid", "hybrid_timing"]:
            delta = road_data.get(bl)
            if delta is not None and delta > 0.01:
                bl_disp = BASELINE_DISPLAY.get(bl, bl)
                print(f"      {knob_label} x {bl_disp:<22s} = {delta:+.3f} (paradoxical)")

    # Finding 5: K5 zero effect
    print("\n  F5. K5 ZERO-EFFECT (confirmed across all datasets):")
    for ds in DATASETS_ORDERED:
        k5_data = delta_matrix.get(ds, {}).get("5", {})
        if k5_data:
            max_abs = max(abs(v) for v in k5_data.values() if v is not None)
            ds_name = DATASET_NAMES[ds]
            print(f"      {ds_name:<14s}: max |d| = {max_abs:.4f}")

    # Finding 6: Near-random baseline count
    print("\n  F6. BASELINE VALIDITY (v4, 10 baselines):")
    n_bl = len(STEP3_BASELINES)
    for ds in DATASETS_ORDERED:
        nr_count = sum(1 for bl in STEP3_BASELINES if nr_map.get((ds, bl), False))
        valid = n_bl - nr_count
        ds_name = DATASET_NAMES[ds]
        valid_names = [BASELINE_DISPLAY.get(bl, bl) for bl in STEP3_BASELINES
                       if not nr_map.get((ds, bl), False)]
        print(f"      {ds_name:<14s}: {valid}/{n_bl} valid -- {', '.join(valid_names)}")

    # Finding 7: Timing alternatives (Step 2)
    print("\n  F7. TIMING ALTERNATIVES (Step 2 only):")
    for ds in DATASETS_ORDERED:
        ds_name = DATASET_NAMES[ds]
        for bl in ["timing", "timing_ks", "timing_gmm"]:
            entry = auc_table.get(ds, {}).get(bl, {})
            auc = entry.get("mean_auc")
            if auc is not None:
                bl_disp = BASELINE_DISPLAY.get(bl, bl)
                marker = ""
                if bl != "timing":
                    orig = auc_table.get(ds, {}).get("timing", {}).get("mean_auc", 0)
                    if orig is not None and auc > orig + 0.05:
                        marker = f" (UP vs timing {orig:.3f})"
                    elif orig is not None:
                        marker = f" (~= timing {orig:.3f})"
                print(f"      {ds_name:<14s} x {bl_disp:<22s} = {auc:.3f}{marker}")


# ---------------------------------------------------------------------------
# 5. LaTeX table generation
# ---------------------------------------------------------------------------
def generate_latex_table_v1(delta_matrix, nr_map, auc_table):
    """Previous LaTeX table of v4 delta-AUC (subtable layout, no 'Tgt rel. Δ' column).

    Kept for the historical outputs; the manuscript table is produced by
    :func:`generate_latex_table` below (audit 2026-09-24, Phase 3.2 / D-10)."""
    tex_lines = []
    tex_lines.append("% v4 Cross-Dataset Summary Table (auto-generated)")
    tex_lines.append("% 10 baselines x 5 knobs x 3 datasets")
    tex_lines.append("\\begin{table*}[t]")
    tex_lines.append("  \\centering")
    tex_lines.append("  \\caption{ROC-AUC change ($\\Delta$AUC) from degradation level 0.0 to 1.0 "
                     "across all knob--baseline combinations (v4, 10 baselines).}")
    tex_lines.append("  \\label{tab:v4-delta-auc}")
    tex_lines.append("  \\small")

    # Table for each dataset
    for ds in DATASETS_ORDERED:
        if ds not in delta_matrix:
            continue
        ds_name = DATASET_NAMES[ds]

        n_bl = len(STEP3_BASELINES)
        col_spec = "l" + "r" * n_bl
        tex_lines.append(f"  \\begin{{subtable}}{{\\textwidth}}")
        tex_lines.append(f"    \\centering")
        tex_lines.append(f"    \\caption{{{ds_name}}}")
        tex_lines.append(f"    \\begin{{tabular}}{{{col_spec}}}")
        tex_lines.append(f"      \\toprule")

        # Header row
        header_parts = ["Knob"]
        for bl in STEP3_BASELINES:
            short = BASELINE_DISPLAY.get(bl, bl)
            # Abbreviate for table
            abbrevs = {
                "TimingIDS": "Tim",
                "SequenceIDS": "Seq",
                "PayloadIDS": "Pay",
                "HybridIDS": "Hyb",
                "HybridTimingIDS": "H-Tim",
                "HybridFrequencyIDS": "H-Freq",
                "HybridPayloadIDS": "H-Pay",
                "PayloadPercentileIDS": "Pay-Pct",
                "TimingKSIDS": "T-KS",
                "TimingGMMIDS": "T-GMM",
            }
            header_parts.append(abbrevs.get(short, short[:6]))

        tex_lines.append(f"      {' & '.join(header_parts)} \\\\")
        tex_lines.append(f"      \\midrule")

        for knob_id in sorted(delta_matrix[ds].keys(), key=int):
            knob_label = KNOB_DISPLAY.get(knob_id, f"K{knob_id}")
            parts = [knob_label]

            for bl in STEP3_BASELINES:
                delta = delta_matrix[ds][knob_id].get(bl)
                target_bls = KNOB_TARGET_BASELINES.get(knob_id)
                is_target = target_bls is not None and bl in target_bls
                is_nr = nr_map.get((ds, bl), False)

                if delta is None:
                    parts.append("---")
                elif is_nr:
                    parts.append(f"\\textcolor{{gray}}{{{delta:+.3f}}}$^\\dagger$")
                elif abs(delta) < 0.005:
                    val = "\\approx 0"
                    if is_target:
                        parts.append(f"\\cellcolor{{green!10}}${val}$")
                    else:
                        parts.append(f"${val}$")
                elif is_target and abs(delta) > 0.05:
                    parts.append(f"\\cellcolor{{green!15}}\\textbf{{{delta:+.3f}}}")
                elif not is_target and abs(delta) > 0.05:
                    parts.append(f"\\cellcolor{{red!10}}{delta:+.3f}")
                else:
                    parts.append(f"{delta:+.3f}")

            tex_lines.append(f"      {' & '.join(parts)} \\\\")

        tex_lines.append(f"      \\bottomrule")
        tex_lines.append(f"    \\end{{tabular}}")
        tex_lines.append(f"  \\end{{subtable}}")
        tex_lines.append(f"  \\vspace{{0.5em}}")

    tex_lines.append("  \\\\[0.5em]")
    tex_lines.append(f"  \\footnotesize $\\dagger$ Near-random baseline (AUC$_0$ $<$ {NEAR_RANDOM_THRESHOLD}). "
                     "Bold green = target baseline with $|\\Delta| > 0.05$. "
                     "Red = off-target with $|\\Delta| > 0.05$ (cross-coupling).")
    tex_lines.append("\\end{table*}")

    return "\n".join(tex_lines)


# ---------------------------------------------------------------------------
# 6. Save all outputs
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 5a. Manuscript layout of the delta-AUC table (Overleaf snapshot 2026-09-23,
#     tables/v4_cross_dataset_summary.tex) -- audit 2026-09-24, Phase 3.2 / D-10.
#     Until now the file in the manuscript was "auto-generated, manually formatted":
#     the 'Tgt rel. Δ' column, the caption and the K5 label were hand-edited. They are
#     generated here so that every cell traces to this script.
# ---------------------------------------------------------------------------
KNOB_LABELS_TABLE = {**KNOB_DISPLAY, "5": "K5: Byte Resampling"}   # manuscript naming (main.tex 2026-09-23)
DS_LONG = {"car_hacking": "Car-Hacking", "mirgu": "CAN-MIRGU", "road": "ROAD"}
COLUMN_ABBREV = {"timing": "Tim", "sequence": "Seq", "payload": "Pay", "hybrid": "Hyb",
                 "hybrid_timing": "H-Tim", "hybrid_frequency": "H-Freq", "hybrid_payload": "H-Pay",
                 "payload_pct": "Pay-Pct", "timing_ks": "T-KS", "timing_gmm": "T-GMM"}
CAPTION_ABBREV = ("Tim = TimingIDS; Seq = SequenceIDS; Pay = PayloadIDS; Hyb = HybridIDS; "
                  "H-Tim = HybridTimingIDS; H-Freq = HybridFreqIDS; H-Pay = HybridPayloadIDS; "
                  "Pay-Pct = PayloadPctIDS; T-KS = TimingKSIDS; T-GMM = TimingGMMIDS")
APPROX_ZERO = 0.005      # |Δ| below this prints as "≈ 0"
FLAG_DELTA = 0.05        # bold-green target / red off-target threshold
TGT_REL_FLOOR = 0.01     # max(AUC0 - 0.5, 0.01)
TGT_REL_DEFINITION = (r"$|\Delta\text{AUC}_\text{target}| / \max(\text{AUC}_0 - 0.5,\, "
                      + f"{TGT_REL_FLOOR:g})$")


def format_delta_cell(delta, is_target, is_nr):
    """One table cell; the rule is verbatim from the v1 generator (and the manuscript)."""
    if delta is None:
        return "---"
    if is_nr:
        return f"\\textcolor{{gray}}{{{delta:+.3f}}}$^\\dagger$"
    if abs(delta) < APPROX_ZERO:
        return "\\cellcolor{green!10}$\\approx 0$" if is_target else "$\\approx 0$"
    if is_target and abs(delta) > FLAG_DELTA:
        return f"\\cellcolor{{green!15}}\\textbf{{{delta:+.3f}}}"
    if not is_target and abs(delta) > FLAG_DELTA:
        return f"\\cellcolor{{red!10}}{delta:+.3f}"
    return f"{delta:+.3f}"


def target_relative_delta(ds, knob_id, delta_row, auc0_row, nr_map):
    """'Tgt rel. Δ' of one (dataset, knob): |ΔAUC_target| / max(AUC0_target − 0.5, 0.01) over the
    eligible (not near-random) target probes of the ten-probe panel.

    Returns ``{"value", "reason", "per_target", "n_eligible"}``; ``value`` is None with reason
    ``no_target`` (K5) or ``all_targets_near_random``. With one eligible target (every archived
    cell) ``value`` is that probe's ratio; with several it is their mean and ``per_target`` keeps
    each ratio (the manuscript defines the column for a single target probe)."""
    targets = KNOB_TARGET_BASELINES.get(str(knob_id))
    if not targets:
        return {"value": None, "reason": "no_target", "per_target": {}, "n_eligible": 0}
    per = {}
    for bl in targets:
        d, a0 = delta_row.get(bl), auc0_row.get(bl)
        if d is None or a0 is None or nr_map.get((ds, bl), False):
            continue
        per[bl] = {"delta": float(d), "auc0": float(a0),
                   "value": abs(float(d)) / max(float(a0) - 0.5, TGT_REL_FLOOR)}
    if not per:
        return {"value": None, "reason": "all_targets_near_random", "per_target": {}, "n_eligible": 0}
    return {"value": float(np.mean([p["value"] for p in per.values()])), "reason": "ok",
            "per_target": per, "n_eligible": len(per)}


def compute_target_relative(delta_matrix, nr_map, curves=None, auc_table=None):
    """``{ds: {knob_id: target_relative_delta(...)}}``. AUC0 comes from the knob's own level-0
    curve value when *curves* is given (``auc0_source = "curve"``), else from the representative
    table (mean over knobs)."""
    out = {}
    for ds in DATASETS_ORDERED:
        if ds not in delta_matrix:
            continue
        out[ds] = {}
        for knob_id in sorted(delta_matrix[ds].keys(), key=int):
            if curves is not None and knob_id in curves.get(ds, {}):
                auc0_row = {bl: c["mean_auc"][0] for bl, c in curves[ds][knob_id].items() if c.get("mean_auc")}
                src = "curve"
            else:
                auc0_row = {bl: (auc_table or {}).get(ds, {}).get(bl, {}).get("mean_auc") for bl in STEP3_BASELINES}
                src = "representative_table"
            rec = target_relative_delta(ds, knob_id, delta_matrix[ds][knob_id], auc0_row, nr_map)
            rec["auc0_source"] = src
            out[ds][knob_id] = rec
    return out


def format_tgt_rel_cell(rec):
    if rec["value"] is None:
        return "--"
    if rec["n_eligible"] == 1:
        return f"{100 * rec['value']:.0f}\\%"
    return "/".join(f"{100 * p['value']:.0f}\\%" for p in rec["per_target"].values())   # several eligible targets: all shown


def _knob_range_phrase(knob_ids):
    """[1,2,3,4] -> 'K1--K4'; [1,3] -> 'K1, K3'; [2] -> 'K2'."""
    ids = sorted(int(k) for k in knob_ids)
    runs, start, prev = [], ids[0], ids[0]
    for k in ids[1:] + [None]:
        if k is not None and k == prev + 1:
            prev = k
            continue
        runs.append(f"K{start}--K{prev}" if prev - start >= 2 else (f"K{start}, K{prev}" if prev != start else f"K{start}"))
        if k is not None:
            start = prev = k
    return ", ".join(runs)


def dash_phrase(tgt_rel):
    """'K1--K4 on ROAD; K2 on CAN-MIRGU': the cells printed as '--' because every target is near-random."""
    by_ds = {}
    for ds, knobs in tgt_rel.items():
        ks = [k for k, rec in knobs.items() if rec["reason"] == "all_targets_near_random"]
        if ks:
            by_ds[ds] = ks
    ordered = sorted(by_ds.items(), key=lambda kv: (-len(kv[1]), DATASETS_ORDERED.index(kv[0])))
    return "; ".join(f"{_knob_range_phrase(ks)} on {DS_LONG.get(ds, ds)}" for ds, ks in ordered)


def generate_latex_table(delta_matrix, nr_map, auc_table, curves=None, seeds_per_ds=None, tgt_rel=None):
    """Manuscript delta-AUC table (layout of tables/v4_cross_dataset_summary.tex, Overleaf 2026-09-23)
    with the generated 'Tgt rel. $\\Delta$' column and the snapshot caption."""
    tgt_rel = tgt_rel if tgt_rel is not None else compute_target_relative(delta_matrix, nr_map, curves, auc_table)
    seeds_per_ds = seeds_per_ds or {}
    L = []
    L.append("% Generated by src/step3/gen_v4_summary_table.py (audit 2026-09-24, Phase 3.2); every cell,")
    L.append("% the 'Tgt rel. Delta' column and the caption are produced from the archived step3_v4 grids.")
    L.append("\\begin{table*}[t]")
    L.append("  \\centering")
    L.append("  \\caption{ROC-AUC change ($\\Delta$AUC) from degradation level 0.0 to 1.0 across all "
             "knob--baseline combinations. ``$\\approx 0$'' denotes $|\\Delta| < " + f"{APPROX_ZERO:g}" + "$. "
             "The final column reports the \\emph{absolute endpoint change relative to above-chance baseline AUC}, "
             "computed as " + TGT_REL_DEFINITION + ". The sign of $\\Delta$AUC distinguishes gains from losses. "
             "Column abbreviations: " + CAPTION_ABBREV + ".}")
    L.append("  \\label{tab:v4-delta-auc}")
    L.append("  \\scriptsize")
    L.append("  \\setlength{\\tabcolsep}{4pt}")
    header = "Knob & " + " & ".join(COLUMN_ABBREV[bl] for bl in STEP3_BASELINES) + " & Tgt rel. $\\Delta$ \\\\"
    for i, ds in enumerate(DATASETS_ORDERED):
        if ds not in delta_matrix:
            continue
        n_seeds = seeds_per_ds.get(ds)
        seeds_txt = f" ({n_seeds} seeds)" if n_seeds else ""
        L.append("")
        L.append(f"  \\textbf{{({chr(ord('a') + i)}) {DS_LONG.get(ds, ds)}}}{seeds_txt}")
        L.append("")
        L.append("  \\vspace{0.3em}")
        L.append("  \\begin{tabular}{l" + "r" * len(STEP3_BASELINES) + " r}")
        L.append("    \\toprule")
        L.append("    " + header)
        L.append("    \\midrule")
        for knob_id in sorted(delta_matrix[ds].keys(), key=int):
            targets = KNOB_TARGET_BASELINES.get(knob_id) or []
            cells = [KNOB_LABELS_TABLE.get(knob_id, f"K{knob_id}")]
            for bl in STEP3_BASELINES:
                cells.append(format_delta_cell(delta_matrix[ds][knob_id].get(bl), bl in targets, nr_map.get((ds, bl), False)))
            cells.append(format_tgt_rel_cell(tgt_rel[ds][knob_id]))
            L.append("    " + " & ".join(cells) + " \\\\")
        L.append("    \\bottomrule")
        L.append("  \\end{tabular}")
        if i < len(DATASETS_ORDERED) - 1:
            L.append("")
            L.append("  \\vspace{0.8em}")
    L.append("")
    L.append("  \\vspace{0.5em}")
    dashes = dash_phrase(tgt_rel)
    dash_txt = f" ({dashes})" if dashes else ""
    multi = any(rec["n_eligible"] > 1 for knobs in tgt_rel.values() for rec in knobs.values())
    multi_txt = (" Cells with several eligible target baselines list one value per target." if multi else "")
    L.append("  {\\footnotesize $\\dagger$ Near-random baseline (AUC$_0$ $<$ " + f"{NEAR_RANDOM_THRESHOLD:g}" + "). "
             "Bold green = target baseline with $|\\Delta| > " + f"{FLAG_DELTA:g}" + "$. "
             "Red = off-target with $|\\Delta| > " + f"{FLAG_DELTA:g}" + "$ (cross-coupling). "
             "``Tgt rel. $\\Delta$'' = absolute endpoint change of the target relative to its above-chance AUC, "
             "defined as " + TGT_REL_DEFINITION + "; ``--'' if all target baselines are near-random on the dataset"
             + dash_txt + " or the knob has no target (K5)." + multi_txt + "}")
    L.append("\\end{table*}")
    return "\n".join(L) + "\n"


def save_outputs(step2_auc_table, rep_auc_table, delta_matrix, nr_map, dr_data, latex_str,
                 out_dir=None, tgt_rel=None):
    """Save comprehensive JSON summary and LaTeX table under *out_dir*.

    Parameters
    ----------
    step2_auc_table : dict
        The *true* Step 2 baseline AUC table built from ``step2_results.json``
        via :func:`build_step2_auc_table`. Its ``n_attacks`` field is the
        real number of attack types per dataset.
    rep_auc_table : dict
        Representative AUC0 values derived from Step 3 level-0 curves. Used
        by the LaTeX Table 3 / AUC0 table so those tables stay in the same
        scope as the delta matrix and the near-random map. Its count field
        reports knobs, not attacks, and is stored under ``n_knobs``.
    out_dir : Path or None
        Destination folder (default: a new outputs/runs/ folder).
    """
    out_dir = default_out_dir("gen_v4_summary_table", out_dir)

    # JSON summary
    summary = {
        "_metadata": {
            "version": "v4",
            "step2_baselines": STEP2_BASELINES,
            "step3_baselines": STEP3_BASELINES,
            "datasets": DATASETS_ORDERED,
            "near_random_threshold": NEAR_RANDOM_THRESHOLD,
        },
        "step2_baseline_auc": {},
        "step3_representative_auc0": {},
        "step3_delta_auc": {},
        "near_random_map": {},
    }

    # Step 2 AUC (true baselines, per-attack counts from step2_results.json)
    for ds in DATASETS_ORDERED:
        summary["step2_baseline_auc"][ds] = {}
        for bl in STEP2_BASELINES:
            entry = step2_auc_table.get(ds, {}).get(bl, {})
            summary["step2_baseline_auc"][ds][bl] = {
                "mean_auc": entry.get("mean_auc"),
                "n_attacks": entry.get("n_attacks", 0),
            }

    # Step 3 representative AUC0 (mean of level-0 curve values across knobs)
    for ds in DATASETS_ORDERED:
        summary["step3_representative_auc0"][ds] = {}
        for bl in STEP3_BASELINES:
            entry = rep_auc_table.get(ds, {}).get(bl, {})
            summary["step3_representative_auc0"][ds][bl] = {
                "mean_auc": entry.get("mean_auc"),
                "n_knobs": entry.get("n_knobs", 0),
            }

    # Step 3 delta-AUC
    for ds in DATASETS_ORDERED:
        summary["step3_delta_auc"][ds] = {}
        if ds in delta_matrix:
            for knob_id in sorted(delta_matrix[ds].keys(), key=int):
                summary["step3_delta_auc"][ds][knob_id] = delta_matrix[ds][knob_id]

    # Near-random map
    for ds in DATASETS_ORDERED:
        for bl in STEP3_BASELINES:
            key = f"{ds}|{bl}"
            summary["near_random_map"][key] = bool(nr_map.get((ds, bl), False))

    # 'Tgt rel. Δ' column of the manuscript table (per dataset and knob, with per-target detail)
    if tgt_rel is not None:
        summary["target_relative_delta"] = {
            "definition": "|delta_AUC_target| / max(AUC0_target - 0.5, 0.01) over eligible (not near-random) "
                          "ten-probe targets; value None with reason no_target / all_targets_near_random",
            "values": tgt_rel,
        }

    # Include DR summary if available
    if dr_data is not None:
        summary["diagonal_ratio_v4"] = {
            "aggregate": dr_data.get("aggregate_dr", {}),
            "with_ci": dr_data.get("dr_with_ci", {}),
        }

    json_path = out_path(out_dir, "v4_cross_dataset_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Saved JSON summary to: {json_path}")

    # LaTeX table
    tex_path = out_path(out_dir, "v4_cross_dataset_summary.tex")
    with open(tex_path, "w") as f:
        f.write(latex_str)
    print(f"  Saved LaTeX table to: {tex_path}")


# ---------------------------------------------------------------------------
# 5b. AUC0 standalone LaTeX table (with rank + mean row)
# ---------------------------------------------------------------------------
def generate_auc0_latex_table(auc_table, nr_map):
    """Generate a standalone LaTeX table for undegraded baseline AUC0.

    Columns: Baseline | CH AUC | CH Rank | MIRGU AUC | MIRGU Rank | ROAD AUC | ROAD Rank
    NR baselines marked with dagger. Last row: mean across baselines.
    """
    tex = []
    tex.append("% Undegraded Baseline AUC0 Table (auto-generated)")
    tex.append("% 10 baselines x 3 datasets with per-dataset ranking")
    tex.append("\\begin{table}[t]")
    tex.append("  \\centering")
    tex.append("  \\caption{Undegraded baseline ROC-AUC (AUC$_0$) for all 10 IDS probes "
               "across three datasets. Rank indicates per-dataset ordering (1 = highest). "
               "H- abbreviates Hybrid (e.g., H-TimingIDS = HybridTimingIDS); PayPctIDS = PayloadPctIDS.}")
    tex.append("  \\label{tab:baseline-auc0}")
    tex.append("  \\small")
    tex.append("  \\begin{tabular}{l rr rr rr}")
    tex.append("    \\toprule")
    tex.append("    & \\multicolumn{2}{c}{Car-Hacking}")
    tex.append("    & \\multicolumn{2}{c}{MIRGU}")
    tex.append("    & \\multicolumn{2}{c}{ROAD} \\\\")
    tex.append("    \\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}")
    tex.append("    Baseline & AUC$_0$ & Rk & AUC$_0$ & Rk & AUC$_0$ & Rk \\\\")
    tex.append("    \\midrule")

    # Compute ranks per dataset
    ranks = {}
    for ds in DATASETS_ORDERED:
        ds_aucs = []
        for bl in STEP2_BASELINES:
            entry = auc_table.get(ds, {}).get(bl, {})
            auc = entry.get("mean_auc")
            ds_aucs.append((bl, auc if auc is not None else -1))
        ds_aucs.sort(key=lambda x: -x[1])  # descending
        for rank_idx, (bl, _) in enumerate(ds_aucs):
            ranks[(ds, bl)] = rank_idx + 1

    # Abbreviations for baseline names
    abbrevs = {
        "TimingIDS": "TimingIDS",
        "SequenceIDS": "SequenceIDS",
        "PayloadIDS": "PayloadIDS",
        "HybridIDS": "HybridIDS",
        "HybridTimingIDS": "H-TimingIDS",
        "HybridFrequencyIDS": "H-FreqIDS",
        "HybridPayloadIDS": "H-PayloadIDS",
        "PayloadPercentileIDS": "PayPctIDS",
        "TimingKSIDS": "TimingKSIDS",
        "TimingGMMIDS": "TimingGMMIDS",
    }

    means_per_ds = {ds: [] for ds in DATASETS_ORDERED}

    for bl in STEP2_BASELINES:
        bl_disp = BASELINE_DISPLAY.get(bl, bl)
        bl_short = abbrevs.get(bl_disp, bl_disp)
        parts = [bl_short]

        for ds in DATASETS_ORDERED:
            entry = auc_table.get(ds, {}).get(bl, {})
            auc = entry.get("mean_auc")
            is_nr = nr_map.get((ds, bl), False)
            rank = ranks.get((ds, bl), "--")

            if auc is None:
                parts.append("---")
                parts.append("--")
            elif is_nr:
                parts.append(f"\\textcolor{{gray}}{{{auc:.3f}}}$^\\dagger$")
                parts.append(f"\\textcolor{{gray}}{{{rank}}}")
                means_per_ds[ds].append(auc)
            else:
                parts.append(f"{auc:.3f}")
                parts.append(f"{rank}")
                means_per_ds[ds].append(auc)

        tex.append(f"    {' & '.join(parts)} \\\\")

    # Mean row
    tex.append("    \\midrule")
    mean_parts = ["\\textit{Mean}"]
    for ds in DATASETS_ORDERED:
        vals = means_per_ds[ds]
        if vals:
            m = np.mean(vals)
            mean_parts.append(f"\\textit{{{m:.3f}}}")
        else:
            mean_parts.append("--")
        mean_parts.append("")  # empty rank cell
    tex.append(f"    {' & '.join(mean_parts)} \\\\")

    tex.append("    \\bottomrule")
    tex.append("  \\end{tabular}")
    tex.append(f"  \\\\[0.3em]")
    tex.append(f"  \\footnotesize $\\dagger$ Near-random (AUC$_0$ $<$ {NEAR_RANDOM_THRESHOLD}); "
               "delta values for these baselines are uninformative.")
    tex.append("\\end{table}")

    return "\n".join(tex)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(out_dir=None):
    """Build the cross-dataset summary; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    print("=" * 80)
    print("V4 CROSS-DATASET SUMMARY TABLE GENERATION")
    print("=" * 80)
    out_dir = default_out_dir("gen_v4_summary_table", out_dir)

    # 1. Load Step 2 results
    print("\n  Loading Step 2 results (10 baselines)...")
    step2_data = load_step2_results()
    auc_table = build_step2_auc_table(step2_data)

    # 2. Load Step 3 v4 results
    print("  Loading Step 3 v4 results (10 baselines)...")
    all_data = load_all_results(v4=True)
    if not all_data:
        print("ERROR: No v4 Step 3 results found.")
        sys.exit(1)

    # 3. Extract curves and compute near-random map
    curves = extract_curves(all_data, baselines=STEP3_BASELINES, metric="roc_auc")

    # near-random map: mean over knobs of the level-0 AUC < threshold (shared helper, same rule)
    nr_map = near_random_map(curves, STEP3_BASELINES, DATASETS_ORDERED)
    seeds_per_ds = {ds: len(seeds_in_results(all_data[ds])) for ds in DATASETS_ORDERED if ds in all_data}

    # 4. Build delta-AUC matrix
    delta_matrix = build_delta_auc_matrix(curves)

    # 5. Load existing DR
    dr_data = load_v4_dr()

    # 6. Print all tables
    print_step2_table(auc_table)
    print_delta_matrix(delta_matrix, nr_map)
    print_dr_summary(dr_data)
    print_key_findings(delta_matrix, auc_table, nr_map, dr_data)

    # 6b. Build representative AUC0 table from step3 level-0 data.
    #     This ensures Table 3 uses the same scope as Table 4 and the NR map.
    #     NOTE: we iterate per knob here, so the count field reports knobs,
    #     not attack types — hence ``n_knobs`` rather than ``n_attacks``.
    rep_auc_table = build_rep_auc0_table(curves, STEP3_BASELINES, DATASETS_ORDERED)

    # 7. Generate LaTeX (manuscript layout with the generated 'Tgt rel. Δ' column; the previous
    #    subtable layout is kept as v4_cross_dataset_summary_v1.tex for the historical outputs)
    tgt_rel = compute_target_relative(delta_matrix, nr_map, curves, rep_auc_table)
    latex_str = generate_latex_table(delta_matrix, nr_map, rep_auc_table, curves=curves,
                                     seeds_per_ds=seeds_per_ds, tgt_rel=tgt_rel)
    latex_v1 = generate_latex_table_v1(delta_matrix, nr_map, rep_auc_table)
    auc0_latex_str = generate_auc0_latex_table(rep_auc_table, nr_map)

    # 8. Save — pass both the true Step 2 table AND the representative AUC0
    #     table so the exported JSON has accurate provenance for each.
    save_outputs(auc_table, rep_auc_table, delta_matrix, nr_map, dr_data, latex_str,
                 out_dir=out_dir, tgt_rel=tgt_rel)
    with open(out_path(out_dir, "v4_cross_dataset_summary_v1.tex"), "w", encoding="utf-8") as f:
        f.write(latex_v1)

    # 8b. Save AUC0 LaTeX table
    auc0_tex_path = out_path(out_dir, "v4_baseline_auc0_table.tex")
    with open(auc0_tex_path, "w") as f:
        f.write(auc0_latex_str)
    print(f"  Saved AUC0 LaTeX table to: {auc0_tex_path}")

    print("\n" + "=" * 80)
    print("DONE -- Cross-dataset v4 summary complete")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="v4 cross-dataset summary table (reads the archived grids, writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/gen_v4_summary_table_<ts>/)")
    main(out_dir=ap.parse_args().out_dir)
