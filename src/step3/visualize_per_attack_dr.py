"""
Step 3 -- Per-Attack DR Stratification Visualization (MP2)
==========================================================

Checks if per-attack DR is reportable for specific attacks even when the
aggregate DR is NR (near-random). Generates grouped bar chart + LaTeX table.

DR > 0.3 threshold: the knob's intended target accounts for nearly a third
of total degradation. Below this, diagonal signal is drowned by off-target noise.

Outputs (written to the run folder ``--out-dir``, default: a new
outputs/runs/visualize_per_attack_dr_<timestamp>/; the archived copies under
outputs/paper_figures*/ are frozen — audit 2026-09-24, Phase 1.3):
  - fig12_per_attack_dr.{png,pdf}
  - per_attack_dr_stratified.tex
Reads the archived DR summary from outputs/paper_figures/ (read-only reference input).

Usage:
    python src/step3/visualize_per_attack_dr.py [--out-dir DIR]
"""

import json
import sys
import io
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.constants import (
    PROJECT_ROOT, OUTPUTS_ROOT,
    KNOB_DISPLAY, DATASET_NAMES,
    CATEGORY_COLORS,
)
from step3.plot_utils import save_figure
from step3.utils import ATTACK_CATEGORIES
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# Short attack names for display
ATTACK_SHORT = {
    # Car-Hacking
    "DoS": "DoS", "Fuzzy": "Fuzzy", "gear": "Gear", "RPM": "RPM",
    # MIRGU
    "DoS_attack": "DoS", "Gear_shifter_attack_1": "GearShift",
    "EMS_replay_attack": "EMSReplay", "ID_160_suspension_attack": "Suspension",
    "Break_and_fog_light_attack": "BrakeFog",
    # ROAD
    "fuzzing_attack_1": "Fuzzing", "reverse_light_off_attack_1": "RevLtOFF",
    "max_speedometer_attack_1": "MaxSpd", "correlated_signal_attack_1": "CorrSig",
    "reverse_light_on_attack_1": "RevLtON",
}

REPORTABLE_THRESHOLD = 0.3


def main(out_dir=None):
    """Per-attack DR stratification; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    print("=" * 72)
    print("PER-ATTACK DR STRATIFICATION")
    print("=" * 72)
    out_dir = default_out_dir("visualize_per_attack_dr", out_dir)

    # Load existing DR summary (archived, read-only reference input)
    dr_path = OUTPUTS_ROOT / "paper_figures" / "diagonal_ratio_summary_v4.json"
    with open(dr_path) as f:
        dr_data = json.load(f)

    per_attack_dr = dr_data["per_attack_dr"]
    aggregate_dr = dr_data["aggregate_dr"]
    dr_with_ci = dr_data.get("dr_with_ci", {})   # manuscript estimator: mean of per-seed DR (dr_mean)

    # Collect all data into a structured format
    ds_keys = ["car_hacking", "mirgu", "road"]
    knob_ids = ["1", "2", "3", "4"]  # Skip K5 (no target)
    knob_labels = {k: KNOB_DISPLAY.get(k, f"K{k}") for k in knob_ids}

    # -----------------------------------------------------------------------
    # Print summary table
    # -----------------------------------------------------------------------
    print(f"\n  {'Knob':<25} {'Dataset':<15} {'DRseed':>7} {'DRpool':>7} {'Attack':<20} {'PerAtkDR':>9} {'Reportable':>10}")
    print("  " + "-" * 98)

    reportable_cells = []
    all_rows = []

    for kid in knob_ids:
        for ds in ds_keys:
            # Dataset-level DR: the manuscript reports dr_with_ci.dr_mean (mean of per-seed DR,
            # e.g. 0.4971 for K1 x Car-Hacking); aggregate_dr.dr is the pooled-curve ratio
            # (0.4964 there). The table used to print the pooled value under "Agg. DR" -- audit
            # 2026-09-24, D-05. Both are now shown and labelled.
            agg = aggregate_dr.get(kid, {}).get(ds, {})
            agg_dr = agg.get("dr") if isinstance(agg, dict) else None
            ci = dr_with_ci.get(kid, {}).get(ds, {})
            dr_mean = ci.get("dr_mean") if isinstance(ci, dict) else None
            agg_str = f"{dr_mean:.3f}" if dr_mean is not None else "N/A"
            pool_str = f"{agg_dr:.3f}" if agg_dr is not None else "N/A"

            # Get per-attack DR
            atk_data = per_attack_dr.get(kid, {}).get(ds, {})
            if not atk_data:
                continue

            for atk_name, atk_info in sorted(atk_data.items()):
                if not isinstance(atk_info, dict):
                    continue
                pa_dr = atk_info.get("dr")
                if pa_dr is None:
                    pa_str = "N/A"
                    report = ""
                else:
                    pa_str = f"{pa_dr:.3f}"
                    report = "YES" if pa_dr >= REPORTABLE_THRESHOLD else ""

                cat = ATTACK_CATEGORIES.get(atk_name, "uncategorized")
                short = ATTACK_SHORT.get(atk_name, atk_name[:15])
                klab = knob_labels[kid]
                ds_name = DATASET_NAMES.get(ds, ds)

                all_rows.append({
                    "knob": kid, "knob_label": klab,
                    "dataset": ds, "ds_name": ds_name,
                    "attack": atk_name, "attack_short": short,
                    "category": cat,
                    "dr_mean": dr_mean, "agg_dr": agg_dr, "per_atk_dr": pa_dr,
                    "reportable": pa_dr is not None and pa_dr >= REPORTABLE_THRESHOLD,
                })

                if report:
                    reportable_cells.append(
                        f"{klab} x {ds_name} x {short}: DR={pa_dr:.3f}"
                    )

                print(f"  {klab:<25} {ds_name:<15} {agg_str:>7} {pool_str:>7} "
                      f"{short:<20} {pa_str:>9} {report:>10}")

    print(f"\n  Reportable cells (DR >= {REPORTABLE_THRESHOLD}):")
    for cell in reportable_cells:
        print(f"    {cell}")
    if not reportable_cells:
        print("    (none)")

    # -----------------------------------------------------------------------
    # Generate figure: 4 rows (knobs) x 3 cols (datasets)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(4, 3, figsize=(14, 12))
    fig.suptitle("Per-Attack Diagonal Ratio (DR) Stratification",
                 fontsize=14, fontweight="bold", y=0.98)

    for row_idx, kid in enumerate(knob_ids):
        for col_idx, ds in enumerate(ds_keys):
            ax = axes[row_idx, col_idx]
            ds_name = DATASET_NAMES.get(ds, ds)

            atk_data = per_attack_dr.get(kid, {}).get(ds, {})
            if not atk_data:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        fontsize=12, color="gray", transform=ax.transAxes)
                ax.set_title(f"{knob_labels[kid]}\n{ds_name}", fontsize=9, fontweight="bold")
                ax.set_ylim(0, 1)
                ax.axhline(y=REPORTABLE_THRESHOLD, color="red", linestyle="--",
                           alpha=0.5, linewidth=0.8)
                continue

            attacks = sorted(atk_data.keys())
            x_pos = np.arange(len(attacks))
            bars_dr = []
            bars_color = []
            bars_label = []
            bars_hatch = []

            for atk_name in attacks:
                info = atk_data[atk_name]
                dr_val = info.get("dr")
                cat = ATTACK_CATEGORIES.get(atk_name, "uncategorized")
                color = CATEGORY_COLORS.get(cat, "#999999")
                short = ATTACK_SHORT.get(atk_name, atk_name[:8])

                bars_dr.append(dr_val if dr_val is not None else 0)
                bars_color.append(color)
                bars_label.append(short)
                # Hatch NR (no valid targets)
                bars_hatch.append("//" if dr_val is None else "")

            bars = ax.bar(x_pos, bars_dr, color=bars_color, edgecolor="black",
                          linewidth=0.5, width=0.7)
            for bar, hatch in zip(bars, bars_hatch):
                if hatch:
                    bar.set_hatch(hatch)
                    bar.set_alpha(0.4)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(bars_label, rotation=45, ha="right", fontsize=7)
            ax.set_ylim(0, 1)
            ax.axhline(y=REPORTABLE_THRESHOLD, color="red", linestyle="--",
                       alpha=0.5, linewidth=0.8, label=f"DR={REPORTABLE_THRESHOLD}")
            ax.grid(True, alpha=0.2, axis="y")

            if col_idx == 0:
                ax.set_ylabel("DR", fontsize=9)
            if row_idx == 0:
                ax.set_title(ds_name, fontsize=10, fontweight="bold")

            # Add knob label on left
            if col_idx == 0:
                ax.annotate(knob_labels[kid], xy=(-0.35, 0.5),
                            xycoords="axes fraction", fontsize=9,
                            fontweight="bold", rotation=90, va="center")

    fig.tight_layout(rect=[0.05, 0.02, 1.0, 0.95])
    save_figure(fig, out_path(out_dir, "fig12_per_attack_dr.png"), dpi=300)

    # PDF version
    fig2, axes2 = plt.subplots(4, 3, figsize=(14, 12))
    fig2.suptitle("Per-Attack Diagonal Ratio (DR) Stratification",
                  fontsize=14, fontweight="bold", y=0.98)
    for row_idx, kid in enumerate(knob_ids):
        for col_idx, ds in enumerate(ds_keys):
            ax = axes2[row_idx, col_idx]
            ds_name = DATASET_NAMES.get(ds, ds)
            atk_data = per_attack_dr.get(kid, {}).get(ds, {})
            if not atk_data:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        fontsize=12, color="gray", transform=ax.transAxes)
                ax.set_title(f"{knob_labels[kid]}\n{ds_name}", fontsize=9, fontweight="bold")
                ax.set_ylim(0, 1)
                ax.axhline(y=REPORTABLE_THRESHOLD, color="red", linestyle="--",
                           alpha=0.5, linewidth=0.8)
                continue
            attacks = sorted(atk_data.keys())
            x_pos = np.arange(len(attacks))
            bars_dr, bars_color, bars_label, bars_hatch = [], [], [], []
            for atk_name in attacks:
                info = atk_data[atk_name]
                dr_val = info.get("dr")
                cat = ATTACK_CATEGORIES.get(atk_name, "uncategorized")
                color = CATEGORY_COLORS.get(cat, "#999999")
                short = ATTACK_SHORT.get(atk_name, atk_name[:8])
                bars_dr.append(dr_val if dr_val is not None else 0)
                bars_color.append(color)
                bars_label.append(short)
                bars_hatch.append("//" if dr_val is None else "")
            bars = ax.bar(x_pos, bars_dr, color=bars_color, edgecolor="black",
                          linewidth=0.5, width=0.7)
            for bar, hatch in zip(bars, bars_hatch):
                if hatch:
                    bar.set_hatch(hatch)
                    bar.set_alpha(0.4)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(bars_label, rotation=45, ha="right", fontsize=7)
            ax.set_ylim(0, 1)
            ax.axhline(y=REPORTABLE_THRESHOLD, color="red", linestyle="--",
                       alpha=0.5, linewidth=0.8)
            ax.grid(True, alpha=0.2, axis="y")
            if col_idx == 0:
                ax.set_ylabel("DR", fontsize=9)
            if row_idx == 0:
                ax.set_title(ds_name, fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.annotate(knob_labels[kid], xy=(-0.35, 0.5),
                            xycoords="axes fraction", fontsize=9,
                            fontweight="bold", rotation=90, va="center")
    fig2.tight_layout(rect=[0.05, 0.02, 1.0, 0.95])
    save_figure(fig2, out_path(out_dir, "fig12_per_attack_dr.pdf"), dpi=300)

    # -----------------------------------------------------------------------
    # Generate LaTeX table
    # -----------------------------------------------------------------------
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Per-Attack Diagonal Ratio (DR) Stratification. "
        r"Cells with DR $\geq " + f"{REPORTABLE_THRESHOLD:g}" + r"$ are \textbf{bold}. "
        r"``--'' indicates all target baselines near-random for that attack. "
        r"DR (seed mean) is the dataset-level estimator reported in the manuscript (mean of the "
        r"per-seed DR, \texttt{dr\_with\_ci.dr\_mean}); DR (pooled) is the ratio of the pooled "
        r"curves (\texttt{aggregate\_dr.dr}).}",
        r"\label{tab:per_attack_dr}",
        r"\small",
        r"\begin{tabular}{llll rrrr}",
        r"\toprule",
        r"Knob & Dataset & Attack & Category & DR (seed mean) & DR (pooled) & Per-Atk DR & Reportable \\",
        r"\midrule",
    ]

    prev_knob = None
    for row in all_rows:
        klab = row["knob_label"].replace(":", r"\!:\!")
        if row["knob"] != prev_knob and prev_knob is not None:
            tex_lines.append(r"\midrule")
        prev_knob = row["knob"]

        mean_str = f"{row['dr_mean']:.3f}" if row["dr_mean"] is not None else "--"
        agg_str = f"{row['agg_dr']:.3f}" if row["agg_dr"] is not None else "--"
        if row["per_atk_dr"] is not None:
            pa_str = f"{row['per_atk_dr']:.3f}"
            if row["reportable"]:
                pa_str = r"\textbf{" + pa_str + "}"
        else:
            pa_str = "--"
        rep_str = r"\checkmark" if row["reportable"] else ""

        cat_tex = str(row["category"]).replace("_", r"\_")     # 'unknown_id' is not valid LaTeX text
        atk_tex = str(row["attack_short"]).replace("_", r"\_")
        tex_lines.append(
            f"  {klab} & {row['ds_name']} & {atk_tex} & "
            f"{cat_tex} & {mean_str} & {agg_str} & {pa_str} & {rep_str} \\\\"
        )

    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    tex_path = out_path(out_dir, "per_attack_dr_stratified.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(tex_lines))
    print(f"\n  Saved LaTeX: {tex_path}")

    print(f"\n{'=' * 72}")
    print("DONE -- Per-attack DR stratification complete")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Per-attack DR stratification (reads the archived DR summary, writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/visualize_per_attack_dr_<ts>/)")
    main(out_dir=ap.parse_args().out_dir)
