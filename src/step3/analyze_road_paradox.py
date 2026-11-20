"""
Step 3 -- ROAD Paradox Per-Attack Analysis (HP2)
================================================

Determines whether the ROAD paradox (K1/K3 *increasing* HybridIDS AUC)
is consistent across all 5 representative attacks or driven by specific ones.

Pure analysis on existing Step 3 results -- no new experiments needed.

Outputs (audit 2026-09-24, Phase 1.3 -- run folder, --out-dir, default outputs/runs/analyze_road_paradox_<ts>/):
  - <run>/road_paradox_per_attack.json
  - <run>/fig11_road_paradox_per_attack.{png,pdf}
The archived step3_v4 grids are read only; outputs/paper_figures* are frozen.

Usage:
    python src/step3/analyze_road_paradox.py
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
    BASELINE_NAMES_V4, BASELINE_DISPLAY,
    DATASET_NAMES, DEFAULT_LEVELS,
    CATEGORY_COLORS,
)
from step3.data_utils import load_all_results, extract_per_attack_curves
from step3.plot_utils import setup_degradation_ax, save_figure
from step3.utils import ATTACK_CATEGORIES
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PARADOX_CELLS = [
    ("1", "hybrid",        "K1 x HybridIDS"),
    ("1", "hybrid_timing", "K1 x HybridTimingIDS"),
    ("3", "hybrid",        "K3 x HybridIDS"),
    ("3", "hybrid_timing", "K3 x HybridTimingIDS"),
]

# 5-colour palette for ROAD attacks (distinct from baseline palette)
ROAD_ATTACK_COLORS = {
    "fuzzing_attack_1":              "#e41a1c",   # red
    "reverse_light_off_attack_1":    "#377eb8",   # blue
    "max_speedometer_attack_1":      "#4daf4a",   # green
    "correlated_signal_attack_1":    "#ff7f00",   # orange
    "reverse_light_on_attack_1":     "#984ea3",   # purple
}

ROAD_ATTACK_SHORT = {
    "fuzzing_attack_1":              "Fuzzing",
    "reverse_light_off_attack_1":    "RevLight OFF",
    "max_speedometer_attack_1":      "MaxSpeedometer",
    "correlated_signal_attack_1":    "CorrSignal",
    "reverse_light_on_attack_1":     "RevLight ON",
}

ROAD_ATTACK_MARKERS = {
    "fuzzing_attack_1":              "o",
    "reverse_light_off_attack_1":    "s",
    "max_speedometer_attack_1":      "^",
    "correlated_signal_attack_1":    "D",
    "reverse_light_on_attack_1":     "v",
}


def main(out_dir=None):
    out_dir = default_out_dir("analyze_road_paradox", out_dir)
    print("=" * 72)
    print("ROAD PARADOX -- PER-ATTACK ANALYSIS")
    print("=" * 72)

    # Load ROAD-only data
    all_data = load_all_results(v4=True)
    if "road" not in all_data:
        print("ERROR: ROAD results not found")
        return

    road_only = {"road": all_data["road"]}
    per_atk = extract_per_attack_curves(
        road_only, baselines=BASELINE_NAMES_V4, levels=DEFAULT_LEVELS
    )

    # -----------------------------------------------------------------------
    # Extract per-attack dAUC for each paradox cell
    # -----------------------------------------------------------------------
    results = {}
    print("\n  Per-attack dAUC (level 0 -> 1):")
    print(f"  {'Cell':<25} {'Attack':<28} {'AUC0':>7} {'AUC1':>7} {'dAUC':>8} {'Category':<22}")
    print("  " + "-" * 100)

    for knob_id, bl, label in PARADOX_CELLS:
        cell_results = {}
        atk_curves = per_atk.get("road", {}).get(knob_id, {}).get(bl, {})

        for atk_name in sorted(atk_curves.keys()):
            curve = atk_curves[atk_name]
            levels = curve["levels"]
            aucs = curve["mean_auc"]
            auc0 = aucs[0] if len(aucs) > 0 else float("nan")
            auc1 = aucs[-1] if len(aucs) > 0 else float("nan")
            dauc = auc1 - auc0
            cat = ATTACK_CATEGORIES.get(atk_name, "uncategorized")

            cell_results[atk_name] = {
                "auc0": round(auc0, 4),
                "auc1": round(auc1, 4),
                "dauc": round(dauc, 4),
                "category": cat,
                "curve_levels": levels,
                "curve_aucs": [round(a, 4) for a in aucs],
            }

            sign = "+" if dauc >= 0 else ""
            print(f"  {label:<25} {ROAD_ATTACK_SHORT.get(atk_name, atk_name):<28} "
                  f"{auc0:>7.4f} {auc1:>7.4f} {sign}{dauc:>7.4f} {cat:<22}")

        results[label] = cell_results

    # -----------------------------------------------------------------------
    # Consistency analysis
    # -----------------------------------------------------------------------
    print("\n  Consistency analysis:")
    consistency = {}
    for label in [c[2] for c in PARADOX_CELLS]:
        cell = results[label]
        daucs = [v["dauc"] for v in cell.values()]
        n_positive = sum(1 for d in daucs if d > 0)
        n_negative = sum(1 for d in daucs if d < 0)
        n_near_zero = sum(1 for d in daucs if abs(d) < 0.01)

        if n_positive >= 4:
            verdict = "CONSISTENT_PARADOX"
        elif n_positive >= 3:
            verdict = "MOSTLY_CONSISTENT"
        elif n_positive >= 1 and n_negative >= 1:
            verdict = "MIXED"
        else:
            verdict = "NO_PARADOX"

        consistency[label] = {
            "n_positive": n_positive,
            "n_negative": n_negative,
            "n_near_zero": n_near_zero,
            "verdict": verdict,
            "mean_dauc": round(float(np.mean(daucs)), 4),
            "std_dauc": round(float(np.std(daucs)), 4),
        }
        print(f"    {label:<25} {verdict:<22} "
              f"({n_positive}+/{n_negative}-/{n_near_zero}~0)  "
              f"mean={np.mean(daucs):+.4f}")

    # Determine overall framing
    all_verdicts = [v["verdict"] for v in consistency.values()]
    n_consistent = sum(1 for v in all_verdicts if "CONSISTENT" in v)
    if n_consistent >= 3:
        framing = "genuine_methodological"
        framing_text = (
            "The ROAD paradox is consistent across attack types, suggesting "
            "timing degradation acts as a training-time regulariser for "
            "IsolationForest, improving generalisation on ROAD's heterogeneous "
            "attack distribution."
        )
    else:
        framing = "dataset_artifact"
        framing_text = (
            "The ROAD paradox is driven by specific attack types, suggesting "
            "it reflects attack-category-specific IsolationForest instability "
            "rather than a general methodological phenomenon."
        )

    print(f"\n  Overall framing: {framing}")
    print(f"  {framing_text}")

    # -----------------------------------------------------------------------
    # Save JSON
    # -----------------------------------------------------------------------
    json_out = {
        "description": "ROAD paradox per-attack analysis",
        "paradox_cells": {label: results[label] for label in results},
        "consistency": consistency,
        "framing": framing,
        "framing_text": framing_text,
    }

    json_path = out_path(out_dir, "road_paradox_per_attack.json")
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"\n  Saved JSON: {json_path}")

    # -----------------------------------------------------------------------
    # Generate figure: 2x2 panel
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("ROAD Paradox: Per-Attack Dose-Response", fontsize=14, fontweight="bold")

    for idx, (knob_id, bl, label) in enumerate(PARADOX_CELLS):
        ax = axes[idx // 2, idx % 2]
        atk_curves = per_atk["road"][knob_id][bl]

        for atk_name in sorted(atk_curves.keys()):
            curve = atk_curves[atk_name]
            levels = curve["levels"]
            aucs = curve["mean_auc"]
            dauc = aucs[-1] - aucs[0] if len(aucs) >= 2 else 0
            short = ROAD_ATTACK_SHORT.get(atk_name, atk_name)
            color = ROAD_ATTACK_COLORS.get(atk_name, "#999999")
            marker = ROAD_ATTACK_MARKERS.get(atk_name, "o")

            ax.plot(levels, aucs, color=color, marker=marker, markersize=5,
                    linewidth=1.5, label=f"{short} ({dauc:+.3f})")

        setup_degradation_ax(ax, title=label, ylim=(0.3, 1.0))
        ax.legend(fontsize=7, loc="best", framealpha=0.8)

    save_figure(fig, out_path(out_dir, "fig11_road_paradox_per_attack.png"), dpi=300)

    # PDF version
    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 9))
    fig2.suptitle("ROAD Paradox: Per-Attack Dose-Response", fontsize=14, fontweight="bold")
    for idx, (knob_id, bl, label) in enumerate(PARADOX_CELLS):
        ax = axes2[idx // 2, idx % 2]
        atk_curves = per_atk["road"][knob_id][bl]
        for atk_name in sorted(atk_curves.keys()):
            curve = atk_curves[atk_name]
            levels = curve["levels"]
            aucs = curve["mean_auc"]
            dauc = aucs[-1] - aucs[0] if len(aucs) >= 2 else 0
            short = ROAD_ATTACK_SHORT.get(atk_name, atk_name)
            color = ROAD_ATTACK_COLORS.get(atk_name, "#999999")
            marker = ROAD_ATTACK_MARKERS.get(atk_name, "o")
            ax.plot(levels, aucs, color=color, marker=marker, markersize=5,
                    linewidth=1.5, label=f"{short} ({dauc:+.3f})")
        setup_degradation_ax(ax, title=label, ylim=(0.3, 1.0))
        ax.legend(fontsize=7, loc="best", framealpha=0.8)
    save_figure(fig2, out_path(out_dir, "fig11_road_paradox_per_attack.pdf"), dpi=300)

    print(f"\n{'=' * 72}")
    print("DONE -- ROAD paradox per-attack analysis complete")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="ROAD paradox per-attack analysis (HP2)")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/analyze_road_paradox_<ts>/)")
    a = ap.parse_args()
    main(out_dir=a.out_dir)
