"""
Step 3 — Degradation curve plots and summary heatmap.

Generates:
  - One figure per knob:  AUC vs degradation level, one line per baseline
  - Summary heatmap:      knobs x baselines, cell = AUC drop (level=0 -> level=max)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import Patch

from step3.constants import (
    KNOB_NAMES, BASELINE_COLORS_V3 as BASELINE_COLOURS,
    BASELINE_COLORS, BASELINE_MARKERS, BASELINE_NAMES_V4,
)
from step3.plot_utils import save_figure
from core.paths import out_path  # validated destinations (audit 2026-09-24, Phase 1.3)

BAND_LABEL = "±1 population SD across seeds"


def _present_baselines(names_present):
    """Probes to draw, in the canonical ten-probe order, restricted to those in the result
    (four for v3 runs, ten for v4 runs -- audit 2026-09-24, D-15: the plots drew only the
    four v3 probes of a ten-probe run)."""
    ordered = [b for b in BASELINE_NAMES_V4 if b in names_present]
    return ordered + sorted(b for b in names_present if b not in BASELINE_NAMES_V4)


def _colour(bname):
    return BASELINE_COLORS.get(bname) or BASELINE_COLOURS.get(bname, "#333333")


# ============================================================================
# Degradation curves  (one figure per knob)
# ============================================================================
def plot_degradation_curves(degradation_curves, out_dir, dataset_name,
                            multi_seed=False):
    """Generate degradation curve plots.

    Parameters
    ----------
    degradation_curves : dict
        From step3_results.json["degradation_curves"].
        Keys like "knob_1_timing_jitter", values have per-baseline lists
        with {level, mean, std}.
    out_dir : Path
    dataset_name : str
    multi_seed : bool
        If True, draw mean +/- std band; otherwise just lines.
    """
    for curve_key, baselines in degradation_curves.items():
        fig, ax = plt.subplots(figsize=(7, 4.5))
        band_drawn = False

        for bname in _present_baselines(list(baselines)):
            data_pts = baselines.get(bname, [])
            if not data_pts:
                continue
            levels = [p["level"] for p in data_pts]
            means = [p["mean"] for p in data_pts]
            stds = [p.get("std", 0.0) for p in data_pts]

            colour = _colour(bname)
            marker = BASELINE_MARKERS.get(bname, "o")

            ax.plot(levels, means, color=colour, marker=marker,
                    label=bname, linewidth=1.8, markersize=6)

            if multi_seed and any(s > 0 for s in stds):
                lo = [m - s for m, s in zip(means, stds)]
                hi = [m + s for m, s in zip(means, stds)]
                ax.fill_between(levels, lo, hi, color=colour, alpha=0.15)
                band_drawn = True

        # cosmetics
        parts = curve_key.split("_", 2)           # "knob", "1", "timing_jitter"
        knob_id = int(parts[1]) if len(parts) >= 2 else 0
        knob_label = KNOB_NAMES.get(knob_id, curve_key)

        ax.set_xlabel("Degradation Level", fontsize=11)
        ax.set_ylabel("ROC-AUC (mean across attacks)", fontsize=11)
        ax.set_title(f"{dataset_name} — Knob {knob_id}: {knob_label}",
                     fontsize=12)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        handles, labels = ax.get_legend_handles_labels()
        if band_drawn:      # name the band instead of leaving it unlabelled (D-15)
            handles.append(Patch(facecolor="gray", alpha=0.25, edgecolor="none"))
            labels.append(BAND_LABEL)
        ax.legend(handles, labels, loc="best", fontsize=8, ncol=2 if len(labels) > 6 else 1)
        ax.grid(True, alpha=0.3)

        fname = out_path(out_dir, f"degradation_curve_knob{knob_id}.png")
        save_figure(fig, fname)


# ============================================================================
# Summary heatmap  (knobs x baselines)
# ============================================================================
def plot_summary_heatmap(summary_heatmap, out_dir, dataset_name):
    """Generate a heatmap of AUC drops (level=0 -> level=max).

    Rows: knobs,  Columns: baselines.
    Negative values = AUC decreased (expected for targeted knob-baseline pairs).
    """
    knob_keys = sorted(summary_heatmap.keys())
    baselines = _present_baselines({b for k in knob_keys for b in summary_heatmap[k]})   # 4 (v3) or 10 (v4)

    # build matrix
    matrix = []
    row_labels = []
    for key in knob_keys:
        drops = summary_heatmap[key]
        row = []
        for bname in baselines:
            v = drops.get(bname)
            row.append(v if v is not None else 0.0)
        matrix.append(row)
        # short label
        parts = key.split("_", 2)
        kid = parts[1] if len(parts) >= 2 else "?"
        kname = "_".join(parts[2:]) if len(parts) >= 3 else key
        row_labels.append(f"K{kid}: {kname}")

    matrix = np.array(matrix)

    fig, ax = plt.subplots(figsize=(max(6, 1.0 * len(baselines) + 2), max(3, 0.8 * len(knob_keys) + 1)))
    vmax = max(abs(matrix.min()), abs(matrix.max()), 0.01)
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(baselines)))
    ax.set_xticklabels(baselines, fontsize=10 if len(baselines) <= 4 else 8,
                       rotation=0 if len(baselines) <= 4 else 30, ha="center" if len(baselines) <= 4 else "right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    # annotate cells
    for i in range(len(row_labels)):
        for j in range(len(baselines)):
            val = matrix[i, j]
            txt = f"{val:+.3f}" if val != 0 else "0"
            text_col = "white" if abs(val) > 0.6 * vmax else "black"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=9, color=text_col)

    ax.set_title(f"{dataset_name} — AUC Drop (level=0 → level=max)",
                 fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="ΔAUC")

    fname = out_path(out_dir, "summary_heatmap.png")
    save_figure(fig, fname)


# ============================================================================
# Convenience: generate all plots
# ============================================================================
def generate_all_plots(results_dict, out_dir, dataset_name):
    """Generate all Step 3 plots from a results dict (or loaded JSON)."""
    print(f"\n  Generating plots...")
    curves = results_dict.get("degradation_curves", {})
    heatmap = results_dict.get("summary_heatmap", {})
    seeds = results_dict.get("_metadata", {}).get("random_seeds", [42])
    multi_seed = len(seeds) > 1

    if curves:
        plot_degradation_curves(curves, out_dir, dataset_name,
                                multi_seed=multi_seed)
    if heatmap:
        plot_summary_heatmap(heatmap, out_dir, dataset_name)
