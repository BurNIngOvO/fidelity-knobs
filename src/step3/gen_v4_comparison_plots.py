"""
Generate v4 vs v3 comparison plots for any dataset.

Reads the archived outputs/<ds>/step3/ and step3_v4/ results (read-only reference
inputs) and writes the six PNGs to the run folder ``<out-dir>/<ds>/`` (``--out-dir``,
default: a new outputs/runs/gen_v4_comparison_plots_<timestamp>/). The archived
copies under outputs/<ds>/step3_v4/ are frozen (audit 2026-09-24, Phase 1.3).

Usage:
    python src/step3/gen_v4_comparison_plots.py --dataset car_hacking
    python src/step3/gen_v4_comparison_plots.py --dataset mirgu
    python src/step3/gen_v4_comparison_plots.py --dataset road
    python src/step3/gen_v4_comparison_plots.py --all [--out-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from step3.constants import (
    OUTPUTS_ROOT as BASE,
    DATASET_NAMES,
    BASELINE_NAMES_V3 as V3_BASELINES,
    BASELINE_NAMES_V4_ONLY as V4_ONLY_BASELINES,
    BASELINE_NAMES_V4 as V4_ALL_BASELINES,
    BASELINE_SHORT_V4 as V4_SHORT,
    KNOB_SHORT,
    BASELINE_COLORS as COLORS_8,
    CATEGORY_COLORS,
)
from step3.plot_utils import annotate_heatmap, save_figure
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

BAND_LABEL = "±1 SD across seeds"


def sd_band(curve):
    """(lower, upper) = mean ∓ std of a degradation-curve list of {level, mean, std} points.

    step3_results.json stores ``mean`` and ``std`` (population SD across seeds); the earlier
    code read ``ci_lower``/``ci_upper``, which no result file contains, so every band collapsed
    onto the mean (audit 2026-09-24, D-03). Returns (None, None) when no point carries ``std``.
    """
    if not curve or not any("std" in p for p in curve):
        return None, None
    lo = [p["mean"] - p.get("std", 0.0) for p in curve]
    hi = [p["mean"] + p.get("std", 0.0) for p in curve]
    return lo, hi


def load_results(ds_key):
    v3_path = BASE / ds_key / "step3" / "step3_results.json"
    v4_path = BASE / ds_key / "step3_v4" / "step3_results.json"
    with open(v3_path) as f:
        v3 = json.load(f)
    with open(v4_path) as f:
        v4 = json.load(f)
    return v3, v4


# ============================================================================
# Plot 1: v3 vs v4 overlay curves (shared baselines)
# ============================================================================
def plot_v3_vs_v4_overlay(v3, v4, ds_key, out_dir):
    """Overlay v3 (dashed) and v4 (solid) degradation curves for shared baselines."""
    dc_v3 = v3["degradation_curves"]
    dc_v4 = v4["degradation_curves"]
    knobs = list(dc_v4.keys())
    n_knobs = len(knobs)

    fig, axes = plt.subplots(1, n_knobs, figsize=(6 * n_knobs, 5), squeeze=False)
    fig.suptitle(f"{DATASET_NAMES[ds_key]}: v3 vs v4 Degradation Curves (shared baselines)",
                 fontsize=14, fontweight="bold", y=1.02)

    for ki, knob_key in enumerate(knobs):
        ax = axes[0, ki]
        for bl in V3_BASELINES:
            color = COLORS_8[bl]
            # v3
            if knob_key in dc_v3 and bl in dc_v3[knob_key]:
                curve = dc_v3[knob_key][bl]
                levels = [p["level"] for p in curve]
                means = [p["mean"] for p in curve]
                ax.plot(levels, means, color=color, linestyle="--", linewidth=1.5,
                        alpha=0.6, marker="s", markersize=4)
            # v4
            if bl in dc_v4[knob_key]:
                curve = dc_v4[knob_key][bl]
                levels = [p["level"] for p in curve]
                means = [p["mean"] for p in curve]
                ax.plot(levels, means, color=color, linestyle="-", linewidth=2,
                        marker="o", markersize=5, label=bl)

        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(KNOB_SHORT.get(knob_key, knob_key), fontsize=11, fontweight="bold")
        ax.set_xlabel("Degradation Level")
        if ki == 0:
            ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0.3, 1.05)
        ax.grid(True, alpha=0.3)
        if ki == 0:
            ax.legend(fontsize=8, title="solid=v4, dashed=v3", title_fontsize=7)

    save_figure(fig, out_path(out_dir, "curves_v3_vs_v4_overlay.png"))


# ============================================================================
# Plot 2: v3 vs v4 heatmap side-by-side
# ============================================================================
def plot_heatmap_v3_vs_v4(v3, v4, ds_key, out_dir):
    """Side-by-side heatmaps: v3 (4 baselines) and v4 (8 baselines)."""
    hm_v3 = v3["summary_heatmap"]
    hm_v4 = v4["summary_heatmap"]
    knobs_v4 = list(hm_v4.keys())
    knobs_v3 = [k for k in knobs_v4 if k in hm_v3]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, max(4, len(knobs_v4) * 0.9 + 1)))
    fig.suptitle(f"{DATASET_NAMES[ds_key]}: Summary Heatmap — v3 vs v4",
                 fontsize=14, fontweight="bold")

    # v3
    mat_v3 = np.zeros((len(knobs_v3), len(V3_BASELINES)))
    for ki, kk in enumerate(knobs_v3):
        for bi, bl in enumerate(V3_BASELINES):
            mat_v3[ki, bi] = hm_v3[kk].get(bl, 0)
    im1 = ax1.imshow(mat_v3, cmap="RdYlGn", vmin=-0.5, vmax=0.5, aspect="auto")
    ax1.set_xticks(range(len(V3_BASELINES)))
    ax1.set_xticklabels(V3_BASELINES, rotation=45, ha="right", fontsize=9)
    ax1.set_yticks(range(len(knobs_v3)))
    ax1.set_yticklabels([KNOB_SHORT.get(k, k) for k in knobs_v3], fontsize=10)
    ax1.set_title("v3 (4 baselines, 3 seeds)", fontsize=11)
    annotate_heatmap(ax1, mat_v3)

    # v4
    mat_v4 = np.zeros((len(knobs_v4), len(V4_ALL_BASELINES)))
    for ki, kk in enumerate(knobs_v4):
        for bi, bl in enumerate(V4_ALL_BASELINES):
            mat_v4[ki, bi] = hm_v4[kk].get(bl, 0)
    im2 = ax2.imshow(mat_v4, cmap="RdYlGn", vmin=-0.5, vmax=0.5, aspect="auto")
    ax2.set_xticks(range(len(V4_ALL_BASELINES)))
    ax2.set_xticklabels(V4_SHORT, rotation=45, ha="right", fontsize=9)
    ax2.set_yticks(range(len(knobs_v4)))
    ax2.set_yticklabels([KNOB_SHORT.get(k, k) for k in knobs_v4], fontsize=10)
    ax2.set_title("v4 (8 baselines, 5 seeds)", fontsize=11)
    annotate_heatmap(ax2, mat_v4, fontsize=8)

    plt.colorbar(im2, ax=ax2, label="delta-AUC", shrink=0.8)
    save_figure(fig, out_path(out_dir, "heatmap_v3_vs_v4.png"))


# ============================================================================
# Plot 3: v4 new baselines comparison (hybrid ablation variants)
# ============================================================================
def plot_new_baselines_comparison(v4, ds_key, out_dir):
    """Degradation curves for the 4 new baselines + hybrid, per knob."""
    dc = v4["degradation_curves"]
    knobs = list(dc.keys())
    new_bls = ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload", "payload_pct"]
    new_labels = ["hybrid (all)", "hybrid_timing", "hybrid_freq", "hybrid_payload", "payload_pct"]
    n_knobs = len(knobs)

    fig, axes = plt.subplots(1, n_knobs, figsize=(6 * n_knobs, 5), squeeze=False)
    fig.suptitle(f"{DATASET_NAMES[ds_key]}: v4 New Baselines — Hybrid Ablation Variants"
                 f"\n({BAND_LABEL})",
                 fontsize=14, fontweight="bold", y=1.02)

    for ki, knob_key in enumerate(knobs):
        ax = axes[0, ki]
        for bl, label in zip(new_bls, new_labels):
            if bl not in dc[knob_key]:
                continue
            curve = dc[knob_key][bl]
            levels = [p["level"] for p in curve]
            means = [p["mean"] for p in curve]
            lw = 3 if bl == "hybrid" else 2
            ls = "--" if bl == "hybrid" else "-"
            ax.plot(levels, means, color=COLORS_8[bl], linestyle=ls,
                    linewidth=lw, marker="o", markersize=5, label=label)
            lo, hi = sd_band(curve)          # ±1 SD across seeds (D-03)
            if lo is not None:
                ax.fill_between(levels, lo, hi, alpha=0.1, color=COLORS_8[bl])

        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(KNOB_SHORT.get(knob_key, knob_key), fontsize=11, fontweight="bold")
        ax.set_xlabel("Degradation Level")
        if ki == 0:
            ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0.3, 1.05)
        ax.grid(True, alpha=0.3)
        if ki == 0:
            ax.legend(fontsize=8)

    save_figure(fig, out_path(out_dir, "v4_new_baselines_comparison.png"))


# ============================================================================
# Plot 4: v4 category heatmap
# ============================================================================
def plot_category_heatmap(v4, ds_key, out_dir):
    """Heatmap of delta-AUC per (knob × baseline × attack category)."""
    v4a = v4.get("v4_aggregates", {})
    cat_hm = v4a.get("category_heatmap", {})
    if not cat_hm:
        print("  No v4_aggregates/category_heatmap — skipping category heatmap")
        return

    knobs = list(cat_hm.keys())
    # Collect all categories
    all_cats = set()
    for kk in knobs:
        for bname in cat_hm[kk]:
            all_cats.update(cat_hm[kk][bname].keys())
    cats = sorted(all_cats)
    n_cats = len(cats)

    fig, axes = plt.subplots(1, n_cats, figsize=(max(8, 4 * n_cats), max(4, len(knobs) * 1.2 + 1)),
                             squeeze=False)
    fig.suptitle(f"{DATASET_NAMES[ds_key]}: Delta-AUC by Attack Category (v4)",
                 fontsize=14, fontweight="bold")

    for ci, cat in enumerate(cats):
        ax = axes[0, ci]
        mat = np.zeros((len(knobs), len(V4_ALL_BASELINES)))
        for ki, kk in enumerate(knobs):
            for bi, bl in enumerate(V4_ALL_BASELINES):
                val = cat_hm[kk].get(bl, {}).get(cat, None)
                mat[ki, bi] = val if val is not None else 0.0

        im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.5, vmax=0.5, aspect="auto")
        ax.set_xticks(range(len(V4_ALL_BASELINES)))
        ax.set_xticklabels(V4_SHORT, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(knobs)))
        ax.set_yticklabels([KNOB_SHORT.get(k, k) for k in knobs], fontsize=9)
        ax.set_title(f"{cat}", fontsize=11, fontweight="bold",
                     color=CATEGORY_COLORS.get(cat, "black"))
        annotate_heatmap(ax, mat, fontsize=7)

    plt.colorbar(im, ax=axes[0, -1], label="delta-AUC", shrink=0.8)
    save_figure(fig, out_path(out_dir, "v4_category_heatmap.png"))


# ============================================================================
# Plot 5: v3 vs v4 delta comparison bar chart
# ============================================================================
def plot_v3_vs_v4_comparison(v3, v4, ds_key, out_dir):
    """Bar chart comparing v3 and v4 delta-AUC for shared baselines per knob."""
    hm_v3 = v3["summary_heatmap"]
    hm_v4 = v4["summary_heatmap"]
    knobs = list(hm_v4.keys())

    fig, axes = plt.subplots(1, len(knobs), figsize=(5 * len(knobs), 5), squeeze=False)
    fig.suptitle(f"{DATASET_NAMES[ds_key]}: v3 vs v4 Delta-AUC (shared baselines)",
                 fontsize=14, fontweight="bold", y=1.02)

    for ki, kk in enumerate(knobs):
        ax = axes[0, ki]
        x = np.arange(len(V3_BASELINES))
        w = 0.35
        v3_vals = [hm_v3.get(kk, {}).get(bl, 0) for bl in V3_BASELINES]
        v4_vals = [hm_v4[kk].get(bl, 0) for bl in V3_BASELINES]

        bars1 = ax.bar(x - w / 2, v3_vals, w, label="v3 (3 seeds)", color="#4a90d9",
                        edgecolor="black", alpha=0.8)
        bars2 = ax.bar(x + w / 2, v4_vals, w, label="v4 (5 seeds)", color="#e74c3c",
                        edgecolor="black", alpha=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels(V3_BASELINES, rotation=30, ha="right", fontsize=9)
        ax.set_title(KNOB_SHORT.get(kk, kk), fontsize=11, fontweight="bold")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.set_ylabel("delta-AUC" if ki == 0 else "")
        ax.grid(True, alpha=0.3, axis="y")
        if ki == 0:
            ax.legend(fontsize=8)

        # Value labels
        for bar, val in zip(bars1, v3_vals):
            if abs(val) > 0.005:
                ax.text(bar.get_x() + bar.get_width() / 2, val,
                        f"{val:.3f}", ha="center",
                        va="bottom" if val >= 0 else "top",
                        fontsize=7, color="#2c5f8a")
        for bar, val in zip(bars2, v4_vals):
            if abs(val) > 0.005:
                ax.text(bar.get_x() + bar.get_width() / 2, val,
                        f"{val:.3f}", ha="center",
                        va="bottom" if val >= 0 else "top",
                        fontsize=7, color="#b03020")

    save_figure(fig, out_path(out_dir, "v3_vs_v4_comparison.png"))


# ============================================================================
# Plot 6: Comprehensive analysis report (6-panel)
# ============================================================================
def plot_analysis_report(v3, v4, ds_key, out_dir):
    """6-panel comprehensive v4 analysis report."""
    dc = v4["degradation_curves"]
    hm_v4 = v4["summary_heatmap"]
    v4a = v4.get("v4_aggregates", {})
    cat_hm = v4a.get("category_heatmap", {})
    pcc = v4a.get("per_category_curves", {})
    knobs = list(dc.keys())
    display_name = DATASET_NAMES[ds_key]

    fig = plt.figure(figsize=(22, 20))
    fig.suptitle(f"{display_name}: v4 Comprehensive Analysis Report",
                 fontsize=18, fontweight="bold", y=0.98)

    # ---- Panel 1: K1 masking effect (hybrid vs hybrid_timing) ----
    ax1 = fig.add_subplot(3, 2, 1)
    k1_key = "knob_1_timing_jitter"
    if k1_key in dc:
        for bl, color, ls, lw, label in [
            ("hybrid",           "#d62728", "-",  2,   "hybrid (all features)"),
            ("hybrid_timing",    "#9467bd", "-",  3,   "hybrid_timing (timing only)"),
            ("hybrid_frequency", "#8c564b", "--", 1.5, "hybrid_frequency"),
            ("hybrid_payload",   "#e377c2", "--", 1.5, "hybrid_payload"),
        ]:
            if bl not in dc[k1_key]:
                continue
            curve = dc[k1_key][bl]
            levels = [p["level"] for p in curve]
            means = [p["mean"] for p in curve]
            ax1.plot(levels, means, color=color, linestyle=ls, linewidth=lw,
                     marker="o", markersize=5, label=label)
            if bl == "hybrid_timing":
                lo, hi = sd_band(curve)      # ±1 SD across seeds (D-03)
                if lo is not None:
                    ax1.fill_between(levels, lo, hi, alpha=0.2, color=color)
    ax1.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="random chance")
    ax1.set_title("Finding 1: Feature Masking Effect\nK1 (timing jitter) × Hybrid variants"
                  f" (band: {BAND_LABEL})",
                  fontsize=11, fontweight="bold")
    ax1.set_xlabel("Degradation Level"); ax1.set_ylabel("ROC-AUC")
    ax1.set_ylim(0.2, 1.0); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

    # ---- Panel 2: K4 payload sensitivity spectrum ----
    ax2 = fig.add_subplot(3, 2, 2)
    k4_key = "knob_4_payload_degradation"
    if k4_key in dc:
        for bl, color, ls, lw, label in [
            ("payload",        "#2ca02c", "-",  2,   "payload (min/max)"),
            ("payload_pct",    "#7f7f7f", "-",  2,   "payload_pct (p2/p98) NEW"),
            ("hybrid_payload", "#e377c2", "-",  3,   "hybrid_payload (IF) NEW"),
            ("hybrid",         "#d62728", "--", 1.5, "hybrid (all features)"),
        ]:
            if bl not in dc[k4_key]:
                continue
            curve = dc[k4_key][bl]
            levels = [p["level"] for p in curve]
            means = [p["mean"] for p in curve]
            ax2.plot(levels, means, color=color, linestyle=ls, linewidth=lw,
                     marker="o", markersize=5, label=label)
            lo, hi = sd_band(curve)          # ±1 SD across seeds (D-03)
            if lo is not None:
                ax2.fill_between(levels, lo, hi, alpha=0.12, color=color)
    ax2.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax2.set_title("Finding 2: Payload Sensitivity Spectrum\nK4 × Payload-related baselines"
                  f" (bands: {BAND_LABEL})",
                  fontsize=11, fontweight="bold")
    ax2.set_xlabel("Degradation Level"); ax2.set_ylabel("ROC-AUC")
    ax2.set_ylim(0.2, 1.0); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    # ---- Panel 3: Category confound bar chart ----
    ax3 = fig.add_subplot(3, 2, 3)
    if k4_key in cat_hm:
        bls_to_show = [bl for bl in ["payload", "payload_pct", "hybrid_payload", "hybrid"]
                       if bl in cat_hm[k4_key]]
        cats_in_data = sorted(set(c for b in bls_to_show for c in cat_hm[k4_key].get(b, {})))
        x = np.arange(len(bls_to_show))
        n_cats = len(cats_in_data)
        w = 0.8 / max(n_cats, 1)
        for ci_idx, cat in enumerate(cats_in_data):
            vals = [cat_hm[k4_key].get(bl, {}).get(cat, 0) or 0 for bl in bls_to_show]
            offset = (ci_idx - (n_cats - 1) / 2) * w
            bars = ax3.bar(x + offset, vals, w,
                           label=cat, color=CATEGORY_COLORS.get(cat, "#999"),
                           edgecolor="black", alpha=0.85)
            for bar, val in zip(bars, vals):
                if abs(val) > 0.01:
                    ax3.text(bar.get_x() + bar.get_width() / 2, val,
                             f"{val:.3f}", ha="center",
                             va="bottom" if val >= 0 else "top", fontsize=7)
        ax3.set_xticks(x)
        bl_labels = [bl.replace("_", "\n") for bl in bls_to_show]
        ax3.set_xticklabels(bl_labels, fontsize=9)
    ax3.set_ylabel("delta-AUC (level=0 → max)")
    ax3.set_title("Finding 3: Attack Category Confound\nK4 impact by attack mechanism",
                  fontsize=11, fontweight="bold")
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3, axis="y")
    ax3.axhline(y=0, color="black", linewidth=0.5)

    # ---- Panel 4: Per-category K4 payload curves ----
    ax4 = fig.add_subplot(3, 2, 4)
    if k4_key in pcc and "payload" in pcc[k4_key]:
        for cat in sorted(pcc[k4_key]["payload"].keys()):
            curve = pcc[k4_key]["payload"][cat]
            levels = [p["level"] for p in curve]
            means = [p["mean"] for p in curve]
            ax4.plot(levels, means, color=CATEGORY_COLORS.get(cat, "#999"),
                     linewidth=2.5, marker="o", markersize=6, label=cat)
    ax4.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="random chance")
    ax4.set_title("Finding 3 (detail): K4 × payload per category",
                  fontsize=11, fontweight="bold")
    ax4.set_xlabel("Degradation Level"); ax4.set_ylabel("ROC-AUC")
    ax4.set_ylim(0.3, 1.05); ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3)

    # ---- Panel 5: Full 8-baseline heatmap ----
    ax5 = fig.add_subplot(3, 2, 5)
    mat = np.zeros((len(knobs), len(V4_ALL_BASELINES)))
    for ki, kk in enumerate(knobs):
        for bi, bl in enumerate(V4_ALL_BASELINES):
            mat[ki, bi] = hm_v4[kk].get(bl, 0)
    im = ax5.imshow(mat, cmap="RdYlGn", vmin=-0.5, vmax=0.5, aspect="auto")
    ax5.set_xticks(range(len(V4_ALL_BASELINES)))
    ax5.set_xticklabels(V4_SHORT, rotation=45, ha="right", fontsize=9)
    ax5.set_yticks(range(len(knobs)))
    ax5.set_yticklabels([KNOB_SHORT.get(k, k) for k in knobs], fontsize=10)
    ax5.set_title("v4 Full 8-Baseline Heatmap", fontsize=11, fontweight="bold")
    annotate_heatmap(ax5, mat, fontsize=8)
    plt.colorbar(im, ax=ax5, label="delta-AUC", shrink=0.8)

    # ---- Panel 6: Key findings summary text ----
    ax6 = fig.add_subplot(3, 2, 6)
    ax6.axis("off")

    # Compute key stats
    k1_hybrid = hm_v4.get(k1_key, {}).get("hybrid", 0)
    k1_htiming = hm_v4.get(k1_key, {}).get("hybrid_timing", 0)
    k4_payload = hm_v4.get(k4_key, {}).get("payload", 0)
    k4_ppct = hm_v4.get(k4_key, {}).get("payload_pct", 0)
    k4_hpayl = hm_v4.get(k4_key, {}).get("hybrid_payload", 0)
    k4_hybrid = hm_v4.get(k4_key, {}).get("hybrid", 0)
    k5_key = "knob_5_cross_signal_decorrelation"
    k5_max = max(abs(hm_v4.get(k5_key, {}).get(bl, 0)) for bl in V4_ALL_BASELINES) if k5_key in hm_v4 else 0

    # v3 backward compatibility
    hm_v3 = v3["summary_heatmap"]
    shared_knobs = [k for k in knobs if k in hm_v3]
    n_match = 0
    n_total = 0
    for kk in shared_knobs:
        for bl in V3_BASELINES:
            v3_val = hm_v3.get(kk, {}).get(bl, 0)
            v4_val = hm_v4.get(kk, {}).get(bl, 0)
            n_total += 1
            if abs(v3_val - v4_val) < 0.05:
                n_match += 1
    compat_pct = (n_match / n_total * 100) if n_total > 0 else 0

    summary = (
        f"KEY FINDINGS SUMMARY — {display_name}\n"
        f"\n"
        f"Finding 1: Feature Masking (K1)\n"
        f"  hybrid:        dAUC = {k1_hybrid:+.3f}\n"
        f"  hybrid_timing: dAUC = {k1_htiming:+.3f}\n"
        f"  => {'Masking confirmed' if abs(k1_htiming) > abs(k1_hybrid) + 0.05 else 'Minimal masking'}\n"
        f"\n"
        f"Finding 2: Payload Sensitivity (K4)\n"
        f"  hybrid_payload: {k4_hpayl:+.3f}\n"
        f"  payload_pct:    {k4_ppct:+.3f}\n"
        f"  payload:        {k4_payload:+.3f}\n"
        f"  hybrid:         {k4_hybrid:+.3f}\n"
        f"\n"
        f"Finding 3: Category Confound (K4)\n"
    )
    if k4_key in cat_hm and "payload" in cat_hm[k4_key]:
        for cat, val in sorted(cat_hm[k4_key]["payload"].items()):
            if val is not None:
                summary += f"  {cat:30s}: {val:+.3f}\n"
    summary += (
        f"\n"
        f"Finding 4: K5 Null Result\n"
        f"  Max |dAUC| across 8 baselines: {k5_max:.4f}\n"
        f"  => {'Confirmed null' if k5_max < 0.01 else 'Near-null'}\n"
        f"\n"
        f"Finding 5: v3 Backward Compatibility\n"
        f"  {n_match}/{n_total} cells within 0.05 ({compat_pct:.1f}%)\n"
    )

    ax6.text(0.02, 0.98, summary, transform=ax6.transAxes, fontsize=10,
             verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    save_figure(fig, out_path(out_dir, "v4_analysis_report.png"), tight_rect=[0, 0, 1, 0.96])


# ============================================================================
# Main
# ============================================================================
def generate_all(ds_key, out_dir=None):
    """Generate the six plots for *ds_key* into *out_dir* (default: a new outputs/runs/.../<ds_key>/ folder)."""
    display_name = DATASET_NAMES[ds_key]
    out_dir = default_out_dir("gen_v4_comparison_plots", out_dir, dataset=ds_key)
    print(f"\n{'='*60}")
    print(f"Generating v4 comparison plots for {display_name}")
    print(f"{'='*60}")

    v3, v4 = load_results(ds_key)

    plot_v3_vs_v4_overlay(v3, v4, ds_key, out_dir)
    plot_heatmap_v3_vs_v4(v3, v4, ds_key, out_dir)
    plot_new_baselines_comparison(v4, ds_key, out_dir)
    plot_v3_vs_v4_comparison(v3, v4, ds_key, out_dir)
    plot_category_heatmap(v4, ds_key, out_dir)
    plot_analysis_report(v3, v4, ds_key, out_dir)

    print(f"\nDone — all plots saved to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="v3 vs v4 comparison plots (reads the archived results, writes to a run folder)")
    parser.add_argument("--dataset", choices=["car_hacking", "mirgu", "road"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out-dir", default=None,
                        help="run folder; plots go to <out-dir>/<dataset>/ (default: new outputs/runs/gen_v4_comparison_plots_<ts>/)")
    args = parser.parse_args()

    if args.all or args.dataset:
        run_root = default_out_dir("gen_v4_comparison_plots", args.out_dir)
        for ds in (["car_hacking", "mirgu", "road"] if args.all else [args.dataset]):
            generate_all(ds, out_dir=run_root / ds)
    else:
        parser.print_help()
