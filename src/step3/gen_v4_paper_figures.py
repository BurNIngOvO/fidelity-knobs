"""
Step 3 -- Publication-Quality v4 Paper Figures
==============================================

Generates 9 main + 3 supplementary figures at 300 DPI, dual output (PNG + PDF).

Main Figures:
  Fig 1: Cross-dataset 10-baseline delta-AUC heatmap (3 panels)
  Fig 2: Feature masking + timing model comparison (K1, Car-Hacking, 2-panel)
  Fig 3: Payload sensitivity spectrum (K4, all payload-related baselines)
  Fig 4: Attack category confound (K4, unknown-ID vs known-ID)
  Fig 5: K2 x HybridFrequencyIDS dose-response (3 datasets overlay)
  Fig 6: ROAD paradox (K1/K3 non-monotonic curves)
  Fig 7: DR summary with CI (visual table)
  Fig 8: Timing alternatives comparison (Step 2 AUC per attack)
  Fig 9: Key findings panel (2x2: K2/K4/K1-timing/K5-zero)

Supplementary:
  Fig S1: Full 10-baseline dose-response curves (Car-Hacking)
  Fig S2: Full 10-baseline dose-response curves (MIRGU)
  Fig S3: Full 10-baseline dose-response curves (ROAD)

All figures are written to the run folder (``--out-dir``, default: a new
outputs/runs/gen_v4_paper_figures_<timestamp>/). The archived copies under
outputs/paper_figures_v4/ are frozen (audit 2026-09-24, Phase 1.3); the archived
step3_v4 / result_v4 grids and outputs/paper_figures/diagonal_ratio_summary_v4.json
are read-only reference inputs.

Note (audit 2026-09-24, Phase 3.2): the five figures of the current manuscript (files
fig2_feature_masking_k1, fig5_k2_frequency_cross_dataset, fig3_payload_spectrum_k4,
fig4_category_confound_k4, fig6_road_paradox) are produced by ``paper_figures_2026_09.py``
(column-width redraw with provenance). The same-named figures here are the earlier v1
designs, kept for the historical outputs; their annotations are now printed from the data.

Usage:
    python src/step3/gen_v4_paper_figures.py [--out-dir DIR]
"""

import json
import sys
import io
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.constants import (
    PROJECT_ROOT, OUTPUTS_ROOT,
    BASELINE_DISPLAY, BASELINE_COLORS, BASELINE_MARKERS, BASELINE_LINESTYLES,
    KNOB_DISPLAY, KNOB_SHORT,
    DATASET_NAMES, NEAR_RANDOM_THRESHOLD,
    DEFAULT_LEVELS,
    DS_COLORS, DS_MARKERS,
    CATEGORY_COLORS,
)
from step3.data_utils import (load_all_results, extract_curves, extract_per_attack_curves,
                              near_random_map, build_rep_auc0_table)
from step3.plot_utils import annotate_heatmap
from core.paths import default_out_dir, out_path, sha256_file  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DPI = 300

DATASETS_ORDERED = ["car_hacking", "mirgu", "road"]
STEP3_BASELINES = [
    "timing", "sequence", "payload", "hybrid",
    "hybrid_timing", "hybrid_frequency", "hybrid_payload", "payload_pct",
    "timing_ks", "timing_gmm",
]
STEP3_BL_SHORT = ["Tim", "Seq", "Pay", "Hyb", "H-Tim", "H-Freq", "H-Pay", "Pay%",
                  "T-KS", "T-GMM"]

KNOB_IDS_ALL = ["1", "2", "3", "4", "5"]
KNOB_LABELS = [KNOB_DISPLAY.get(k, f"K{k}") for k in KNOB_IDS_ALL]
# Shorter for heatmap axes
KNOB_LABELS_SHORT = ["K1:timing", "K2:sched", "K3:burst", "K4:payload", "K5:cross"]

LEVELS = DEFAULT_LEVELS

# Matplotlib defaults for publication — minimum 9pt for any text element
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,  # TrueType fonts in PDF
    "ps.fonttype": 42,
})


def save_pub(fig, name, out_dir=None, tight_rect=None):
    """Save figure at 300 DPI in PNG + PDF under *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("gen_v4_paper_figures", out_dir)
    if tight_rect:
        fig.tight_layout(rect=tight_rect)
    else:
        fig.tight_layout()
    for ext in ["png", "pdf"]:
        path = out_path(out_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {name}.png + {name}.pdf")


# ---------------------------------------------------------------------------
# Fig 1: Cross-dataset delta-AUC heatmap
# ---------------------------------------------------------------------------
def fig1_cross_dataset_heatmap(curves, nr_map, out_dir=None):
    """3-panel heatmap: knobs x 10 baselines for each dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    for idx, ds in enumerate(DATASETS_ORDERED):
        ax = axes[idx]
        ds_name = DATASET_NAMES[ds]

        if ds not in curves:
            ax.set_title(f"{ds_name}\n(no data)")
            ax.axis("off")
            continue

        # Available knobs for this dataset
        knobs_avail = sorted(curves[ds].keys(), key=int)
        n_knobs = len(knobs_avail)
        n_bl = len(STEP3_BASELINES)

        matrix = np.zeros((n_knobs, n_bl))
        for i, kid in enumerate(knobs_avail):
            for j, bl in enumerate(STEP3_BASELINES):
                c = curves[ds][kid].get(bl, {})
                vals = c.get("mean_auc", [])
                if len(vals) >= 2:
                    matrix[i, j] = vals[-1] - vals[0]

        # Symmetric color scale
        vmax = max(0.1, np.max(np.abs(matrix)))
        im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

        # Annotate cells with luminance-based text colour for WCAG contrast
        for i in range(n_knobs):
            for j in range(n_bl):
                val = matrix[i, j]
                is_nr = nr_map.get((ds, STEP3_BASELINES[j]), False)
                # Use colormap to get cell background, then pick text colour
                norm_val = (val - (-vmax)) / (2 * vmax)  # normalise to [0,1]
                bg_rgb = plt.cm.RdBu_r(norm_val)[:3]
                luminance = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
                color = "gray" if is_nr else ("white" if luminance < 0.5 else "black")
                suffix = "†" if is_nr else ""
                ax.text(j, i, f"{val:.3f}{suffix}", ha="center", va="center",
                        fontsize=9, fontweight="bold", color=color)

        knob_labels = [KNOB_LABELS_SHORT[int(k) - 1] for k in knobs_avail]
        ax.set_xticks(range(n_bl))
        ax.set_xticklabels(STEP3_BL_SHORT, rotation=45, ha="right", fontsize=10)
        ax.set_yticks(range(n_knobs))
        ax.set_yticklabels(knob_labels, fontsize=10)
        ax.set_title(ds_name, fontsize=12, fontweight="bold")

        plt.colorbar(im, ax=ax, shrink=0.8, label="ΔAUC")

    fig.suptitle("Delta-AUC (Level 0->1): 10 Baselines x 5 Knobs x 3 Datasets",
                 fontsize=13, fontweight="bold", y=1.02)
    save_pub(fig, "fig1_cross_dataset_heatmap", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig 2: Feature masking (K1 × Hybrid variants)
# ---------------------------------------------------------------------------
def fig2_feature_masking(curves, out_dir=None):
    """K1 dose-response: hybrid variants + timing alternatives on Car-Hacking.

    Shows feature masking (hybrid hides timing damage) AND timing model
    comparison (TimingGMMIDS -0.464 vs TimingIDS near-random).
    """
    ds = "car_hacking"
    kid = "1"
    if ds not in curves or kid not in curves[ds]:
        print("  [SKIP] Fig 2 -- no Car-Hacking K1 data")
        return

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Left panel: Feature masking (hybrid variants) ---
    highlight_bls = ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"]
    for bl in highlight_bls:
        c = curves[ds][kid].get(bl, {})
        lvs = c.get("levels", [])
        vals = c.get("mean_auc", [])
        if not lvs:
            continue
        bl_disp = BASELINE_DISPLAY.get(bl, bl)
        color = BASELINE_COLORS.get(bl, "#333333")
        marker = BASELINE_MARKERS.get(bl, "o")
        lw = 2.5 if bl == "hybrid_timing" else 1.5
        ax_left.plot(lvs, vals, marker=marker, color=color, label=bl_disp,
                     linewidth=lw, markersize=6)

    ax_left.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Chance")
    # Near-random band
    ax_left.axhspan(0, NEAR_RANDOM_THRESHOLD, alpha=0.03, color="gray")
    ax_left.axhline(y=NEAR_RANDOM_THRESHOLD, color="red", linestyle="--",
                    alpha=0.3, linewidth=0.8)
    ax_left.set_xlabel("Degradation Level (K1: Timing Jitter)")
    ax_left.set_ylabel("ROC-AUC")
    ax_left.set_title("(a) Feature Masking: K1 x Hybrid Variants",
                      fontsize=11, fontweight="bold")
    ax_left.set_ylim(0.3, 1.05)
    ax_left.grid(True, alpha=0.3)
    ax_left.legend(loc="lower left", fontsize=8)

    # Annotate the masking effect
    ax_left.annotate("Timing damage hidden\nin HybridIDS (masking)",
                     xy=(1.0, 0.875), fontsize=8, color="red",
                     ha="center", va="bottom",
                     bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                               ec="orange", alpha=0.8))
    ax_left.annotate("Exposed in\nHybridTimingIDS",
                     xy=(1.0, 0.56), fontsize=8, color="darkred",
                     ha="center", va="top",
                     bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                               ec="red", alpha=0.8))

    # --- Right panel: Timing model comparison ---
    timing_bls = [
        ("timing", "TimingIDS (Gaussian)", "--"),
        ("timing_ks", "TimingKSIDS (KS-test)", "-."),
        ("timing_gmm", "TimingGMMIDS (GMM)", "-"),
    ]
    for bl, label, ls in timing_bls:
        c = curves[ds][kid].get(bl, {})
        lvs = c.get("levels", [])
        vals = c.get("mean_auc", [])
        if not lvs:
            continue
        color = BASELINE_COLORS.get(bl, "#333333")
        marker = BASELINE_MARKERS.get(bl, "o")
        delta = vals[-1] - vals[0] if len(vals) >= 2 else 0
        lw = 2.5 if bl == "timing_gmm" else 1.5
        ax_right.plot(lvs, vals, marker=marker, color=color,
                      label=f"{label} (d={delta:+.3f})",
                      linewidth=lw, linestyle=ls, markersize=6)

    # Also show hybrid_timing for reference
    c = curves[ds][kid].get("hybrid_timing", {})
    if c.get("levels"):
        delta = c["mean_auc"][-1] - c["mean_auc"][0] if len(c["mean_auc"]) >= 2 else 0
        ax_right.plot(c["levels"], c["mean_auc"], marker="v",
                      color=BASELINE_COLORS.get("hybrid_timing", "gray"),
                      label=f"HybridTimingIDS (d={delta:+.3f})",
                      linewidth=1.5, linestyle="-", alpha=0.7)

    ax_right.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Chance")
    # Near-random band
    ax_right.axhspan(0, NEAR_RANDOM_THRESHOLD, alpha=0.03, color="gray",
                     label=f"Near-random (<{NEAR_RANDOM_THRESHOLD})")
    ax_right.axhline(y=NEAR_RANDOM_THRESHOLD, color="red", linestyle="--",
                     alpha=0.3, linewidth=0.8)
    ax_right.set_xlabel("Degradation Level (K1: Timing Jitter)")
    ax_right.set_ylabel("ROC-AUC")
    ax_right.set_title("(b) Timing Model Comparison: K1 Impact",
                       fontsize=11, fontweight="bold")
    ax_right.set_ylim(0.0, 1.05)
    ax_right.grid(True, alpha=0.3)
    ax_right.legend(loc="upper right", fontsize=7.5)

    # Annotate the largest endpoint change among the timing probes, printed from the plotted data.
    # (audit 2026-09-24, D-02: the previous literal "d=-0.464" disagreed with the legend's data
    # value -0.465 in the same panel. The manuscript's Fig. 1 is produced by paper_figures_2026_09.py.)
    timing_deltas = {}
    for bl, _, _ in timing_bls:
        vals = curves[ds][kid].get(bl, {}).get("mean_auc", [])
        if len(vals) >= 2:
            timing_deltas[bl] = vals[-1] - vals[0]
    if timing_deltas:
        bl_min = min(timing_deltas, key=timing_deltas.get)
        ax_right.annotate(f"Largest K1 endpoint change\namong timing probes:\n"
                          f"{BASELINE_DISPLAY.get(bl_min, bl_min)} d={timing_deltas[bl_min]:+.3f}",
                          xy=(1.0, 0.43), fontsize=8, color="darkgreen",
                          ha="center", va="top",
                          bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                                    ec="green", alpha=0.8))

    fig.suptitle("K1 (Timing Jitter) on Car-Hacking: Feature Masking + Timing Model Comparison",
                 fontsize=12, fontweight="bold", y=1.02)
    save_pub(fig, "fig2_feature_masking_k1", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig 3: Payload sensitivity spectrum (K4)
# ---------------------------------------------------------------------------
def fig3_payload_spectrum(curves, out_dir=None):
    """K4 dose-response for payload-related baselines on Car-Hacking."""
    ds = "car_hacking"
    kid = "4"
    if ds not in curves or kid not in curves[ds]:
        print("  [SKIP] Fig 3 — no Car-Hacking K4 data")
        return

    fig, ax = plt.subplots(figsize=(7, 5))

    bls_ordered = ["hybrid_payload", "payload_pct", "payload", "hybrid"]
    for bl in bls_ordered:
        c = curves[ds][kid].get(bl, {})
        lvs = c.get("levels", [])
        vals = c.get("mean_auc", [])
        if not lvs:
            continue
        bl_disp = BASELINE_DISPLAY.get(bl, bl)
        color = BASELINE_COLORS.get(bl, "#333333")
        marker = BASELINE_MARKERS.get(bl, "o")
        delta = vals[-1] - vals[0] if len(vals) >= 2 else 0
        ax.plot(lvs, vals, marker=marker, color=color,
                label=f"{bl_disp} (Δ={delta:+.3f})",
                linewidth=2.0, markersize=6)

    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Degradation Level (K4: Payload Degradation)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Payload Sensitivity Spectrum: K4 × Payload Baselines (Car-Hacking)",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0.3, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)

    save_pub(fig, "fig3_payload_spectrum_k4", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig 4: Attack category confound (K4 per-category)
# ---------------------------------------------------------------------------
def fig4_category_confound(per_atk_curves, out_dir=None):
    """K4 delta-AUC for unknown_id vs known_id attacks (Car-Hacking)."""
    ds = "car_hacking"
    kid = "4"
    if ds not in per_atk_curves or kid not in per_atk_curves[ds]:
        print("  [SKIP] Fig 4 — no data")
        return

    # Categorize attacks
    unknown_id = ["DoS", "Fuzzy"]
    known_id = ["RPM", "gear"]

    fig, ax = plt.subplots(figsize=(8, 5))

    bls_to_show = ["payload", "hybrid", "hybrid_payload", "payload_pct"]
    x = np.arange(len(bls_to_show))
    width = 0.35

    # Compute mean delta for each category
    unknown_deltas = []
    known_deltas = []

    for bl in bls_to_show:
        bl_atk = per_atk_curves[ds][kid].get(bl, {})

        # Unknown-ID mean delta
        uk_vals = []
        for atk in unknown_id:
            ac = bl_atk.get(atk, {})
            vals = ac.get("mean_auc", [])
            if len(vals) >= 2:
                uk_vals.append(vals[-1] - vals[0])
        unknown_deltas.append(np.mean(uk_vals) if uk_vals else 0)

        # Known-ID mean delta
        ki_vals = []
        for atk in known_id:
            ac = bl_atk.get(atk, {})
            vals = ac.get("mean_auc", [])
            if len(vals) >= 2:
                ki_vals.append(vals[-1] - vals[0])
        known_deltas.append(np.mean(ki_vals) if ki_vals else 0)

    bars1 = ax.bar(x - width / 2, unknown_deltas, width, label="Unknown-ID (DoS, Fuzzy)",
                   color=CATEGORY_COLORS["unknown_id"], edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, known_deltas, width, label="Known-ID (RPM, gear)",
                   color=CATEGORY_COLORS["known_id_fabrication"], edgecolor="black",
                   linewidth=0.5)

    ax.set_xlabel("Baseline")
    ax.set_ylabel("ΔAUC (Level 0→1)")
    ax.set_title("Attack Category Confound: K4 × Payload Baselines (Car-Hacking)",
                 fontsize=11, fontweight="bold")
    bl_labels = [BASELINE_DISPLAY.get(bl, bl) for bl in bls_to_show]
    ax.set_xticks(x)
    ax.set_xticklabels(bl_labels, rotation=20, ha="right")
    ax.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate the confound
    ax.annotate("Unknown-ID attacks have\nceiling AUC₀ → near-zero Δ",
                xy=(0, unknown_deltas[0]), xytext=(0.5, 0.05),
                fontsize=8, color="darkred", ha="center",
                arrowprops=dict(arrowstyle="->", color="darkred", lw=1),
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="red", alpha=0.8))

    save_pub(fig, "fig4_category_confound_k4", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig 5: K2 × HybridFrequencyIDS (3 datasets overlay)
# ---------------------------------------------------------------------------
def fig5_k2_frequency(curves, out_dir=None):
    """K2 dose-response for HybridFrequencyIDS across 3 datasets."""
    kid = "2"
    bl = "hybrid_frequency"

    fig, ax = plt.subplots(figsize=(7, 5))

    for ds in DATASETS_ORDERED:
        if ds not in curves or kid not in curves[ds]:
            continue
        c = curves[ds][kid].get(bl, {})
        lvs = c.get("levels", [])
        vals = c.get("mean_auc", [])
        if not lvs:
            continue
        ds_name = DATASET_NAMES[ds]
        delta = vals[-1] - vals[0] if len(vals) >= 2 else 0
        ax.plot(lvs, vals, marker=DS_MARKERS[ds], color=DS_COLORS[ds],
                label=f"{ds_name} (Δ={delta:+.3f})", linewidth=2.0, markersize=7)

    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Degradation Level (K2: ID Scheduling Permutation)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("K2 × HybridFrequencyIDS: Cross-Dataset Comparison",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0.3, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)

    save_pub(fig, "fig5_k2_frequency_cross_dataset", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig 6: ROAD paradox (K1/K3 non-monotonic)
# ---------------------------------------------------------------------------
def fig6_road_paradox(curves, out_dir=None):
    """ROAD K1/K3 showing paradoxical AUC increase."""
    ds = "road"
    if ds not in curves:
        print("  [SKIP] Fig 6 — no ROAD data")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, kid in enumerate(["1", "3"]):
        ax = axes[idx]
        if kid not in curves[ds]:
            ax.set_title(f"K{kid} — no data")
            continue

        knob_label = KNOB_DISPLAY.get(kid, f"K{kid}")
        bls_show = ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"]

        for bl in bls_show:
            c = curves[ds][kid].get(bl, {})
            lvs = c.get("levels", [])
            vals = c.get("mean_auc", [])
            if not lvs:
                continue
            bl_disp = BASELINE_DISPLAY.get(bl, bl)
            color = BASELINE_COLORS.get(bl, "#333333")
            marker = BASELINE_MARKERS.get(bl, "o")
            delta = vals[-1] - vals[0] if len(vals) >= 2 else 0
            lw = 2.5 if delta > 0.03 else 1.5
            ax.plot(lvs, vals, marker=marker, color=color,
                    label=f"{bl_disp} (Δ={delta:+.3f})", linewidth=lw, markersize=5)

        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_xlabel(f"Degradation Level ({knob_label})")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"ROAD: {knob_label}", fontsize=11, fontweight="bold")
        ax.set_ylim(0.3, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

        # Highlight paradox
        if kid in ["1", "3"]:
            ax.annotate("Paradox: degradation\nINCREASES detection",
                        xy=(0.5, 0.73), fontsize=8, color="darkorange",
                        ha="center",
                        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                                  ec="orange", alpha=0.8),
                        xycoords="axes fraction")

    fig.suptitle("ROAD Paradox: Degradation Increases Detection (K1 & K3)",
                 fontsize=12, fontweight="bold", y=1.02)
    save_pub(fig, "fig6_road_paradox", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig 7: DR summary with CI
# ---------------------------------------------------------------------------
def fig7_dr_summary(out_dir=None, dr_path=None):
    """Horizontal bar chart of Diagonal Ratio with 95% CI error bars.

    Reads from the archived diagonal_ratio_summary_v4.json (read-only reference
    input).  Bars are colour-coded by dataset; entries where all target
    baselines are near-random show 'NR'.  Knob groups are visually separated
    by extra vertical spacing.
    """
    dr_path = Path(dr_path) if dr_path is not None else OUTPUTS_ROOT / "paper_figures" / "diagonal_ratio_summary_v4.json"
    if not dr_path.exists():
        print("  [SKIP] Fig 7 — DR v4 data not found")
        return

    with open(dr_path) as f:
        dr_data = json.load(f)

    # Collect entries (with spacing gaps between knob groups)
    entries = []
    knob_ids = ["1", "2", "3", "4"]
    for gi, kid in enumerate(knob_ids):
        for ds in DATASETS_ORDERED:
            ci_entry = dr_data.get("dr_with_ci", {}).get(kid, {}).get(ds, {})
            dr_mean = ci_entry.get("dr_mean")
            ci_lo = ci_entry.get("dr_ci_lo")
            ci_hi = ci_entry.get("dr_ci_hi")
            note = ci_entry.get("note", "")
            # Equal-response reference per cell: n_targets / (n_targets + n_eligible_off_target)
            # from aggregate_dr (audit 2026-09-24, D-02: a global "Chance (1/10)" line is wrong for a
            # ratio whose denominator counts only eligible probes, e.g. 1/8 for K1 x Car-Hacking).
            agg = dr_data.get("aggregate_dr", {}).get(kid, {}).get(ds, {})
            n_t, n_o = agg.get("n_valid_targets"), agg.get("n_valid_off_target")
            ref = (n_t / (n_t + n_o)) if (n_t is not None and n_o is not None and (n_t + n_o) > 0) else None

            knob_label = KNOB_DISPLAY.get(kid, f"K{kid}")
            ds_name = DATASET_NAMES[ds]
            label = f"{knob_label}\n× {ds_name}"

            entries.append({
                "label": label, "dr_mean": dr_mean,
                "ci_lo": ci_lo, "ci_hi": ci_hi, "ref": ref,
                "note": note, "ds": ds, "kid": kid,
            })

    # Compute y positions with a gap between knob groups
    y_positions = []
    gap = 0.6  # extra spacing between knob groups
    y = 0
    prev_kid = entries[0]["kid"] if entries else None
    for e in entries:
        if e["kid"] != prev_kid:
            y += gap
            prev_kid = e["kid"]
        y_positions.append(y)
        y += 1

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, e in enumerate(entries):
        yp = y_positions[i]
        color = DS_COLORS.get(e["ds"], "gray")
        if e["dr_mean"] is not None:
            xerr_lo = e["dr_mean"] - e["ci_lo"] if e["ci_lo"] is not None else 0
            xerr_hi = e["ci_hi"] - e["dr_mean"] if e["ci_hi"] is not None else 0
            ax.barh(yp, e["dr_mean"], color=color, alpha=0.7,
                    edgecolor="black", linewidth=0.5, height=0.7)
            if e["ci_lo"] is not None:
                ax.errorbar(e["dr_mean"], yp, xerr=[[xerr_lo], [xerr_hi]],
                            fmt="none", color="black", capsize=3, linewidth=1)
            # Place text to the RIGHT of the CI upper bound (avoids overlap)
            right_edge = e["ci_hi"] if e["ci_hi"] is not None else e["dr_mean"]
            text_x = right_edge + 0.015
            if text_x > 0.92:  # clip protection — put inside bar instead
                text_x = e["dr_mean"] - 0.01
                ax.text(text_x, yp, f"{e['dr_mean']:.3f}",
                        va="center", ha="right", fontsize=8, color="white",
                        fontweight="bold")
            else:
                ax.text(text_x, yp, f"{e['dr_mean']:.3f}",
                        va="center", fontsize=8)
        else:
            short = "NR" if "near-random" in e["note"] else "N/A"
            ax.text(0.02, yp, short, va="center", fontsize=8, color="gray",
                    fontstyle="italic")
        if e.get("ref") is not None:      # per-cell equal-response mark (targets / eligible probes)
            ax.plot([e["ref"], e["ref"]], [yp - 0.35, yp + 0.35], color="red",
                    linestyle="--", alpha=0.6, linewidth=1)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([e["label"] for e in entries], fontsize=8)
    ax.set_xlabel("Diagonal Ratio (DR)")
    ax.set_title("v4 Diagonal Ratio with 95% CI (10 Baselines)",
                 fontsize=12, fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.axvline(x=1.0, color="green", linestyle="--", alpha=0.3, label="Perfect")

    # Dataset colour legend patches
    ds_patches = [mpatches.Patch(color=DS_COLORS[ds], alpha=0.7, label=DATASET_NAMES[ds])
                  for ds in DATASETS_ORDERED]
    ref_handles = [
        plt.Line2D([], [], color="red", linestyle="--", alpha=0.6,
                   label="equal-response reference (targets/eligible)"),
        plt.Line2D([], [], color="green", linestyle="--", alpha=0.3, label="Perfect"),
    ]
    ax.legend(handles=ds_patches + ref_handles, loc="upper right", fontsize=8)

    ax.grid(True, axis="x", alpha=0.3)
    ax.invert_yaxis()

    save_pub(fig, "fig7_dr_summary_v4", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig 8: Timing alternatives comparison (Step 2)
# ---------------------------------------------------------------------------
def fig8_timing_alternatives(out_dir=None, inputs=None):
    """Compare TimingIDS vs TimingKSIDS vs TimingGMMIDS per-attack AUC (Step 2).

    For baselines not evaluated in Step 2 (e.g. timing_ks/timing_gmm on ROAD),
    bars are omitted and a 'N/E' annotation is shown instead of a misleading
    zero-height bar.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    timing_bls = ["timing", "timing_ks", "timing_gmm"]
    bl_colors = {
        "timing": "#1f77b4",
        "timing_ks": "#17becf",
        "timing_gmm": "#bcbd22",
    }
    bl_labels = {
        "timing": "TimingIDS (Gaussian z-score)",
        "timing_ks": "TimingKSIDS (KS-test)",
        "timing_gmm": "TimingGMMIDS (GMM)",
    }

    for idx, ds in enumerate(DATASETS_ORDERED):
        ax = axes[idx]
        ds_name = DATASET_NAMES[ds]

        # Load Step 2 results
        path = (Path(inputs[ds]) if inputs is not None else
                OUTPUTS_ROOT / ds / "result_v4" / "step2_results.json")
        if not path.exists():
            ax.set_title(f"{ds_name}\n(no data)")
            ax.axis("off")
            continue

        with open(path) as f:
            data = json.load(f)

        # Collect per-attack AUC for each timing baseline
        attacks = sorted(data.get("results", {}).keys())
        attack_labels = [a[:15] for a in attacks]
        x = np.arange(len(attacks))

        bar_width = 0.25
        for bi, bl in enumerate(timing_bls):
            aucs = []
            has_any_data = False
            for atk in attacks:
                bl_data = data["results"][atk].get("baselines", {}).get(bl, {})
                agg = bl_data.get("aggregated", {})
                auc = agg.get("roc_auc_mean")
                if auc is not None:
                    aucs.append(float(auc))
                    has_any_data = True
                else:
                    aucs.append(np.nan)

            offset = (bi - 1) * bar_width
            if has_any_data:
                # NaN bars are simply not drawn by matplotlib
                ax.bar(x + offset, aucs, bar_width, label=bl_labels[bl],
                       color=bl_colors[bl], edgecolor="black", linewidth=0.3,
                       alpha=0.8)
            else:
                # Entire baseline missing for this dataset — add "N/E" label
                ax.bar([], [], bar_width, label=f"{bl_labels[bl]} (N/E)",
                       color=bl_colors[bl], edgecolor="black", linewidth=0.3,
                       alpha=0.3)

        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
        ax.axhspan(0, NEAR_RANDOM_THRESHOLD, alpha=0.03, color="gray")
        ax.axhline(y=NEAR_RANDOM_THRESHOLD, color="red", linestyle="--",
                   alpha=0.3, label=f"NR threshold ({NEAR_RANDOM_THRESHOLD})")
        ax.set_xlabel("Attack Type")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(ds_name, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(attack_labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=7)

    fig.suptitle("Timing IDS Alternatives: Step 2 Baseline Comparison",
                 fontsize=13, fontweight="bold", y=1.02)
    save_pub(fig, "fig8_timing_alternatives", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig 9: Key Findings Panel (2x2) — revised from analysis.py
# ---------------------------------------------------------------------------
def fig9_key_findings(curves, nr_map, out_dir=None):
    """2x2 key findings panel with corrected labels and cleaner design.

    (a) K2 -> SequenceIDS: diagonal validation (CH strongest)
    (b) K4 -> PayloadIDS: payload sensitivity (CH strongest)
    (c) K1 -> TimingIDS: near-random baseline (floor effect, not null)
        + overlay TimingGMMIDS showing actual timing sensitivity
    (d) K5 -> zero-effect: negative finding (cross-signal unused)
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Panel (a): K2 -> SequenceIDS
    ax = axes[0, 0]
    ax.set_title("(a) K2: ID Scheduling -> SequenceIDS", fontsize=10, fontweight="bold")
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves or "2" not in curves[ds_key]:
            continue
        c = curves[ds_key]["2"].get("sequence", {})
        lvs = c.get("levels", [])
        vals = c.get("mean_auc", [])
        if not lvs:
            continue
        ds_name = DATASET_NAMES[ds_key]
        is_nr = nr_map.get((ds_key, "sequence"), False)
        label = f"{ds_name}" + (" (NR)" if is_nr else "")
        alpha = 0.4 if is_nr else 1.0
        ax.plot(lvs, vals, marker=DS_MARKERS[ds_key], color=DS_COLORS[ds_key],
                linewidth=1.5, markersize=5, label=label, alpha=alpha)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.axhspan(0, NEAR_RANDOM_THRESHOLD, alpha=0.03, color="gray")
    ax.set_xlabel("Degradation Level")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(LEVELS)

    # Panel (b): K4 -> PayloadIDS
    ax = axes[0, 1]
    ax.set_title("(b) K4: Payload Degrad. -> PayloadIDS", fontsize=10, fontweight="bold")
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves or "4" not in curves[ds_key]:
            continue
        c = curves[ds_key]["4"].get("payload", {})
        lvs = c.get("levels", [])
        vals = c.get("mean_auc", [])
        if not lvs:
            continue
        ds_name = DATASET_NAMES[ds_key]
        is_nr = nr_map.get((ds_key, "payload"), False)
        label = f"{ds_name}" + (" (NR)" if is_nr else "")
        alpha = 0.4 if is_nr else 1.0
        ax.plot(lvs, vals, marker=DS_MARKERS[ds_key], color=DS_COLORS[ds_key],
                linewidth=1.5, markersize=5, label=label, alpha=alpha)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.axhspan(0, NEAR_RANDOM_THRESHOLD, alpha=0.03, color="gray")
    ax.set_xlabel("Degradation Level")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(LEVELS)

    # Panel (c): K1 -> TimingIDS (floor effect) + TimingGMMIDS overlay
    ax = axes[1, 0]
    ax.set_title("(c) K1: Timing Jitter -> Timing Models\n"
                 "(TimingIDS = near-random floor, not null effect)",
                 fontsize=9, fontweight="bold")
    # TimingIDS (near-random) in dashed
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves or "1" not in curves[ds_key]:
            continue
        c = curves[ds_key]["1"].get("timing", {})
        lvs = c.get("levels", [])
        vals = c.get("mean_auc", [])
        if not lvs:
            continue
        ds_name = DATASET_NAMES[ds_key]
        ax.plot(lvs, vals, marker=DS_MARKERS[ds_key], color=DS_COLORS[ds_key],
                linewidth=1.0, markersize=4, linestyle="--", alpha=0.5,
                label=f"{ds_name} TimingIDS (NR)")
    # TimingGMMIDS (solid, thicker) — shows actual timing sensitivity
    for ds_key in DATASETS_ORDERED:
        if ds_key not in curves or "1" not in curves[ds_key]:
            continue
        c = curves[ds_key]["1"].get("timing_gmm", {})
        lvs = c.get("levels", [])
        vals = c.get("mean_auc", [])
        if not lvs:
            continue
        ds_name = DATASET_NAMES[ds_key]
        is_nr = nr_map.get((ds_key, "timing_gmm"), False)
        suffix = " (NR)" if is_nr else ""
        alpha = 0.5 if is_nr else 1.0
        ax.plot(lvs, vals, marker=DS_MARKERS[ds_key], color=DS_COLORS[ds_key],
                linewidth=2.0, markersize=5, linestyle="-", alpha=alpha,
                label=f"{ds_name} GMM{suffix}")
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.axhspan(0, NEAR_RANDOM_THRESHOLD, alpha=0.03, color="gray")
    ax.axhline(y=NEAR_RANDOM_THRESHOLD, color="red", linestyle="--",
               alpha=0.3, linewidth=0.8)
    ax.set_xlabel("Degradation Level")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(LEVELS)
    ax.set_ylim(0.3, 1.05)
    # Annotation
    ax.annotate("Near-random floor:\nmodel limitation, not\nnull knob effect",
                xy=(0.5, 0.48), fontsize=8, color="gray",
                ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                          ec="gray", alpha=0.7))

    # Panel (d): K5 -> zero-effect (negative finding)
    # Show 4 representative baselines (not all 10) for readability:
    # one from each detection category to prove universality
    ax = axes[1, 1]
    ax.set_title("(d) K5: Cross-Signal Decorrelation\n"
                 "(zero-effect = negative finding)",
                 fontsize=10, fontweight="bold")
    k5_representatives = ["timing_gmm", "sequence", "payload", "hybrid"]
    ds_key = "car_hacking"
    if ds_key in curves and "5" in curves[ds_key]:
        for bl in k5_representatives:
            c = curves[ds_key]["5"].get(bl, {})
            lvs = c.get("levels", [])
            vals = c.get("mean_auc", [])
            if not lvs:
                continue
            bl_disp = BASELINE_DISPLAY.get(bl, bl)
            color = BASELINE_COLORS.get(bl, "#333333")
            ls = BASELINE_LINESTYLES.get(bl, "-")
            is_nr = nr_map.get((ds_key, bl), False)
            alpha = 0.4 if is_nr else 0.9
            label = f"{bl_disp}" + (" (NR)" if is_nr else "")
            ax.plot(lvs, vals, color=color, linewidth=1.5, markersize=5,
                    marker=BASELINE_MARKERS.get(bl, "o"), alpha=alpha,
                    linestyle=ls, label=label)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Degradation Level")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(LEVELS)
    # K5 summary printed from the data (audit 2026-09-24, D-02: literal "< 0.004" replaced)
    k5_abs = [abs(c["mean_auc"][-1] - c["mean_auc"][0])
              for c in curves.get(ds_key, {}).get("5", {}).values() if len(c.get("mean_auc", [])) >= 2]
    k5_text = (f"All {len(k5_abs)} baselines: max |ΔAUC| = {max(k5_abs):.3f}\n"
               "(K5 has no target probe; four representatives drawn)" if k5_abs else "K5: no data")
    # xycoords="axes fraction": the previous call used xy in data coordinates (AUC = 0.15, outside
    # the autoscaled axes) plus a Text 'transform' kwarg, so the annotation was clipped and never
    # appeared in the rendered figure (found by the 2026-09-24 paper-assets tests).
    ax.annotate(k5_text,
                xy=(0.5, 0.15), xycoords="axes fraction", fontsize=9, color="darkblue",
                ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                          ec="blue", alpha=0.7))

    fig.suptitle("Key Ablation Findings Across Datasets (10 Baselines)",
                 fontsize=13, fontweight="bold", y=1.01)
    save_pub(fig, "fig9_key_findings", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig S1–S3: Supplementary — Full 10-baseline dose-response per dataset
# ---------------------------------------------------------------------------
def _figS_full_curves(ds, ds_display, fig_tag, curves, nr_map, out_dir=None):
    """Shared implementation for full 10-baseline dose-response grid.

    Parameters
    ----------
    ds : str          Dataset key (e.g. "car_hacking")
    ds_display : str  Human-readable name for title (e.g. "Car-Hacking")
    fig_tag : str     Output filename stem (e.g. "figS1_full_curves_car_hacking")
    curves : dict     Nested curve data from extract_curves()
    nr_map : dict     Near-random flags {(ds, baseline): bool}
    out_dir : Path    Destination folder (default: a new outputs/runs/ folder)
    """
    if ds not in curves:
        print(f"  [SKIP] {fig_tag} -- no {ds_display} data")
        return

    knobs_avail = sorted(curves[ds].keys(), key=int)
    n_knobs = len(knobs_avail)

    fig, axes = plt.subplots(n_knobs, 1, figsize=(10, 4 * n_knobs), sharex=True)
    if n_knobs == 1:
        axes = [axes]

    for row, kid in enumerate(knobs_avail):
        ax = axes[row]
        knob_label = KNOB_DISPLAY.get(kid, f"K{kid}")

        for bl in STEP3_BASELINES:
            c = curves[ds][kid].get(bl, {})
            lvs = c.get("levels", [])
            vals = c.get("mean_auc", [])
            if not lvs:
                continue
            bl_disp = BASELINE_DISPLAY.get(bl, bl)
            color = BASELINE_COLORS.get(bl, "#333333")
            marker = BASELINE_MARKERS.get(bl, "o")
            ls = BASELINE_LINESTYLES.get(bl, "-")
            is_nr = nr_map.get((ds, bl), False)
            delta = vals[-1] - vals[0] if len(vals) >= 2 else 0
            lw = 1.0 if is_nr else 1.5
            alpha = 0.3 if is_nr else 0.9
            label = f"{bl_disp} (Δ={delta:+.3f})"
            if is_nr:
                label += " [NR]"
            ax.plot(lvs, vals, marker=marker, color=color, label=label,
                    linewidth=lw, markersize=4, alpha=alpha, linestyle=ls)

        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
        ax.axhspan(0, NEAR_RANDOM_THRESHOLD, alpha=0.03, color="gray")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"{knob_label}", fontsize=11, fontweight="bold")
        ax.set_ylim(0.3, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, ncol=3, loc="lower left",
                  bbox_to_anchor=(0.0, -0.02))

    axes[-1].set_xlabel("Degradation Level")
    axes[-1].set_xticks(LEVELS)

    fig.suptitle(f"{ds_display}: Full 10-Baseline Dose-Response Curves (Supplementary)",
                 fontsize=13, fontweight="bold", y=1.01)
    save_pub(fig, fig_tag, out_dir=out_dir)


def figS1_full_curves(curves, nr_map, out_dir=None):
    """Full 10-baseline dose-response grid for Car-Hacking (supplementary)."""
    _figS_full_curves("car_hacking", "Car-Hacking",
                      "figS1_full_curves_car_hacking", curves, nr_map, out_dir=out_dir)


def figS2_full_curves_mirgu(curves, nr_map, out_dir=None):
    """Full 10-baseline dose-response grid for CAN-MIRGU (supplementary)."""
    _figS_full_curves("mirgu", "MIRGU",
                      "figS2_full_curves_mirgu", curves, nr_map, out_dir=out_dir)


def figS3_full_curves_road(curves, nr_map, out_dir=None):
    """Full 10-baseline dose-response grid for ROAD (supplementary)."""
    _figS_full_curves("road", "ROAD",
                      "figS3_full_curves_road", curves, nr_map, out_dir=out_dir)


# ---------------------------------------------------------------------------
# Fig S4: AUC0 Baseline Table (publication figure)
# ---------------------------------------------------------------------------
def figS4_baseline_auc0_table(out_dir=None, curves=None):
    """Publication-quality table figure showing undegraded AUC0 for all 10 baselines.

    Includes per-dataset ranking, NR flagging, and mean row. Values are the Step-3
    representative AUC0 (level-0 value of the mean curve, averaged over knobs) -- the same
    scope as the manuscript's AUC0 table and the near-random map. The previous version used
    the Step-2 all-attack means, which differ from those (audit 2026-09-24, D-04).
    """
    if curves is None:
        all_data = load_all_results(v4=True)
        if not all_data:
            print("  [SKIP] Fig S4 -- no Step 3 v4 results")
            return
        curves = extract_curves(all_data, baselines=STEP3_BASELINES, metric="roc_auc")
    rep = build_rep_auc0_table(curves, STEP3_BASELINES, DATASETS_ORDERED)
    auc_data = {ds: {bl: rep.get(ds, {}).get(bl, {}).get("mean_auc") for bl in STEP3_BASELINES}
                for ds in DATASETS_ORDERED}
    if not any(v is not None for d in auc_data.values() for v in d.values()):
        print("  [SKIP] Fig S4 -- no Step 3 level-0 data")
        return

    # Compute ranks per dataset (descending AUC)
    ranks = {}
    for ds in DATASETS_ORDERED:
        ds_vals = [(bl, auc_data[ds].get(bl, -1) or -1) for bl in STEP3_BASELINES]
        ds_vals.sort(key=lambda x: -x[1])
        for rank_idx, (bl, _) in enumerate(ds_vals):
            ranks[(ds, bl)] = rank_idx + 1

    # Build table data
    col_labels = ["Baseline", "CH AUC", "Rk", "MIRGU AUC", "Rk", "ROAD AUC", "Rk"]
    cell_text = []
    cell_colors = []

    for bl in STEP3_BASELINES:
        bl_disp = BASELINE_DISPLAY.get(bl, bl)
        row = [bl_disp]
        row_colors = ["white"]

        for ds in DATASETS_ORDERED:
            auc = auc_data[ds].get(bl)
            rank = ranks.get((ds, bl), "--")
            is_nr = auc is not None and auc < NEAR_RANDOM_THRESHOLD

            if auc is None:
                row.extend(["--", "--"])
                row_colors.extend(["white", "white"])
            else:
                suffix = " *" if is_nr else ""
                row.append(f"{auc:.3f}{suffix}")
                row.append(str(rank))

                if is_nr:
                    row_colors.extend(["#FFE0E0", "#FFE0E0"])
                elif rank <= 3:
                    row_colors.extend(["#E0FFE0", "#E0FFE0"])
                else:
                    row_colors.extend(["white", "white"])

        cell_text.append(row)
        cell_colors.append(row_colors)

    # Mean row
    mean_row = ["Mean"]
    mean_colors = ["#D6E4F0"]
    for ds in DATASETS_ORDERED:
        vals = [v for v in [auc_data[ds].get(bl) for bl in STEP3_BASELINES] if v is not None]
        if vals:
            mean_row.append(f"{np.mean(vals):.3f}")
        else:
            mean_row.append("--")
        mean_row.append("")
        mean_colors.extend(["#D6E4F0", "#D6E4F0"])
    cell_text.append(mean_row)
    cell_colors.append(mean_colors)

    # Create figure
    n_rows = len(cell_text)
    fig_height = max(4, 0.4 * n_rows + 2)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)

    # Style header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#4472C4")
        cell.set_text_props(color="white", fontweight="bold")

    # Style data cells
    for i in range(n_rows):
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(cell_colors[i][j])
            # Left-align baseline name
            if j == 0:
                table[i + 1, j].set_text_props(ha="left")
            # Bold mean row
            if i == n_rows - 1:
                table[i + 1, j].set_text_props(fontweight="bold", fontstyle="italic")

    fig.suptitle("Undegraded Baseline ROC-AUC (AUC0): 10 Baselines x 3 Datasets\n"
                 f"(Step 3 level 0, mean over knobs; * = near-random, AUC0 < {NEAR_RANDOM_THRESHOLD}; "
                 "Rk = per-dataset rank, 1 = highest)",
                 fontsize=11, fontweight="bold", y=0.98)

    save_pub(fig, "figS4_baseline_auc0", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_dataset_paths(items):
    """Parse repeated DS=PATH options without accepting duplicate or unknown keys."""
    result = {}
    for item in items:
        ds, sep, path = item.partition("=")
        if not sep or ds not in DATASETS_ORDERED or not path or ds in result:
            raise ValueError(f"Expected a unique DATASET=PATH for {DATASETS_ORDERED}: {item!r}")
        result[ds] = Path(path).expanduser().resolve()
    return result


def explicit_figure_inputs(results, step2_results, dr_summary):
    """Explicit mode is complete and strict: no dataset or figure falls back to archives."""
    required = set(DATASETS_ORDERED)
    if set(results) != required or set(step2_results or {}) != required or dr_summary is None:
        raise ValueError("Explicit figures require --results and --step2-results for all three datasets, "
                         "plus --dr-summary; archive fallback is disabled")
    paths = {f"step3/{ds}": Path(p).resolve() for ds, p in results.items()}
    paths.update({f"step2/{ds}": Path(p).resolve() for ds, p in step2_results.items()})
    paths["dr_summary"] = Path(dr_summary).resolve()
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Explicit figure input not found: {path}")
    return paths


def main(out_dir=None, results=None, step2_results=None, dr_summary=None):
    """Generate all figures into *out_dir* (default: a new outputs/runs/ folder)."""
    print("=" * 80)
    print("V4 PUBLICATION-QUALITY FIGURES (300 DPI, PNG + PDF)")
    print("=" * 80)

    explicit = results is not None or step2_results is not None or dr_summary is not None
    sources = explicit_figure_inputs(results or {}, step2_results, dr_summary) if explicit else None
    out_dir = default_out_dir("gen_v4_paper_figures", out_dir)

    # Load data
    print("\n  Loading v4 Step 3 results...")
    all_data = load_all_results(v4=True, paths=results) if explicit else load_all_results(v4=True)
    if not all_data:
        print("ERROR: No v4 results found.")
        sys.exit(1)

    curves = extract_curves(all_data, baselines=STEP3_BASELINES, metric="roc_auc")
    per_atk_curves = extract_per_attack_curves(all_data, baselines=STEP3_BASELINES)

    # Near-random map (shared helper: mean over knobs of the level-0 AUC < threshold)
    nr_map = near_random_map(curves, STEP3_BASELINES, DATASETS_ORDERED)

    print(f"\n  Generating figures (10 baselines) to {out_dir}...")
    print()

    # Main figures (8)
    fig1_cross_dataset_heatmap(curves, nr_map, out_dir=out_dir)
    fig2_feature_masking(curves, out_dir=out_dir)
    fig3_payload_spectrum(curves, out_dir=out_dir)
    fig4_category_confound(per_atk_curves, out_dir=out_dir)
    fig5_k2_frequency(curves, out_dir=out_dir)
    fig6_road_paradox(curves, out_dir=out_dir)
    fig7_dr_summary(out_dir=out_dir, dr_path=dr_summary)
    fig8_timing_alternatives(out_dir=out_dir, inputs=step2_results)
    fig9_key_findings(curves, nr_map, out_dir=out_dir)

    # Supplementary figures
    print("\n  Supplementary figures...")
    figS1_full_curves(curves, nr_map, out_dir=out_dir)
    figS2_full_curves_mirgu(curves, nr_map, out_dir=out_dir)
    figS3_full_curves_road(curves, nr_map, out_dir=out_dir)
    figS4_baseline_auc0_table(out_dir=out_dir, curves=curves)

    if sources is not None:
        provenance = {"mode": "explicit_only", "archive_fallback": False,
                      "inputs": {name: {"path": str(path), "sha256": sha256_file(path)}
                                 for name, path in sources.items()},
                      "script_sha256": sha256_file(__file__)}
        out_path(out_dir, "figure_inputs.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    # Count files
    n_png = len(list(out_dir.glob("*.png")))
    n_pdf = len(list(out_dir.glob("*.pdf")))
    print(f"\n  Total: {n_png} PNG + {n_pdf} PDF files saved to {out_dir}")
    print(f"  Format: PNG ({DPI} DPI) + PDF (vector)")

    print("\n" + "=" * 80)
    print("DONE -- Publication figures complete")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="v4 publication figures (reads the archived grids, writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/gen_v4_paper_figures_<ts>/)")
    ap.add_argument("--results", action="append", default=[], metavar="DATASET=PATH",
                    help="Explicit Step 3 input for each of the three datasets; disables archive fallback")
    ap.add_argument("--step2-results", action="append", default=[], metavar="DATASET=PATH",
                    help="Explicit Step 2 inputs for figure 8; required with --results")
    ap.add_argument("--dr-summary", type=Path, default=None,
                    help="Explicit DR JSON for figure 7; required with --results")
    a = ap.parse_args()
    try:
        main(out_dir=a.out_dir, results=parse_dataset_paths(a.results) if a.results else None,
             step2_results=parse_dataset_paths(a.step2_results) if a.step2_results else None,
             dr_summary=a.dr_summary)
    except ValueError as exc:
        ap.error(str(exc))
