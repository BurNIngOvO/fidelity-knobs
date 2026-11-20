"""
K5 Cross-Signal Decorrelation: Before/After Correlation Matrix Heatmap
======================================================================

Visualises the effect of Knob 5 on cross-byte payload correlations.
For each dataset, picks the highest-count CAN ID with informative bytes,
computes the 8×8 Pearson correlation matrix before (level=0) and after
(level=1) decorrelation, and produces a 3×2 publication figure.

Outputs (written to the run folder ``--out-dir``, default: a new
outputs/runs/gen_k5_correlation_heatmap_<timestamp>/; the archived copies under
outputs/paper_figures*/ are frozen — audit 2026-09-24, Phase 1.3):
  - fig16_k5_correlation_heatmap.{png,pdf}
  - k5_correlation_matrices.json

Usage:
    python src/step3/gen_k5_correlation_heatmap.py [--out-dir DIR]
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

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.main import TRAIN_BENIGN_FRACTION
from step2.utils import load_benign_arrays
from step3.knobs import apply_cross_signal_decorrelation
from step3.constants import PROJECT_ROOT, DATASET_NAMES
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DPI = 300
DATASETS = ["car_hacking", "mirgu", "road"]
SEED = 42


def load_config(ds_key):
    if ds_key == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig()
    elif ds_key == "mirgu":
        from configs.mirgu import MirguConfig
        return MirguConfig()
    elif ds_key == "road":
        from configs.road import RoadConfig
        return RoadConfig()
    raise ValueError(f"Unknown dataset: {ds_key}")


def select_representative_can_id(payloads, can_ids, min_count=500,
                                  min_nonconstant=3):
    """Pick the highest-frame-count CAN ID with >= min_nonconstant varying bytes."""
    unique_ids, counts = np.unique(can_ids, return_counts=True)
    # Sort by count descending
    order = np.argsort(-counts)
    for idx in order:
        cid = unique_ids[idx]
        cnt = counts[idx]
        if cnt < min_count:
            break
        mask = can_ids == cid
        pay_sub = payloads[mask]
        n_varying = int(np.sum(np.std(pay_sub.astype(float), axis=0) > 0.5))
        if n_varying >= min_nonconstant:
            return cid, int(cnt)
    # Fallback: just return highest-count ID
    best = order[0]
    return unique_ids[best], int(counts[best])


def compute_correlation_pair(config):
    """Compute before/after 8×8 correlation matrices for one dataset."""
    print(f"  Loading benign data for {config.name}...")
    b_ts, b_ids, b_dlcs, b_pay, b_labels = load_benign_arrays(
        config, max_frames=1_000_000)

    n_train = int(len(b_ts) * TRAIN_BENIGN_FRACTION)
    train_ids = b_ids[:n_train]
    train_pay = b_pay[:n_train]

    cid, n_frames = select_representative_can_id(train_pay, train_ids)
    cid_hex = f"0x{cid:03X}"
    print(f"    Selected CAN ID {cid_hex} ({n_frames:,} frames)")

    # Before (original)
    mask = train_ids == cid
    pay_before = train_pay[mask].astype(np.float64)
    corr_before = np.corrcoef(pay_before.T)  # (8, 8)

    # After (K5 level=1.0)
    rng = np.random.default_rng(SEED)
    deg_pay = apply_cross_signal_decorrelation(train_pay, train_ids, 1.0, rng)
    pay_after = deg_pay[mask].astype(np.float64)
    corr_after = np.corrcoef(pay_after.T)  # (8, 8)

    # Replace NaN (constant columns) with 0
    corr_before = np.nan_to_num(corr_before, nan=0.0)
    corr_after = np.nan_to_num(corr_after, nan=0.0)

    return {
        "corr_before": corr_before,
        "corr_after": corr_after,
        "can_id_hex": cid_hex,
        "n_frames": n_frames,
    }


def generate_figure(results_by_dataset, out_dir=None):
    """Generate 3×2 correlation heatmap figure into *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("gen_k5_correlation_heatmap", out_dir)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(9, 12))
    gs = GridSpec(3, 3, figure=fig, width_ratios=[1, 1, 0.05],
                  hspace=0.35, wspace=0.25)

    byte_labels = [f"B{i}" for i in range(8)]

    for row, ds_key in enumerate(DATASETS):
        res = results_by_dataset[ds_key]
        ds_name = DATASET_NAMES[ds_key]

        for col, (corr, subtitle) in enumerate([
            (res["corr_before"], "Original (Level 0)"),
            (res["corr_after"], "Decorrelated (Level 1)"),
        ]):
            ax = fig.add_subplot(gs[row, col])
            im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1,
                           aspect="equal")

            # Annotate cells
            for i in range(8):
                for j in range(8):
                    val = corr[i, j]
                    color = "white" if abs(val) > 0.5 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            fontsize=6.5, color=color)

            ax.set_xticks(range(8))
            ax.set_yticks(range(8))
            ax.set_xticklabels(byte_labels, fontsize=8)
            ax.set_yticklabels(byte_labels, fontsize=8)

            if row == 0:
                ax.set_title(subtitle, fontsize=11, fontweight="bold", pad=8)

            # Row label on left panel
            if col == 0:
                ax.set_ylabel(
                    f"{ds_name}\n(ID {res['can_id_hex']}, "
                    f"n={res['n_frames']:,})",
                    fontsize=9, fontweight="bold")

    # Shared colorbar
    cbar_ax = fig.add_subplot(gs[:, 2])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Pearson Correlation", fontsize=10)

    fig.suptitle("K5: Cross-Signal Decorrelation Effect on Byte Correlations",
                 fontsize=13, fontweight="bold", y=0.98)

    # Save
    for ext in ("png", "pdf"):
        path = out_path(out_dir, f"fig16_k5_correlation_heatmap.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
        print(f"  Saved {path}")
    plt.close(fig)


def save_json(results_by_dataset, out_dir=None):
    """Save correlation matrices to JSON under *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("gen_k5_correlation_heatmap", out_dir)
    out = {}
    for ds_key, res in results_by_dataset.items():
        out[ds_key] = {
            "can_id_hex": res["can_id_hex"],
            "n_frames": res["n_frames"],
            "corr_before": res["corr_before"].tolist(),
            "corr_after": res["corr_after"].tolist(),
        }
    path = out_path(out_dir, "k5_correlation_matrices.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Saved {path}")


def main(out_dir=None):
    """Compute the K5 correlation pairs; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    print("=" * 60)
    print("  K5 Correlation Heatmap Generator")
    print("=" * 60)
    out_dir = default_out_dir("gen_k5_correlation_heatmap", out_dir)

    results = {}
    for ds_key in DATASETS:
        print(f"\n--- {DATASET_NAMES[ds_key]} ---")
        config = load_config(ds_key)
        results[ds_key] = compute_correlation_pair(config)

    print("\nGenerating figure...")
    generate_figure(results, out_dir=out_dir)
    save_json(results, out_dir=out_dir)
    print("\nDone.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="K5 correlation heatmap (writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/gen_k5_correlation_heatmap_<ts>/)")
    main(out_dir=ap.parse_args().out_dir)
