"""Render the recovered three-panel training-record completeness figure.

Only the historical plotting block is reused; no other figure exporter is imported
and no training/model/score code is run. Input means and sample SDs are read as-is.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY = ROOT / "reference_results/paper_figures/combined_mean_auc.csv"
DATASETS = ("car_hacking", "mirgu", "road")
DS_NAMES = {"car_hacking": "Car-Hacking", "mirgu": "CAN-MIRGU", "road": "ROAD"}
RC = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 10.8, 'axes.titlesize': 10.8, 'axes.labelsize': 10.8, 'xtick.labelsize': 10.3, 'ytick.labelsize': 10.3, 'legend.fontsize': 10.3, 'lines.linewidth': 1.2, 'lines.markersize': 4.2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600, 'figure.dpi': 150}


def read_summary(path):
    frame = pd.read_csv(path)
    required = {"dataset", "probe", "condition", "level", "mean_auc", "sd_auc", "n_seeds"}
    if not required.issubset(frame):
        raise ValueError(f"Summary missing required columns: {sorted(required - set(frame))}")
    selected = frame[(frame.probe == "hybrid_frequency") & frame.dataset.isin(DATASETS)]
    if selected.duplicated(["dataset", "condition", "level"]).any():
        raise ValueError("Duplicate dataset/condition/level in plotted summary")
    if not np.isfinite(selected[["level", "mean_auc", "sd_auc", "n_seeds"]].to_numpy(dtype=float)).all():
        raise ValueError("Plot inputs must be finite")
    if (selected.sd_auc < 0).any() or not selected.mean_auc.between(0, 1).all() or (selected.n_seeds < 2).any():
        raise ValueError("Invalid AUC, sample SD or seed count")
    for ds in DATASETS:
        subset = selected[selected.dataset == ds]
        base = subset[subset.condition == "baseline"]
        if len(base) != 1 or base.iloc[0].level != 0:
            raise ValueError(f"Exactly one zero-omission baseline required: {ds}")
        for condition in ("random", "contiguous"):
            levels = subset[subset.condition == condition].sort_values("level").level.to_numpy()
            if not np.array_equal(levels, np.array([0.05, 0.10, 0.25])):
                raise ValueError(f"Expected 5%, 10%, 25% omissions for {ds}/{condition}")
    return frame


def plotted_values(frame):
    values = {}
    for ds in DATASETS:
        subset = frame[(frame.dataset == ds) & (frame.probe == "hybrid_frequency")]
        baseline = subset[subset.condition == "baseline"].iloc[0]
        values[ds] = {}
        for condition in ("random", "contiguous"):
            rows = subset[subset.condition == condition].sort_values("level")
            values[ds][condition] = {
                "omitted_percent": np.r_[0, rows.level.to_numpy() * 100].tolist(),
                "mean_auc": np.r_[baseline.mean_auc, rows.mean_auc.to_numpy()].tolist(),
                "sample_sd_auc": np.r_[baseline.sd_auc, rows.sd_auc.to_numpy()].tolist(),
                "n_seeds": np.r_[baseline.n_seeds, rows.n_seeds.to_numpy()].astype(int).tolist(),
            }
    return values


def render(frame, out_dir):
    OUT = Path(out_dir)
    old = SimpleNamespace(DS_NAMES=DS_NAMES)
    with matplotlib.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.48), sharey=True)
        for ax, ds in zip(axes, ['car_hacking', 'mirgu', 'road']):
            subset = frame[(frame.dataset == ds) & (frame.probe == 'hybrid_frequency')]
            base = subset[subset.condition == 'baseline'].iloc[0].mean_auc
            for condition, color, marker in [('random', '#2878b5', 'o'), ('contiguous', '#c85428', 's')]:
                rows = subset[subset.condition == condition].sort_values('level')
                levels = np.r_[0, rows.level.values * 100]
                means = np.r_[base, rows.mean_auc.values]
                spread = np.r_[subset[subset.condition == 'baseline'].iloc[0].sd_auc, rows.sd_auc.values]
                ax.errorbar(levels, means, yerr=spread, color=color, marker=marker, capsize=2, lw=1.4, label=condition.title())
            ax.set_title(old.DS_NAMES[ds])
            ax.set_xticks([0, 5, 10, 25])
            ax.set_ylim(0.5, 0.9)
            ax.set_xlabel('Omitted records (%)')
            ax.grid(alpha=0.25)
        axes[0].set_ylabel('Attack-macro AUC')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0.12, 1, 1), pad=0.5, w_pad=0.8)
        fig.savefig(OUT / 'training_record_completeness.pdf', bbox_inches='tight', pad_inches=0.02)
        fig.savefig(OUT / 'training_record_completeness.png', bbox_inches='tight', pad_inches=0.02, dpi=220)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary, output = args.summary.resolve(), args.out_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Preserve existing figures; select a new output directory: {output}")
    frame = read_summary(summary)
    input_sha = hashlib.sha256(summary.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    render(frame, output)
    if hashlib.sha256(summary.read_bytes()).hexdigest() != input_sha:
        raise RuntimeError("Summary changed during rendering")
    receipt = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "archived_summary_plot_only", "model_fits": 0,
        "summary": {"path": str(summary), "sha256": input_sha},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "plotted": plotted_values(frame),
        "error_bars": "One sample standard deviation across the recorded seeds, not a confidence interval",
        "original_exporter": "outputs/runs/revision_2026-10-03/prepare_figures.py:63-88",
        "original_pdf_matches_ZIP5_sha256": "aeafa2d7737da600cdf4585ccf746568b39ba3c7a15d9e3addf07b82cd3b5dde",
        "new_pdf_byte_or_pixel_equality_claimed": False,
        "environment": {"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
    }
    (output / "render_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "curves": 6, "points_per_curve": 4, "model_fits": 0}))
    return receipt


if __name__ == "__main__":
    main()
