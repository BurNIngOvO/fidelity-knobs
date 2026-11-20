"""IEEE-size figures from completed control outputs; reuse campaign styling.

Reads <root>/<stage>/<dataset>/results.json (default root: the archived campaign,
read-only). Figures, tables, figure_qa.json and control_figure_qa.json go to
--output (default: a new outputs/runs/plot_controls_<timestamp>/ folder,
mirroring <stage>/<dataset>/figures/).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from step3.constants import BASELINE_COLORS, BASELINE_DISPLAY, DATASET_NAMES
from step3.revision_followup.common import CAMPAIGN_ROOT, file_hash, write_json
from step3.revision_followup.plot_reanalysis import set_style, save, inspect_pdfs, WIDTH
from step3.revision_followup.control_tables import write_tables
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3

SHORT = {"car_hacking": "CH", "mirgu": "MIRGU", "road": "ROAD"}
MARKERS = ["o", "s", "^", "D"]


def interval(ax, cell, position, color, marker, label):
    mean, low, high = [cell[k] for k in ("mean_delta", "ci95_lo", "ci95_hi")]
    ax.errorbar(position, mean, yerr=[[max(0, mean-low)], [max(0, high-mean)]],
                fmt=marker, color=color, capsize=3, markersize=4.5, label=label)


def draw_duration(data, output, restored_label="Restored\n(epoch origin)"):
    cells = data["cells"]
    levels = sorted({c["level"] for c in cells})
    probes = list(dict.fromkeys(c["probe"] for c in cells))
    for knob in sorted({c["knob"] for c in cells}):
        fig, axes = plt.subplots(1, len(levels), figsize=(WIDTH, 3.65), sharey=True, squeeze=False)
        fig.subplots_adjust(left=.105, right=.98, bottom=.20, top=.73, wspace=.18)
        for ax, level in zip(axes[0], levels):
            for pi, probe in enumerate(probes):
                for xi, variant in enumerate(("operator", "duration_only", "duration_normalized")):
                    cell = next(c for c in cells if c["knob"] == knob and c["probe"] == probe
                                and c["level"] == level and c["contrast"] == variant + "-original")
                    interval(ax, cell, xi + (pi-(len(probes)-1)/2)*.13,
                             BASELINE_COLORS[probe], MARKERS[pi], BASELINE_DISPLAY[probe] if xi == 0 else None)
            ax.axhline(0, color="#555555", linewidth=.8)
            ax.set(xticks=[0, 1, 2], xticklabels=["Operator", "Duration\nonly", restored_label],
                   title=f"{SHORT[data['dataset']]} K{knob}: level {level:g}", xlim=(-.35, 2.35))
            ax.grid(axis="y", alpha=.2)
        axes[0, 0].set_ylabel("AUC change from original")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
                   bbox_to_anchor=(.55, .985), frameon=False)
        fig.text(.54, .025, f"n = {len(data['seeds'])}; 95% paired CI for variable effects; constant effects: means only", ha="center", fontsize=10)
        save(fig, output, f"fig_duration_{data['dataset']}_K{knob}")


def draw_diagnostics(directory, output):
    with open(directory / "full_grid_diagnostics.csv", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.45))
    fig.subplots_adjust(left=.09, right=.985, bottom=.19, top=.77, wspace=.55)
    for knob, color, marker in [(1, "#0072B2", "o"), (3, "#D55E00", "s")]:
        selected = [r for r in rows if int(r["knob"]) == knob]
        if not selected:
            continue
        levels = sorted({float(r["level"]) for r in selected})
        for ax, metric in zip(axes, ("duration_ratio", "zero_gap_fraction", "below_50us_fraction")):
            values = [np.array([float(r[metric]) for r in selected if float(r["level"]) == level]) for level in levels]
            ax.plot(levels, [np.median(v) for v in values], marker=marker, color=color, label=f"K{knob}")
            ax.fill_between(levels, [min(v) for v in values], [max(v) for v in values], color=color, alpha=.15)
            ax.set(xlabel="Knob level", xticks=levels, xticklabels=[f"{v:g}" for v in levels])
            ax.grid(alpha=.2)
    axes[0].set(ylabel="Duration ratio (log scale)", yscale="log", title="(a) Duration")
    # Plain numbers avoid the automatically smaller exponent glyphs on log axes.
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[1].set(ylabel="Gap fraction", title="(b) Zero gaps", ylim=(-.025, .55))
    axes[2].set(ylabel="Gap fraction", title="(c) Gaps < 50 μs", ylim=(-.025, 1.025))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.text(.55, .025, f"{SHORT[directory.name]}: median and full seed range; zeros included", ha="center")
    save(fig, output, f"fig_gap_diagnostics_{directory.name}")


def draw_interaction(data, output):
    cells = data["cells"]
    levels = sorted({c["level"] for c in cells})
    probes = list(dict.fromkeys(c["probe"] for c in cells))
    fig, axes = plt.subplots(1, len(levels), figsize=(WIDTH, 4.0), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.115, right=.98, bottom=.23, top=.72, wspace=.17)
    for ax, level in zip(axes[0], levels):
        ax.axhspan(-.005, .005, color="#dddddd", zorder=0)
        ax.axhline(0, color="#555555", linewidth=.8)
        for pi, probe in enumerate(probes):
            for xi, contrast in enumerate(("interaction_AB", "interaction_BA", "order_AB-minus-BA")):
                cell = next(c for c in cells if c["probe"] == probe and c["level"] == level and c["contrast"] == contrast)
                interval(ax, cell, xi + (pi-(len(probes)-1)/2)*.11, BASELINE_COLORS[probe],
                         MARKERS[pi], BASELINE_DISPLAY[probe] if xi == 0 else None)
        ax.set(xticks=[0, 1, 2], xticklabels=["Interaction\nA then B", "Interaction\nB then A", "Order\nAUC difference"],
               xlim=(-.35, 2.35), title=f"{SHORT[data['dataset']]} {cells[0]['pair']}: level {level:g}")
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("Effect in AUC units")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, .99), ncol=2, frameon=False)
    fig.text(.55, .065, "Interaction > 0: greater-than-additive damage; order = AUC(AB) - AUC(BA)", ha="center", fontsize=10)
    fig.text(.55, .018, f"n = {len(data['seeds'])} paired seeds; 95% CI; constants: means only; gray band: +/-0.005", ha="center", fontsize=10)
    save(fig, output, f"fig_interaction_{data['dataset']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT,
                        help="campaign folder holding <stage>/<dataset>/results.json (default: archived campaign, read-only)")
    parser.add_argument("--output", type=Path, default=None,
                        help="figure root (default: new outputs/runs/plot_controls_<ts>/)")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--stages", nargs="+", choices=["02_duration", "03_interaction"],
                        default=["02_duration", "03_interaction"])
    args = parser.parse_args()
    out_dir = default_out_dir("plot_controls", args.output)
    set_style()
    receipt = []
    for stage, draw in (("02_duration", draw_duration), ("03_interaction", draw_interaction)):
        if stage not in args.stages:
            continue
        for result_path in sorted((args.root / stage).glob("*/results.json")):
            if args.datasets and result_path.parent.name not in args.datasets:
                continue
            data = json.loads(result_path.read_text(encoding="utf-8"))
            if not data["completed"]:
                continue
            output = out_path(out_dir, stage, result_path.parent.name, "figures")
            output.mkdir(exist_ok=True)
            draw(data, output)
            if stage == "02_duration":
                draw_diagnostics(result_path.parent, output)
            write_tables(data, output)
            qa = inspect_pdfs(output)
            for item in qa:
                item["source_results_sha256"] = file_hash(result_path)
                item["plot_sources"] = {str(path): file_hash(path) for path in
                    [Path(__file__), Path(__file__).with_name("control_tables.py"),
                     Path(__file__).with_name("plot_reanalysis.py")]}
            write_json(output / "figure_qa.json", qa)
    for stage in ("02_duration", "03_interaction"):
        for qa_path in sorted((out_dir / stage).glob("*/figures/figure_qa.json")):
            receipt.append({"directory": str(qa_path.parent),
                            "qa": json.loads(qa_path.read_text(encoding="utf-8"))})
    write_json(out_path(out_dir, "control_figure_qa.json"), receipt)


if __name__ == "__main__":
    main()
