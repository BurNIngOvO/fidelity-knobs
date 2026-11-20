"""Fixed-size IEEE figure/table exports from the stored-result reanalysis.

    python -B -m src.step3.revision_followup.plot_reanalysis

No fitting or recomputation of scientific results. The source JSON remains the
authority. PDF dimensions are exact; the legacy save helper crops the page and
is intentionally not used here. Review render_*.png after each layout change.

Figures, tables and figure_qa.json go to --output (default: a new
outputs/runs/plot_reanalysis_<timestamp>/ folder); --source (the archived
reanalysis folder by default) is read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .reanalysis import DEFAULT_OUTPUT, ROOT, read_json, write_json

sys.path.insert(0, str(ROOT / "src"))
from step3.constants import BASELINE_COLORS, BASELINE_DISPLAY, DATASET_NAMES
from core.paths import default_out_dir, guard_write, out_path  # audit 2026-09-24, Phase 1.3

WIDTH = 7.16
FONT_SIZE = 10.5
BLUE, ORANGE = BASELINE_COLORS["timing"], BASELINE_COLORS["sequence"]
DS_SHORT = {"car_hacking": "CH", "mirgu": "MIRGU", "road": "ROAD"}
ENVELOPE_CASES = (
    ("car_hacking", 1, "timing_gmm", .02),
    ("mirgu", 2, "hybrid_frequency", .05),
    ("car_hacking", 4, "payload", .05),
)


def set_style():
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE, "axes.titlesize": 11.5, "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "lines.linewidth": 1.5, "savefig.bbox": None,
        "figure.facecolor": "white", "axes.facecolor": "white"})


def save(fig, output, name):
    fig.savefig(out_path(output, f"{name}.pdf"), bbox_inches=None)
    fig.savefig(out_path(output, f"{name}.png"), dpi=300, bbox_inches=None)
    plt.close(fig)


def dr_figure(data, output):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.55), sharey=True)
    fig.subplots_adjust(left=.155, right=.975, bottom=.18, top=.78, wspace=.16)
    rows = [r for r in data["comparison"] if r["variant"] == "original" and r["max_mean"] is not None]
    labels = [f"{DS_SHORT[r['dataset']]}: K{r['knob']}" for r in rows]
    for ax, variant, title in zip(axes, ("original", "normalized"), ("(a) Original DR", "(b) Group-normalized DR")):
        entries = [r for r in data["comparison"] if r["variant"] == variant and r["max_mean"] is not None]
        for offset, prefix, label, color, marker in ((-.13, "max", "Max over grid", BLUE, "o"), (.13, "endpoint", "Endpoint only", ORANGE, "s")):
            means = np.array([r[f"{prefix}_mean"] for r in entries])
            bounds = np.array([[r[f"{prefix}_ci_low"], r[f"{prefix}_ci_high"]] for r in entries])
            ax.errorbar(means, np.arange(len(rows)) + offset, xerr=np.array([means - bounds[:, 0], bounds[:, 1] - means]),
                fmt=marker, markersize=4.5, capsize=2.7, color=color, label=label, linewidth=1.25)
        ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1], xlabel="Diagonal ratio", title=title)
        ax.set_yticks(np.arange(len(rows)), labels)
        ax.grid(axis="x", alpha=.2)
        ax.set_ylim(len(rows) - .55, -.55)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.57, .98), ncol=2, frameon=False)
    fig.text(.57, .025, "Means and 95% Student-t intervals; 10 seeds per cell", ha="center", fontsize=FONT_SIZE)
    save(fig, output, "fig_dr_definition")


def predictive_figure(data, output):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.55))
    fig.subplots_adjust(left=.155, right=.98, bottom=.20, top=.79, wspace=.66)
    overall = {r["model"]: r for r in data["metrics"] if r["group"] == "overall"}
    models = ("archived_ridge", "zero", "training_median", "training_context_mean")
    labels = ("Ridge", "Zero", "Train median", "Context mean")
    ax = axes[0]
    values = [overall[m]["mae"] for m in models]
    ax.barh(range(4), values, color=[BLUE, ORANGE, "#999999", "#999999"], height=.57)
    for y, value in enumerate(values):
        ax.text(value + .001, y, f"{value:.4f}", va="center", fontsize=FONT_SIZE)
    ax.set(yticks=range(4), yticklabels=labels, xlim=(0, .063), xticks=[0, .02, .04, .06],
        xlabel="Mean absolute error", title="(a) Overall: 112 cells")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax = axes[1]
    datasets = ("car_hacking", "mirgu", "road")
    for offset, model, label, color in ((-.17, "archived_ridge", "Ridge", BLUE), (.17, "zero", "Zero", ORANGE)):
        entries = [next(r for r in data["metrics"] if r["group"] == "dataset" and r["stratum"] == ds and r["model"] == model) for ds in datasets]
        values = [r["mae"] for r in entries]
        positions = np.arange(3) + offset
        ax.barh(positions, values, color=color, height=.29, label=label)
        for y, value in zip(positions, values):
            ax.text(value + .001, y, f"{value:.4f}", va="center", fontsize=FONT_SIZE)
    ax.set(yticks=range(3), yticklabels=["CH (32)", "MIRGU (40)", "ROAD (40)"], xlim=(0, .066),
        xticks=[0, .02, .04, .06], xlabel="Mean absolute error", title="(b) By dataset")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.58, .99), ncol=2, frameon=False)
    fig.text(.56, .035, "Lower is better; cells are correlated, so no cell-level confidence intervals", ha="center", fontsize=FONT_SIZE)
    save(fig, output, "fig_predictive_baselines")


def envelope_figures(data, output):
    for dataset, knob, probe, threshold in ENVELOPE_CASES:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.60))
        fig.subplots_adjust(left=.105, right=.975, bottom=.18, top=.74, wspace=.32)
        name = f"fig_envelope_{DS_SHORT[dataset].lower()}_k{knob}_{probe}"
        curves = {c["source"]: c for c in data["curves"] if (c["dataset"], c["knob"], c["probe"]) == (dataset, knob, probe)}
        for ax, maximum, panel in zip(axes, (1, .25), ("(a) Full sampled range", "(b) Early-level detail")):
            ax.axhspan(-threshold, threshold, color="#777777", alpha=.09, zorder=0)
            ax.axhline(0, color="#555555", linewidth=.7, zorder=0)
            for sign in (-1, 1):
                ax.axhline(sign * threshold, color="#666666", linewidth=.9, linestyle=":")
            for source, color, marker, style, label in (
                ("main_grid", BLUE, "s", "--", "Coarse grid (n=10)"),
                ("archived_five_seed_fine_sweep", ORANGE, "o", "-", "Archived fine grid (n=5)"),
            ):
                curve = curves[source]
                points = curve["points"]
                levels = [p["level"] for p in points]
                delta = np.array([p["mean"] for p in points]) - points[0]["mean"]
                ax.plot(levels, delta, marker=marker, markersize=4.2, linestyle=style, color=color, label=label)
                envelope = next(e for e in data["envelopes"] if (e["dataset"], e["knob"], e["probe"], e["source"], e["threshold"]) == (dataset, knob, probe, source, threshold))
                boundary = envelope["boundary_level"]
                if boundary <= maximum:
                    ax.axvline(boundary, color=color, linewidth=.9, linestyle="--", alpha=.85)
                if maximum == .25:
                    ax.text(.97, .91 if source == "main_grid" else .79, f"{'Coarse' if source == 'main_grid' else 'Fine'} boundary: {boundary:.3f}",
                        transform=ax.transAxes, ha="right", va="top", color=color, fontsize=FONT_SIZE,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 1.5})
            ax.set(xlim=(0, maximum), xlabel="Knob level", title=panel)
            ax.set_xticks([0, .25, .5, .75, 1] if maximum == 1 else [0, .05, .10, .15, .20, .25])
            if maximum == .25:
                early = [p["mean"] - curve["points"][0]["mean"] for curve in curves.values() for p in curve["points"] if p["level"] <= maximum]
                low, high = min(early + [-threshold]), max(early + [threshold])
                ax.set_ylim(low - (high - low) * .12, high + (high - low) * .38)
            ax.grid(axis="x", alpha=.17)
        axes[0].set_ylabel("Change in ROC AUC")
        fig.suptitle(f"{DS_SHORT[dataset]}: K{knob} / {BASELINE_DISPLAY[probe]}   |   Absolute tolerance {threshold:.2f}", y=.985, fontsize=11.5)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, .915), ncol=2, frameon=False)
        fig.text(.55, .025, "Lines interpolate sampled means; boundaries do not guarantee a safe range", ha="center", fontsize=FONT_SIZE)
        save(fig, output, name)


def latex_tables(dr, predictive, envelopes, output):
    tables = []

    def make(name, caption, headings, rows, note):
        body = [r"\begin{table*}[!t]", r"\centering", r"\fontsize{10.5}{12.5}\selectfont",
            "\\caption{" + caption + "}", "\\label{tab:" + name + "}",
            "\\begin{tabular}{@{}" + "l" * len(headings) + "@{}}", r"\toprule",
            " & ".join(headings) + r" \\", r"\midrule"]
        body += [" & ".join(row) + r" \\" for row in rows]
        body += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{4pt}",
            r"\begin{minipage}{0.98\textwidth}\fontsize{10.5}{12.5}\selectfont " + note + r"\end{minipage}", r"\end{table*}"]
        out_path(output, f"{name}.tex").write_text("\n".join(body) + "\n", encoding="utf-8")
        tables.append(name)

    rows = []
    for r in dr["comparison"]:
        if r["variant"] == "original" and r["max_mean"] is not None:
            rows.append([f"{DS_SHORT[r['dataset']]} / K{r['knob']}", f"{r['max_mean']:.4f} [{r['max_ci_low']:.4f}, {r['max_ci_high']:.4f}]",
                f"{r['endpoint_mean']:.4f} [{r['endpoint_ci_low']:.4f}, {r['endpoint_ci_high']:.4f}]"])
    make("table_dr_definition", "DR sensitivity to the selected response amplitude.", ["Dataset / knob", "Max over grid [95\\% CI]", "Endpoint [95\\% CI]"], rows,
        "All six computable cells retain 10 seeds under both definitions. Confidence intervals use the original Student-t estimator. Near-random gates and target mappings are unchanged; unavailable cells are omitted. Group-normalized and weighted values are supplied in the machine-readable results.")
    labels = {"archived_ridge": "Archived ridge", "zero": "Zero delta", "training_median": "Training median", "training_context_mean": "Training context mean"}
    make("table_predictive_baselines", "Held-out prediction compared with training-only baselines.", ["Predictor", "MAE", "MAE minus zero"],
        [[labels[r["model"]], f"{r['mae']:.6f}", f"{r['mae_minus_zero']:+.6f}"] for r in predictive["metrics"] if r["group"] == "overall"],
        "The archived ridge and held-out split are unchanged: 448 training and 112 held-out cells. Baselines use no held-out targets. Lower MAE is better. Cells share datasets, probes and levels; this descriptive table does not use independent-cell significance tests.")
    rows = []
    for dataset, knob, probe, threshold in ENVELOPE_CASES:
        items = [next(e for e in envelopes["envelopes"] if (e["dataset"], e["knob"], e["probe"], e["source"], e["threshold"]) == (dataset, knob, probe, source, threshold)) for source in ("main_grid", "archived_five_seed_fine_sweep")]
        rows.append([f"{DS_SHORT[dataset]} / K{knob} / {BASELINE_DISPLAY[probe]}", f"{threshold:.2f}", f"{items[0]['boundary_level']:.4f}", f"{items[1]['boundary_level']:.4f}"])
    make("table_envelope_boundaries", "Illustrative first-contiguous absolute-deviation boundaries.", ["Dataset / knob / probe", "Tolerance", "Coarse (10)", "Fine (5)"], rows,
        "Both columns interpolate their own sampled mean curve and baseline; neither is a safety bound. The fine grid is the archived five-seed sweep, not a new ten-seed experiment. HybridFrequencyIDS is a reference probe, not K2's predefined DR target. Full brackets and later accepted intervals are in the source JSON.")
    preview = [r"\documentclass[10pt]{article}", r"\usepackage[paperwidth=7.16in,paperheight=4.6in,margin=0.25in]{geometry}",
        r"\usepackage{booktabs}", r"\usepackage{mathptmx}", r"\pagestyle{empty}",
        r"\makeatletter\setlength{\@fptop}{0pt}\setlength{\@dblfptop}{0pt}\long\def\@makecaption#1#2{\vskip\abovecaptionskip{\fontsize{10.5}{12.5}\selectfont #1: #2\par}\vskip\belowcaptionskip}\makeatother",
        r"\begin{document}"]
    for i, name in enumerate(tables):
        preview += ([r"\clearpage"] if i else []) + ["\\input{" + name + ".tex}"]
    preview += [r"\end{document}"]
    path = out_path(output, "table_preview.tex")
    path.write_text("\n".join(preview), encoding="utf-8")
    engine = shutil.which("pdflatex")
    if engine is None:
        raise RuntimeError("pdflatex is required to visually verify the exported tables")
    run = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error", path.name], cwd=guard_write(output), capture_output=True, text=True)
    out_path(output, "table_compile.log").write_text(run.stdout + run.stderr, encoding="utf-8")
    if run.returncode:
        raise RuntimeError("Table compilation failed; see table_compile.log")
    if "Overfull" in run.stdout:
        raise RuntimeError("Table text overflows; revise the unscaled layout before delivery")


def inspect_pdfs(output):
    """Check dimensions, actual text point sizes, embedded fonts and bounds."""
    reports = []
    poppler = shutil.which("pdftoppm")
    output = guard_write(output)  # render_*.png / poppler_*.png are written next to the PDFs
    for path in sorted(output.glob("*.pdf")):
        doc = fitz.open(path)
        page_reports = []
        for number, page in enumerate(doc):
            spans = [s for block in page.get_text("dict")["blocks"] if "lines" in block for line in block["lines"] for s in line["spans"] if s["text"].strip()]
            fonts = [{"name": f[3], "type": f[2], "embedded_bytes": len(doc.extract_font(f[0])[3])} for f in page.get_fonts(full=True)]
            clipped = [s["text"] for s in spans if not (page.rect + (-.2, -.2, .2, .2)).contains(fitz.Rect(s["bbox"]))]
            result = {"page": number + 1, "width_in": page.rect.width / 72, "height_in": page.rect.height / 72,
                "minimum_text_pt": min(s["size"] for s in spans), "fonts": fonts, "clipped_text": clipped,
                "raster_images": len(page.get_images()), "text_spans": len(spans)}
            assert abs(result["width_in"] - WIDTH) < .002, result
            assert result["minimum_text_pt"] >= 10, result
            assert all(f["embedded_bytes"] > 0 for f in fonts), result
            assert not clipped, result
            assert result["raster_images"] == 0, "Plots/tables should remain vector"
            page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(out_path(output, f"render_{path.stem}_{number + 1}.png"))
            page_reports.append(result)
        if poppler:
            subprocess.run([poppler, "-r", "144", "-png", str(path), str(output / f"poppler_{path.stem}")], check=True, capture_output=True)
        reports.append({"file": path.name, "pages": page_reports, "visual_review": "pending", "preferred_width_in": WIDTH})
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_OUTPUT,
                        help="reanalysis result folder to read (default: archived campaign, read-only)")
    parser.add_argument("--output", type=Path, default=None,
                        help="figure folder (default: new outputs/runs/plot_reanalysis_<ts>/)")
    args = parser.parse_args(argv)
    output = default_out_dir("plot_reanalysis", args.output)
    sources = {name: args.source / name for name in ("dr_comparison.json", "predictive_comparison.json", "envelope_reanalysis.json")}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
    dr, predictive, envelopes = (read_json(path) for path in sources.values())
    set_style()
    dr_figure(dr, output)
    predictive_figure(predictive, output)
    envelope_figures(envelopes, output)
    latex_tables(dr, predictive, envelopes, output)
    reports = inspect_pdfs(output)
    assert hashes == {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
    write_json(output / "figure_qa.json", {"source_sha256": hashes, "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "minimum_required_font_pt": 10, "no_bbox_crop": True, "source_results_unchanged": True, "pdfs": reports})
    print(json.dumps({"output": str(output), "pdfs": len(reports), "pages": sum(len(r["pages"]) for r in reports), "automated_checks": "passed", "visual_review": "pending"}))


if __name__ == "__main__":
    main()
