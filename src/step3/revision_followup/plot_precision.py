"""Relative-origin duration figures and all precision sensitivity contrasts.

Reuses duration plot geometry, paired interval drawing, typography, PDF QA,
LaTeX preamble and numerical formatting from the existing campaign modules.

Reads <root>/02_duration/<dataset>/results.json (paired references) and
<precision-root>/<dataset>/results.json (default: the archived
02_duration/precision_sensitivity folder); both are read-only. Figures, tables and
figure_qa.json go to --output (default: a new outputs/runs/plot_precision_<timestamp>/
folder, as <dataset>/figures/).
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from step3.constants import BASELINE_COLORS, BASELINE_DISPLAY, DATASET_NAMES
from step3.revision_followup.common import CAMPAIGN_ROOT, file_hash, write_json
from step3.revision_followup.plot_controls import draw_duration, interval, MARKERS, SHORT
from step3.revision_followup.plot_reanalysis import set_style, save, inspect_pdfs, WIDTH
from step3.revision_followup.control_tables import effect, ptext
from core.paths import default_out_dir, guard_write, out_path  # audit 2026-09-24, Phase 1.3


def draw_precision(data, output):
    cells = data["cells"]
    levels = sorted({c["level"] for c in cells})
    knobs = sorted({c["knob"] for c in cells})
    probes = list(dict.fromkeys(c["probe"] for c in cells))
    fig, axes = plt.subplots(1, len(levels), figsize=(WIDTH, 3.8), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.13, right=.98, bottom=.21, top=.72, wspace=.18)
    for ax, level in zip(axes[0], levels):
        ax.axhspan(-.005, .005, color="#dddddd", zorder=0)
        ax.axhline(0, color="#555555", linewidth=.8)
        for pi, probe in enumerate(probes):
            for ki, knob in enumerate(knobs):
                cell = next(c for c in cells if (c["level"], c["probe"], c["knob"], c["contrast"]) ==
                            (level, probe, knob, "relative-epoch"))
                interval(ax, cell, ki + (pi-(len(probes)-1)/2)*.16,
                         BASELINE_COLORS[probe], MARKERS[pi], BASELINE_DISPLAY[probe] if ki == 0 else None)
        ax.set(xticks=range(len(knobs)), xticklabels=[f"K{k}" for k in knobs],
               title=f"{SHORT[data['dataset']]}: level {level:g}", xlim=(-.45, len(knobs)-.55))
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("AUC(relative) - AUC(epoch origin)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(.55, .99), frameon=False)
    fig.text(.55, .075, "Both conditions restore duration; relative origin preserves the operator zero mask", ha="center", fontsize=10)
    fig.text(.55, .022, f"n = {len(data['seeds'])}; paired 95% CI; constants: means only; gray band: +/-0.005", ha="center", fontsize=10)
    save(fig, output, f"fig_precision_{data['dataset']}")


def write_tables(data, output):
    output = guard_write(output)  # pdflatex also writes its .pdf/.aux/.log here
    names = []
    for contrast, title in (("relative-original", "Relative-origin restored minus original"),
                            ("relative-operator", "Relative-origin restored minus operator"),
                            ("relative-epoch", "Relative-origin restored minus epoch-origin restored")):
        name = "table_" + contrast.replace("-", "_")
        names.append(name)
        lines = [r"\begin{table*}[!t]", r"\centering\fontsize{10.5}{12.5}\selectfont",
            r"\setlength{\tabcolsep}{4pt}", "\\caption{" + DATASET_NAMES[data["dataset"]] + ": " + title + ".}",
            r"\begin{tabular}{@{}llllll@{}}\toprule",
            r"Probe & Knob/level & Effect [95\% CI] & BH q & Holm TOST p & Decision \\\midrule"]
        labels = {"significant": "difference", "equivalent": "equivalent", "inconclusive": "inconclusive",
                  "significant-within-δ": "small effect", "deterministic": "constant"}
        for cell in data["cells"]:
            if cell["contrast"] != contrast:
                continue
            decision = "constant" if cell["test_status"] == "deterministic" else labels.get(cell["conclusion"], cell["conclusion"])
            lines.append(" & ".join([BASELINE_DISPLAY[cell["probe"]], f"K{cell['knob']}/{cell['level']:g}",
                effect(cell), ptext(cell), ptext(cell, "tost_p_holm"), decision]) + r" \\")
        lines += [r"\bottomrule\end{tabular}\par\vspace{4pt}",
            r"\begin{minipage}{.98\textwidth}\fontsize{10.5}{12.5}\selectfont " +
            f"Post-hoc numerical sensitivity; {len(data['seeds'])} paired seeds on the same primary split. " +
            r"Intervals are unadjusted 95\% Student-t intervals. BH and Holm families include all three contrasts, probes, knobs and levels within this dataset. " +
            r"TOST margin: 0.005 AUC. Constants have no inferential interval or p-value. Display rounds effects to four decimals; tests use unrounded values. " +
            r"The relative origin removes additional normalization rounding, not rounding already present in the operator. Seeds are not independent recordings.\end{minipage}", r"\end{table*}"]
        out_path(output, f"{name}.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
    preamble = (CAMPAIGN_ROOT / "01_reanalysis/figures/table_preview.tex").read_text(encoding="utf-8").split(r"\begin{document}")[0]
    preview = preamble.replace("paperheight=4.6in", "paperheight=5.2in") + "\n\\begin{document}\n"
    preview += "\n\\clearpage\n".join("\\input{"+name+".tex}" for name in names) + "\n\\end{document}\n"
    out_path(output, "table_preview.tex").write_text(preview, encoding="utf-8")
    engine = shutil.which("pdflatex")
    if not engine:
        raise RuntimeError("pdflatex required")
    run = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error", "table_preview.tex"], cwd=output, capture_output=True, text=True)
    out_path(output, "table_compile.log").write_text(run.stdout+run.stderr, encoding="utf-8")
    if run.returncode or "Overfull" in run.stdout:
        raise RuntimeError(f"Review table_compile.log before delivery: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CAMPAIGN_ROOT,
                        help="campaign folder holding 02_duration/<dataset>/results.json (default: archived campaign, read-only)")
    parser.add_argument("--precision-root", type=Path, default=None,
                        help="folder holding <dataset>/results.json from precision_controls (default: <root>/02_duration/precision_sensitivity)")
    parser.add_argument("--output", type=Path, default=None,
                        help="figure root (default: new outputs/runs/plot_precision_<ts>/)")
    parser.add_argument("--datasets", nargs="+", default=["car_hacking", "mirgu", "road"])
    args = parser.parse_args()
    precision_root = args.precision_root or args.root / "02_duration/precision_sensitivity"
    out_dir = default_out_dir("plot_precision", args.output)
    set_style()
    for name in args.datasets:
        parent = args.root / "02_duration" / name / "results.json"
        path = precision_root / name / "results.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        original = json.loads(parent.read_text(encoding="utf-8"))
        corrected = copy.deepcopy(original)
        # Original/operator/stretch remain the current-campaign paired references.
        # Replace restored points/intervals only; tables below use new BH families.
        mapping = {"duration_normalized-original": "relative-original",
                   "duration_normalized-operator": "relative-operator"}
        for index, cell in enumerate(corrected["cells"]):
            if cell["contrast"] in mapping:
                replacement = next(c for c in data["cells"] if c["contrast"] == mapping[cell["contrast"]]
                    and all(c[k] == cell[k] for k in ("knob", "level", "probe")))
                corrected["cells"][index] = {**replacement, "contrast": cell["contrast"]}
        output = out_path(out_dir, name, "figures")
        output.mkdir(exist_ok=True)
        draw_duration(corrected, output, restored_label="Restored\n(relative time)")
        draw_precision(data, output)
        write_tables(data, output)
        qa = inspect_pdfs(output)
        for item in qa:
            item.update(source_results_sha256=file_hash(path), paired_reference_sha256=file_hash(parent),
                plot_sources={str(p): file_hash(p) for p in [Path(__file__), Path(__file__).with_name("plot_controls.py"),
                    Path(__file__).with_name("plot_reanalysis.py"), Path(__file__).with_name("control_tables.py")]},
                interpretation="Duration-restored points use relative origin; original/operator/stretch from verified same-campaign parent. Precision contrast is relative minus epoch-origin restored.")
        write_json(output / "figure_qa.json", qa)


if __name__ == "__main__":
    main()
