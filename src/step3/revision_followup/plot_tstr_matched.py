"""Fixed-size TSTR figures and complete tables from the finished matched run.

Run with: python -B -m src.step3.revision_followup.plot_tstr_matched
The shared revision style and PDF inspection routines are reused unchanged.
--root is the completed matched run to read (analysis_corrected.json; default: the
archived campaign, read-only). Figures, tables and figure_qa.json go to --output
(default: a new outputs/runs/plot_tstr_matched_<timestamp>/ folder).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib.pyplot as plt
import numpy as np

from .plot_reanalysis import set_style, save, inspect_pdfs, WIDTH, FONT_SIZE
from .tstr_review import DEFAULT_ROOT, LEGACY_MAIN
from .tstr_matched import file_hash
from step3.constants import BASELINE_DISPLAY
from step3.summarise_tstr_campaign import PROBE_ORDER
from core.paths import default_out_dir, guard_write, out_path  # audit 2026-09-24, Phase 1.3

COLORS = {"Archived": "#777777", "Matched": "#0072B2"}
VARIANTS = ("real_trtr", "T0P0", "T1P0", "T0P1", "T1P1", "T1P1_coherent")
LABELS = ("TRTR", "T0P0", "T1P0", "T0P1", "T1P1", "Coherent")
EFFECT_LABELS = {"E_T": "Temporal main effect", "E_P": "Payload main effect",
                 "E_TP": "Temporal-payload interaction", "C_coherence": "Coherence contrast"}


def point_with_interval(ax, estimate, y, label, marker):
    """Constant seed effects are points only; no effective confidence interval."""
    mean = estimate["mean"]
    ci = estimate.get("ci95")
    if estimate.get("sd") is not None and estimate["sd"] > 0 and ci is not None:
        ax.errorbar(mean, y, xerr=[[max(0, mean - ci[0])], [max(0, ci[1] - mean)]],
                    fmt=marker, markersize=5, capsize=3, linewidth=1.2,
                    color=COLORS[label], label=label)
    else:
        ax.plot(mean, y, marker, markersize=5, color=COLORS[label], label=label)


def cell_heatmap(run, output):
    analysis = run["analysis"]["macro"]
    values = np.array([[analysis[name]["cell_means"][cell] for cell in VARIANTS]
                       for name in PROBE_ORDER])
    fig, ax = plt.subplots(figsize=(WIDTH, 4.8))
    fig.subplots_adjust(left=.285, right=.90, bottom=.19, top=.87)
    matrix = ax.pcolormesh(values, vmin=.4, vmax=1., cmap="Blues", rasterized=False,
                           edgecolors="white", linewidth=.4)
    ax.set_ylim(len(PROBE_ORDER), 0)
    ax.set_xticks(np.arange(len(VARIANTS)) + .5, ("TRTR", "T0P0", "T1P0", "T0P1", "T1P1", "T1P1\ncoherent"))
    ax.set_yticks(np.arange(len(PROBE_ORDER)) + .5, [BASELINE_DISPLAY[name] for name in PROBE_ORDER])
    ax.tick_params(axis="both", length=0, pad=5)
    for row, column in np.ndindex(values.shape):
        value = values[row, column]
        rgb = np.array(matrix.cmap(matrix.norm(value))[:3])
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        luminance = float(linear @ np.array([.2126, .7152, .0722]))
        ax.text(column + .5, row + .5, f"{value:.3f}", ha="center", va="center",
                fontsize=FONT_SIZE, color="black" if luminance > .179 else "white")
    color_ax = fig.add_axes([.925, .265, .024, .49])
    colorbar = fig.colorbar(matrix, cax=color_ax, ticks=[.4, .6, .8, 1.])
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    fig.suptitle("Matched-stream TSTR: macro AUC", x=.58, y=.965, fontsize=11.5)
    fig.text(.58, .10, "Cell means over 10 seeds; fixed chronological split", ha="center", fontsize=FONT_SIZE)
    fig.text(.58, .055, "At fixed T, payload variants share timestamps, IDs and seams", ha="center", fontsize=FONT_SIZE)
    save(fig, output, "fig_tstr_cell_means")


def contrast_comparison(run, legacy, output):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.75))
    fig.subplots_adjust(left=.19, right=.97, bottom=.29, top=.77, wspace=.85)
    cases = [
        [("timing_gmm", "E_T", "TimingGMM\ntemporal"),
         ("sequence", "E_T", "Sequence\ntemporal"),
         ("payload", "E_P", "PayloadIDS\npayload"),
         ("payload_pct", "E_P", "PayloadPct\npayload"),
         ("hybrid_payload", "E_P", "HybridPayload\npayload")],
        [("sequence", "E_P", "Payload"), ("sequence", "E_TP", "Interaction"),
         ("sequence", "C_coherence", "Coherence")],
    ]
    for panel, (ax, entries) in enumerate(zip(axes, cases)):
        for position, (probe, contrast, label) in enumerate(entries):
            for offset, name, data, marker in ((-.12, "Archived", legacy, "o"),
                                              (.12, "Matched", run, "s")):
                point_with_interval(ax, data["analysis"]["macro"][probe][contrast],
                                    position + offset, name, marker)
        ax.set_yticks(range(len(entries)), [row[2] for row in entries])
        ax.set_ylim(len(entries) - .5, -.5)
        ax.axvline(0, color="#444444", linewidth=.7, zorder=0)
        ax.grid(axis="x", alpha=.18)
        ax.set_xlabel("Change in macro AUC")
        ax.set_title("(a) On-target main effects" if panel == 0 else "(b) Sequence off-target")
    axes[0].set_xlim(-.03, .46)
    axes[0].set_xticks([0, .2, .4])
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper center", bbox_to_anchor=(.58, .98),
               frameon=False, ncol=2)
    fig.text(.54, .105, "10 paired seeds per run; 95% Student-t intervals when variance is nonzero", ha="center", fontsize=FONT_SIZE)
    fig.text(.54, .055, "Constant contrasts: points only. Archived-to-matched comparison is descriptive.", ha="center", fontsize=FONT_SIZE)
    save(fig, output, "fig_tstr_matched_contrasts")


def export_table(output, name, title, headings, rows, widths, note):
    """Export a full-size vector table, plus editable LaTeX with the same content."""
    fig, ax = plt.subplots(figsize=(WIDTH, 4.65))
    ax.axis("off")
    fig.subplots_adjust(left=.025, right=.975, bottom=.18, top=.87)
    table = ax.table(cellText=rows, colLabels=headings, colWidths=widths,
                     cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(FONT_SIZE)
    for (row, column), cell in table.get_celld().items():
        cell.PAD = .04
        cell.visible_edges = "B" if row in (0, len(rows)) else ""
        cell.set_edgecolor("#444444")
        cell.set_linewidth(.65)
        if row == 0:
            cell.get_text().set_weight("bold")
    fig.suptitle(title, y=.965, fontsize=11.5)
    fig.text(.04, .07, note, fontsize=FONT_SIZE, ha="left", va="center")
    save(fig, output, name)
    escape = lambda value: str(value).replace("%", r"\%").replace("_", r"\_")
    body = [r"\begin{table*}[!t]", r"\centering", r"\fontsize{10.5}{12.5}\selectfont",
            "\\caption{" + escape(title) + "}", "\\label{tab:" + name.replace("_", "-") + "}",
            "\\begin{tabular}{@{}" + "l" * len(headings) + "@{}}", r"\toprule",
            " & ".join(map(escape, headings)) + r" \\", r"\midrule"]
    body += [" & ".join(map(escape, row)) + r" \\" for row in rows]
    body += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{4pt}",
             r"\begin{minipage}{0.98\textwidth}\fontsize{10.5}{12.5}\selectfont "
             + escape(note.replace("\n", " ")) + r"\end{minipage}", r"\end{table*}"]
    out_path(output, f"{name}.tex").write_text("\n".join(body) + "\n", encoding="utf-8")


def format_effect(value):
    """Keep genuinely nonzero small effects visible without widening the table."""
    if 0 < abs(value) < .00005:
        return f"{value:+.1e}".replace("e-0", "e-").replace("e+0", "e+")
    return f"{value:+.4f}"


def full_tables(run, output):
    analysis = run["analysis"]["macro"]
    rows = [[BASELINE_DISPLAY[probe]] + [f"{analysis[probe]['cell_means'][cell]:.4f}" for cell in VARIANTS]
            for probe in PROBE_ORDER]
    export_table(output, "table_tstr_cells", "Matched-stream TSTR: complete cell means",
                 ["Probe", *LABELS], rows, [.28, *([.12] * 6)],
                 "Macro AUC over four attacks; 10 seeds per cell. Coherent = T1P1 with source payloads.\n"
                 "TRTR is the real-training reference. All synthetic cells use train-only exact permutations.")
    statuses = {"significant": "Significant", "equivalent": "Equivalent", "inconclusive": "Inconclusive",
                "significant-within-δ": "Signif. + equiv."}
    for contrast, label in EFFECT_LABELS.items():
        rows = []
        for probe in PROBE_ORDER:
            value = analysis[probe][contrast]
            constant = value.get("sd") == 0
            interval = ("--" if constant or not value.get("ci95") else
                        f"[{format_effect(value['ci95'][0])}, {format_effect(value['ci95'][1])}]")
            p = value.get("p_t_bh")
            tost = value.get("tost_holm", {}).get("0.005")
            status = "Constant" if constant else statuses.get(value.get("conclusion"), "Descriptive")
            rows.append([BASELINE_DISPLAY[probe], format_effect(value['mean']), interval,
                         "--" if p is None else f"{p:.3g}",
                         "--" if tost is None else f"{tost:.3g}", status])
        export_table(output, f"table_tstr_{contrast}", f"Matched-stream TSTR: {label.lower()}",
                     ["Probe", "Mean", "95% CI", "BH p", "TOST p", "Status"], rows,
                     [.27, .095, .235, .09, .09, .22],
                     "Paired seed contrasts (n=10); TOST p uses Holm adjustment and margin 0.005 AUC.\n"
                     "Weak probes are descriptive only; constants have no inferential CI or p value.")


def compile_editable_tables(output):
    """Also inspect the actual LaTeX exports, without shrinking their typography."""
    names = ["table_tstr_cells", *[f"table_tstr_{contrast}" for contrast in EFFECT_LABELS]]
    source = [r"\documentclass[10pt]{article}",
              r"\usepackage[paperwidth=7.16in,paperheight=5.3in,margin=0.25in]{geometry}",
              r"\usepackage{booktabs,mathptmx}", r"\pagestyle{empty}",
              r"\makeatletter\setlength{\@fptop}{0pt}\setlength{\@dblfptop}{0pt}\long\def\@makecaption#1#2{\vskip\abovecaptionskip{\fontsize{10.5}{12.5}\selectfont #1: #2\par}\vskip\belowcaptionskip}\makeatother",
              r"\begin{document}"]
    for index, name in enumerate(names):
        source += ([r"\clearpage"] if index else []) + ["\\input{" + name + ".tex}"]
    source += [r"\end{document}"]
    path = out_path(output, "table_tstr_latex_preview.tex")
    path.write_text("\n".join(source) + "\n", encoding="utf-8")
    engine = shutil.which("pdflatex")
    if engine is None:
        raise RuntimeError("pdflatex is required to review the editable table exports")
    process = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error", path.name],
                              cwd=guard_write(output), capture_output=True, text=True)
    out_path(output, "table_compile.log").write_text(process.stdout + process.stderr, encoding="utf-8")
    if process.returncode or "Overfull" in process.stdout:
        raise RuntimeError("LaTeX table compilation or width check failed; inspect table_compile.log")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="completed matched run holding analysis_corrected.json (default: archived campaign, read-only)")
    parser.add_argument("--legacy-main", type=Path, default=LEGACY_MAIN)
    parser.add_argument("--output", type=Path, default=None,
                        help="figure folder (default: new outputs/runs/plot_tstr_matched_<ts>/)")
    args = parser.parse_args(argv)
    source = args.root / "analysis_corrected.json"
    run = json.loads(source.read_text(encoding="utf-8"))
    legacy = json.loads(args.legacy_main.read_text(encoding="utf-8"))
    if len(run["records"]) != 60:
        raise ValueError("Complete n=10 matched campaign is required for final exports")
    output = default_out_dir("plot_tstr_matched", args.output)
    hashes = {str(path): file_hash(path) for path in (source, args.legacy_main)}
    set_style()
    cell_heatmap(run, output)
    contrast_comparison(run, legacy, output)
    full_tables(run, output)
    compile_editable_tables(output)
    reports = inspect_pdfs(output)
    assert hashes == {str(path): file_hash(path) for path in (source, args.legacy_main)}
    qa = {"source_sha256": hashes, "code_sha256": file_hash(__file__),
          "shared_style_sha256": file_hash(Path(__file__).with_name("plot_reanalysis.py")),
          "minimum_required_font_pt": 10,
          "no_bbox_crop": True, "source_results_unchanged": True, "pdfs": reports,
          "constant_contrasts_have_no_interval": True, "visual_review": "pending"}
    out_path(output, "figure_qa.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "pdfs": len(reports), "automated_checks": "passed",
                      "visual_review": "pending"}))


if __name__ == "__main__":
    main()
