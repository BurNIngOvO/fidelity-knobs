"""Unscaled LaTeX tables, using the already reviewed campaign preview template.

The template is read from the archived campaign; tables, the preview and the
compile log are written to the caller's (validated) output folder.
"""
from pathlib import Path
import shutil
import subprocess

from step3.constants import BASELINE_DISPLAY, DATASET_NAMES
from step3.revision_followup.common import CAMPAIGN_ROOT
from core.paths import guard_write, out_path  # audit 2026-09-24, Phase 1.3


def ptext(cell, key="p_t_bh"):
    value = cell.get(key)
    return "--" if value is None else (r"$<$.001" if value < .001 else f"{value:.3f}")


def effect(cell):
    if cell["test_status"] == "deterministic":
        return f"{cell['mean_delta']:+.4f} (constant)"
    return f"{cell['mean_delta']:+.4f} [{cell['ci95_lo']:+.4f}, {cell['ci95_hi']:+.4f}]"


def write_tables(data, output):
    output = guard_write(output)  # pdflatex also writes its .pdf/.aux/.log here
    cells, names = data["cells"], []
    def table(name, caption, headings, rows, note):
        body = [r"\begin{table*}[!t]", r"\centering\fontsize{10.5}{12.5}\selectfont",
            r"\setlength{\tabcolsep}{4pt}", "\\caption{" + caption + "}",
            "\\begin{tabular}{@{}" + "l"*len(headings) + "@{}}", r"\toprule",
            " & ".join(headings) + r" \\", r"\midrule"]
        body += [" & ".join(row) + r" \\" for row in rows]
        body += [r"\bottomrule\end{tabular}\par\vspace{4pt}",
            r"\begin{minipage}{.98\textwidth}\fontsize{10.5}{12.5}\selectfont " + note + r"\end{minipage}", r"\end{table*}"]
        out_path(output, f"{name}.tex").write_text("\n".join(body)+"\n", encoding="utf-8")
        names.append(name)
    note = (f"Paired effects over {len(data['seeds'])} seeds on the archived primary split. "
        r"Intervals are 95\% Student-t intervals for nonconstant differences. Constant effects have no inferential interval or p-value. "
        "BH q uses all declared contrasts, levels and probes within this stage and dataset. Seeds are not independent recordings. ")
    if data["stage"] == "duration":
        for knob in sorted({c["knob"] for c in cells}):
            rows = []
            for probe in dict.fromkeys(c["probe"] for c in cells):
                for level in sorted({c["level"] for c in cells}):
                    selected = {c["contrast"]: c for c in cells if (c["knob"], c["probe"], c["level"]) == (knob, probe, level)}
                    recovery = selected["duration_normalized-operator"]
                    rows.append([BASELINE_DISPLAY[probe], f"{level:g}",
                        *[f"{selected[v+'-original']['mean_delta']:+.4f}" for v in ("operator", "duration_only", "duration_normalized")],
                        effect(recovery), ptext(recovery)])
            table(f"table_duration_K{knob}", f"{DATASET_NAMES[data['dataset']]} K{knob}: duration controls with epoch-origin restoration.",
                ["Probe", "Level", "Operator", "Stretch", "Restored", "Recovery [95\\% CI]", "BH q"], rows,
                note + "Operator, stretch and restored columns are AUC changes from original training. Recovery is restored minus operator. "
                "Adding back the epoch origin can create additional zero gaps; relative-origin sensitivity is reported separately. "
                "These controls do not eliminate clipping or identify a pure causal mechanism.")
    else:
        for contrast, label in (("interaction_AB", "A then B"), ("interaction_BA", "B then A"), ("order_AB-minus-BA", "Order difference")):
            rows = [[BASELINE_DISPLAY[c["probe"]], f"{c['level']:g}", effect(c), ptext(c), ptext(c, "tost_p_holm")]
                    for c in cells if c["contrast"] == contrast]
            table("table_"+contrast.replace("-", "_"), f"{DATASET_NAMES[data['dataset']]}, {cells[0]['pair']}: {label}.",
                  ["Probe", "Level", "Effect [95\\% CI]", "BH q", "Holm TOST p"], rows,
                  note + "Positive interaction means greater-than-additive AUC damage. Order difference is AUC(AB) minus AUC(BA). "
                  "Equivalence uses a 0.005 AUC margin and requires Holm-adjusted TOST; nonsignificance alone is inconclusive.")
    template = CAMPAIGN_ROOT / "01_reanalysis/figures/table_preview.tex"
    preamble = template.read_text(encoding="utf-8").split(r"\begin{document}")[0]
    preview = preamble.replace("paperheight=4.6in", "paperheight=5.2in") + "\n\\begin{document}\n"
    preview += "\n\\clearpage\n".join("\\input{"+name+".tex}" for name in names)
    preview += "\n\\end{document}\n"
    out_path(output, "table_preview.tex").write_text(preview, encoding="utf-8")
    engine = shutil.which("pdflatex")
    if not engine:
        raise RuntimeError("pdflatex required for table layout verification")
    run = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error", "table_preview.tex"], cwd=output, capture_output=True, text=True)
    out_path(output, "table_compile.log").write_text(run.stdout+run.stderr, encoding="utf-8")
    if run.returncode or "Overfull" in run.stdout:
        raise RuntimeError(f"Review table_compile.log before delivery: {output}")
