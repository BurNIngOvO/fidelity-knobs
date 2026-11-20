"""Small LaTeX-table readers used by the manuscript verifier, the paper-assets check tool and the
tests: data rows of a tabular, the caption and the footnote, with Overleaf change markup stripped."""
import re

CUM = re.compile(r"\\CumAdded\{([^{}]*)\}")   # Overleaf change markup: \CumAdded{words} -> words


def strip_markup(tex):
    prev = None
    while prev != tex:
        prev, tex = tex, CUM.sub(r"\1", tex)
    return tex


def tabular_rows(tex):
    """Every data row inside \\begin{tabular}...\\end{tabular}: list of cell strings (whitespace-normalised)."""
    rows, inside = [], False
    for line in strip_markup(tex).splitlines():
        t = line.strip()
        if t.startswith("\\begin{tabular}"):
            inside = True
            continue
        if t.startswith("\\end{tabular}"):
            inside = False
            continue
        if inside and "&" in t and t.endswith("\\\\"):
            rows.append([re.sub(r"\s+", " ", c.strip()) for c in t[:-2].split("&")])
    return rows


def _balanced(tex, macro):
    i = tex.find(macro + "{")
    if i < 0:
        return ""
    depth, j = 0, i + len(macro)
    while j < len(tex):
        if tex[j] == "{":
            depth += 1
        elif tex[j] == "}":
            depth -= 1
            if depth == 0:
                return tex[i + len(macro) + 1:j]
        j += 1
    return ""


def caption_of(tex):
    return re.sub(r"\s+", " ", _balanced(strip_markup(tex), "\\caption")).strip()


def footnote_of(tex):
    tex = strip_markup(tex)
    lines = [ln.strip() for ln in tex.splitlines() if "\\footnotesize" in ln]
    if not lines:
        return ""
    s = " ".join(lines).replace("{\\footnotesize", "").replace("\\footnotesize", "")
    s = re.sub(r"\}\s*$", "", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def compare_rows(gen_tex, ref_tex):
    """[(row, col, generated, reference)] for every differing cell (row-count differences included)."""
    g_rows, r_rows = tabular_rows(gen_tex), tabular_rows(ref_tex)
    out = []
    for i in range(max(len(g_rows), len(r_rows))):
        g = g_rows[i] if i < len(g_rows) else None
        r = r_rows[i] if i < len(r_rows) else None
        if g is None or r is None or len(g) != len(r):
            out.append((i, None, g, r))
            continue
        for j, (x, y) in enumerate(zip(g, r)):
            if x != y:
                out.append((i, j, x, y))
    return out
