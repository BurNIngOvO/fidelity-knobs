# -*- coding: utf-8 -*-
"""Paper figures of the 2026-09 revision (Figs. 1, 4, 5, 6 and 7 of the TVT manuscript).

Output files: ``fig2_feature_masking_k1``, ``fig5_k2_frequency_cross_dataset``,
``fig3_payload_spectrum_k4``, ``fig4_category_confound_k4``, ``fig6_road_paradox`` (PDF + PNG).
The file names predate the current figure numbering; they are the names ``\\includegraphics``
expects in ``main.tex`` (Overleaf snapshot 2026-09-23, all five at ``width=\\columnwidth``).

Adopted from the verified redraw
``reviewmodification/overleaf_2026-09-18/figures_regenerated/regenerate_figures_2026-09-18.py``
(change plan 2026-09-24, Phase 3.2).  Plot code, geometry, colours and texts are unchanged;
three things differ:

* explicit inputs (``--results DS=PATH``, default: the archived ``outputs/<ds>/step3_v4`` grids)
  and run-folder outputs (``--out-dir``, default: a new ``outputs/runs/paper_figures_2026_09_<ts>/``);
* every annotation is printed from the plotted data -- the redraw still typed the three Fig. 1
  deltas ("ΔAUC ≈ 0", "−0.331", "−0.465"); here they come from the same arrays that are drawn;
* ``provenance.json`` records the input, code and output hashes, the environment and every plotted
  value; ``--compare-to PROVENANCE`` diffs the plotted values against a reference file (for example
  the 2026-09-18 ``provenance.json``) and exits non-zero on any difference.

Design (from the redraw): printed column width (3.5 in), all text >= 8 pt at that width, legends
outside the data area, canonical probe and dataset names, no hard-coded findings.

Usage:
    python src/step3/paper_figures_2026_09.py [--out-dir DIR] [--results car_hacking=PATH ...]
                                              [--compare-to provenance.json] [--atol 1e-9]
"""
import argparse
import datetime
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if __name__ == "__main__":  # console UTF-8 only when run as a script
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.constants import (  # noqa: E402
    BASELINE_COLORS, BASELINE_MARKERS, CATEGORY_COLORS, DS_COLORS, DS_MARKERS,
    NEAR_RANDOM_THRESHOLD, DATASET_DIRS_V4,
)
from step3.data_utils import load_all_results, extract_curves, extract_per_attack_curves  # noqa: E402
from core.paths import default_out_dir, out_path, sha256_file  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration (identical to the redraw)
# ---------------------------------------------------------------------------
COL_W = 3.5     # IEEE column width in inches (design width; every PDF page must be <= this wide)
DPI = 600
FS = 8.5        # base font size (pt) at the printed width
APPROX_ZERO = 0.005   # |ΔAUC| below this prints as "≈ 0" (same rule as the manuscript table)
LEGEND_MARGIN_IN = 0.04   # legends are re-flowed to fit COL_W minus this margin
PAGE_TOL_IN = 0.02        # a saved page wider than COL_W + this is reported (provenance "fits_column")

NAMES = {"timing": "TimingIDS", "sequence": "SequenceIDS", "payload": "PayloadIDS", "hybrid": "HybridIDS",
         "hybrid_timing": "HybridTimingIDS", "hybrid_frequency": "HybridFreqIDS", "hybrid_payload": "HybridPayloadIDS",
         "payload_pct": "PayloadPctIDS", "timing_ks": "TimingKSIDS", "timing_gmm": "TimingGMMIDS"}
DS_NAMES = {"car_hacking": "Car-Hacking", "mirgu": "CAN-MIRGU", "road": "ROAD"}
DATASETS = ("car_hacking", "mirgu", "road")

RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS, "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5,
    "legend.fontsize": FS - 0.5, "lines.linewidth": 1.2, "lines.markersize": 4.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": DPI, "figure.dpi": 150,
}

FIGURE_NAMES = ("fig2_feature_masking_k1", "fig5_k2_frequency_cross_dataset", "fig3_payload_spectrum_k4",
                "fig4_category_confound_k4", "fig6_road_paradox")
FORBIDDEN_LITERALS = ("0.464", "Strongest", "Paradox", "ceiling", "INCREASES")   # retired hard-coded findings


def default_inputs():
    """{dataset: step3_results.json} of the archived v4 grids (read-only reference inputs)."""
    return {ds: DATASET_DIRS_V4[ds] / "step3_results.json" for ds in DATASETS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _curve(curves, ds, kid, bl):
    c = curves[ds][kid].get(bl, {})
    return list(c.get("levels", [])), list(c.get("mean_auc", []))


def _rec(lv, va):
    """Provenance record of one plotted curve (same fields as the 2026-09-18 provenance file)."""
    return {"levels": [float(x) for x in lv], "auc": [float(x) for x in va], "delta": round(float(va[-1] - va[0]), 4)}


def _band(ax):
    ax.axhspan(0.0, NEAR_RANDOM_THRESHOLD, color="gray", alpha=0.08, linewidth=0)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.9)


def delta_text(name, d, approx_zero=APPROX_ZERO):
    """Fig. 1 annotation printed from the plotted endpoint change (unicode minus, 3 dp)."""
    if abs(d) < approx_zero:
        return f"{name}: ΔAUC ≈ 0"
    return f"{name}: ΔAUC = {'−' if d < 0 else '+'}{abs(d):.3f}"


def _legend_handles():
    chance_h = Line2D([0], [0], color="gray", linestyle=":", linewidth=0.9)
    band_h = Patch(facecolor="gray", alpha=0.2, edgecolor="none")
    return chance_h, band_h


def fit_legend(owner, handles, labels, *, max_width_in, ncol_start, **kw):
    """Legend with the largest column count (<= *ncol_start*) whose rendered width fits *max_width_in*.

    Found by the 2026-09-24 paper-assets check: with ``bbox_inches="tight"`` a legend wider than the
    figure widens the PDF page (fig2 / fig6: 4.45 in, fig3: 4.00 in instead of 3.5 in), so the figure
    is scaled down at ``\\columnwidth`` and its 8 pt text prints at 6.3-7.0 pt. The legend is now
    measured on the renderer and re-flowed until it fits inside the column width.
    Returns (legend, ncol, width_in, height_in)."""
    fig = owner.figure if hasattr(owner, "figure") and owner.figure is not None else owner
    for ncol in range(ncol_start, 0, -1):
        leg = owner.legend(handles, labels, ncol=ncol, **kw)
        fig.canvas.draw()
        bb = leg.get_window_extent(fig.canvas.get_renderer())
        w_in, h_in = bb.width / fig.dpi, bb.height / fig.dpi
        if w_in <= max_width_in or ncol == 1:
            return leg, ncol, w_in, h_in
        leg.remove()
    raise RuntimeError("unreachable")


def _bottom_legend(fig, handles, labels, ncol_start=3):
    """Shared legend below stacked panels, re-flowed to the column width; reserves its height in tight_layout."""
    leg, ncol, w_in, h_in = fit_legend(fig, handles, labels, max_width_in=COL_W - LEGEND_MARGIN_IN, ncol_start=ncol_start,
                                       loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.0),
                                       handlelength=1.6, columnspacing=1.0, fontsize=FS - 0.5)
    bottom = (h_in + 0.08) / fig.get_size_inches()[1]
    fig.tight_layout(rect=[0, bottom, 1, 1], pad=0.3)
    return {"ncol": ncol, "width_in": round(w_in, 3), "height_in": round(h_in, 3)}


def _below_axes_legend(ax, ncol_start=2):
    """Legend under a single panel, re-flowed to the column width."""
    handles, labels = ax.get_legend_handles_labels()
    leg, ncol, w_in, h_in = fit_legend(ax, handles, labels, max_width_in=COL_W - LEGEND_MARGIN_IN, ncol_start=ncol_start,
                                       loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False,
                                       handlelength=1.6, columnspacing=1.2)
    return {"ncol": ncol, "width_in": round(w_in, 3), "height_in": round(h_in, 3)}


# ---------------------------------------------------------------------------
# Figures (plot code verbatim from the redraw; annotations from data)
# ---------------------------------------------------------------------------
def fig_k1_feature_masking(curves):
    """Manuscript Fig. 1 (file fig2_feature_masking_k1): K1 on Car-Hacking, two stacked panels."""
    ds, kid = "car_hacking", "1"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W, 4.9))
    plotted, handles = {}, {}
    for bl in ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"]:
        lv, va = _curve(curves, ds, kid, bl)
        plotted[f"a:{bl}"] = _rec(lv, va)
        (h,) = ax1.plot(lv, va, marker=BASELINE_MARKERS[bl], color=BASELINE_COLORS[bl], linewidth=1.8 if bl == "hybrid_timing" else 1.2)
        handles[bl] = h
    _band(ax1)
    ax1.set_ylim(0.3, 1.02); ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylabel("ROC-AUC"); ax1.set_xlabel("K1 level ℓ (timing jitter)")
    ax1.set_title("(a) Full HybridIDS and its feature-subset probes", loc="left")
    d_hyb = plotted["a:hybrid"]["auc"][-1] - plotted["a:hybrid"]["auc"][0]
    d_ht = plotted["a:hybrid_timing"]["auc"][-1] - plotted["a:hybrid_timing"]["auc"][0]
    ax1.text(0.50, 0.935, delta_text("full HybridIDS", d_hyb), fontsize=FS - 0.5, color="#333333", ha="center", va="center")
    ax1.text(0.76, 0.64, delta_text("HybridTimingIDS", d_ht), fontsize=FS - 0.5, color="#333333", ha="center", va="center")
    for bl, ls in [("timing", "--"), ("timing_ks", "-."), ("timing_gmm", "-"), ("hybrid_timing", "-")]:
        lv, va = _curve(curves, ds, kid, bl)
        plotted[f"b:{bl}"] = _rec(lv, va)
        (h,) = ax2.plot(lv, va, marker=BASELINE_MARKERS[bl], color=BASELINE_COLORS[bl], linestyle=ls,
                        linewidth=1.8 if bl == "timing_gmm" else 1.2, alpha=0.7 if bl == "hybrid_timing" else 1.0)
        if bl not in handles:
            handles[bl] = h
    _band(ax2)
    ax2.set_ylim(0.25, 1.02); ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylabel("ROC-AUC"); ax2.set_xlabel("K1 level ℓ (timing jitter)")
    ax2.set_title("(b) Timing probes", loc="left")
    d_gmm = plotted["b:timing_gmm"]["auc"][-1] - plotted["b:timing_gmm"]["auc"][0]
    ax2.text(0.42, 0.965, delta_text("TimingGMMIDS", d_gmm), fontsize=FS - 0.5, color="#333333", ha="center", va="center")
    order = ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload", "timing", "timing_ks", "timing_gmm"]
    chance_h, band_h = _legend_handles()
    fig._layout_note = _bottom_legend(fig, [handles[b] for b in order] + [chance_h, band_h],
                                      [NAMES[b] for b in order] + ["chance (0.5)", f"below eligibility threshold ({NEAR_RANDOM_THRESHOLD})"])
    return fig, plotted


def fig_k2_frequency_cross_dataset(curves):
    """Manuscript Fig. 4 (file fig5_k2_frequency_cross_dataset): HybridFreqIDS under K2, three datasets."""
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    plotted = {}
    for ds_ in ["car_hacking", "mirgu", "road"]:
        lv, va = _curve(curves, ds_, "2", "hybrid_frequency")
        d = va[-1] - va[0]
        plotted[ds_] = _rec(lv, va)
        ax.plot(lv, va, marker=DS_MARKERS[ds_], color=DS_COLORS[ds_], label=f"{DS_NAMES[ds_]} (ΔAUC = {d:+.3f})")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.9)
    ax.set_ylim(0.3, 1.0); ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("K2 level ℓ (ID scheduling permutation)"); ax.set_ylabel("ROC-AUC")
    ax.set_title("HybridFreqIDS under K2", loc="left")
    fig._layout_note = _below_axes_legend(ax)
    fig.tight_layout(pad=0.3)
    return fig, plotted


def fig_k4_payload_spectrum(curves):
    """Manuscript Fig. 5 (file fig3_payload_spectrum_k4): payload-sensitive probes under K4, Car-Hacking."""
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    plotted = {}
    for bl in ["hybrid_payload", "payload_pct", "payload", "hybrid"]:
        lv, va = _curve(curves, "car_hacking", "4", bl)
        d = va[-1] - va[0]
        plotted[bl] = _rec(lv, va)
        ax.plot(lv, va, marker=BASELINE_MARKERS[bl], color=BASELINE_COLORS[bl], label=f"{NAMES[bl]} (ΔAUC = {d:+.3f})")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.9)
    ax.set_ylim(0.3, 1.0); ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("K4 level ℓ (payload degradation)"); ax.set_ylabel("ROC-AUC")
    ax.set_title("Payload-sensitive probes under K4 (Car-Hacking)", loc="left")
    fig._layout_note = _below_axes_legend(ax)
    fig.tight_layout(pad=0.3)
    return fig, plotted


def fig_k4_category_confound(per_atk):
    """Manuscript Fig. 6 (file fig4_category_confound_k4): K4 endpoint change by attack group, Car-Hacking."""
    unknown_id, known_id = ["DoS", "Fuzzy"], ["RPM", "gear"]
    bls = ["payload", "payload_pct", "hybrid", "hybrid_payload"]
    ticklabels = ["PayloadIDS", "PayloadPctIDS", "HybridIDS", "Hybrid-\nPayloadIDS"]
    uk, kn, plotted = [], [], {}
    for bl in bls:
        bl_atk = per_atk["car_hacking"]["4"][bl]
        u = [bl_atk[a]["mean_auc"][-1] - bl_atk[a]["mean_auc"][0] for a in unknown_id]
        k = [bl_atk[a]["mean_auc"][-1] - bl_atk[a]["mean_auc"][0] for a in known_id]
        uk.append(float(np.mean(u))); kn.append(float(np.mean(k)))
        plotted[bl] = {"unknown_id_files": dict(zip(unknown_id, [round(float(x), 5) for x in u])),
                       "known_id_files": dict(zip(known_id, [round(float(x), 5) for x in k])),
                       "unknown_id_mean": round(uk[-1], 5), "known_id_mean": round(kn[-1], 5)}
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    x = np.arange(len(bls)); w = 0.36
    ax.bar(x - w / 2, uk, w, label="unknown-ID files (DoS, fuzzing)", color=CATEGORY_COLORS["unknown_id"], edgecolor="black", linewidth=0.4)
    ax.bar(x + w / 2, kn, w, label="known-ID files (RPM, gear)", color=CATEGORY_COLORS["known_id_fabrication"], edgecolor="black", linewidth=0.4)
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels(ticklabels, fontsize=FS - 0.5)
    ax.set_ylabel("ΔAUC (ℓ = 0 → 1)"); ax.set_ylim(-0.55, 0.04)
    ax.set_title("K4 endpoint change by attack group (Car-Hacking)", loc="left")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc")
    ax.grid(True, axis="y", alpha=0.3); ax.grid(False, axis="x")
    fig.tight_layout(pad=0.3)
    return fig, plotted


def fig_road_k1_k3(curves):
    """Manuscript Fig. 7 (file fig6_road_paradox): ROAD under K1 and K3, two stacked panels."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.6))
    plotted, handles = {}, {}
    for ax, kid, klabel, tag in zip(axes, ["1", "3"], ["K1 level ℓ (timing jitter)", "K3 level ℓ (burst ablation)"], ["(a) ROAD, K1", "(b) ROAD, K3"]):
        for bl in ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"]:
            lv, va = _curve(curves, "road", kid, bl)
            d = va[-1] - va[0]
            plotted[f"K{kid}:{bl}"] = _rec(lv, va)
            (h,) = ax.plot(lv, va, marker=BASELINE_MARKERS[bl], color=BASELINE_COLORS[bl], linewidth=1.8 if d > 0.03 else 1.2)
            handles.setdefault(bl, h)
        _band(ax)
        ax.set_ylim(0.3, 0.85); ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel(klabel); ax.set_ylabel("ROC-AUC")
        ax.set_title(tag, loc="left")
    order = ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"]
    chance_h, band_h = _legend_handles()
    fig._layout_note = _bottom_legend(fig, [handles[b] for b in order] + [chance_h, band_h],
                                      [NAMES[b] for b in order] + ["chance (0.5)", f"below eligibility threshold ({NEAR_RANDOM_THRESHOLD})"])
    return fig, plotted


BUILDERS = (
    ("fig2_feature_masking_k1", "curves", fig_k1_feature_masking),
    ("fig5_k2_frequency_cross_dataset", "curves", fig_k2_frequency_cross_dataset),
    ("fig3_payload_spectrum_k4", "curves", fig_k4_payload_spectrum),
    ("fig4_category_confound_k4", "per_attack", fig_k4_category_confound),
    ("fig6_road_paradox", "curves", fig_road_k1_k3),
)


# ---------------------------------------------------------------------------
# Provenance and comparison
# ---------------------------------------------------------------------------
def compare_plotted(new, ref, atol=1e-9):
    """Differences between two ``plotted`` blocks: [(path, new_value, ref_value)] (empty = identical)."""
    diffs = []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    diffs.append((f"{path}/{k}", a.get(k, "<missing>"), b.get(k, "<missing>")))
                else:
                    walk(a[k], b[k], f"{path}/{k}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append((path, f"len {len(a)}", f"len {len(b)}"))
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            if not math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=atol):
                diffs.append((path, a, b))
        elif a != b:
            diffs.append((path, a, b))

    walk(new, ref, "")
    return diffs


def _page_size_in(pdf_path):
    """(width, height) of the first PDF page in inches (MediaBox) -- read back from the file."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None, None
    doc = fitz.open(pdf_path)
    w, h = doc[0].rect.width / 72.0, doc[0].rect.height / 72.0
    doc.close()
    return round(w, 3), round(h, 3)


def _save(fig, name, out_dir, prov):
    for ext in ("pdf", "png"):
        p = out_path(out_dir, f"{name}.{ext}")
        fig.savefig(p, dpi=DPI, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        prov["outputs"][f"{name}.{ext}"] = sha256_file(p)
    w_in, h_in = _page_size_in(out_path(out_dir, f"{name}.pdf"))
    fits = (w_in is not None) and (w_in <= COL_W + PAGE_TOL_IN)
    prov["layout"][name] = {"page_in": [w_in, h_in], "fits_column": fits, "legend": getattr(fig, "_layout_note", None)}
    plt.close(fig)
    print(f"  saved {name}  page {w_in} x {h_in} in{'' if fits else '  ** WIDER THAN THE COLUMN **'}")


def main(out_dir=None, inputs=None, compare_to=None, atol=1e-9):
    """Draw the five figures into *out_dir*; return the provenance dict (with ``comparison`` when asked)."""
    explicit = inputs is not None
    if explicit and set(inputs) != set(DATASETS):
        raise ValueError("Explicit manuscript figures require all three dataset inputs; archive fallback is disabled")
    inputs = {k: Path(v).expanduser().resolve() for k, v in
              (inputs if explicit else default_inputs()).items()}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(f"Explicit figure input not found: {path}")
    out_dir = default_out_dir("paper_figures_2026_09", out_dir)
    here = Path(__file__).resolve()
    prov = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": {"path": str(here), "sha256": sha256_file(here)},
        "inputs": {str(p): sha256_file(p) for p in inputs.values()},
        "input_mode": "explicit_only" if explicit else "archived_review",
        "code": {str(here.parent / f): sha256_file(here.parent / f) for f in ("data_utils.py", "constants.py")},
        "environment": {"python": platform.python_version(), "matplotlib": matplotlib.__version__, "numpy": np.__version__},
        "design": {"column_width_in": COL_W, "dpi": DPI, "base_font_pt": FS, "min_font_pt": FS - 0.5,
                   "approx_zero": APPROX_ZERO, "legend_margin_in": LEGEND_MARGIN_IN},
        "plotted": {}, "outputs": {}, "layout": {},
    }
    data = load_all_results(v4=True, paths=inputs)
    missing = [ds for ds in inputs if ds not in data]
    if missing:
        raise FileNotFoundError(f"step3 results missing for {missing}: {[str(inputs[d]) for d in missing]}")
    probes = list(NAMES)
    with matplotlib.rc_context(RC):
        curves = extract_curves(data, baselines=probes)                # seeds -> attack files (equal weight)
        per_atk = extract_per_attack_curves(data, baselines=probes)    # seeds, per attack file
        for name, source, builder in BUILDERS:
            fig, plotted = builder(curves if source == "curves" else per_atk)
            prov["plotted"][name] = plotted
            _save(fig, name, out_dir, prov)
    if compare_to:
        ref = json.loads(Path(compare_to).read_text(encoding="utf-8"))
        diffs = compare_plotted(prov["plotted"], ref.get("plotted", {}), atol=atol)
        prov["comparison"] = {"reference": str(compare_to), "atol": atol, "n_differences": len(diffs),
                              "identical": not diffs, "differences": [{"path": p, "new": a, "ref": b} for p, a, b in diffs[:200]]}
        print(f"  plotted values vs {compare_to}: {'identical' if not diffs else f'{len(diffs)} differences'}")
    prov["all_pages_fit_column"] = all(v["fits_column"] for v in prov["layout"].values())
    prov_path = out_path(out_dir, "provenance.json")
    prov_path.write_text(json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8")
    print("  provenance:", prov_path)
    return prov


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Paper figures (2026-09 redraw) from the archived step3 grids into a run folder")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/paper_figures_2026_09_<ts>/)")
    ap.add_argument("--results", action="append", default=[], metavar="DS=PATH",
                    help="step3_results.json for a dataset (car_hacking|mirgu|road); default: archived step3_v4 grids")
    ap.add_argument("--compare-to", default=None, help="reference provenance.json; plotted values must match")
    ap.add_argument("--atol", type=float, default=1e-9)
    a = ap.parse_args()
    overrides = {}
    for item in a.results:
        ds, _, p = item.partition("=")
        if ds not in DATASETS or not p or ds in overrides:
            ap.error(f"--results expects DS=PATH with DS in {DATASETS}: {item!r}")
        overrides[ds] = p
    try:
        result = main(out_dir=a.out_dir, inputs=overrides if a.results else None,
                      compare_to=a.compare_to, atol=a.atol)
    except ValueError as exc:
        ap.error(str(exc))
    if a.compare_to and not result["comparison"]["identical"]:
        sys.exit(1)
