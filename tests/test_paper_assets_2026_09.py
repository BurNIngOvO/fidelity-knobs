"""Phase 3.2 (audit 2026-09-24) -- paper assets.

* paper_figures_2026_09.py reproduces every plotted value of the verified 2026-09-18 redraw and prints
  its annotations from the data (D-02 / MG-10);
* gen_v4_summary_table.py and compute_knob_validation.py reproduce every cell, the captions and the
  footnotes of the Overleaf 2026-09-23 tables (D-10, B-09), including the generated 'Tgt rel. Δ' column;
* historical-lane generators draw from data (D-03 bands, D-04 figS4, D-05 dr_mean, D-15 ten probes, D-16).
Tests that read the archived grids skip when the archive is absent.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import paths  # noqa: E402
from tex_tables import tabular_rows, caption_of, footnote_of  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
PROV_REF = FIX / "paper_figures_provenance_2026-09-18.json"
TABLE_REF = FIX / "overleaf_2026-09-23_tables"
ARCH = [paths.OUTPUTS_ROOT / ds / "step3_v4" / "step3_results.json" for ds in ("car_hacking", "mirgu", "road")]
DR_JSON = paths.OUTPUTS_ROOT / "paper_figures" / "diagonal_ratio_summary_v4.json"
KV_JSON = paths.OUTPUTS_ROOT / "paper_figures" / "knob_validation_metrics.json"
needs_archive = pytest.mark.skipif(not all(p.exists() for p in ARCH), reason="archived step3_v4 grids not present")


def _pdf_text(pdf):
    fitz = pytest.importorskip("fitz")
    return fitz.open(pdf)[0].get_text().replace("\n", " ")


# ---------------------------------------------------------------- figures (current paper)
def test_delta_text_rules():
    from step3.paper_figures_2026_09 import delta_text
    assert delta_text("full HybridIDS", 0.0012) == "full HybridIDS: ΔAUC ≈ 0"
    assert delta_text("HybridTimingIDS", -0.33082) == "HybridTimingIDS: ΔAUC = −0.331"
    assert delta_text("TimingGMMIDS", -0.4652) == "TimingGMMIDS: ΔAUC = −0.465"
    assert delta_text("X", 0.0201) == "X: ΔAUC = +0.020"


def test_compare_plotted_detects_differences():
    from step3.paper_figures_2026_09 import compare_plotted
    a = {"f": {"x": {"levels": [0.0, 1.0], "auc": [0.5, 0.6], "delta": 0.1}}}
    b = json.loads(json.dumps(a))
    b["f"]["x"]["auc"][1] = 0.61
    assert compare_plotted(a, a) == []
    assert [d[0] for d in compare_plotted(a, b)] == ["/f/x/auc[1]"]
    c = json.loads(json.dumps(a))
    del c["f"]["x"]["delta"]
    assert len(compare_plotted(a, c)) == 1


@needs_archive
def test_paper_figures_reproduce_2026_09_18_provenance(tmp_path):
    from step3 import paper_figures_2026_09 as pf
    with contextlib.redirect_stdout(io.StringIO()):
        prov = pf.main(out_dir=tmp_path, compare_to=PROV_REF)
    assert prov["comparison"]["identical"], prov["comparison"]["differences"][:5]
    for name in pf.FIGURE_NAMES:
        assert (tmp_path / f"{name}.pdf").exists() and (tmp_path / f"{name}.png").exists()
    assert len(prov["inputs"]) == 3 and all(len(h) == 64 for h in prov["inputs"].values())
    ref = json.loads(PROV_REF.read_text(encoding="utf-8"))
    assert set(prov["plotted"]) == set(ref["plotted"])
    # annotations printed from the plotted arrays; retired literals absent
    text = _pdf_text(tmp_path / "fig2_feature_masking_k1.pdf")
    p = prov["plotted"]["fig2_feature_masking_k1"]
    for key, label in (("a:hybrid", "full HybridIDS"), ("a:hybrid_timing", "HybridTimingIDS"), ("b:timing_gmm", "TimingGMMIDS")):
        auc = p[key]["auc"]
        assert pf.delta_text(label, auc[-1] - auc[0]) in text
    for name in pf.FIGURE_NAMES:
        t = _pdf_text(tmp_path / f"{name}.pdf")
        assert not [lit for lit in pf.FORBIDDEN_LITERALS if lit in t], name


# ---------------------------------------------------------------- tables (current paper)
def test_target_relative_delta_rules():
    from step3.gen_v4_summary_table import (target_relative_delta, format_tgt_rel_cell, dash_phrase,
                                            _knob_range_phrase, format_delta_cell)
    nr = {("ds", "timing"): True, ("ds", "timing_ks"): False, ("ds", "timing_gmm"): False}
    rec = target_relative_delta("ds", "1", {"timing": -0.2, "timing_ks": -0.1, "timing_gmm": -0.4},
                                {"timing": 0.5, "timing_ks": 0.6, "timing_gmm": 0.9}, nr)
    assert rec["n_eligible"] == 2 and set(rec["per_target"]) == {"timing_ks", "timing_gmm"}
    assert rec["per_target"]["timing_ks"]["value"] == pytest.approx(1.0)
    assert rec["per_target"]["timing_gmm"]["value"] == pytest.approx(1.0)
    assert format_tgt_rel_cell(rec) == "100\\%/100\\%"
    rec2 = target_relative_delta("ds", "2", {"sequence": -0.05}, {"sequence": 0.505}, {})   # floor 0.01
    assert rec2["value"] == pytest.approx(5.0) and format_tgt_rel_cell(rec2) == "500\\%"
    assert target_relative_delta("ds", "5", {}, {}, {})["reason"] == "no_target"
    assert target_relative_delta("ds", "2", {"sequence": -0.1}, {"sequence": 0.52}, {("ds", "sequence"): True})["reason"] == "all_targets_near_random"
    assert _knob_range_phrase([1, 2, 3, 4]) == "K1--K4" and _knob_range_phrase([1, 3]) == "K1, K3" and _knob_range_phrase([2]) == "K2"
    assert dash_phrase({"road": {"1": {"reason": "all_targets_near_random"}, "2": {"reason": "all_targets_near_random"}},
                        "mirgu": {"2": {"reason": "all_targets_near_random"}}}) == "K1, K2 on ROAD; K2 on CAN-MIRGU"
    assert format_delta_cell(None, False, False) == "---"
    assert format_delta_cell(-0.061, False, True) == "\\textcolor{gray}{-0.061}$^\\dagger$"
    assert format_delta_cell(0.001, False, False) == "$\\approx 0$"
    assert format_delta_cell(-0.465, True, False) == "\\cellcolor{green!15}\\textbf{-0.465}"
    assert format_delta_cell(-0.331, False, False) == "\\cellcolor{red!10}-0.331"
    assert format_delta_cell(0.02, False, False) == "+0.020"


@needs_archive
def test_cross_dataset_and_auc0_tables_match_snapshot(tmp_path):
    from step3 import gen_v4_summary_table as gst
    with contextlib.redirect_stdout(io.StringIO()):
        gst.main(out_dir=tmp_path)
    for t in ("v4_cross_dataset_summary.tex", "v4_baseline_auc0_table.tex"):
        gen = (tmp_path / t).read_text(encoding="utf-8")
        ref = (TABLE_REF / t).read_text(encoding="utf-8")
        assert tabular_rows(gen) == tabular_rows(ref), t
        assert caption_of(gen) == caption_of(ref), t
    gen = (tmp_path / "v4_cross_dataset_summary.tex").read_text(encoding="utf-8")
    assert "K5: Byte Resampling" in gen and "(10 seeds)" in gen and "(5 seeds)" in gen
    assert "(K1--K4 on ROAD; K2 on CAN-MIRGU)" in footnote_of(gen)
    summ = json.loads((tmp_path / "v4_cross_dataset_summary.json").read_text(encoding="utf-8"))
    tr = summ["target_relative_delta"]["values"]
    assert round(100 * tr["car_hacking"]["1"]["value"]) == 117 and set(tr["car_hacking"]["1"]["per_target"]) == {"timing_gmm"}
    assert round(100 * tr["car_hacking"]["2"]["value"]) == 32 and round(100 * tr["car_hacking"]["4"]["value"]) == 37
    assert round(100 * tr["mirgu"]["1"]["value"]) == 108 and round(100 * tr["mirgu"]["3"]["value"]) == 107
    assert round(100 * tr["mirgu"]["4"]["value"]) == 90 and tr["mirgu"]["2"]["reason"] == "all_targets_near_random"
    assert all(tr["road"][k]["reason"] == "all_targets_near_random" for k in ("1", "2", "3", "4"))
    assert tr["car_hacking"]["5"]["reason"] == "no_target"
    assert (tmp_path / "v4_cross_dataset_summary_v1.tex").exists()     # previous layout kept


def test_applicability_phrase_and_table_words():
    from step3.compute_knob_validation import applicability_phrase, build_knob_validation_table
    res = {"a": {"1": {"1.0": {"iat_kl": {"mean": 1.0}}}, "3": {"1.0": {"iat_kl": {"mean": 1.0}}}},
           "b": {"1": {"1.0": {"iat_kl": {"mean": 2.0}}}}}
    assert applicability_phrase(res, ["a", "b"]) == "two for K1; a for K3; no dataset for K2, K4 and K5"
    tex = build_knob_validation_table(res, ["a", "b"], seeds=[1, 2])
    assert "averaged across two seeds" in tex and "Cells report means only" in tex
    assert "K3$^*$" in tex and "below 50\\,$\\mu$s" in tex and "\\shortstack{cross-byte}" in tex
    assert "\\cellcolor{blue!10}\\textbf{+1.500}" in tex      # K1 timing: mean of 1.0 and 2.0


def test_knob_validation_table_matches_snapshot(tmp_path):
    if not KV_JSON.exists():
        pytest.skip("archived knob_validation_metrics.json not present")
    from step3.compute_knob_validation import write_table_from_json
    p = write_table_from_json(KV_JSON, out_dir=tmp_path)
    gen = p.read_text(encoding="utf-8")
    ref = (TABLE_REF / "knob_validation_table.tex").read_text(encoding="utf-8")
    assert tabular_rows(gen) == tabular_rows(ref)
    assert caption_of(gen) == caption_of(ref)
    assert footnote_of(gen) == footnote_of(ref)
    assert (tmp_path / "knob_validation_table_source.json").exists()


# ---------------------------------------------------------------- historical lane
@needs_archive
def test_historical_v4_figures_print_from_data(tmp_path):
    from step3 import gen_v4_paper_figures as g
    from step3.data_utils import load_all_results, extract_curves, near_random_map
    with contextlib.redirect_stdout(io.StringIO()):
        data = load_all_results(v4=True)
        curves = extract_curves(data, baselines=g.STEP3_BASELINES, metric="roc_auc")
        nr_map = near_random_map(curves, g.STEP3_BASELINES, g.DATASETS_ORDERED)
        g.fig2_feature_masking(curves, out_dir=tmp_path)
        g.fig9_key_findings(curves, nr_map, out_dir=tmp_path)
        g.figS4_baseline_auc0_table(out_dir=tmp_path, curves=curves)
        if DR_JSON.exists():
            g.fig7_dr_summary(out_dir=tmp_path)
    t2 = _pdf_text(tmp_path / "fig2_feature_masking_k1.pdf")
    gmm = curves["car_hacking"]["1"]["timing_gmm"]["mean_auc"]
    assert f"d={gmm[-1] - gmm[0]:+.3f}" in t2 and "0.464" not in t2
    t9 = _pdf_text(tmp_path / "fig9_key_findings.pdf")
    k5 = max(abs(c["mean_auc"][-1] - c["mean_auc"][0]) for c in curves["car_hacking"]["5"].values())
    assert f"max |ΔAUC| = {k5:.3f}" in t9 and "< 0.004" not in t9
    ts4 = _pdf_text(tmp_path / "figS4_baseline_auc0.pdf")
    assert "Step 3 level 0" in ts4 and "0.465" in ts4                     # Car-Hacking TimingIDS AUC0 (Step-3 scope)
    if DR_JSON.exists():
        t7 = _pdf_text(tmp_path / "fig7_dr_summary_v4.pdf")
        assert "equal-response reference" in t7 and "Chance (1/10)" not in t7


def test_sd_band_and_plots_ten_probes(tmp_path):
    from step3.gen_v4_comparison_plots import sd_band
    from step3.plots import _present_baselines, plot_degradation_curves, plot_summary_heatmap
    from step3.constants import BASELINE_NAMES_V4
    curve = [{"level": 0.0, "mean": 0.8, "std": 0.02}, {"level": 1.0, "mean": 0.6, "std": 0.05}]
    lo, hi = sd_band(curve)
    assert lo == pytest.approx([0.78, 0.55]) and hi == pytest.approx([0.82, 0.65])
    assert sd_band([{"level": 0.0, "mean": 0.8}]) == (None, None)
    assert _present_baselines(["hybrid", "timing_gmm", "timing"]) == ["timing", "hybrid", "timing_gmm"]
    dc = {"knob_1_timing_jitter": {b: [{"level": l, "mean": 0.9 - 0.1 * l * i / 10, "std": 0.01} for l in (0.0, 0.5, 1.0)]
                                   for i, b in enumerate(BASELINE_NAMES_V4)}}
    plot_degradation_curves(dc, tmp_path, "Synthetic", multi_seed=True)
    plot_summary_heatmap({"knob_1_timing_jitter": {b: -0.01 * i for i, b in enumerate(BASELINE_NAMES_V4)}}, tmp_path, "Synthetic")
    assert (tmp_path / "degradation_curve_knob1.png").exists() and (tmp_path / "summary_heatmap.png").exists()


def test_side_effects_and_per_attack_tables_from_archive(tmp_path):
    if not (KV_JSON.exists() and DR_JSON.exists()):
        pytest.skip("archived inputs not present")
    from step3 import gen_knob_side_effects as se
    from step3 import visualize_per_attack_dr as pa
    with contextlib.redirect_stdout(io.StringIO()):
        se.main(out_dir=tmp_path / "se")
        pa.main(out_dir=tmp_path / "pa")
    tex = (tmp_path / "se" / "knob_side_effects_v4.tex").read_text(encoding="utf-8")
    n = len(json.loads(KV_JSON.read_text(encoding="utf-8"))["seeds_used"])
    assert f"({n} seeds each)" in tex and "Δ" not in tex and "cross_signal &" not in tex and "cross\\_signal" in tex
    ptex = (tmp_path / "pa" / "per_attack_dr_stratified.tex").read_text(encoding="utf-8")
    dr = json.loads(DR_JSON.read_text(encoding="utf-8"))
    mean_k1_ch = dr["dr_with_ci"]["1"]["car_hacking"]["dr_mean"]
    pooled_k1_ch = dr["aggregate_dr"]["1"]["car_hacking"]["dr"]
    assert "DR (seed mean) & DR (pooled)" in ptex
    assert f"Car-Hacking & DoS & unknown\\_id & {mean_k1_ch:.3f} & {pooled_k1_ch:.3f}" in ptex
