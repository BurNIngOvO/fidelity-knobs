"""Phase 3.4 (audit 2026-09-24, B-17 / B-18): the two narrative generators build their prose from the
measured values passed in; nothing about gaps, CV ranges or burst regimes is a fixed literal.

The modules are loaded by file path: other tests put src/step3 on sys.path, where ``analysis.py``
shadows the ``src/analysis`` package, so ``import analysis.mirgu_periodicity_reanalysis`` would be
order-dependent."""
import importlib.util
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, SRC / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_describe_gaps_is_measured_and_conditional():
    m = _load("mirgu_periodicity_reanalysis_under_test", "analysis/mirgu_periodicity_reanalysis.py")
    describe_gaps, summarise_flipped = m.describe_gaps, m.summarise_flipped
    d = describe_gaps({"0x100": 55.2, "0x200": 55.1, "0x300": 54.9}, {"0x100": 100.0, "0x200": 100.4, "0x300": 100.2}, [], "day1.log")
    assert d["n_ids_with_gap_gt_1s"] == 3 and d["colocated"] is True
    assert "3 IDs have a per-ID gap above 1 s in day1.log" in d["statement"]
    assert "single interruption" in d["statement"] and "not determined by this analysis" in d["statement"]
    assert "~55" not in d["statement"]                                   # no literal '~55-second' claim
    d2 = describe_gaps({"0x100": 12.0, "0x200": 30.0}, {"0x100": 10.0, "0x200": 900.0}, [{"frame_index": 5}], "f.log")
    assert d2["colocated"] is False and "do not point to one common interruption" in d2["statement"]
    assert describe_gaps({}, {}, [], "f.log")["statement"].startswith("No per-ID gap above 1 s")
    res = {"0x1": {"n_gaps_removed": 1, "raw_cv": 2.5, "gap_clipped_cv": 0.02},
           "0x2": {"n_gaps_removed": 1, "raw_cv": 0.9, "gap_clipped_cv": 0.05}}
    s = summarise_flipped(["0x1", "0x2"], res)
    assert "exactly one outlier IAT removed" in s and "0.900-2.500" in s and "0.020-0.050" in s
    res["0x2"]["n_gaps_removed"] = 2
    assert "outlier IATs removed per ID" in summarise_flipped(["0x1", "0x2"], res)
    assert summarise_flipped([], res) == "No ID changed classification."


def _fake_dataset(frames, ids, min_iat, s50, s500, n_periodic):
    return {"benign_key": "benign", "color": "#000000", "data": {"benign": {
        "readiness": {"total_frames": frames, "unique_ids": ids, "session_gaps_count": 0, "id_dlc_inconsistency_count": 0},
        "timing": {
            "global_iat_stats": {"mean_us": 500.0, "median_us": 300.0, "min_us": min_iat, "p5_us": 10.0, "p95_us": 2000.0},
            "burst_detection": {"burst_ratio": s50, "threshold_us": 50, "burst_size_max": 5, "burst_size_median": 2.0,
                                "inter_burst_gap_median_us": 800.0},
            "periodicity": {"n_periodic_ids_cv_lt_0.3": n_periodic, "n_total_ids": ids},
            "burst_threshold_sweep": {"10": s50 / 2, "50": s50, "100": s50 + 0.05, "300": s500 - 0.1, "500": s500, "1000": 0.95},
        }}}}


def test_benign_comparison_interpretation_from_measured_values(tmp_path):
    m = _load("benign_traffic_comparison_under_test", "comparison/benign_traffic_comparison.py")
    datasets = {"Car-Hacking": _fake_dataset(988871, 27, 66.0, 0.0, 0.805, 27),
                "CAN-MIRGU": _fake_dataset(500000, 56, 1.0, 0.715, 0.90, 50),
                "ROAD": _fake_dataset(300000, 106, 1.0, 0.644, 0.88, 100)}
    m.generate_report(datasets, tmp_path)
    reports = list(tmp_path.glob("*.md"))
    assert reports, "report not written"
    text = reports[0].read_text(encoding="utf-8")
    assert "### Interpretation (generated from the measured values above)" in text
    assert "**Car-Hacking**: 27 unique IDs, 100% periodic" in text and "0.0% of IATs below 50" in text
    assert "**CAN-MIRGU**: 56 unique IDs" in text and "71.5% of IATs below 50" in text
    # the removed numeric literals of the old interpretation block
    for literal in ("17 IDs at ~10ms", "0-10μs", "sub-microsecond", "80.5% burst ratio", "MIRGU has 71.5%", "ROAD has 64.4%"):
        assert literal not in text
    # a later, qualitative suitability table is still authored text (documented in the ledger, B-18)
    assert "Key Takeaway" in text


def test_report_is_utf8(tmp_path):
    m = _load("benign_traffic_comparison_under_test2", "comparison/benign_traffic_comparison.py")
    datasets = {"Car-Hacking": _fake_dataset(10, 2, 66.0, 0.0, 0.8, 2), "CAN-MIRGU": _fake_dataset(10, 4, 1.0, 0.7, 0.9, 4),
                "ROAD": _fake_dataset(10, 3, 1.0, 0.6, 0.9, 3)}      # the periodicity section indexes all three names
    m.generate_report(datasets, tmp_path)
    raw = next(tmp_path.glob("*.md")).read_bytes()
    raw.decode("utf-8")                       # 'μ' must be written as UTF-8 regardless of the console code page
    if "ascii" in sys.getdefaultencoding().lower():
        pytest.skip("ascii default encoding")
