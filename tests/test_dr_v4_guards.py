"""Phase 2.4 — the silent DR paths the verifier reproduced (B-02, B-03, B-04) are now counted,
never substituted (plan v2 §2.4). Scenarios adapted from the audit's evidence/V/v_b02_dr.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step3 import compute_v4_dr as m  # noqa: E402
from step3.constants import BASELINE_NAMES_V4 as BL, PANELS  # noqa: E402

LV = [0.0, 0.25, 0.5, 0.75, 1.0]
TARGETS = ("timing", "timing_ks", "timing_gmm")


def curve(auc0, d, levels=LV):
    return {"levels": list(levels), "mean_auc": [auc0 - d * lv for lv in levels]}


def build(seeds_per_bl, auc0=0.8, d_target=0.3, d_off=0.1):
    per_seed = {"car_hacking": {"1": {}}}
    for bl in BL:
        per_seed["car_hacking"]["1"][bl] = {}
        for s in seeds_per_bl.get(bl, []):
            d = d_target if bl in TARGETS else d_off
            per_seed["car_hacking"]["1"][bl][s] = curve(auc0, d)
    return per_seed


NR = {("car_hacking", bl): False for bl in BL}


def _cell(per_seed, **kw):
    return m.compute_diagonal_ratio_with_ci_v4(per_seed, NR, **kw)["1"]["car_hacking"]


def test_complete_data_dr_and_counters():
    c = _cell(build({bl: ["42", "123", "456"] for bl in BL}))
    assert c["n_seeds"] == 3 and c["per_seed_dr"] == [0.5625] * 3
    assert c["retained_seeds"] == ["123", "42", "456"] and c["delta_rule"] == "max_over_grid"
    assert c["n_seeds_missing_probe"] == 0 and c["n_seeds_no_level0"] == 0


def test_b02_seed_missing_in_an_off_target_is_not_dr_one():
    seeds = {bl: ["42", "123"] for bl in BL}
    seeds["timing"] = ["42", "123", "456"]                  # third seed only in one target
    c = _cell(build(seeds))                                   # intersection policy
    assert c["n_seeds"] == 2 and 1.0 not in c["per_seed_dr"] and "456" not in c["retained_seeds"]
    c2 = _cell(build(seeds), seed_policy="first")             # discovered from the first target
    assert c2["n_seeds"] == 2 and c2["n_seeds_missing_probe"] == 1 and 1.0 not in c2["per_seed_dr"]


def test_b03_seed_without_level0_is_skipped_and_counted():
    ps = build({bl: ["42", "123", "456"] for bl in BL})
    for bl in BL:
        ps["car_hacking"]["1"][bl]["123"] = curve(0.8, 0.3 if bl in TARGETS else 0.1, levels=LV[1:])
    c = _cell(ps)
    assert c["n_seeds"] == 2 and c["n_seeds_no_level0"] == 1 and "123" not in c["retained_seeds"]
    assert all(v == 0.5625 for v in c["per_seed_dr"])        # the two intact seeds are unchanged


def test_b04_undefined_weighted_variant_is_none_not_substituted():
    ps = build({bl: ["42", "123", "456"] for bl in BL}, auc0=0.5, d_target=0.3, d_off=0.1)
    c = _cell(ps)
    assert c["dr_mean"] == 0.5625
    assert c["dr_weighted_mean"] is None and c["n_weighted_undefined"] == 3 and c["n_weighted_defined"] == 0
    assert c["per_seed_dr_weighted"] == [None, None, None]
    assert c["dr_norm_mean"] is not None and c["n_norm_undefined"] == 0


def test_delta_rules_and_statuses():
    d, a0, st = m.delta_from_curve([0.8, 0.9, 0.7, 0.6, 0.5], LV)          # interior peak
    assert (d, a0, st) == (pytest.approx(0.3), 0.8, "ok")
    d2, _, _ = m.delta_from_curve([0.8, 0.9, 0.7, 0.6, 0.5], LV, delta_rule="endpoint")
    assert d2 == pytest.approx(0.3)
    d3, _, _ = m.delta_from_curve([0.8, 0.9, 0.7, 0.6, 0.75], LV, delta_rule="endpoint")
    assert d3 == pytest.approx(0.05)                                      # endpoint != max over grid
    assert m.delta_from_curve([0.8], LV[:1])[2] == "missing"
    assert m.delta_from_curve([0.8, 0.7], [0.25, 0.5])[2] == "no_level0"
    assert m.delta_from_curve([0.8, 0.7], [0.0, 0.5], expected_levels=LV)[2] == "partial_grid"
    assert m.delta_from_curve([0.8, 0.7], [0.0, 0.5], delta_rule="endpoint")[2] == "no_endpoint"
    with pytest.raises(ValueError):
        m.delta_from_curve([0.8, 0.7], LV[:2], delta_rule="mean")


def test_panels_differ_by_design():
    assert PANELS["ten_probe"]["targets"]["1"] == ["timing", "timing_ks", "timing_gmm"]
    assert PANELS["four_probe"]["targets"]["1"] == "timing"
    assert PANELS["ten_probe"]["targets"] != PANELS["four_probe"]["targets"]
    assert m.KNOB_TARGET_BASELINES is PANELS["ten_probe"]["targets"]
    from step3.compute_4probe_dr import KNOB_TARGET
    assert KNOB_TARGET is PANELS["four_probe"]["targets"]


def test_contrast_policies():
    from step3.compute_significance_grid import is_constant_contrast, paired_tests
    exact = np.full(10, 0.1234567)
    noisy = np.array([0.1234567 + 0.3 - 0.3] * 10)            # equal values, float-noise sd possible
    assert is_constant_contrast(exact, "sd_zero") and is_constant_contrast(exact, "all_equal")
    assert is_constant_contrast(noisy, "all_equal") and is_constant_contrast(noisy, "range_1e-12")
    bumped = np.full(5, 0.01)
    bumped[0] = np.nextafter(0.01, 1)
    assert not is_constant_contrast(bumped, "sd_zero")       # the B-07 case under the archived policy
    assert is_constant_contrast(bumped, "atol_1e-9")          # the proposed policy would catch it
    out = paired_tests(bumped, np.zeros(5))                  # d == bumped exactly
    assert out["contrast_policy"] == "sd_zero" and out["test_status"] == "tested"
    out2 = paired_tests(bumped, np.zeros(5), policy="atol_1e-9")
    assert out2["test_status"] == "deterministic"
    with pytest.raises(ValueError):
        is_constant_contrast(bumped, "no_such_policy")
