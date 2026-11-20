"""Mechanistic-control invariants and matched random-stream checks."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.revision_followup.controls import duration_controls, diagnostics, transform, summarize, trial_key
from step3.revision_followup.common import paired_summary, freeze


@pytest.fixture
def stream():
    rng = np.random.default_rng(2718)
    n = 900
    gaps = rng.choice([0., 2e-6, 80e-6, .01], n-1)
    return (np.r_[0., np.cumsum(gaps)], np.tile(np.arange(3), n//3),
            np.full(n, 8, dtype=np.int8), rng.integers(0, 256, (n, 8), dtype=np.uint8))


@pytest.mark.parametrize("knob", [1, 3])
def test_duration_and_zero_atom_invariants(stream, knob):
    before = [x.copy() for x in stream]
    variants = duration_controls(stream, transform(stream, knob, 1, 42))
    op, stretch, norm = [variants[k] for k in ("operator", "duration_only", "duration_normalized")]
    assert stretch[0][-1] == pytest.approx(op[0][-1])
    assert norm[0][-1] == pytest.approx(stream[0][-1])
    np.testing.assert_array_equal(np.diff(norm[0]) == 0, np.diff(op[0]) == 0)
    np.testing.assert_allclose(np.diff(stretch[0]) / np.diff(stretch[0]).sum(),
                               np.diff(stream[0]) / np.diff(stream[0]).sum(), atol=1e-14)
    for a, b in zip(stream, before):
        np.testing.assert_array_equal(a, b)
    for value in variants.values():
        assert np.all(np.diff(value[0]) >= 0)
        for a, b in zip(value[1:], stream[1:]):
            np.testing.assert_array_equal(a, b)


def test_matched_k1_k4_commute_and_do_not_change_random_draws(stream):
    a = transform(stream, 1, .5, 42)
    b = transform(stream, 4, .5, 42)
    ab = transform(a, 4, .5, 42)
    ba = transform(b, 1, .5, 42)
    for x, y in zip(ab, ba):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(ab[0], a[0])
    np.testing.assert_array_equal(ab[3], b[3])


def test_epoch_origin_normalization_exposes_float_rounding():
    origin = 1.5e9
    original = (origin + np.array([0, 1e-6, 2e-6, 3e-6]), np.ones(4),
                np.full(4, 8), np.zeros((4, 8), dtype=np.uint8))
    changed = (origin + np.array([0, 1e-6, 1e-6, .003]), *original[1:])
    normalized = duration_controls(original, changed)["duration_normalized"]
    original_zeros = np.diff(changed[0]) == 0
    restored_zeros = np.diff(normalized[0]) == 0
    assert np.all(restored_zeros[original_zeros])
    assert np.sum(restored_zeros) > np.sum(original_zeros)


def test_zero_gaps_are_included_and_invalid_ratios_are_na(stream):
    value = diagnostics(stream, stream)
    assert value["zero_gap_fraction"] > 0
    assert value["below_50us_fraction"] == pytest.approx(
        value["zero_gap_fraction"] + value["positive_below_50us_fraction"])
    constant = (np.arange(900, dtype=float), *stream[1:])
    value = diagnostics(constant, constant)
    assert value["median_per_id_std_ratio"] is None
    assert value["per_id_ratio_excluded"] == 3


def test_nonzero_constant_differences_never_infer_significance():
    out = paired_summary(np.full(10, .193), np.zeros(10))
    assert out["test_status"] == "deterministic"
    assert out["p_t"] is None
    assert out["sd_delta"] == 0


def test_freeze_rejects_source_or_protocol_change(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("original")
    sig = freeze(tmp_path / "out", {"levels": [.25, 1]}, {"train": "abc"}, [source])
    assert sig == freeze(tmp_path / "out", {"levels": [.25, 1]}, {"train": "abc"}, [source])
    source.write_text("modified")
    with pytest.raises(ValueError, match="Frozen campaign changed"):
        freeze(tmp_path / "out", {"levels": [.25, 1]}, {"train": "abc"}, [source])


def test_interaction_damage_sign_and_order():
    rows = []
    for seed in [42, 123, 456]:
        for condition, level, auc in [("original", 0, .9), ("K1", 1, .8),
                ("K4", 1, .7), ("K1_then_K4", 1, .5), ("K4_then_K1", 1, .55)]:
            rows.append({"key": trial_key(seed, level, condition), "results": {"hybrid": {"auc": auc}}})
    value = summarize(rows, "interaction", "toy", {"pair": [1, 4], "probes": ["hybrid"]}, [1], [42,123,456])
    cells = {r["contrast"]: r for r in value["cells"]}
    assert cells["interaction_AB"]["mean_delta"] == pytest.approx(.1)
    assert cells["interaction_BA"]["mean_delta"] == pytest.approx(.05)
    assert cells["order_AB-minus-BA"]["mean_delta"] == pytest.approx(-.05)
    assert all(r["test_status"] == "deterministic" for r in value["cells"])
