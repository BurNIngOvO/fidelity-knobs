"""Regression checks for epoch-origin rounding and paired reference direction."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.revision_followup.precision_controls import relative_duration_control, summarize, origin_invariance
from step3.revision_followup.controls import duration_controls, trial_key


def test_relative_control_preserves_positive_gap_lost_at_epoch_origin():
    origin = 1.5e9
    original = (origin + np.array([0, 1e-6, 2e-6, 3e-6]), np.ones(4),
                np.full(4, 8), np.zeros((4, 8), dtype=np.uint8))
    changed = (origin + np.array([0, 1e-6, 1e-6, .003]), *original[1:])
    old = duration_controls(original, changed)["duration_normalized"]
    new = relative_duration_control(original, changed)
    assert np.sum(np.diff(old[0]) == 0) > np.sum(np.diff(new[0]) == 0)
    np.testing.assert_array_equal(np.diff(new[0]) == 0, np.diff(changed[0]) == 0)
    assert new[0][-1] == pytest.approx(original[0][-1] - original[0][0])
    assert new[0][0] == 0
    assert all(a is b for a, b in zip(new[1:], original[1:]))


def test_origin_translation_leaves_actual_probe_features_identical():
    rng = np.random.default_rng(57)
    train = (1.5e9 + np.arange(900) * .000137, np.tile(np.arange(3), 300),
             np.full(900, 8), rng.integers(0, 256, (900, 8), dtype=np.uint8))
    assert origin_invariance(train)["all_22_hybrid_features"] == "bitwise_identical"


def test_precision_comparisons_have_expected_reference_signs():
    seeds = [42, 123, 456]
    rows, refs = [], {}
    for seed in seeds:
        for condition, level, auc in [("original", 0, .9), ("K1_operator", 1, .6),
                                      ("K1_duration_normalized", 1, .7)]:
            key = trial_key(seed, level, condition)
            refs[key] = {"key": key, "results": {"hybrid": {"auc": auc}}}
        rows.append({"key": trial_key(seed, 1, "K1_relative_normalized"),
                     "results": {"hybrid": {"auc": .8}}})
    cells = summarize(rows, refs, "toy", {"knobs": [1], "probes": ["hybrid"]}, [1], seeds)
    values = {c["contrast"]: c for c in cells}
    for contrast, delta in [("relative-original", -.1), ("relative-operator", .2), ("relative-epoch", .1)]:
        assert values[contrast]["mean_delta"] == pytest.approx(delta)
        assert values[contrast]["test_status"] == "deterministic"
