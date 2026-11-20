"""Meaningful mathematical edge cases for the new reanalysis wrapper."""
import copy

import pytest

from src.step3.revision_followup.reanalysis import absolute_envelope, endpoint_view


def points(values, levels=None):
    levels = levels or [i / (len(values) - 1) for i in range(len(values))]
    return [{"level": level, "mean": auc} for level, auc in zip(levels, values)]


def test_positive_gain_is_an_absolute_crossing():
    result = absolute_envelope(points([0.5, 0.7]), 0.05)
    assert result["boundary_level"] == pytest.approx(0.25)
    assert result["crossing_direction"] == "positive"


def test_reentry_is_separate_from_first_interval():
    result = absolute_envelope(points([0.5, 0.7, 0.3]), 0.05)
    assert result["boundary_level"] == pytest.approx(0.125)
    assert len(result["accepted_intervals"]) == 2
    assert result["accepted_intervals"][1] == pytest.approx([0.6875, 0.8125])


def test_equal_boundary_can_reach_grid_end():
    result = absolute_envelope(points([0.5, 0.625, 0.5]), 0.125)
    assert result["boundary_level"] == 1
    assert result["reaches_grid_end"]
    assert result["crossing_bracket"] is None


def test_exact_grid_boundary_before_exit():
    result = absolute_envelope(points([0.5, 0.625, 0.75]), 0.125)
    assert result["boundary_level"] == 0.5
    assert result["crossing_bracket"] == [0.5, 1.0]


@pytest.mark.parametrize("bad_points", [
    [{"level": 0.2, "mean": 0.5}, {"level": 1, "mean": 0.2}],
    [{"level": 0, "mean": 0.5}, {"level": 0, "mean": 0.2}],
    [{"level": 0, "mean": 0.5}, {"level": 1, "mean": float("nan")}],
    [{"level": 0, "mean": 0.5}, {"level": float("nan"), "mean": 0.2}],
])
def test_invalid_curves_rejected(bad_points):
    with pytest.raises(ValueError):
        absolute_envelope(bad_points, 0.05)


def test_endpoint_view_selects_labels_and_preserves_input():
    original = {"probe": {"seed": {"levels": [0, 0.25, 0.5, 1], "mean_auc": [0.8, 0.1, 0.6, 0.7]}}}
    snapshot = copy.deepcopy(original)
    projected = endpoint_view(original)
    assert projected["probe"]["seed"]["levels"] == [0, 1]
    assert projected["probe"]["seed"]["mean_auc"] == [0.8, 0.7]
    assert original == snapshot
