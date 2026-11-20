"""Scientific invariants of matched random and contiguous training omissions."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.availability.transform import apply_mask, diagnostics, omission_masks


@pytest.fixture
def stream():
    rng = np.random.default_rng(718)
    ids = np.repeat(np.array([1, 257, 0x1FFFFFFF], dtype=np.uint32), [101, 67, 3])
    rng.shuffle(ids)
    n = len(ids)
    ts = np.r_[0.0, np.cumsum(rng.choice([0., .001, .005], n - 1))]
    payload = rng.integers(0, 256, (n, 8), dtype=np.uint8)
    return ts, ids, np.full(n, 8, dtype=np.uint8), payload


@pytest.mark.parametrize("fraction", [0, .01, .1, .3, .5, 1])
def test_exact_matching_counts_endpoints_and_mean_iat(stream, fraction):
    masks = omission_masks(stream[1], fraction, 42)
    retained = {name: apply_mask(stream, mask) for name, mask in masks.items()}
    for cid in np.unique(stream[1]):
        indices = np.flatnonzero(stream[1] == cid)
        expected = min(int(np.floor(fraction * len(indices))), max(len(indices) - 2, 0))
        for mask in masks.values():
            assert np.count_nonzero(~mask[indices]) == expected
            assert mask[indices[0]] and mask[indices[-1]]
        time_arrays = [train[0][train[1] == cid] for train in retained.values()]
        assert len(time_arrays[0]) == len(time_arrays[1])
        assert np.mean(np.diff(time_arrays[0])) == pytest.approx(np.mean(np.diff(time_arrays[1])))
        np.testing.assert_array_equal(time_arrays[0][[0, -1]], stream[0][indices[[0, -1]]])
    for train in retained.values():
        np.testing.assert_array_equal(train[0][[0, -1]], stream[0][[0, -1]])


def test_contiguous_means_adjacent_occurrences_of_each_id(stream):
    mask = omission_masks(stream[1], .3, 42)["contiguous"]
    for cid in np.unique(stream[1]):
        removed_occurrences = np.flatnonzero(~mask[stream[1] == cid])
        if len(removed_occurrences) > 1:
            np.testing.assert_array_equal(np.diff(removed_occurrences), 1)


@pytest.mark.parametrize("seed", [0, 42, 2**40])
def test_reproducible_nested_masks_and_global_rng_independence(stream, seed):
    previous = {mode: np.ones(len(stream[1]), dtype=bool) for mode in ("random", "contiguous")}
    for fraction in np.linspace(0, 1, 31):
        masks = omission_masks(stream[1], float(fraction), seed)
        np.random.default_rng(123).random(1000)
        repeated = omission_masks(stream[1], float(fraction), seed)
        for mode in masks:
            np.testing.assert_array_equal(masks[mode], repeated[mode])
            assert np.all(~masks[mode][~previous[mode]])
        previous = masks


def test_large_integer_ids_and_unrelated_ids_do_not_change_mask():
    cid = 2**63 + 17
    ids = np.full(100, cid, dtype=np.uint64)
    extra = np.full(35, 12, dtype=np.uint64)
    one = omission_masks(ids, .2, 7)
    more = omission_masks(np.r_[extra, ids], .2, 7)
    for mode in one:
        np.testing.assert_array_equal(one[mode], more[mode][len(extra):])
    assert not np.array_equal(one["random"], omission_masks(ids, .2, 8)["random"])


def test_zero_and_full_fraction_protect_short_ids():
    ids = np.array([1, 2, 3, 4, 2, 3, 4, 3, 4, 4])
    for mask in omission_masks(ids, 0, 0).values():
        assert np.all(mask)
    expected = np.array([True, True, True, True, True, False, False, True, False, True])
    for mask in omission_masks(ids, 1, 0).values():
        np.testing.assert_array_equal(mask, expected)


def test_apply_mask_preserves_alignment_and_copies_input(stream):
    before = tuple(array.copy() for array in stream)
    mask = omission_masks(stream[1], .3, 42)["random"]
    changed = apply_mask(stream, mask)
    for old, new, saved in zip(stream, changed, before):
        np.testing.assert_array_equal(new, saved[mask])
        assert new.dtype == old.dtype
        assert not np.shares_memory(old, new)
        new[...] = 0
        np.testing.assert_array_equal(old, saved)


def test_diagnostics_are_json_serializable_and_track_real_changes(stream):
    mask = omission_masks(stream[1], .3, 42)["contiguous"]
    changed = apply_mask(stream, mask)
    result = diagnostics(stream, changed, mask)
    json.dumps(result, allow_nan=False)
    assert result["removed_count"] == np.count_nonzero(~mask)
    assert result["global_span_preserved"]
    assert result["summary"]["all_id_endpoints_preserved"]
    assert result["changed"]["count"] == len(changed[0])
    assert result["changed"]["zero_gap_count"] == np.count_nonzero(np.diff(changed[0]) == 0)
    assert result["changed"]["rate_hz"] < result["original"]["rate_hz"]
    for row in result["per_id"]:
        ts = changed[0][changed[1] == row["can_id"]]
        gaps = np.diff(ts)
        expected = float(np.mean(gaps > 10 * np.median(gaps)))
        assert row["changed"]["fraction_gaps_above_10x_median"] == expected


def test_singleton_and_zero_span_diagnostics_are_finite():
    for n in (1, 4):
        stream = (np.zeros(n), np.zeros(n, dtype=int), np.ones(n, dtype=int),
                  np.zeros((n, 8), dtype=np.uint8))
        result = diagnostics(stream, stream, np.ones(n, dtype=bool))
        json.dumps(result, allow_nan=False)
        assert result["changed"]["rate_hz"] is None
        assert result["changed"]["cv_iat"] is None
        assert result["changed"]["unique_payload_count"] == 1


@pytest.mark.parametrize("timestamps, removed", [(np.r_[np.arange(31.), 100.], 1),
                                                (np.r_[np.zeros(31), 100.], 0)])
def test_default_timing_clipping_guards_include_zero_intervals(timestamps, removed):
    n = len(timestamps)
    stream = (timestamps, np.ones(n, dtype=int), np.ones(n, dtype=int),
              np.zeros((n, 8), dtype=np.uint8))
    row = diagnostics(stream, stream, np.ones(n, dtype=bool))["per_id"][0]
    assert row["changed"]["gaps_above_10x_median_count"] == 1
    for probe in row["default_timing_fit"]["changed"].values():
        assert probe["eligible_before_clipping"]
        assert probe["removed_iat_count"] == removed
        assert probe["retained_iat_count"] == n - 1 - removed


@pytest.mark.parametrize("fraction", [-.01, 1.01, float("nan"), float("inf"), "0.1", True])
def test_invalid_fraction_rejected(fraction):
    with pytest.raises(ValueError, match="fraction"):
        omission_masks(np.arange(10), fraction, 0)


@pytest.mark.parametrize("seed", [-1, 1.5, "1", True])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ValueError, match="seed"):
        omission_masks(np.arange(10), .1, seed)


@pytest.mark.parametrize("ids", [[], [[1, 2]], [1., 2.], [-1, 2], [True, False]])
def test_invalid_ids_rejected(ids):
    with pytest.raises(ValueError, match="CAN IDs"):
        omission_masks(ids, .1, 0)


def test_invalid_training_masks_and_diagnostic_alignment_rejected(stream):
    n = len(stream[0])
    for mask in (np.ones(n, dtype=int), np.ones(n - 1, dtype=bool),
                 np.ones((n, 1), dtype=bool), np.zeros(n, dtype=bool)):
        with pytest.raises(ValueError, match="mask"):
            apply_mask(stream, mask)
    for bad in (stream[:3], (stream[0][:-1], *stream[1:]),
                (*stream[:3], stream[3][:, 0]), (stream[0][::-1], *stream[1:])):
        with pytest.raises(ValueError):
            apply_mask(bad, np.ones(n, dtype=bool))
    for value in (float("nan"), float("inf")):
        times = stream[0].copy()
        times[0] = value
        with pytest.raises(ValueError, match="finite"):
            apply_mask((times, *stream[1:]), np.ones(n, dtype=bool))
    mask = omission_masks(stream[1], .3, 42)["random"]
    changed = apply_mask(stream, mask)
    changed[3][0, 0] ^= 1
    with pytest.raises(ValueError, match="do not match"):
        diagnostics(stream, changed, mask)
