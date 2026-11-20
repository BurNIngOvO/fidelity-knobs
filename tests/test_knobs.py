"""
Pytest suite for Step 3 fidelity knob degradation functions.

Tests cover:
  - level=0.0 → identity (exact copy)
  - level=1.0 → maximum degradation (output differs from input)
  - Monotonicity of timestamps after timing knobs
  - dtype preservation
  - Determinism (same seed → same output)
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step3.knobs import (
    apply_timing_jitter,
    apply_id_permutation,
    apply_burst_ablation,
    apply_payload_degradation,
    apply_payload_degradation_partial,
    apply_cross_signal_decorrelation,
)


# ---------------------------------------------------------------------------
# Fixtures: synthetic benign CAN traffic
# ---------------------------------------------------------------------------
@pytest.fixture
def benign_data():
    """Synthetic benign CAN data: 1000 frames, 5 IDs, ~10ms period."""
    rng = np.random.default_rng(999)
    n = 1000
    # 5 IDs cycling with ~10ms period + small jitter
    can_ids = np.array([0x100, 0x200, 0x300, 0x400, 0x500] * (n // 5),
                       dtype=np.int32)
    base_iats = np.full(n - 1, 0.002)  # 2ms between frames
    jitter = rng.normal(0, 0.0001, size=n - 1)
    iats = np.maximum(base_iats + jitter, 1e-6)
    timestamps = np.zeros(n, dtype=np.float64)
    timestamps[1:] = np.cumsum(iats)
    dlcs = np.full(n, 8, dtype=np.int8)
    payloads = rng.integers(0, 256, size=(n, 8), dtype=np.uint8)
    return timestamps, can_ids, dlcs, payloads


@pytest.fixture
def bimodal_data():
    """Synthetic bimodal timing data (like MIRGU/ROAD) for burst ablation tests.

    Pattern: 5-frame bursts at 5μs IAT, separated by 2ms gaps.
    """
    rng = np.random.default_rng(888)
    frames_per_burst = 5
    n_bursts = 40
    n = frames_per_burst * n_bursts
    can_ids = np.tile(
        np.array([0x10, 0x20, 0x30, 0x40, 0x50], dtype=np.int32),
        n_bursts,
    )
    iats = []
    for b in range(n_bursts):
        for f in range(frames_per_burst - 1):
            iats.append(5e-6)    # 5 μs intra-burst
        if b < n_bursts - 1:
            iats.append(2e-3)    # 2 ms inter-burst
    iats = np.array(iats, dtype=np.float64)
    timestamps = np.zeros(n, dtype=np.float64)
    timestamps[1:] = np.cumsum(iats)
    dlcs = np.full(n, 8, dtype=np.int8)
    payloads = rng.integers(0, 256, size=(n, 8), dtype=np.uint8)
    return timestamps, can_ids, dlcs, payloads


# ===================================================================
# Knob 1: Timing Jitter
# ===================================================================
class TestTimingJitter:
    def test_identity_at_level_0(self, benign_data):
        ts, ids, _, _ = benign_data
        rng = np.random.default_rng((42, 1, 0))
        result = apply_timing_jitter(ts, ids, 0.0, rng)
        np.testing.assert_array_equal(result, ts)

    def test_modifies_at_level_1(self, benign_data):
        ts, ids, _, _ = benign_data
        rng = np.random.default_rng((42, 1, 100))
        result = apply_timing_jitter(ts, ids, 1.0, rng)
        assert not np.array_equal(result, ts)

    def test_monotonicity(self, benign_data):
        ts, ids, _, _ = benign_data
        for level in [0.25, 0.5, 0.75, 1.0]:
            rng = np.random.default_rng((42, 1, int(level * 100)))
            result = apply_timing_jitter(ts, ids, level, rng)
            diffs = np.diff(result)
            assert np.all(diffs >= 0), f"Non-monotonic at level={level}"

    def test_dtype(self, benign_data):
        ts, ids, _, _ = benign_data
        rng = np.random.default_rng((42, 1, 50))
        result = apply_timing_jitter(ts, ids, 0.5, rng)
        assert result.dtype == np.float64

    def test_deterministic(self, benign_data):
        ts, ids, _, _ = benign_data
        r1 = apply_timing_jitter(ts, ids, 0.5, np.random.default_rng((42, 1, 50)))
        r2 = apply_timing_jitter(ts, ids, 0.5, np.random.default_rng((42, 1, 50)))
        np.testing.assert_array_equal(r1, r2)

    def test_shape_preserved(self, benign_data):
        ts, ids, _, _ = benign_data
        rng = np.random.default_rng((42, 1, 75))
        result = apply_timing_jitter(ts, ids, 0.75, rng)
        assert result.shape == ts.shape


# ===================================================================
# Knob 2: ID Scheduling Permutation
# ===================================================================
class TestIDPermutation:
    def test_identity_at_level_0(self, benign_data):
        ts, ids, dlcs, pay = benign_data
        rng = np.random.default_rng((42, 2, 0))
        r_ts, r_ids, r_dlcs, r_pay = apply_id_permutation(
            ts, ids, dlcs, pay, 0.0, rng)
        np.testing.assert_array_equal(r_ts, ts)
        np.testing.assert_array_equal(r_ids, ids)
        np.testing.assert_array_equal(r_pay, pay)

    def test_modifies_at_level_1(self, benign_data):
        ts, ids, dlcs, pay = benign_data
        rng = np.random.default_rng((42, 2, 100))
        r_ts, r_ids, r_dlcs, r_pay = apply_id_permutation(
            ts, ids, dlcs, pay, 1.0, rng)
        # IDs should be shuffled
        assert not np.array_equal(r_ids, ids)
        # Timestamps should be unchanged
        np.testing.assert_array_equal(r_ts, ts)

    def test_id_payload_binding_preserved(self, benign_data):
        """Each (ID, payload) pair that appears in output also appeared in input."""
        ts, ids, dlcs, pay = benign_data
        rng = np.random.default_rng((42, 2, 100))
        _, r_ids, _, r_pay = apply_id_permutation(
            ts, ids, dlcs, pay, 1.0, rng)
        # Build set of original (id, payload_tuple) pairs
        originals = set()
        for i in range(len(ids)):
            originals.add((int(ids[i]), tuple(pay[i])))
        for i in range(len(r_ids)):
            pair = (int(r_ids[i]), tuple(r_pay[i]))
            assert pair in originals, f"Frame {i}: pair {pair} not in originals"

    def test_shape_preserved(self, benign_data):
        ts, ids, dlcs, pay = benign_data
        rng = np.random.default_rng((42, 2, 50))
        r_ts, r_ids, r_dlcs, r_pay = apply_id_permutation(
            ts, ids, dlcs, pay, 0.5, rng)
        assert r_ts.shape == ts.shape
        assert r_ids.shape == ids.shape
        assert r_pay.shape == pay.shape

    def test_deterministic(self, benign_data):
        ts, ids, dlcs, pay = benign_data
        args = (ts, ids, dlcs, pay, 0.5)
        _, r1, _, _ = apply_id_permutation(*args, np.random.default_rng((42, 2, 50)))
        _, r2, _, _ = apply_id_permutation(*args, np.random.default_rng((42, 2, 50)))
        np.testing.assert_array_equal(r1, r2)


# ===================================================================
# Knob 3: Burst-Structure Ablation
# ===================================================================
class TestBurstAblation:
    def test_identity_at_level_0(self, bimodal_data):
        ts, ids, _, _ = bimodal_data
        rng = np.random.default_rng((42, 3, 0))
        result = apply_burst_ablation(ts, ids, 0.0, rng)
        np.testing.assert_array_equal(result, ts)

    def test_spreads_bursts_at_level_1(self, bimodal_data):
        ts, ids, _, _ = bimodal_data
        rng = np.random.default_rng((42, 3, 100))
        result = apply_burst_ablation(ts, ids, 1.0, rng, burst_threshold_us=50.0)
        # After full ablation, the small (5μs) burst IATs should be much larger
        orig_iats = np.diff(ts)
        new_iats = np.diff(result)
        burst_orig = orig_iats[orig_iats < 50e-6]
        burst_new = new_iats[:len(burst_orig)]  # approximate check
        # At least the average of previously-burst IATs should increase
        # (since they are interpolated toward non-burst medians)
        assert np.mean(new_iats[orig_iats < 50e-6]) > np.mean(burst_orig) * 5

    def test_monotonicity(self, bimodal_data):
        ts, ids, _, _ = bimodal_data
        for level in [0.25, 0.5, 0.75, 1.0]:
            rng = np.random.default_rng((42, 3, int(level * 100)))
            result = apply_burst_ablation(ts, ids, level, rng)
            assert np.all(np.diff(result) >= 0), f"Non-monotonic at level={level}"

    def test_dtype(self, bimodal_data):
        ts, ids, _, _ = bimodal_data
        rng = np.random.default_rng((42, 3, 50))
        result = apply_burst_ablation(ts, ids, 0.5, rng)
        assert result.dtype == np.float64

    def test_no_burst_data_unaffected(self, benign_data):
        """On data without bursts (<50μs IATs), should behave like identity."""
        ts, ids, _, _ = benign_data  # all IATs ~2ms, no bursts
        rng = np.random.default_rng((42, 3, 100))
        result = apply_burst_ablation(ts, ids, 1.0, rng, burst_threshold_us=50.0)
        np.testing.assert_allclose(result, ts, atol=1e-9)


# ===================================================================
# Knob 4: Payload Degradation
# ===================================================================
class TestPayloadDegradation:
    def test_identity_at_level_0(self, benign_data):
        _, _, _, pay = benign_data
        rng = np.random.default_rng((42, 4, 0))
        result = apply_payload_degradation(pay, 0.0, rng)
        np.testing.assert_array_equal(result, pay)

    def test_modifies_at_level_1(self, benign_data):
        _, _, _, pay = benign_data
        rng = np.random.default_rng((42, 4, 100))
        result = apply_payload_degradation(pay, 1.0, rng)
        assert not np.array_equal(result, pay)

    def test_dtype_uint8(self, benign_data):
        _, _, _, pay = benign_data
        rng = np.random.default_rng((42, 4, 50))
        result = apply_payload_degradation(pay, 0.5, rng)
        assert result.dtype == np.uint8

    def test_shape_preserved(self, benign_data):
        _, _, _, pay = benign_data
        rng = np.random.default_rng((42, 4, 50))
        result = apply_payload_degradation(pay, 0.5, rng)
        assert result.shape == pay.shape

    def test_fraction_modified(self, benign_data):
        """Roughly `level` fraction of frames should be modified."""
        _, _, _, pay = benign_data
        level = 0.5
        rng = np.random.default_rng((42, 4, 50))
        result = apply_payload_degradation(pay, level, rng)
        changed = np.any(result != pay, axis=1).sum()
        frac = changed / len(pay)
        assert 0.3 < frac < 0.7, f"Expected ~50% modified, got {frac:.1%}"

    def test_deterministic(self, benign_data):
        _, _, _, pay = benign_data
        r1 = apply_payload_degradation(pay, 0.5, np.random.default_rng((42, 4, 50)))
        r2 = apply_payload_degradation(pay, 0.5, np.random.default_rng((42, 4, 50)))
        np.testing.assert_array_equal(r1, r2)


# ===================================================================
# Knob 4-partial: Per-Byte Payload Degradation
# ===================================================================
class TestPayloadDegradationPartial:
    def test_identity_at_level_0(self, benign_data):
        _, _, _, pay = benign_data
        rng = np.random.default_rng((42, 41, 0))
        result = apply_payload_degradation_partial(pay, 0.0, rng)
        np.testing.assert_array_equal(result, pay)

    def test_replaces_all_at_level_1(self, benign_data):
        """At level=1.0, every byte should be replaced (extremely unlikely to match)."""
        _, _, _, pay = benign_data
        rng = np.random.default_rng((42, 41, 100))
        result = apply_payload_degradation_partial(pay, 1.0, rng)
        # With 1000 frames * 8 bytes = 8000 bytes, the probability of even
        # one byte remaining identical by chance is ~8000/256 ≈ 31, but we
        # check that the vast majority changed.
        changed = (result != pay).sum()
        total = pay.size
        assert changed / total > 0.95, f"Expected >95% bytes changed, got {changed/total:.1%}"

    def test_intermediate_level_fraction(self, benign_data):
        """At level=0.5, approximately 50% of individual bytes should change."""
        _, _, _, pay = benign_data
        level = 0.5
        rng = np.random.default_rng((42, 41, 50))
        result = apply_payload_degradation_partial(pay, level, rng)
        changed = (result != pay).sum()
        frac = changed / pay.size
        assert 0.35 < frac < 0.65, f"Expected ~50% bytes changed, got {frac:.1%}"

    def test_shape_preserved(self, benign_data):
        _, _, _, pay = benign_data
        rng = np.random.default_rng((42, 41, 50))
        result = apply_payload_degradation_partial(pay, 0.5, rng)
        assert result.shape == pay.shape

    def test_deterministic(self, benign_data):
        _, _, _, pay = benign_data
        r1 = apply_payload_degradation_partial(pay, 0.5, np.random.default_rng((42, 41, 50)))
        r2 = apply_payload_degradation_partial(pay, 0.5, np.random.default_rng((42, 41, 50)))
        np.testing.assert_array_equal(r1, r2)


# ===================================================================
# Knob 5: Cross-Signal Decorrelation
# ===================================================================
class TestCrossSignalDecorrelation:
    def test_identity_at_level_0(self, benign_data):
        _, ids, _, pay = benign_data
        rng = np.random.default_rng((42, 5, 0))
        result = apply_cross_signal_decorrelation(pay, ids, 0.0, rng)
        np.testing.assert_array_equal(result, pay)

    def test_modifies_at_level_1(self, benign_data):
        _, ids, _, pay = benign_data
        rng = np.random.default_rng((42, 5, 100))
        result = apply_cross_signal_decorrelation(pay, ids, 1.0, rng)
        assert not np.array_equal(result, pay)

    def test_per_id_byte_range_preserved(self, benign_data):
        """At level=1.0, per-ID byte ranges should still be within original bounds."""
        _, ids, _, pay = benign_data
        rng = np.random.default_rng((42, 5, 100))
        result = apply_cross_signal_decorrelation(pay, ids, 1.0, rng)

        unique_ids = np.unique(ids)
        for cid in unique_ids:
            mask = ids == cid
            orig_min = pay[mask].min(axis=0)
            orig_max = pay[mask].max(axis=0)
            res_min = result[mask].min(axis=0)
            res_max = result[mask].max(axis=0)
            assert np.all(res_min >= orig_min), f"ID {cid}: min below original"
            assert np.all(res_max <= orig_max), f"ID {cid}: max above original"

    def test_dtype_uint8(self, benign_data):
        _, ids, _, pay = benign_data
        rng = np.random.default_rng((42, 5, 50))
        result = apply_cross_signal_decorrelation(pay, ids, 0.5, rng)
        assert result.dtype == np.uint8

    def test_shape_preserved(self, benign_data):
        _, ids, _, pay = benign_data
        rng = np.random.default_rng((42, 5, 50))
        result = apply_cross_signal_decorrelation(pay, ids, 0.5, rng)
        assert result.shape == pay.shape

    def test_deterministic(self, benign_data):
        _, ids, _, pay = benign_data
        r1 = apply_cross_signal_decorrelation(pay, ids, 0.5,
                                               np.random.default_rng((42, 5, 50)))
        r2 = apply_cross_signal_decorrelation(pay, ids, 0.5,
                                               np.random.default_rng((42, 5, 50)))
        np.testing.assert_array_equal(r1, r2)


# ===================================================================
# Input Validation & Edge Cases
# ===================================================================
class TestLevelValidation:
    """All 5 knobs must reject level values outside [0, 1]."""

    def test_rejects_level_above_1(self, benign_data):
        ts, ids, dlcs, pay = benign_data
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match="level must be in"):
            apply_timing_jitter(ts, ids, 2.0, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_id_permutation(ts, ids, dlcs, pay, 1.5, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_burst_ablation(ts, ids, 1.01, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_payload_degradation(pay, 2.0, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_payload_degradation_partial(pay, 2.0, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_cross_signal_decorrelation(pay, ids, 1.1, rng)

    def test_rejects_negative_level(self, benign_data):
        ts, ids, dlcs, pay = benign_data
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match="level must be in"):
            apply_timing_jitter(ts, ids, -0.5, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_id_permutation(ts, ids, dlcs, pay, -0.1, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_burst_ablation(ts, ids, -1.0, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_payload_degradation(pay, -0.01, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_payload_degradation_partial(pay, -0.01, rng)
        with pytest.raises(ValueError, match="level must be in"):
            apply_cross_signal_decorrelation(pay, ids, -0.5, rng)

    def test_empty_array(self):
        """n=0 inputs should return empty copies gracefully."""
        rng = np.random.default_rng(42)
        empty_ts = np.array([], dtype=np.float64)
        empty_ids = np.array([], dtype=np.int32)
        empty_dlcs = np.array([], dtype=np.int8)
        empty_pay = np.empty((0, 8), dtype=np.uint8)

        # Timing jitter: n<2 returns copy
        r = apply_timing_jitter(empty_ts, empty_ids, 0.5, rng)
        assert len(r) == 0

        # ID permutation: n=0 returns copies
        r_ts, r_ids, r_dlcs, r_pay = apply_id_permutation(
            empty_ts, empty_ids, empty_dlcs, empty_pay, 0.5, rng)
        assert len(r_ts) == 0

        # Burst ablation: n<2 returns copy
        r = apply_burst_ablation(empty_ts, empty_ids, 0.5, rng)
        assert len(r) == 0

        # Payload degradation: n=0 → empty copy
        r = apply_payload_degradation(empty_pay, 0.5, rng)
        assert r.shape == (0, 8)

        # Cross-signal: n=0 → empty copy
        r = apply_cross_signal_decorrelation(empty_pay, empty_ids, 0.5, rng)
        assert r.shape == (0, 8)

    def test_single_frame(self):
        """n=1 inputs should return copies without error."""
        rng = np.random.default_rng(42)
        ts1 = np.array([0.001], dtype=np.float64)
        ids1 = np.array([0x100], dtype=np.int32)
        dlcs1 = np.array([8], dtype=np.int8)
        pay1 = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.uint8)

        # Timing jitter: n<2 returns copy
        r = apply_timing_jitter(ts1, ids1, 0.5, rng)
        np.testing.assert_array_equal(r, ts1)

        # ID permutation: single frame, k<2 → no shuffle
        r_ts, r_ids, _, _ = apply_id_permutation(
            ts1, ids1, dlcs1, pay1, 0.5, rng)
        np.testing.assert_array_equal(r_ids, ids1)

        # Burst ablation: n<2 returns copy
        r = apply_burst_ablation(ts1, ids1, 0.5, rng)
        np.testing.assert_array_equal(r, ts1)

        # Payload degradation: may or may not modify the single frame
        r = apply_payload_degradation(pay1, 0.5, rng)
        assert r.shape == (1, 8)

        # Cross-signal: may or may not modify
        r = apply_cross_signal_decorrelation(pay1, ids1, 0.5, rng)
        assert r.shape == (1, 8)
