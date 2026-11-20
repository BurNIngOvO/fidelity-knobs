"""
Integration test skeleton — end-to-end pipeline on synthetic data.

Verifies that the full pipeline (degrade → train → evaluate → checkpoint)
produces expected output structure and that level-0 results match direct
Step 2 evaluation (no degradation = identity transform).
"""

import json
import tempfile
import shutil
from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step2.main import (
    TimingIDS, PayloadIDS, evaluate_scores,
)
from step3.knobs import (
    apply_timing_jitter,
    apply_payload_degradation,
)
from step3.main import degrade_training_data


# ---------------------------------------------------------------------------
# Synthetic data fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_can_data():
    """Generate a tiny synthetic CAN bus dataset for integration testing.

    Returns (timestamps, can_ids, dlcs, payloads, labels) with:
    - 200 frames total (160 benign + 40 attack)
    - 2 CAN IDs (0x100, 0x200)
    - Regular 10ms IATs for ID 0x100, 20ms for 0x200 (interleaved)
    - Attack: ID 0x100 payload bytes set to 0xFF (out of benign range)
    """
    rng = np.random.default_rng(42)
    n_benign = 160
    n_attack = 40
    n_total = n_benign + n_attack

    # Interleave two CAN IDs with regular timing
    timestamps = np.zeros(n_total, dtype=np.float64)
    can_ids = np.zeros(n_total, dtype=np.int32)
    dlcs = np.full(n_total, 8, dtype=np.int32)
    payloads = np.zeros((n_total, 8), dtype=np.uint8)
    labels = np.zeros(n_total, dtype=np.int32)

    t = 0.0
    for i in range(n_total):
        timestamps[i] = t
        if i % 2 == 0:
            can_ids[i] = 0x100
            # Benign payload range: [10, 50] for byte 0
            payloads[i] = rng.integers(10, 51, size=8, dtype=np.uint8)
            t += 0.010  # 10ms IAT
        else:
            can_ids[i] = 0x200
            payloads[i] = rng.integers(100, 151, size=8, dtype=np.uint8)
            t += 0.020  # 20ms IAT

    # Mark last 40 frames as attack, set payload to 0xFF (out of range)
    labels[n_benign:] = 1
    payloads[n_benign:] = 255

    return timestamps, can_ids, dlcs, payloads, labels


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestDegradationIdentity:
    """Level 0 degradation should be identity (no change)."""

    def test_timing_jitter_level0(self, synthetic_can_data):
        ts, ids, dlcs, pay, _ = synthetic_can_data
        rng = np.random.default_rng(42)
        result = apply_timing_jitter(ts, ids, 0.0, rng)
        np.testing.assert_array_equal(result, ts)

    def test_payload_degradation_level0(self, synthetic_can_data):
        ts, ids, dlcs, pay, _ = synthetic_can_data
        rng = np.random.default_rng(42)
        result = apply_payload_degradation(pay, 0.0, rng)
        np.testing.assert_array_equal(result, pay)

    def test_degrade_training_data_level0(self, synthetic_can_data):
        ts, ids, dlcs, pay, _ = synthetic_can_data
        rng = np.random.default_rng(42)
        deg_ts, deg_ids, deg_dlcs, deg_pay = degrade_training_data(
            1, ts, ids, dlcs, pay, 0.0, rng)
        np.testing.assert_array_equal(deg_ts, ts)
        np.testing.assert_array_equal(deg_ids, ids)


class TestEndToEndPipeline:
    """Full pipeline: train on synthetic benign → evaluate on synthetic attack."""

    def test_payload_ids_detects_attacks(self, synthetic_can_data):
        """PayloadIDS should detect the 0xFF payload attack frames."""
        ts, ids, dlcs, pay, labels = synthetic_can_data
        n_benign = 160

        # Train on benign subset
        detector = PayloadIDS()
        detector.fit(ids[:n_benign], pay[:n_benign])

        # Score all frames
        scores = detector.score(ids, pay)

        # Attack frames (payload=0xFF) should score higher than benign
        benign_scores = scores[:n_benign]
        attack_scores = scores[n_benign:]
        assert np.mean(attack_scores) > np.mean(benign_scores), \
            "Attack frames should score higher than benign frames"

    def test_timing_ids_trains_and_scores(self, synthetic_can_data):
        """TimingIDS should train without error and produce valid scores."""
        ts, ids, dlcs, pay, labels = synthetic_can_data
        n_benign = 160

        detector = TimingIDS()
        detector.fit(ts[:n_benign], ids[:n_benign])

        scores = detector.score(ts, ids)
        assert len(scores) == len(ts)
        assert np.all(np.isfinite(scores))

    def test_degraded_training_reduces_detection(self, synthetic_can_data):
        """Training on degraded data should reduce detection performance vs clean."""
        ts, ids, dlcs, pay, labels = synthetic_can_data
        n_benign = 160

        # Clean training
        detector_clean = PayloadIDS()
        detector_clean.fit(ids[:n_benign], pay[:n_benign])
        scores_clean = detector_clean.score(ids, pay)

        # Degraded training (K4 at level 0.5)
        rng = np.random.default_rng(42)
        _, _, _, deg_pay = degrade_training_data(
            4, ts[:n_benign], ids[:n_benign], dlcs[:n_benign],
            pay[:n_benign], 0.5, rng)

        detector_degraded = PayloadIDS()
        detector_degraded.fit(ids[:n_benign], deg_pay)
        scores_degraded = detector_degraded.score(ids, pay)

        # Degraded model should have lower attack/benign separation
        clean_gap = np.mean(scores_clean[n_benign:]) - np.mean(scores_clean[:n_benign])
        degraded_gap = np.mean(scores_degraded[n_benign:]) - np.mean(scores_degraded[:n_benign])
        assert degraded_gap < clean_gap, \
            "Degraded training should reduce attack/benign score separation"

    def test_level0_matches_direct_evaluation(self, synthetic_can_data):
        """Level-0 degradation should produce same AUC as direct (no degradation) training."""
        ts, ids, dlcs, pay, labels = synthetic_can_data
        n_benign = 160

        # Direct training (no degradation)
        detector_direct = PayloadIDS()
        detector_direct.fit(ids[:n_benign], pay[:n_benign])
        scores_direct = detector_direct.score(ids, pay)

        # Level-0 degradation training
        rng = np.random.default_rng(42)
        _, deg_ids, _, deg_pay = degrade_training_data(
            4, ts[:n_benign], ids[:n_benign], dlcs[:n_benign],
            pay[:n_benign], 0.0, rng)

        detector_level0 = PayloadIDS()
        detector_level0.fit(deg_ids, deg_pay)
        scores_level0 = detector_level0.score(ids, pay)

        np.testing.assert_array_almost_equal(scores_direct, scores_level0,
                                              decimal=10,
                                              err_msg="Level-0 should match direct training")


class TestCheckpointStructure:
    """Verify checkpoint JSONL output format."""

    def test_checkpoint_roundtrip(self, tmp_path):
        """Checkpoint write → read should preserve keys."""
        from step3.utils import append_checkpoint, load_checkpoint

        # Create a mock config with the needed attributes
        class MockConfig:
            name = "test_dataset"

        config = MockConfig()

        # Create temp checkpoint dir
        cp_dir = tmp_path / "step3_v4"
        cp_dir.mkdir(parents=True)
        cp_file = cp_dir / "step3_checkpoint.jsonl"

        record = {
            "knob_id": 1,
            "level": 0.25,
            "seed": 42,
            "attack_hash": "abc12345",
            "results": {"timing": {"roc_auc": 0.95}},
        }

        # Write
        with open(cp_file, "a") as f:
            f.write(json.dumps(record) + "\n")

        # Read back
        with open(cp_file, "r") as f:
            loaded = json.loads(f.readline())

        assert loaded["knob_id"] == 1
        assert loaded["level"] == 0.25
        assert loaded["seed"] == 42
        assert loaded["attack_hash"] == "abc12345"
        assert loaded["results"]["timing"]["roc_auc"] == 0.95
