"""
Regression tests for timestamp rebasing, CI deduplication,
and checkpoint key fixes.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step2.main import rebase_attack_timestamps
from step3.utils import attack_subset_hash


# ============================================================================
# Timestamp Rebasing Tests
# ============================================================================
class TestTimestampRebasing:

    def test_basic_monotonic(self):
        """Concatenated timeline must be strictly monotonic after rebasing."""
        holdout_ts = np.array([10.0, 10.01, 10.02, 10.03])
        atk_ts = np.array([50.0, 50.01, 50.02])
        train_ts = np.linspace(0, 10.0, 10000)

        rebased = rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)
        combined = np.concatenate([holdout_ts, rebased])
        assert np.all(np.diff(combined) > 0), "Combined timeline must be monotonic"

    def test_backward_jump_fixed(self):
        """Rebasing must fix the case where attack timestamps precede holdout."""
        # Simulates Car-Hacking: benign ends ~1479121941, attack starts ~1478198376
        holdout_ts = np.array([1479121940.0, 1479121940.5, 1479121941.0])
        atk_ts = np.array([1478198376.0, 1478198376.5, 1478198377.0])
        train_ts = np.linspace(1479121000, 1479121940, 10000)

        rebased = rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)
        combined = np.concatenate([holdout_ts, rebased])
        assert np.all(np.diff(combined) > 0), "Backward jump must be fixed"

    def test_boundary_iat_equals_median(self):
        """Boundary IAT should equal the median benign IAT."""
        holdout_ts = np.array([10.0, 10.01, 10.02])
        atk_ts = np.array([50.0, 50.01, 50.02])
        train_ts = np.linspace(0, 10.0, 10001)
        median_iat = np.median(np.diff(train_ts))

        rebased = rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)
        boundary_iat = rebased[0] - holdout_ts[-1]

        np.testing.assert_allclose(boundary_iat, median_iat, rtol=1e-10)

    def test_internal_iats_preserved(self):
        """Internal IATs within attack data must be unchanged (constant offset)."""
        holdout_ts = np.array([10.0, 10.01])
        atk_ts = np.array([50.0, 50.005, 50.015, 50.017])
        train_ts = np.linspace(0, 10.0, 10000)

        original_iats = np.diff(atk_ts)
        rebased = rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)
        rebased_iats = np.diff(rebased)

        np.testing.assert_allclose(rebased_iats, original_iats, rtol=1e-12)

    def test_empty_attack_ts(self):
        """Empty attack timestamps should return empty array."""
        holdout_ts = np.array([10.0, 10.01])
        atk_ts = np.array([])
        train_ts = np.linspace(0, 10.0, 10000)

        rebased = rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)
        assert len(rebased) == 0

    def test_empty_holdout_ts(self):
        """Empty holdout timestamps should return copy of attack."""
        holdout_ts = np.array([])
        atk_ts = np.array([50.0, 50.01])
        train_ts = np.linspace(0, 10.0, 10000)

        rebased = rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)
        np.testing.assert_array_equal(rebased, atk_ts)

    def test_returns_copy(self):
        """Rebased array must be a new array (not modify input)."""
        holdout_ts = np.array([10.0, 10.01])
        atk_ts = np.array([50.0, 50.01])
        train_ts = np.linspace(0, 10.0, 10000)
        original = atk_ts.copy()

        rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)
        np.testing.assert_array_equal(atk_ts, original)


# ============================================================================
# CI Deduplication Tests
# ============================================================================
class TestCIDeduplication:

    def test_auc0_not_multiplied_by_knobs(self):
        """AUC0 sample count must equal seeds x attacks, not seeds x attacks x knobs."""
        from step3.analysis import compute_auc0_confidence
        import step3.analysis as analysis_mod

        # Create mock data: 3 knobs, 2 seeds, 2 attacks
        mock_results = {}
        for kid in ["1", "2", "3"]:
            mock_results[kid] = {
                "levels": {
                    "0.0": {
                        "seeds": {
                            "42": {
                                "atk_A": {"timing": {"roc_auc": 0.6}},
                                "atk_B": {"timing": {"roc_auc": 0.55}},
                            },
                            "123": {
                                "atk_A": {"timing": {"roc_auc": 0.62}},
                                "atk_B": {"timing": {"roc_auc": 0.58}},
                            },
                        }
                    }
                }
            }

        mock_all_data = {"test_dataset": {"results": mock_results}}

        original_baselines = analysis_mod.BASELINES
        analysis_mod.BASELINES = ["timing"]
        try:
            ci_map = compute_auc0_confidence(mock_all_data)
        finally:
            analysis_mod.BASELINES = original_baselines

        result = ci_map[("test_dataset", "timing")]
        assert result["n"] == 4, (
            f"Expected n=4 (2 seeds x 2 attacks), got n={result['n']}. "
            f"Possible N-inflation bug: same (seed, attack) counted multiple times."
        )

    def test_metadata_keys_skipped(self):
        """Keys starting with '_' (metadata) must not be counted as attacks."""
        from step3.analysis import compute_auc0_confidence
        import step3.analysis as analysis_mod

        mock_results = {
            "1": {
                "levels": {
                    "0.0": {
                        "seeds": {
                            "42": {
                                "atk_A": {"timing": {"roc_auc": 0.6}},
                                "_category": "injection",
                                "_n_attack_frames": 1000,
                            },
                        }
                    }
                }
            }
        }
        mock_all_data = {"test_dataset": {"results": mock_results}}

        original_baselines = analysis_mod.BASELINES
        analysis_mod.BASELINES = ["timing"]
        try:
            ci_map = compute_auc0_confidence(mock_all_data)
        finally:
            analysis_mod.BASELINES = original_baselines

        result = ci_map[("test_dataset", "timing")]
        assert result["n"] == 1, f"Expected n=1, got n={result['n']}. Metadata keys not skipped."


# ============================================================================
# Checkpoint Key Tests
# ============================================================================
class TestCheckpointKey:

    def test_different_subsets_different_hashes(self):
        """Different attack subsets must produce different hashes."""
        h1 = attack_subset_hash(["DoS", "Fuzzy", "gear", "RPM"])
        h2 = attack_subset_hash(["DoS", "Fuzzy"])
        assert h1 != h2

    def test_order_independent(self):
        """Hash must be order-independent (sorted internally)."""
        h1 = attack_subset_hash(["DoS", "Fuzzy", "gear"])
        h2 = attack_subset_hash(["gear", "DoS", "Fuzzy"])
        assert h1 == h2

    def test_deterministic(self):
        """Same input must always produce the same hash."""
        h1 = attack_subset_hash(["a", "b", "c"])
        h2 = attack_subset_hash(["a", "b", "c"])
        assert h1 == h2

    def test_hash_length(self):
        """Hash must be 8 hex characters."""
        h = attack_subset_hash(["DoS", "Fuzzy"])
        assert len(h) == 8
        assert all(c in "0123456789abcdef" for c in h)
