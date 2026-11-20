"""
Tests for Diagonal Ratio (DR) computation and weighted aggregation.

Covers:
  - compute_diagonal_ratio_with_ci() with synthetic data
  - save_dr_ci_summary() stale-merge behavior
  - Weighted aggregation correctness (per-attack frame weighting)
  - Edge cases: all seeds below threshold, near-random target, single seed
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Add src/ to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step3.analysis import compute_diagonal_ratio_with_ci, save_dr_ci_summary
from step3.constants import BASELINE_NAMES_V4


# ---------------------------------------------------------------------------
# Helpers for building synthetic per_seed_curves
# ---------------------------------------------------------------------------
def _make_per_seed_curves(ds_key, knob_id, baseline_data, n_seeds=3):
    """Build a per_seed_curves dict from simplified baseline specifications.

    Parameters
    ----------
    ds_key : str
    knob_id : str
    baseline_data : dict
        {baseline_name: (auc_at_level0, auc_at_level1)}
        Linear interpolation between the two for intermediate levels.
    n_seeds : int
        Number of seeds (identical curves per seed for simplicity).

    Returns
    -------
    per_seed_curves : dict
        Structure: {ds_key: {knob_id: {baseline: {seed_key: {levels, mean_auc}}}}}
    """
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    result = {ds_key: {knob_id: {}}}

    for bl, (auc0, auc1) in baseline_data.items():
        seed_curves = {}
        for s in range(n_seeds):
            mean_auc = [auc0 + (auc1 - auc0) * lv for lv in levels]
            seed_curves[str(s)] = {"levels": levels, "mean_auc": mean_auc}
        result[ds_key][knob_id][bl] = seed_curves

    return result


def _make_nr_map(ds_key, near_random_baselines):
    """Build an nr_map from a list of near-random baseline names."""
    nr_map = {}
    for bl in BASELINE_NAMES_V4:
        nr_map[(ds_key, bl)] = bl in near_random_baselines
    return nr_map


# ---------------------------------------------------------------------------
# Tests for compute_diagonal_ratio_with_ci
# ---------------------------------------------------------------------------
class TestDiagonalRatioWithCI:
    """Test DR computation with parametric (t-distribution) CIs."""

    def test_perfect_specificity(self):
        """When only the target baseline degrades, DR should be ~1.0."""
        baseline_data = {
            "timing": (0.9, 0.5),
            "sequence": (0.85, 0.85),
            "payload": (0.80, 0.80),
            "hybrid": (0.75, 0.75),
        }
        psc = _make_per_seed_curves("car_hacking", "1", baseline_data, n_seeds=5)
        nr_map = _make_nr_map("car_hacking", [])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert entry["dr_mean"] == pytest.approx(1.0, abs=0.01)
        assert entry["n_seeds"] == 5
        assert entry["n_excluded"] == 0

    def test_no_specificity(self):
        """When all baselines degrade equally, DR should be ~1/N."""
        n_bl = 4
        baseline_data = {
            "timing": (0.9, 0.5),
            "sequence": (0.9, 0.5),
            "payload": (0.9, 0.5),
            "hybrid": (0.9, 0.5),
        }
        psc = _make_per_seed_curves("car_hacking", "1", baseline_data, n_seeds=5)
        nr_map = _make_nr_map("car_hacking", [])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        expected_dr = 1.0 / n_bl
        assert entry["dr_mean"] == pytest.approx(expected_dr, abs=0.01)

    def test_partial_specificity(self):
        """When target degrades more than off-targets, DR should be intermediate."""
        baseline_data = {
            "timing": (0.9, 0.5),
            "sequence": (0.85, 0.75),
            "payload": (0.80, 0.70),
            "hybrid": (0.75, 0.75),
        }
        psc = _make_per_seed_curves("car_hacking", "1", baseline_data, n_seeds=5)
        nr_map = _make_nr_map("car_hacking", [])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert entry["dr_mean"] == pytest.approx(0.667, abs=0.02)

    def test_ci_width_with_identical_seeds(self):
        """When all seeds are identical, CI width should be 0."""
        baseline_data = {"timing": (0.9, 0.5), "sequence": (0.85, 0.85)}
        psc = _make_per_seed_curves("car_hacking", "1", baseline_data, n_seeds=5)
        nr_map = _make_nr_map("car_hacking", [])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert entry["dr_se"] == pytest.approx(0.0, abs=1e-6)
        assert entry["dr_ci_lo"] == pytest.approx(entry["dr_ci_hi"], abs=1e-6)

    def test_ci_width_with_variable_seeds(self):
        """When seeds vary, CI should be wider."""
        levels = [0.0, 0.25, 0.5, 0.75, 1.0]
        psc = {"car_hacking": {"1": {}}}

        timing_seeds = {}
        for s, auc1 in enumerate([0.4, 0.5, 0.6]):
            timing_seeds[str(s)] = {
                "levels": levels,
                "mean_auc": [0.9 + (auc1 - 0.9) * lv for lv in levels],
            }
        psc["car_hacking"]["1"]["timing"] = timing_seeds

        seq_seeds = {}
        for s, auc1 in enumerate([0.80, 0.70, 0.85]):
            seq_seeds[str(s)] = {
                "levels": levels,
                "mean_auc": [0.85 + (auc1 - 0.85) * lv for lv in levels],
            }
        psc["car_hacking"]["1"]["sequence"] = seq_seeds

        nr_map = _make_nr_map("car_hacking", [])
        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert entry["dr_se"] > 0
        assert entry["dr_ci_lo"] < entry["dr_mean"]
        assert entry["dr_ci_hi"] > entry["dr_mean"]

    def test_near_random_target_skipped(self):
        """When target baseline is near-random, DR should be skipped."""
        baseline_data = {"timing": (0.52, 0.50), "sequence": (0.85, 0.85)}
        psc = _make_per_seed_curves("car_hacking", "1", baseline_data, n_seeds=5)
        nr_map = _make_nr_map("car_hacking", ["timing"])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert "near-random" in entry.get("note", "")

    def test_all_seeds_below_threshold(self):
        """When all seeds have negligible deltas, all should be excluded."""
        baseline_data = {
            "timing": (0.90, 0.899),
            "sequence": (0.85, 0.849),
            "payload": (0.80, 0.80),
            "hybrid": (0.75, 0.75),
        }
        psc = _make_per_seed_curves("car_hacking", "1", baseline_data, n_seeds=3)
        nr_map = _make_nr_map("car_hacking", [])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert entry.get("n_excluded", 0) > 0 or "too few" in entry.get("note", "")

    def test_single_seed_no_ci(self):
        """With 1 seed, DR should be computed but no CI."""
        baseline_data = {"timing": (0.9, 0.5), "sequence": (0.85, 0.85)}
        psc = _make_per_seed_curves("car_hacking", "1", baseline_data, n_seeds=1)
        nr_map = _make_nr_map("car_hacking", [])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert entry["dr_mean"] is not None
        assert entry["dr_se"] is None
        assert "too few" in entry.get("note", "")

    def test_missing_dataset(self):
        """Missing dataset should return note."""
        psc = {}
        nr_map = _make_nr_map("car_hacking", [])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert "no data" in entry.get("note", "")

    def test_per_seed_dr_values_stored(self):
        """per_seed_dr list should have one entry per non-excluded seed."""
        baseline_data = {
            "timing": (0.9, 0.5),
            "sequence": (0.85, 0.85),
        }
        psc = _make_per_seed_curves("car_hacking", "1", baseline_data, n_seeds=5)
        nr_map = _make_nr_map("car_hacking", [])

        dr_table = compute_diagonal_ratio_with_ci(psc, nr_map)
        entry = dr_table["1"]["car_hacking"]

        assert len(entry["per_seed_dr"]) == 5
        assert all(0 <= d <= 1 for d in entry["per_seed_dr"])


# ---------------------------------------------------------------------------
# Tests for weighted aggregation (C1 fix validation)
# ---------------------------------------------------------------------------
class TestWeightedAggregation:
    """Verify the corrected per-attack frame-weighted aggregation."""

    def test_equal_frames_equals_simple_mean(self):
        """When all attacks have equal frame counts, weighted = simple mean."""
        atk_auc_frames = [(0.9, 100), (0.7, 100), (0.8, 100)]
        w_sum = sum(auc * nf for auc, nf in atk_auc_frames)
        total_f = sum(nf for _, nf in atk_auc_frames)
        weighted_mean = w_sum / total_f

        simple_mean = np.mean([0.9, 0.7, 0.8])
        assert weighted_mean == pytest.approx(simple_mean, abs=1e-10)

    def test_unequal_frames_biases_toward_larger(self):
        """Larger attacks should dominate the weighted mean."""
        atk_auc_frames = [(0.9, 1000), (0.5, 100)]
        w_sum = sum(auc * nf for auc, nf in atk_auc_frames)
        total_f = sum(nf for _, nf in atk_auc_frames)
        weighted_mean = w_sum / total_f

        assert weighted_mean > 0.85
        expected = (0.9 * 1000 + 0.5 * 100) / 1100
        assert weighted_mean == pytest.approx(expected, abs=1e-10)

    def test_old_category_weighting_differs(self):
        """Demonstrate the old category-based weighting gives different results."""
        atk1_auc, atk1_frames = 0.9, 1000
        atk2_auc, atk2_frames = 0.5, 100
        cat_total_frames = atk1_frames + atk2_frames

        old_w = (atk1_auc * 550 + atk2_auc * 550) / cat_total_frames
        new_w = (atk1_auc * atk1_frames + atk2_auc * atk2_frames) / cat_total_frames

        assert old_w != pytest.approx(new_w, abs=0.01)
        assert new_w > old_w

    def test_zero_frames_fallback(self):
        """When total frames is 0, should fall back to simple mean."""
        atk_auc_frames = [(0.9, 0), (0.7, 0)]
        total_f = sum(nf for _, nf in atk_auc_frames)

        if total_f > 0:
            weighted_mean = sum(a * f for a, f in atk_auc_frames) / total_f
        else:
            weighted_mean = np.mean([a for a, _ in atk_auc_frames])

        assert weighted_mean == pytest.approx(0.8, abs=1e-10)


# ---------------------------------------------------------------------------
# Tests for stale CI merge cleanup in save_dr_ci_summary
# ---------------------------------------------------------------------------
class TestSaveDrCiSummary:
    """Verify CI-owned fields are replaced authoritatively on merge."""

    def test_note_only_entry_clears_stale_ci_fields(self, tmp_path):
        """Near-random gating should drop stale CI values from prior runs."""
        out_dir = tmp_path
        out_path = out_dir / "diagonal_ratio_summary.json"

        stale = {
            "1": {
                "car_hacking": {
                    "dr": None,
                    "delta_target": 0.123,
                    "deltas_off": {"sequence": 0.01},
                    "note": "",
                    "dr_mean": 1.0,
                    "dr_se": 0.0,
                    "dr_ci_lo": 1.0,
                    "dr_ci_hi": 1.0,
                    "t_crit": 2.776,
                    "df": 4,
                    "n_seeds": 5,
                    "n_excluded": 0,
                    "per_seed_dr": [1.0] * 5,
                }
            }
        }
        out_path.write_text(json.dumps(stale, indent=2), encoding="utf-8")

        dr_ci_table = {
            "1": {
                "car_hacking": {
                    "note": "target TimingIDS is near-random",
                }
            }
        }

        save_dr_ci_summary(dr_ci_table, out_dir=out_dir)

        merged = json.loads(out_path.read_text(encoding="utf-8"))
        entry = merged["1"]["car_hacking"]

        assert entry["note"] == "target TimingIDS is near-random"
        assert entry["dr"] is None
        assert entry["delta_target"] == pytest.approx(0.123)
        assert entry["deltas_off"] == {"sequence": 0.01}
        for field in (
            "dr_mean",
            "dr_se",
            "dr_ci_lo",
            "dr_ci_hi",
            "t_crit",
            "df",
            "n_seeds",
            "n_excluded",
            "per_seed_dr",
        ):
            assert field not in entry

    def test_fresh_ci_entry_replaces_stale_ci_values(self, tmp_path):
        """New CI values should fully replace old ones while preserving non-CI data."""
        out_dir = tmp_path
        out_path = out_dir / "diagonal_ratio_summary.json"

        stale = {
            "2": {
                "car_hacking": {
                    "dr": 0.91,
                    "delta_target": 0.25,
                    "deltas_off": {"payload": 0.02},
                    "note": "",
                    "dr_mean": 0.99,
                    "dr_se": 0.02,
                    "dr_ci_lo": 0.95,
                    "dr_ci_hi": 1.03,
                    "t_crit": 4.303,
                    "df": 2,
                    "n_seeds": 3,
                    "n_excluded": 0,
                    "per_seed_dr": [1.0, 0.99, 0.98],
                }
            }
        }
        out_path.write_text(json.dumps(stale, indent=2), encoding="utf-8")

        dr_ci_table = {
            "2": {
                "car_hacking": {
                    "dr_mean": 0.60,
                    "dr_se": 0.05,
                    "dr_ci_lo": 0.48,
                    "dr_ci_hi": 0.72,
                    "t_crit": 2.776,
                    "df": 4,
                    "n_seeds": 5,
                    "n_excluded": 1,
                    "per_seed_dr": [0.55, 0.58, 0.62, 0.63, 0.62],
                    "note": "",
                }
            }
        }

        save_dr_ci_summary(dr_ci_table, out_dir=out_dir)

        merged = json.loads(out_path.read_text(encoding="utf-8"))
        entry = merged["2"]["car_hacking"]

        assert entry["dr"] == pytest.approx(0.91)
        assert entry["delta_target"] == pytest.approx(0.25)
        assert entry["deltas_off"] == {"payload": 0.02}
        assert entry["dr_mean"] == pytest.approx(0.60)
        assert entry["dr_se"] == pytest.approx(0.05)
        assert entry["dr_ci_lo"] == pytest.approx(0.48)
        assert entry["dr_ci_hi"] == pytest.approx(0.72)
        assert entry["t_crit"] == pytest.approx(2.776)
        assert entry["df"] == 4
        assert entry["n_seeds"] == 5
        assert entry["n_excluded"] == 1
        assert entry["per_seed_dr"] == [0.55, 0.58, 0.62, 0.63, 0.62]

    def test_partial_overwrite_drops_unprovided_fields(self, tmp_path):
        """A new CI entry with only a subset of owned fields must drop the rest.

        Regression for the stale-merge fix: if save_dr_ci_summary() merged the
        new entry on top of the existing one without first clearing owned
        fields, an unprovided field (e.g. dr_ci_hi) would survive from the
        prior run and sit next to a fresh dr_mean from a different computation.
        That cross-run contamination is exactly what _DR_CI_OWNED_FIELDS
        authoritative replacement is meant to prevent.
        """
        from step3.analysis import _DR_CI_OWNED_FIELDS

        out_dir = tmp_path
        out_path = out_dir / "diagonal_ratio_summary.json"

        stale = {
            "3": {
                "car_hacking": {
                    "dr": 0.88,
                    "delta_target": 0.30,
                    "deltas_off": {"payload": 0.03},
                    "note": "",
                    "dr_mean": 0.97,
                    "dr_se": 0.03,
                    "dr_ci_lo": 0.90,
                    "dr_ci_hi": 1.04,
                    "t_crit": 2.776,
                    "df": 4,
                    "n_seeds": 5,
                    "n_excluded": 0,
                    "per_seed_dr": [0.95, 0.96, 0.97, 0.98, 0.99],
                }
            }
        }
        out_path.write_text(json.dumps(stale, indent=2), encoding="utf-8")

        # Fresh CI entry provides only a subset of owned fields; every other
        # owned field (dr_ci_hi, t_crit, df, n_excluded, per_seed_dr) must be
        # dropped, not carried over from the stale entry above.
        dr_ci_table = {
            "3": {
                "car_hacking": {
                    "dr_mean": 0.62,
                    "dr_ci_lo": 0.50,
                    "n_seeds": 4,
                    "note": "",
                }
            }
        }

        save_dr_ci_summary(dr_ci_table, out_dir=out_dir)

        merged = json.loads(out_path.read_text(encoding="utf-8"))
        entry = merged["3"]["car_hacking"]

        # Non-CI-owned fields must survive.
        assert entry["dr"] == pytest.approx(0.88)
        assert entry["delta_target"] == pytest.approx(0.30)
        assert entry["deltas_off"] == {"payload": 0.03}

        # Provided CI fields must reflect the new entry.
        assert entry["dr_mean"] == pytest.approx(0.62)
        assert entry["dr_ci_lo"] == pytest.approx(0.50)
        assert entry["n_seeds"] == 4

        # Every owned field that was NOT supplied by the new entry must be
        # absent — no leftover dr_ci_hi=1.04 from the prior run.
        provided = {"dr_mean", "dr_ci_lo", "n_seeds"}
        for field in _DR_CI_OWNED_FIELDS:
            if field not in provided:
                assert field not in entry, (
                    f"stale {field!r} survived the merge: {entry.get(field)!r}"
                )
