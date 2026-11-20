"""
Test for the near-random off-target filter in
``step3.stats.fdr_correct_cross_coupling``.

Covers:
  - Near-random off-target cells are excluded from the FDR test list.
  - Excluded cells appear in ``excluded_near_random_cells`` with the right shape.
  - ``excluded_count`` matches the number of excluded cells.
"""

import json
import sys
from pathlib import Path

import pytest

# Add src/ to path so ``import step3.*`` works
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step3.stats import fdr_correct_cross_coupling


# ---------------------------------------------------------------------------
# Helpers for building a synthetic checkpoint
# ---------------------------------------------------------------------------
def _make_attacks_block(baseline_aucs):
    """Return one attack's per-baseline metric block."""
    block = {}
    for bl, auc in baseline_aucs.items():
        block[bl] = {"roc_auc": float(auc), "pr_auc": 0.5, "best_f1": 0.5}
    return block


def _write_synthetic_checkpoint(tmp_path, knob_id, knob_name,
                                 baseline_curves, n_seeds=4):
    """Build a minimal checkpoint JSONL covering level 0.0 and level 1.0.

    Parameters
    ----------
    tmp_path : Path
        Per-test temporary directory (pytest fixture).
    knob_id : int
        Knob index used by ``fdr_correct_cross_coupling``.
    knob_name : str
        Free-form knob label.
    baseline_curves : dict
        ``{baseline_name: (auc_at_level0_per_seed, auc_at_level1_per_seed)}``
        Each tuple has length ``n_seeds``.
    n_seeds : int
        Number of seeds (must be >= 3 for the t-test to fire).

    Returns
    -------
    results_path : Path
        Path to a (placeholder) ``step3_results.json`` whose parent directory
        contains the synthetic ``step3_checkpoint.jsonl``. The caller can
        feed ``{ds_name: results_path}`` into ``fdr_correct_cross_coupling``.
    """
    cp_path = tmp_path / "step3_checkpoint.jsonl"
    results_path = tmp_path / "step3_results.json"
    results_path.write_text("{}")  # placeholder; not read by the function

    seeds = list(range(42, 42 + n_seeds))
    with open(cp_path, "w") as f:
        for level_idx, level in enumerate((0.0, 1.0)):
            for seed_pos, seed in enumerate(seeds):
                aucs_for_seed = {
                    bl: curve[level_idx][seed_pos]
                    for bl, curve in baseline_curves.items()
                }
                rec = {
                    "knob_id": knob_id,
                    "knob_name": knob_name,
                    "level": level,
                    "seed": seed,
                    "attack_hash": "synthetic",
                    "attacks": {
                        "synthetic_attack": _make_attacks_block(aucs_for_seed),
                    },
                }
                f.write(json.dumps(rec) + "\n")

    return results_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestFDRNearRandomFilter:
    """Verify the near-random off-target filter behaves as the manuscript wording requires."""

    def test_near_random_off_target_is_excluded(self, tmp_path):
        """One near-random off-target + one normal off-target → 1 test, 1 excluded."""
        # Knob 4: target = {"payload"}. Both ``timing`` and ``sequence`` are
        # off-target. We mark only ``sequence`` as near-random in the map.
        # Per-seed AUC curves chosen so deltas are positive, varied (no NaN p),
        # and the on-target ``payload`` shows the largest drop (irrelevant for
        # the FDR test list, which only contains off-target cells).
        baseline_curves = {
            "payload":  ((0.95, 0.95, 0.95, 0.95), (0.40, 0.40, 0.40, 0.40)),
            "timing":   ((0.80, 0.81, 0.79, 0.82), (0.90, 0.93, 0.87, 0.91)),
            "sequence": ((0.81, 0.82, 0.80, 0.83), (0.86, 0.88, 0.85, 0.89)),
        }
        results_path = _write_synthetic_checkpoint(
            tmp_path, knob_id=4, knob_name="synthetic_payload",
            baseline_curves=baseline_curves, n_seeds=4,
        )

        near_random_map = {
            "car_hacking|sequence": True,
            "car_hacking|timing":   False,
            "car_hacking|payload":  False,
        }

        out = fdr_correct_cross_coupling(
            {"car_hacking": results_path},
            near_random_map=near_random_map,
            near_random_threshold=0.55,
        )

        # Sanity: filter metadata is present and uses the supplied threshold.
        assert out["near_random_threshold"] == 0.55
        assert out["excluded_count"] == 1

        # The excluded cell is the one we flagged as near-random.
        excluded = out["excluded_near_random_cells"]
        assert len(excluded) == 1
        e = excluded[0]
        assert e["dataset"] == "car_hacking"
        assert e["knob"] == 4
        assert e["off_target"] == "sequence"
        assert e["targets"] == ["payload"]

        # The near-random cell does NOT appear in the FDR test list.
        baselines_in_tests = {(t["dataset"], t["knob"], t["baseline"])
                              for t in out["tests"]}
        assert ("car_hacking", 4, "sequence") not in baselines_in_tests

        # The non-near-random off-target IS in the test list.
        assert ("car_hacking", 4, "timing") in baselines_in_tests

        # Exactly one test cell remains for this synthetic dataset.
        assert out["n_tests"] == 1
