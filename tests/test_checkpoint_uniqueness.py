"""
Tests for the uniqueness invariant in ``step3.utils.append_checkpoint``.

Covers:
  - Identical re-append: warns to stderr, no-op (file row count unchanged).
  - Divergent re-append: raises ValueError.
"""

import sys
from pathlib import Path

import pytest

# Add src/ to path so ``import step3.*`` works
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step3.utils import append_checkpoint, checkpoint_path


class _MockConfig:
    """Minimal config exposing what step3.utils helpers need (output_root)."""

    def __init__(self, output_root: Path):
        self.output_root = output_root


def _record(attacks: dict) -> dict:
    """Build a checkpoint record with a fixed (knob, level, seed, hash) key."""
    return {
        "knob_id": 1,
        "knob_name": "timing_jitter",
        "level": 0.0,
        "seed": 42,
        "attack_hash": "abcdef12",
        "elapsed_s": 1.0,
        "attacks": attacks,
    }


class TestCheckpointUniqueness:
    """Verify that append_checkpoint refuses to introduce duplicate rows."""

    def test_identical_reappend_is_noop(self, tmp_path, capsys):
        cfg = _MockConfig(output_root=tmp_path)
        rec = _record({"DoS": {"timing": {"roc_auc": 0.5,
                                           "pr_auc": 0.3, "best_f1": 0.4}}})
        append_checkpoint(cfg, rec, v4=False)
        # Second call with the same key and same metrics must skip + warn.
        append_checkpoint(cfg, rec, v4=False)

        cp = checkpoint_path(cfg, v4=False)
        rows = [ln for ln in cp.read_text().splitlines() if ln.strip()]
        assert len(rows) == 1, f"expected 1 row after identical re-append, got {len(rows)}"

        captured = capsys.readouterr()
        assert "duplicate checkpoint key" in captured.err
        assert "skipping" in captured.err

    def test_divergent_reappend_raises(self, tmp_path):
        cfg = _MockConfig(output_root=tmp_path)
        rec1 = _record({"DoS": {"timing": {"roc_auc": 0.5,
                                            "pr_auc": 0.3, "best_f1": 0.4}}})
        rec2 = _record({"DoS": {"timing": {"roc_auc": 0.9,  # divergent metric
                                            "pr_auc": 0.3, "best_f1": 0.4}}})
        append_checkpoint(cfg, rec1, v4=False)

        with pytest.raises(ValueError) as exc_info:
            append_checkpoint(cfg, rec2, v4=False)
        msg = str(exc_info.value).lower()
        assert "duplicate checkpoint key" in msg
        assert "divergent metrics" in msg

        # File should still contain only the first record (the raise must occur
        # before any second-line write).
        cp = checkpoint_path(cfg, v4=False)
        rows = [ln for ln in cp.read_text().splitlines() if ln.strip()]
        assert len(rows) == 1
