"""Phase 1.4 — atomic, conflict-checked merge of per-seed checkpoint files (A-04, CP-05)."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402
from step3 import checkpoint as ck  # noqa: E402


def _rec(knob, level, seed, auc, extra=None):
    r = {"knob_id": knob, "knob_name": "timing_jitter", "level": level, "seed": seed,
         "attack_hash": "abcdef12", "elapsed_s": 1.0,
         "attacks": {"DoS": {"timing": {"roc_auc": auc, "pr_auc": 0.3, "best_f1": 0.4}}}}
    if extra:
        r.update(extra)
    return r


def _write(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def test_merge_appends_new_and_skips_identical(tmp_path):
    main = tmp_path / "main.jsonl"
    _write(main, [_rec(1, 0.0, 42, 0.9)])
    s42 = tmp_path / "seed42.jsonl"
    s43 = tmp_path / "seed43.jsonl"
    _write(s42, [_rec(1, 0.0, 42, 0.9, {"elapsed_s": 5.0})])        # identical results, different runtime
    _write(s43, [_rec(1, 0.0, 43, 0.8), _rec(1, 1.0, 43, 0.7)])
    res = ck.merge_seed_checkpoint_files(main, [s42, s43])
    assert res["n_merged"] == 2 and res["n_identical_skipped"] == 1
    keys, recs, stats = ck.load_checkpoint_file(main)
    assert stats["n_unique_keys"] == 3 and stats["n_rows"] == 3
    assert not s42.exists() and not s43.exists()
    assert not (tmp_path / "main.jsonl.tmp").exists()


def test_merge_divergent_aborts_before_any_write_or_delete(tmp_path):
    main = tmp_path / "main.jsonl"
    _write(main, [_rec(1, 0.0, 42, 0.9)])
    before = main.read_bytes()
    s42 = tmp_path / "seed42.jsonl"
    s43 = tmp_path / "seed43.jsonl"
    _write(s42, [_rec(1, 0.0, 42, 0.1)])                              # divergent
    _write(s43, [_rec(1, 0.0, 43, 0.8)])                              # would be new
    with pytest.raises(ValueError, match="divergent"):
        ck.merge_seed_checkpoint_files(main, [s42, s43])
    assert main.read_bytes() == before
    assert s42.exists() and s43.exists()


def test_merge_is_atomic_on_replace_failure(tmp_path, monkeypatch):
    main = tmp_path / "main.jsonl"
    _write(main, [_rec(1, 0.0, 42, 0.9)])
    before = main.read_bytes()
    s43 = tmp_path / "seed43.jsonl"
    _write(s43, [_rec(1, 0.0, 43, 0.8)])
    real_replace = os.replace

    def boom(src, dst, *a, **k):
        raise OSError("simulated interruption during replace")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        ck.merge_seed_checkpoint_files(main, [s43])
    monkeypatch.setattr(os, "replace", real_replace)
    assert main.read_bytes() == before
    assert s43.exists()


def test_merge_into_frozen_archive_is_refused(tmp_path):
    archived = paths.OUTPUTS_ROOT / "car_hacking" / "step3_v4" / "step3_checkpoint.jsonl"
    if not archived.exists():
        pytest.skip("archive not present")
    before = archived.stat().st_mtime_ns
    s = tmp_path / "seed_x.jsonl"
    _write(s, [_rec(9, 0.0, 999999, 0.5)])
    with pytest.raises(paths.FrozenArchiveError):
        ck.merge_seed_checkpoint_files(archived, [s])
    assert archived.stat().st_mtime_ns == before and s.exists()
    assert not archived.with_name(archived.name + ".tmp").exists()


def test_append_and_load_roundtrip_and_duplicates(tmp_path, capsys):
    cp = tmp_path / "cp.jsonl"
    assert ck.append_checkpoint_file(cp, _rec(1, 0.25, 42, 0.5)) is True
    assert ck.append_checkpoint_file(cp, _rec(1, 0.25, 42, 0.5)) is False   # identical -> skipped
    assert "duplicate checkpoint key" in capsys.readouterr().err
    with pytest.raises(ValueError, match="divergent"):
        ck.append_checkpoint_file(cp, _rec(1, 0.25, 42, 0.6))
    keys, recs, stats = ck.load_checkpoint_file(cp)
    assert stats == {"path": str(cp), "n_rows": 1, "n_unique_keys": 1, "n_duplicate_rows": 0, "n_malformed": 0}


def test_compare_records():
    a = _rec(1, 1.0, 42, 0.9)
    b = _rec(1, 1.0, 42, 0.9)
    c = _rec(1, 1.0, 42, 0.8)
    same = ck.compare_records(a, b)
    assert same["identical"] and same["n_values"] == 3 and same["n_equal"] == 3
    diff = ck.compare_records(a, c)
    assert not diff["identical"] and diff["mismatches"][0]["metric"] == "roc_auc"
