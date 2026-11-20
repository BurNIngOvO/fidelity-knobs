"""Phase 1.4 — execution modes of step3.main.run_step3 on a synthetic dataset (plan v2 §1.4).

fresh: every requested cell computed, nothing reused, outputs only in the run dir;
assemble: no fits, results assembled from a named source;
resume: rows of a named run count as done, the rest is computed;
compare_to: every computed cell is diffed against a reference checkpoint (replay report);
fresh into a populated run dir is refused; the archived folder is never a destination.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_dataset import SynthConfig  # noqa: E402
from step3.main import run_step3, resolve_seeds  # noqa: E402
from step3.checkpoint import load_checkpoint_file  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    cfg = SynthConfig(root)
    run1 = root / "run1"
    out = run_step3(cfg, knobs=[1, 4], levels=[0.0, 1.0], seeds=[1, 2], v4=False,
                    mode="fresh", run_dir=run1)
    return cfg, root, run1, out


def test_resolve_seeds_defaults():
    from step3.constants import DEFAULT_SEEDS, DEFAULT_SEEDS_V4, ROAD_SEEDS_V4

    class C:
        name = "car_hacking"

    class R:
        name = "road"
    assert resolve_seeds(C(), True) == list(DEFAULT_SEEDS_V4)
    assert resolve_seeds(R(), True) == list(ROAD_SEEDS_V4)
    assert resolve_seeds(C(), False) == list(DEFAULT_SEEDS)
    assert resolve_seeds(R(), True, [5]) == [5]


def test_fresh_writes_only_to_run_dir(synth):
    cfg, root, run1, out = synth
    keys, recs, stats = load_checkpoint_file(run1 / "step3_checkpoint.jsonl")
    assert stats["n_unique_keys"] == 8 and stats["n_duplicate_rows"] == 0        # 2 knobs x 2 levels x 2 seeds
    assert (run1 / "step3_results.json").exists() and (run1 / "knob_definitions.json").exists()
    meta = out["_metadata"]
    assert meta["mode"] == "fresh" and meta["random_seeds"] == [1, 2] and meta["knobs_run"] == [1, 4]
    assert meta["n_unique_keys"] == 8 and meta["n_fits"] == 6                      # level 0 once per seed
    assert meta["requested"]["seeds"] == [1, 2]
    archived_like = cfg.output_root / "step3"
    assert not (archived_like / "step3_checkpoint.jsonl").exists()
    assert not (archived_like / "step3_results.json").exists()


def test_fresh_refuses_populated_run_dir(synth):
    cfg, root, run1, out = synth
    with pytest.raises(ValueError, match="mode='fresh'"):
        run_step3(cfg, knobs=[1], levels=[0.0], seeds=[1], v4=False, mode="fresh", run_dir=run1)


def test_frozen_archive_is_never_a_destination(synth):
    cfg, root, run1, out = synth
    with pytest.raises(paths.FrozenArchiveError):
        run_step3(cfg, knobs=[1], levels=[0.0], seeds=[1], v4=False, mode="fresh",
                  run_dir=paths.OUTPUTS_ROOT / "car_hacking" / "step3_v4")


def test_assemble_reproduces_results_without_fits(synth):
    cfg, root, run1, out = synth
    run2 = root / "run2"
    out2 = run_step3(cfg, knobs=[1, 4], levels=[0.0, 1.0], seeds=[1, 2], v4=False,
                     mode="assemble", run_dir=run2, resume_from=run1)
    assert out2["results"] == out["results"]
    assert out2["degradation_curves"] == out["degradation_curves"]
    assert out2["_metadata"]["mode"] == "assemble" and "n_fits" not in out2["_metadata"]
    assert out2["_metadata"]["checkpoint_sources"][0]["n_rows"] == 8
    assert not (run2 / "step3_checkpoint.jsonl").exists()


def test_resume_computes_only_missing_cells(synth):
    cfg, root, run1, out = synth
    run3 = root / "run3"
    out3 = run_step3(cfg, knobs=[1, 4], levels=[0.0, 1.0], seeds=[1, 2, 3], v4=False,
                     mode="resume", run_dir=run3, resume_from=run1)
    keys, recs, stats = load_checkpoint_file(run3 / "step3_checkpoint.jsonl")
    assert stats["n_unique_keys"] == 4 and all(r["seed"] == 3 for r in recs)
    meta = out3["_metadata"]
    assert meta["n_fits"] == 3 and meta["n_cells_reused"] == 8 and meta["random_seeds"] == [1, 2, 3]
    assert meta["n_unique_keys"] == 12
    # rows that were reused come through unchanged
    for k, lv, sd in [(1, 0.0, 1), (4, 1.0, 2)]:
        assert out3["results"][k]["levels"][str(lv)]["seeds"][str(sd)] == \
            out["results"][k]["levels"][str(lv)]["seeds"][str(sd)]


def test_compare_to_replay_report_is_identical_for_deterministic_code(synth):
    cfg, root, run1, out = synth
    run4 = root / "run4"
    run_step3(cfg, knobs=[1, 4], levels=[0.0, 1.0], seeds=[1], v4=False,
              mode="fresh", run_dir=run4, compare_to=run1)
    rep = json.loads((run4 / "replay_report.json").read_text(encoding="utf-8"))
    assert rep["n_cells"] == 4 and rep["n_cells_identical"] == 4
    assert rep["n_values"] > 0 and rep["n_equal"] == rep["n_values"]
    assert rep["n_cells_missing_reference"] == 0


def test_resume_requires_source(synth):
    cfg, root, run1, out = synth
    with pytest.raises(ValueError, match="resume_from"):
        run_step3(cfg, knobs=[1], levels=[0.0], seeds=[1], v4=False, mode="resume",
                  run_dir=root / "run5")
