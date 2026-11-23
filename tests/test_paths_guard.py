"""Phase 1.3 — frozen-archive write guard and run-directory contract (plan v2 §1.3)."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402  (importing installs the runtime guard)

FROZEN_DIR = paths.OUTPUTS_ROOT / "car_hacking" / "step3_v4"
FROZEN_FILE = FROZEN_DIR / "step3_results.json"


@pytest.fixture
def frozen_tree(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    archive = outputs / "car_hacking" / "step3_v4"
    reviewer = outputs / "reviewer" / "02_significance"
    archive.mkdir(parents=True)
    reviewer.mkdir(parents=True)
    result = archive / "step3_results.json"
    result.write_text('{"synthetic": true}\n', encoding="utf-8")
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(paths, "OUTPUTS_ROOT", outputs)
    monkeypatch.setattr(paths, "RUNS_ROOT", outputs / "runs")
    monkeypatch.setattr(paths, "WORK_FOLDER", outputs / "reviewer" / "20_code_audit")
    monkeypatch.setattr(paths, "_inventory", lambda: None)
    monkeypatch.setattr(paths, "frozen_roots", paths.frozen_roots.__wrapped__)
    monkeypatch.setattr(paths, "frozen_files", paths.frozen_files.__wrapped__)
    return result, reviewer


def test_frozen_classification(frozen_tree):
    result, reviewer = frozen_tree
    assert paths.is_frozen(result)
    assert paths.is_frozen(result.parent / "new_subdir" / "x.png")
    assert paths.is_frozen(reviewer / "anything.json")
    assert paths.is_frozen(paths.OUTPUTS_ROOT / "paper_figures" / "x.json")
    assert paths.is_frozen(paths.OUTPUTS_ROOT / "_entry15_envelope_values.json")
    assert not paths.is_frozen(paths.RUNS_ROOT / "x" / "y.json")
    assert not paths.is_frozen(paths.WORK_FOLDER / "work" / "receipts" / "r.json")
    assert not paths.is_frozen(Path.cwd() / "tests" / "x.txt")


def test_out_path_refuses_frozen_and_creates_parent(tmp_path):
    with pytest.raises(paths.FrozenArchiveError):
        paths.out_path(FROZEN_DIR, "x.json")
    p = paths.out_path(tmp_path / "a" / "b", "c.json")
    assert p.parent.exists() and not p.exists()


def test_reading_frozen_is_allowed(frozen_tree):
    result, _ = frozen_tree
    with result.open("rb") as handle:
        assert handle.read(1) == b"{"
    assert json.loads(result.read_text(encoding="utf-8")) == {"synthetic": True}


def test_runtime_guard_open_write_text_replace_copy_savefig(tmp_path, frozen_tree):
    frozen_file, _ = frozen_tree
    frozen_dir = frozen_file.parent
    with pytest.raises(paths.FrozenArchiveError):
        open(frozen_file, "a")
    with pytest.raises(paths.FrozenArchiveError):
        (frozen_dir / "guard_probe.txt").write_text("x")
    src = tmp_path / "s.txt"
    src.write_text("x")
    with pytest.raises(paths.FrozenArchiveError):
        os.replace(src, frozen_dir / "guard_probe.txt")
    with pytest.raises(paths.FrozenArchiveError):
        shutil.copy2(src, frozen_dir / "guard_probe.txt")
    with pytest.raises(paths.FrozenArchiveError):
        os.remove(frozen_file)
    with pytest.raises(paths.FrozenArchiveError):
        os.mkdir(frozen_dir / "guard_probe_dir")
    os.makedirs(frozen_dir, exist_ok=True)  # existing frozen dir: no-op, allowed
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    with pytest.raises(paths.FrozenArchiveError):
        fig.savefig(frozen_dir / "guard_probe.png")
    fig.savefig(tmp_path / "ok.png")
    plt.close(fig)
    assert (tmp_path / "ok.png").exists()
    assert not (frozen_dir / "guard_probe.txt").exists()
    assert not (frozen_dir / "guard_probe_dir").exists()


def test_new_run_dir_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    run = paths.new_run_dir("unit_test", dataset="car_hacking", extra={"note": "t"})
    assert run.exists() and run.name == "car_hacking"
    m = json.loads((run.parent / "manifest.json").read_text(encoding="utf-8"))
    assert m["schema_version"] == 2 and m["name"] == "unit_test" and m["note"] == "t"
    assert "numpy" in m["environment"]
    second = paths.new_run_dir("unit_test")
    assert second != run.parent


def test_default_out_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    explicit = paths.default_out_dir("x", out_dir=tmp_path / "explicit")
    assert explicit.exists()
    with pytest.raises(paths.FrozenArchiveError):
        paths.default_out_dir("x", out_dir=FROZEN_DIR)
    auto = paths.default_out_dir("x")
    assert auto.parent == tmp_path / "runs"


def test_verify_inventory_detects_change(tmp_path):
    root = tmp_path / "root"
    (root / "a").mkdir(parents=True)
    f = root / "a" / "f.txt"
    f.write_text("one")
    inv = {"root": str(root), "files": [{"path": "a/f.txt", "sha256": paths.sha256_file(f)},
                                        {"path": "a/missing.txt", "sha256": "0" * 64}]}
    inv_file = tmp_path / "inv.json"
    inv_file.write_text(json.dumps(inv))
    r = paths.verify_inventory(inv_file)
    assert r["changed"] == [] and r["missing"] == ["a/missing.txt"] and not r["ok"]
    f.write_text("two")
    assert paths.verify_inventory(inv_file)["changed"] == ["a/f.txt"]


def test_real_inventory_is_intact():
    if not paths.INVENTORY_FILE.exists():
        pytest.skip("no inventory file")
    r = paths.verify_inventory()
    assert r["ok"], {"changed": r["changed"][:10], "missing": r["missing"][:10]}
