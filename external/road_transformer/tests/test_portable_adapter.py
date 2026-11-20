"""Synthetic ROAD transport/label/membership smoke; never train or load a model."""
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
EXTERNAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXTERNAL / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import road_data


def synthetic_road(base):
    raw = base / "raw corpus"
    attacks = raw / "attacks"
    attacks.mkdir(parents=True)
    metadata = {}
    for split, suffix in road_data.SPLIT_SUFFIX.items():
        for cls, family in road_data.FAMILIES:
            name = f"{family}_{suffix}"
            # Byte-distinct captures, one attacked W15 window, otherwise benign.
            epoch = 1_100_000_000 + 100 * suffix + cls
            lines = [f"({epoch}.{row * 1000:06d}) can0 {0x101 + row % 2:03X}#AA11223344556677\n"
                     for row in range(75)]
            (attacks / (name + ".log")).write_text("".join(lines), encoding="ascii")
            metadata[name] = {"injection_interval": ["0.032", "0.032"], "modified": False,
                              "injection_id": "101", "injection_data_str": "AAXXXXXXXXXXXXXX"}
    (attacks / "capture_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return raw


def test_prepare_verify_and_r8_load_at_new_location(tmp_path, monkeypatch):
    from step3.statgraph.data import load_data
    monkeypatch.delenv("FIDELITY_ROAD_DATA_ROOT", raising=False)
    raw = synthetic_road(tmp_path / "first location")
    out = tmp_path / "first location" / "prepared"
    arrays, manifest = road_data.prepare(raw, out)
    assert manifest["schema_version"] == 2 and manifest["path_base"] == "manifest_parent"
    assert not Path(manifest["road_root"]).is_absolute()
    assert all(not Path(c["path"]).is_absolute() for c in manifest["captures"])
    assert manifest["adapter_source"]["sha256"] != manifest["historical_adapter_sha256"]
    shutil.copytree(tmp_path / "first location", tmp_path / "moved tree")
    moved = tmp_path / "moved tree/prepared/road_development.npz"
    loaded, resolved = road_data.load_prepared(moved)
    assert Path(resolved["road_root"]) == tmp_path / "moved tree/raw corpus"
    assert all(np.array_equal(value, loaded[key]) for key, value in arrays.items())
    splits, receipt = load_data(moved)
    assert receipt["source_hashes_and_membership_verified"]
    for split in splits.values():
        assert split["ids"].shape == (25, 15)
        assert np.array_equal(split["node_labels"].max(axis=1), split["window_labels"])
    command = [sys.executable, "-B", str(EXTERNAL / "scripts/road_data.py"), "verify", "--data", str(moved)]
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    assert json.loads(result.stdout)["raw_captures"] == 15
    with pytest.raises(FileExistsError, match="Preserve existing preparation"):
        road_data.prepare(raw, out)


def test_preparation_does_not_require_torch_or_vendor_imports(tmp_path):
    raw = synthetic_road(tmp_path)
    output = tmp_path / "cli prepared"
    code = ("import runpy,sys; sys.argv=" + repr(["road_data.py", "prepare", "--road-root", str(raw),
             "--output-dir", str(output)]) + "; runpy.run_path(" + repr(str(EXTERNAL / "scripts/road_data.py")) +
             ",run_name='__main__'); assert 'torch' not in sys.modules; assert 'new_trainer' not in sys.modules")
    subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    assert (output / "road_development.npz").is_file()


def test_r7_transform_preparation_has_no_upstream_execution(tmp_path, monkeypatch):
    from run_road_knobs import prepare
    from road_knob_data import RoadKnobSource
    from run_pilot import validate_train_transform
    monkeypatch.delenv("FIDELITY_ROAD_DATA_ROOT", raising=False)
    raw = synthetic_road(tmp_path)
    out = tmp_path / "prepared"
    road_data.prepare(raw, out)
    config = json.loads((EXTERNAL / "configs/road_knobs_2026-09-07.json").read_text())
    config.update(base_data=str(out / "road_development.npz"), output=str(tmp_path / "new campaign"),
                  knobs=["K4"], levels=[0.5], seeds=[1])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    source = RoadKnobSource(config)
    changed, receipt = source.transform("K4", 0.5, 1)
    validate_train_transform(source.arrays, changed)
    assert receipt["all_protected_arrays_unchanged"]
    assert "new_trainer" not in sys.modules
    prepare(config_path)
    frozen = json.loads((tmp_path / "new campaign/preparation.json").read_text())
    assert frozen["completed"] and not frozen["scoring_performed"]
    assert (tmp_path / "new campaign/prepared/K4_L0.5_seed_1.npz").is_file()
    with pytest.raises(FileExistsError, match="Preserve existing preparation"):
        prepare(config_path)


def test_frozen_historical_knob_is_distinct_from_repaired_framework():
    import hashlib
    historical = EXTERNAL / "historical_knobs/knobs.py"
    assert hashlib.sha256(historical.read_bytes()).hexdigest() == "7e2dff07b73381c319f66afb0466d06650604ffcf625f58e0d8d33481941cfaa"
    assert hashlib.sha256((ROOT / "src/step3/knobs.py").read_bytes()).hexdigest() != hashlib.sha256(historical.read_bytes()).hexdigest()


def test_no_import_time_author_code_and_r7_environment_gate():
    import baseline
    assert "new_trainer" not in sys.modules
    if sys.version_info[:2] != (3, 11) or __import__("torch").__version__.split("+")[0] != "2.7.1":
        with pytest.raises(RuntimeError, match="isolated R7"):
            baseline.assert_environment()
    else:
        baseline.assert_environment()


def test_cross_volume_reference_requires_explicit_raw_root(tmp_path, monkeypatch):
    raw = synthetic_road(tmp_path)
    monkeypatch.delenv("FIDELITY_ROAD_DATA_ROOT", raising=False)
    def cross_volume(*args):
        raise ValueError("different volumes")
    monkeypatch.setattr(road_data.os.path, "relpath", cross_volume)
    out = tmp_path / "cross volume prepared"
    road_data.prepare(raw, out)
    path = out / "road_development.npz"
    with pytest.raises(ValueError, match="cross-volume sidecar"):
        road_data.load_prepared(path)
    _, manifest = road_data.load_prepared(path, road_root=raw)
    assert Path(manifest["road_root"]) == raw
