"""Verify spawned trial workers preserve the serial experiment and safe resume."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.availability import run
from step3.revision_followup.common import Dataset, array_hash, read_records


def miniature_dataset():
    rng = np.random.default_rng(1096173897)
    n, m = 800, 320
    train = (np.cumsum(rng.uniform(.001, .003, n)), np.arange(n, dtype=np.int32) % 4,
             np.full(n, 8, dtype=np.int8), rng.integers(0, 256, (n, 8), dtype=np.uint8))
    tests = {"attack_a": (np.cumsum(rng.uniform(.001, .005, m)),
                          np.arange(m, dtype=np.int32) % 5,
                          rng.integers(0, 256, (m, 8), dtype=np.uint8),
                          np.r_[np.zeros(m//2, dtype=np.int8), np.ones(m//2, dtype=np.int8)])}
    manifest = {"training_sha256": array_hash(*train), "tests": {
        name: {"sha256": array_hash(*arrays)} for name, arrays in tests.items()}}
    return Dataset("car_hacking", train, tests, manifest)


def assert_scientific_parity(first, second):
    assert {r["key"] for r in first} == {r["key"] for r in second}
    reference = {r["key"]: r for r in first}
    for row in second:
        expected = reference[row["key"]]
        for field in ("seed", "level", "condition", "training_sha256", "mask_sha256",
                      "retained_frames", "removed_fraction"):
            assert row[field] == expected[field]
        assert row["results"].keys() == expected["results"].keys()
        for probe, result in row["results"].items():
            baseline = expected["results"][probe]
            assert result["auc"] == pytest.approx(baseline["auc"], rel=0, abs=1e-14)
            assert result["per_attack"] == pytest.approx(baseline["per_attack"], rel=0, abs=1e-14)
            # Full raw score hashes also detect changes hidden by equal AUC.
            assert result["score_sha256"] == baseline["score_sha256"]
            assert result["training_dependency_sha256"] == baseline["training_dependency_sha256"]


def test_spawned_workers_match_serial_all_primary_probes_and_resume(tmp_path, monkeypatch):
    for key in ("LOKY_MAX_CPU_COUNT", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(key, "1")
    data = miniature_dataset()
    monkeypatch.setattr(run, "load_dataset", lambda *args, **kwargs: data)
    config = json.loads(run.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config.update(max_frames=1000, levels=[.1], seeds=[42, 123], datasets=["car_hacking"],
                  expected_attacks={"car_hacking": ["attack_a"]})
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    run.run_dataset(config, config_path, "car_hacking", tmp_path / "serial")
    run.run_dataset(config, config_path, "car_hacking", tmp_path / "parallel", workers=2)
    serial = read_records(tmp_path / "serial/car_hacking/checkpoint.jsonl")
    directory = tmp_path / "parallel/car_hacking"
    checkpoint = directory / "checkpoint.jsonl"
    parallel = read_records(checkpoint)
    assert len(serial) == len(parallel) == 6
    assert_scientific_parity(serial, parallel)
    assert run.summarize(serial, config, "car_hacking") == run.summarize(parallel[::-1], config, "car_hacking")
    assert array_hash(*data.train) == data.manifest["training_sha256"]
    assert array_hash(*data.tests["attack_a"]) == data.manifest["tests"]["attack_a"]["sha256"]
    frozen = json.loads((directory / "FREEZE.json").read_text(encoding="utf-8"))
    assert frozen["protocol"]["execution"]["workers"] == 2
    assert frozen["protocol"]["execution"]["start_method"] == "spawn"
    assert len(list((directory / "masks").glob("*.npz"))) == 6
    assert len(list((directory / "diagnostics").glob("*.json"))) == 6

    # Emulate interruption after five receipts, and recompute only the missing cell.
    run.save_checkpoint(checkpoint, parallel[:-1])
    run.run_dataset(config, config_path, "car_hacking", tmp_path / "parallel", workers=2)
    resumed = read_records(checkpoint)
    assert resumed[:-1] == parallel[:-1]
    assert_scientific_parity(serial, resumed)
    before = checkpoint.read_bytes()
    run.run_dataset(config, config_path, "car_hacking", tmp_path / "parallel", workers=2)
    assert checkpoint.read_bytes() == before
    assert json.loads((directory / "results.json").read_text())["fits_this_invocation"] == 0
    with pytest.raises(ValueError, match="Frozen campaign changed"):
        run.run_dataset(config, config_path, "car_hacking", tmp_path / "parallel", workers=1)


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_rejects_invalid_worker_counts(workers):
    with pytest.raises(ValueError, match="workers must be a positive integer"):
        list(run.evaluate_trials(None, None, None, None, workers=workers))
