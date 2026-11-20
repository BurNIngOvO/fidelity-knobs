"""Check seed pairing, complete attack coverage, frozen tests and safe resumption."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.availability import run
from step3.revision_followup.common import Dataset, array_hash, read_records


def small_config():
    return {"max_frames": 1000, "levels": [.1], "seeds": [42, 123, 456],
            "datasets": ["car_hacking"], "probes": ["timing"],
            "expected_attacks": {"car_hacking": ["attack_a", "attack_b"]}}


def sample_rows(config):
    rows = []
    for i, seed in enumerate(config["seeds"]):
        for level, mode in [(0., "baseline"), (.1, "random"), (.1, "contiguous")]:
            effect = {"baseline": 0., "random": -.02, "contiguous": -.03 - .01*i}[mode]
            per_attack = {"attack_a": .9 + effect, "attack_b": .7 + effect}
            rows.append({"key": run.trial_key(seed, level, mode), "seed": seed,
                         "level": level, "condition": mode,
                         "results": {"timing": {"auc": np.mean(list(per_attack.values())),
                                                 "per_attack": per_attack}}})
    return rows


def test_pairs_by_seed_not_checkpoint_order_and_uses_attack_macro():
    config = small_config()
    summary = run.summarize(sample_rows(config)[::-1], config, "car_hacking")
    primary = next(c for c in summary["cells"] if c["contrast"] == "contiguous_minus_random")
    assert primary["mean_delta"] == pytest.approx(-.02)
    assert primary["sd_delta"] == pytest.approx(.01)
    assert primary["n_seeds"] == 3
    assert primary["baseline_mean_auc"] == pytest.approx(.8)
    assert primary["ci95_lo"] < primary["mean_delta"] < primary["ci95_hi"]
    assert primary["p_t_bh"] >= primary["p_t"]
    constant = next(c for c in summary["cells"] if c["contrast"] == "random_minus_baseline")
    assert constant["test_status"] == "deterministic"
    assert constant["p_t"] is None and constant["ci95_lo"] is None


def test_refuses_missing_trial_attack_or_wrong_macro():
    config = small_config()
    with pytest.raises(ValueError, match="trial grid"):
        run.summarize(sample_rows(config)[:-1], config, "car_hacking")
    rows = sample_rows(config)
    del rows[0]["results"]["timing"]["per_attack"]["attack_b"]
    with pytest.raises(ValueError, match="attack coverage"):
        run.summarize(rows, config, "car_hacking")
    rows = sample_rows(config)
    rows[0]["results"]["timing"]["auc"] += .1
    with pytest.raises(ValueError, match="equal-weight"):
        run.summarize(rows, config, "car_hacking")


def test_real_pipeline_keeps_tests_fixed_and_resume_checks_freeze(tmp_path, monkeypatch):
    rng = np.random.default_rng(94)
    n = 2000
    ts = np.cumsum(rng.uniform(.001, .002, n))
    ids = np.arange(n, dtype=np.int32) % 4
    train = (ts, ids, np.full(n, 8, dtype=np.int8), rng.integers(0, 256, (n, 8), dtype=np.uint8))
    test_ts = np.cumsum(rng.uniform(.001, .01, 500))
    tests = {"attack_a": (test_ts, np.arange(500, dtype=np.int32) % 5,
                          rng.integers(0, 256, (500, 8), dtype=np.uint8),
                          np.r_[np.zeros(250, dtype=np.int8), np.ones(250, dtype=np.int8)])}
    manifest = {"training_sha256": array_hash(*train), "tests": {
        name: {"sha256": array_hash(*arrays)} for name, arrays in tests.items()}}
    data = Dataset("car_hacking", train, tests, manifest)
    monkeypatch.setattr(run, "load_dataset", lambda *args, **kwargs: data)
    config = small_config()
    config.update(seeds=[42, 123], probes=["timing", "sequence", "payload", "hybrid"])
    config["expected_attacks"]["car_hacking"] = ["attack_a"]
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    run.run_dataset(config, config_path, "car_hacking", tmp_path / "run")
    directory = tmp_path / "run/car_hacking"
    records = read_records(directory / "checkpoint.jsonl")
    assert len(records) == 6
    assert array_hash(*train) == manifest["training_sha256"]
    assert array_hash(*tests["attack_a"]) == manifest["tests"]["attack_a"]["sha256"]
    for seed in config["seeds"]:
        changed = [r for r in records if r["seed"] == seed and r["level"]]
        assert changed[0]["retained_frames"] == changed[1]["retained_frames"] == 1800
    assert len(list((directory / "masks").glob("*.npz"))) == 6
    before = (directory / "checkpoint.jsonl").read_bytes()
    run.run_dataset(config, config_path, "car_hacking", tmp_path / "run")
    assert (directory / "checkpoint.jsonl").read_bytes() == before
    assert json.loads((directory / "results.json").read_text())["fits_this_invocation"] == 0
    config["levels"] = [.2]
    with pytest.raises(ValueError, match="Frozen campaign changed"):
        run.run_dataset(config, config_path, "car_hacking", tmp_path / "run")


def test_checkpoint_failure_preserves_last_complete_file(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    first = [{"key": "done", "auc": .8}]
    run.save_checkpoint(path, first)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        run.save_checkpoint(path, first + [{"key": "bad", "auc": float("nan")}])
    assert path.read_bytes() == before
    run.save_checkpoint(path, first + [{"key": "next", "auc": .9}])
    assert [r["key"] for r in read_records(path)] == ["done", "next"]
