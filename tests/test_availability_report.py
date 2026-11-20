"""A result report must reject stale statistics and changed frozen inputs/code."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.availability import report, run
from step3.revision_followup.common import Dataset, array_hash


@pytest.fixture
def complete_campaign(tmp_path, monkeypatch):
    rng = np.random.default_rng(13)
    n = 400
    train = (np.cumsum(rng.uniform(.001, .002, n)), np.arange(n, dtype=np.int32) % 3,
             np.full(n, 8, dtype=np.int8), rng.integers(0, 256, (n, 8), dtype=np.uint8))
    test = (np.cumsum(rng.uniform(.001, .003, n)), np.arange(n, dtype=np.int32) % 4,
            rng.integers(0, 256, (n, 8), dtype=np.uint8),
            np.r_[np.zeros(n//2, dtype=np.int8), np.ones(n//2, dtype=np.int8)])
    manifest = {"training_sha256": array_hash(*train),
                "tests": {"attack": {"sha256": array_hash(*test)}}}
    data = Dataset("car_hacking", train, {"attack": test}, manifest)
    monkeypatch.setattr(run, "load_dataset", lambda *args, **kwargs: data)
    config = {"max_frames": n, "levels": [.1], "seeds": [42, 123],
              "datasets": ["car_hacking"], "probes": ["timing"],
              "expected_attacks": {"car_hacking": ["attack"]}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    run.run_dataset(config, path, "car_hacking", tmp_path)
    return tmp_path


def test_reports_only_complete_recomputed_results(complete_campaign):
    config, summaries, diagnostic, integrity = report.load_complete(complete_campaign)
    assert integrity["trials"] == integrity["probe_evaluations"] == 6
    assert integrity["matched_pairs"] == 2
    assert len(diagnostic) == 6
    assert summaries["car_hacking"]["complete"]


def test_rejects_stale_summary(complete_campaign):
    path = complete_campaign / "car_hacking/results.json"
    summary = json.loads(path.read_text())
    summary["cells"][0]["mean_delta"] += .02
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError):
        report.load_complete(complete_campaign)


def test_rejects_modified_frozen_source(complete_campaign):
    # Whitespace leaves the parsed configuration identical but changes its frozen file hash.
    path = complete_campaign / "config.json"
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        report.load_complete(complete_campaign)
