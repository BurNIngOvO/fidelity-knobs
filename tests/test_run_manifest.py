"""Phase 2.2 — run manifest identity gates checkpoint reuse; records carry RNG provenance
(plan v2 §2.2-2.3; C-04, C-05, RF-08, CP-03, CP-04). Uses the synthetic dataset of test_run_modes."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from step3.main import run_step3  # noqa: E402
from step3.checkpoint import load_checkpoint_file  # noqa: E402
from step3 import manifest as mf  # noqa: E402
from synth_dataset import SynthConfig  # noqa: E402


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("manifest")
    cfg = SynthConfig(root)
    run1 = root / "run1"
    run_step3(cfg, knobs=[1], levels=[0.0, 1.0], seeds=[1], v4=False, mode="fresh", run_dir=run1)
    return cfg, root, run1


def test_manifest_written_with_identity_fields(base):
    cfg, root, run1 = base
    m = json.loads((run1 / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["schema_version"] == 3 and m["dataset"] == "car_hacking" and m["v4"] is False
    assert set(m["inputs"]["attacks"]) == {"DoS", "RPM"} and m["inputs"]["benign"]["sha256"]
    assert m["attack_selection"] == ["DoS", "RPM"]
    assert m["preprocessing"]["benign_cap_frames"] == 1_000_000 and m["preprocessing"]["split_fraction"] == 0.8
    assert m["probes"]["hybrid"]["n_estimators"] == 100 and "timing_gmm" not in m["probes"]
    assert m["rng_profile"] == "current"
    assert m["scoring_policy"]["auc_rounding_dp"] == 4
    assert m["code"]["files"]["src/step3/knobs.py"]


def test_records_carry_rng_provenance(base):
    cfg, root, run1 = base
    _, recs, _ = load_checkpoint_file(run1 / "step3_checkpoint.jsonl")
    assert all(r["rng_rule"] == "current" and r["rng_evidence"] == "fixed" and r["rng_profile"] == "current"
               for r in recs)


def test_resume_refuses_different_rng_profile(base):
    cfg, root, run1 = base
    with pytest.raises(ValueError, match="differs on .*rng_profile"):
        run_step3(cfg, knobs=[1], levels=[0.0, 1.0], seeds=[1, 2], v4=False, mode="resume",
                  run_dir=root / "run_legacy", resume_from=run1, rng_profile="legacy")


def test_resume_refuses_source_without_manifest(base, tmp_path):
    cfg, root, run1 = base
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "step3_checkpoint.jsonl").write_text((run1 / "step3_checkpoint.jsonl").read_text(encoding="utf-8"),
                                                 encoding="utf-8")
    with pytest.raises(ValueError, match="no schema-3 run_manifest.json"):
        run_step3(cfg, knobs=[1], levels=[0.0, 1.0], seeds=[1], v4=False, mode="resume",
                  run_dir=tmp_path / "run_x", resume_from=bare)


def test_reconstruction_profile_refuses_unknown_cells(base):
    cfg, root, run1 = base
    with pytest.raises(LookupError, match="no evidence"):
        run_step3(cfg, knobs=[1], levels=[0.0, 1.0], seeds=[1], v4=False, mode="fresh",
                  run_dir=root / "run_recon", rng_profile="reconstruction")


def test_incompatible_fields_and_env_diff():
    a = {"dataset": "x", "inputs": 1, "attack_selection": ["a"], "preprocessing": {}, "probes": {},
         "rng_profile": "current", "scoring_policy": {}, "v4": True, "environment": {"numpy": "2.3.1"}}
    b = dict(a, attack_selection=["a", "b"], environment={"numpy": "2.1.2"})
    assert mf.incompatible_fields(a, b) == ["attack_selection", "environment"]
    assert mf.environment_differences(a, b) == {"numpy": ("2.3.1", "2.1.2")}
    assert mf.incompatible_fields(a, dict(a)) == []
