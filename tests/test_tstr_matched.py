"""Protocol tests on invented CAN frames; no real training or raw dataset reads."""
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from step3.run_tstr_case_study import PermutationCANGenerator, VARIANTS, evaluate
from step3 import run_tstr_case_study as runner
from step3.main import train_all_baselines, score_model
from step3.revision_followup import tstr_matched as matched
from step3.revision_followup.tstr_review import correct_statistics


@pytest.fixture
def segments():
    count = 1200
    ids = np.resize(np.array([0x100, 0x200, 0x100, 0x300], dtype=np.int32), count)
    gaps = np.resize(np.array([0.001, 0.002, 0.001, 0.004]), count - 1)
    ts = np.r_[10., 10. + np.cumsum(gaps)]
    pay = np.random.default_rng(51).integers(0, 256, (count, 8), dtype=np.uint8)
    pay[:, 0] = ids // 0x100
    return [(ts, ids, pay)]


@pytest.fixture
def legacy_class():
    snapshot = (ROOT / "outputs/reviewer/13_followup_2026-09-07/04_tstr/legacy_runner_snapshot.py")
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == (
        "52f7be3ac47670f59f14168ff73da49fd93651b392f1e267cfedeb9fbe25ecb0")
    tree = ast.parse(snapshot.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PermutationCANGenerator")
    scope = {"np": np, "BLOCK_SIZE_MAIN": 4096}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(snapshot), "exec"), scope)
    return scope["PermutationCANGenerator"]


@pytest.mark.parametrize("split", [False, True])
def test_defaults_and_matched_p0_exactly_preserve_archived_generator(segments, legacy_class, split):
    if split:
        ts, ids, pay = segments[0]
        segments = [(ts[:700], ids[:700], pay[:700]), (ts[800:], ids[800:], pay[800:])]
    original = legacy_class(64).fit(segments)
    current = PermutationCANGenerator(64).fit(segments)
    for seed in (42, 123):
        for name, variant in VARIANTS.items():
            legacy = original.sample(seed, *variant)
            for left, right in zip(legacy, current.sample(seed, *variant)):
                np.testing.assert_array_equal(left, right)
            if name in ("T0P0", "T1P0"):
                for left, right in zip(legacy, current.sample(seed, *variant, matched_stream=True)):
                    np.testing.assert_array_equal(left, right)


def test_shared_streams_reproducibility_and_exact_marginals(segments):
    generator = PermutationCANGenerator(64).fit(segments)
    real_ids, real_pay = segments[0][1:]
    checks = matched.MatchedStreamAudit()
    for name, variant in VARIANTS.items():
        sample = generator.sample(42, *variant, matched_stream=True)
        ts, ids, pay, seams = sample
        checks.register(42, variant[0], matched.temporal_fingerprint(ts, ids, seams))
        for first, second in zip(sample, generator.sample(42, *variant, matched_stream=True)):
            np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(np.sort(ids), np.sort(real_ids))
        np.testing.assert_allclose(np.sort(np.diff(ts)), np.sort(np.diff(segments[0][0])), atol=1e-12)
        assert sorted(map(tuple, pay)) == sorted(map(tuple, real_pay))
        if variant[1]:
            for cid in np.unique(ids):
                assert sorted(map(tuple, pay[ids == cid])) == sorted(map(tuple, real_pay[real_ids == cid]))
        if variant[2]:
            np.testing.assert_array_equal(pay[:, 0], ids // 0x100)
    assert len(checks.references) == 2
    broken = dict(checks.references[(42, True)], timestamps="wrong")
    with pytest.raises(ValueError, match="matched temporal-stream violation"):
        checks.register(42, True, broken)


def test_six_cached_probes_have_identical_raw_scores(segments):
    generator = PermutationCANGenerator(64).fit(segments)
    left = generator.sample(42, *VARIANTS["T1P0"], matched_stream=True)
    right = generator.sample(42, *VARIANTS["T1P1"], matched_stream=True)
    assert not np.array_equal(left[2], right[2])
    probes = list(matched.TEMPORAL_PROBES)
    models = [train_all_baselines(*cell[:3], 42, v4=True, baseline_names=probes)
              for cell in (left, right)]
    ts, ids, pay = segments[0]
    for name in probes:
        np.testing.assert_array_equal(score_model(name, models[0][name], ts, ids, pay),
                                      score_model(name, models[1][name], ts, ids, pay))


def test_cache_only_reuses_current_seed_and_exact_temporal_inputs():
    fingerprint = {"timestamps": "a", "ids": "b", "seams": "c"}
    probes = {"timing": {"macro": .71}, "payload": {"macro": .84}}
    done = {(42, "T1P0"): {"temporal_fingerprint": fingerprint, "probes": probes}}
    cached, sources = matched.matching_cached_probes(done, 42, fingerprint)
    assert cached == {"timing": {"macro": .71}}
    assert sources["timing"]["variant"] == "T1P0"
    assert matched.matching_cached_probes(done, 123, fingerprint) == ({}, {})
    assert matched.matching_cached_probes(done, 42, dict(fingerprint, seams="x")) == ({}, {})


def test_shared_hybrid_features_preserve_raw_scores_and_all_tstr_metrics(segments):
    ts, ids, pay = segments[0]
    names = ["hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"]
    features = matched.hybrid_window_features(ts, ids, pay)
    original = train_all_baselines(ts, ids, pay, 42, v4=True, baseline_names=names)
    cached = train_all_baselines(ts, ids, pay, 42, v4=True, baseline_names=names,
                                 hybrid_features=features)
    for name in names:
        np.testing.assert_array_equal(score_model(name, original[name], ts, ids, pay),
            cached[name].score(ts, ids, pay, window_features=features))
    labels = np.r_[np.zeros(500, dtype=np.int8), np.ones(700, dtype=np.int8)]
    attacks = {"gear": (ts, ids, pay, labels)}
    plain = evaluate(original, (ts, ids, pay), attacks, np.unique(ids))
    optimized = evaluate(cached, (ts, ids, pay), attacks, np.unique(ids),
                          window_features={"_holdout": features, "gear": features})
    assert optimized == plain


def test_local_freeze_refuses_parameter_changes_and_overwrite(tmp_path, monkeypatch):
    args = SimpleNamespace(freeze_manifest=tmp_path / "freeze.json", freeze_only=True)
    manifest = {"parameters": {"seed": 42}, "files": {"runner": "abc"}}
    monkeypatch.setattr(matched, "freeze_inputs", lambda *args: manifest)
    digest = matched.prepare_freeze(args, None, None)
    with pytest.raises(ValueError, match="already exists"):
        matched.prepare_freeze(args, None, None)
    args.freeze_only = False
    assert matched.prepare_freeze(args, None, None) == digest
    manifest["parameters"]["seed"] = 123
    with pytest.raises(ValueError, match="mismatch in parameters"):
        matched.prepare_freeze(args, None, None)


def test_runner_records_all_cells_and_resumes_without_refitting(segments, tmp_path, monkeypatch):
    ts, ids, pay = segments[0]
    config = SimpleNamespace(display_name="invented CAN stream", get_attack_files=lambda: [])
    monkeypatch.setattr(runner, "load_config", lambda name: config)
    monkeypatch.setattr(runner, "prepare_freeze", lambda *args: "synthetic-test-freeze")
    monkeypatch.setattr(runner, "load_benign_arrays", lambda *args, **kwargs:
                        (ts, ids, np.full(len(ts), 8), pay, np.zeros(len(ts), dtype=np.int8)))
    monkeypatch.setattr(runner, "get_representative_attacks", lambda *args:
                        [SimpleNamespace(attack_type="gear")])
    labels = np.r_[np.zeros(500, dtype=np.int8), np.ones(700, dtype=np.int8)]
    monkeypatch.setattr(runner, "load_file_arrays", lambda *args, **kwargs:
                        (ts, ids, np.full(len(ts), 8), pay, labels))
    protocol = tmp_path / "protocol.md"
    protocol.write_text("Invented data integration test only.")
    argv = ["--matched-stream", "--cache-matched-scores", "--out-root", str(tmp_path),
            "--protocol", str(protocol), "--freeze-manifest", str(tmp_path / "freeze.json")]
    runner.main(argv)
    result = json.loads((tmp_path / "main_fold4_block4096/results.json").read_text())
    assert len(result["records"]) == 6
    assert sum(len(row["cached_probe_sources"]) for row in result["records"]) == 18
    assert all(len(row["probes"]) == 10 for row in result["records"])
    assert all(row["local_freeze_sha256"] == "synthetic-test-freeze" for row in result["records"])
    def forbid_training(*args, **kwargs):
        raise AssertionError("completed cells must not be refit on resume")
    monkeypatch.setattr(runner, "train_all_baselines", forbid_training)
    # Audit 2026-09-24 (plan v2 §1.4): reuse of completed cells is explicit, never implicit
    runner.main(argv + ["--resume-from", str(tmp_path)])


def test_exact_constant_nonzero_guard_recomputes_families_without_changing_means():
    records = []
    delta = 0.2825288452145569
    eligibility = {name: {"status": "confirmatory"} for name in ("payload", "hybrid", "sequence")}
    for seed in range(10):
        for cell in ("real_trtr", *VARIANTS):
            temporal = cell.startswith("T1")
            payload = "P1" in cell
            records.append({"seed": seed, "variant": cell, "probes": {
                "payload": {"macro": delta if payload else 0.},
                "hybrid": {"macro": (.0002 + seed * .00001) if payload else 0.},
                # Tiny but genuine variation must not be converted to a constant.
                "sequence": {"macro": (.02 + seed * 1e-14) if temporal else 0.},
            }})
    raw = {"records": records, "frozen_probe_eligibility": eligibility,
           "analysis": {"macro": runner.analyse(records, "macro", eligibility)}}
    assert raw["analysis"]["macro"]["payload"]["E_P"]["status"] == "tested"
    corrected = correct_statistics(raw)
    value = corrected["analysis"]["macro"]["payload"]["E_P"]
    assert value["mean"] == raw["analysis"]["macro"]["payload"]["E_P"]["mean"]
    assert value["status"] == "deterministic" and value["sd"] == 0
    assert value["ci95"] is None and value["p_t"] is None and value["tost"] is None
    assert "p_t_bh" not in value and "tost_holm" not in value
    assert corrected["analysis"]["macro"]["sequence"]["E_T"]["status"] == "tested"
    assert corrected["_statistical_correction"]["all_point_estimates_unchanged"]
    family = [entry[name] for entry in corrected["analysis"]["macro"].values()
              for name in ("E_T", "E_P") if entry[name]["p_t"] is not None]
    expected = runner.sp_stats.false_discovery_control(np.array([value["p_t"] for value in family]), method="bh")
    np.testing.assert_array_equal([value["p_t_bh"] for value in family], expected)
    # Removing the constant outside-equivalence effect changes the whole Holm family.
    new_holm = corrected["analysis"]["macro"]["hybrid"]["E_P"]["tost_holm"]["0.005"]
    old_holm = raw["analysis"]["macro"]["hybrid"]["E_P"]["tost_holm"]["0.005"]
    assert 0 < new_holm < old_holm
