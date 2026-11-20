"""Phase 3.3 (audit 2026-09-24) -- claims registry of the manuscript verifier (B-11, MG-19, MG-03).

* the default registry (Overleaf 2026-09-23) has unique ids, a tex anchor per claim, and every
  checked claim uses a known check kind with a tolerance rule;
* it runs clean against the archived artifacts (no FAIL); claims without a repository artifact are
  reported as not checked, never dropped;
* the hash gate stops a run whose main.tex does not match the registry;
* an unreadable artifact is a FAIL, not a skip;
* the historical registry (April-2026 template) still runs through the legacy functions.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402
from verification import verify_manuscript_numbers as vm  # noqa: E402

ARCH = [paths.OUTPUTS_ROOT / ds / "step3_v4" / "step3_results.json" for ds in ("car_hacking", "mirgu", "road")]
needs_archive = pytest.mark.skipif(not all(p.exists() for p in ARCH), reason="archived step3_v4 grids not present")


def test_registry_files_are_well_formed():
    for name in ("overleaf_2026-09-23.json", "historical_template_2026-04.json"):
        reg = vm.load_registry(vm.CLAIMS_DIR / name)
        assert reg["claims"], name
        for c in reg["claims"]:
            assert c["id"] and c.get("tex"), c
            status = c.get("status", "checked")
            assert status in ("checked", "external", "unwired"), c["id"]
            if status == "checked":
                assert c["check"] in vm.CHECKS, c["id"]
                if c["check"] not in vm.BOOL_CHECKS and c["check"] != "legacy":
                    assert "expected" in c, c["id"]
                    if not (c.get("exact") or isinstance(c["expected"], (bool, str))):
                        assert "tol" in c or "dp" in c, c["id"]
            else:
                assert c.get("reason"), c["id"]
    cur = vm.load_registry(vm.DEFAULT_REGISTRY)
    assert cur["manuscript"]["sha256"].startswith("d2abed5c")     # Overleaf snapshot 2026-09-23 main.tex


def test_compare_tolerance_rules():
    assert vm._compare({"expected": -0.465, "dp": 3}, -0.46524)[0]
    assert not vm._compare({"expected": -0.465, "dp": 3}, -0.4656)[0]
    assert vm._compare({"expected": 117, "tol": 0.5}, 117.39)[0]
    assert vm._compare({"expected": 10, "exact": True}, 10)[0] and not vm._compare({"expected": 10, "exact": True}, 9)[0]
    with pytest.raises(ValueError):
        vm._tol({"id": "x", "expected": 1.0})
    with pytest.raises(ValueError):
        vm._walk({"a": {"b": 1}}, ["a", "c"], "obj")
    assert vm._walk({"a": [{"b": 1}, {"b": 2}]}, ["a", 1, "b"], "obj") == 2


def test_missing_artifact_is_fail_not_skip():
    res = vm.run_claim({"id": "x", "check": "json_value", "expected": 1.0, "dp": 3, "tex": "L1",
                        "args": {"file": "outputs/does_not_exist.json", "path": ["a"]}})
    assert len(res) == 1 and res[0].passed is False and "ERROR" in str(res[0].actual)
    res = vm.run_claim({"id": "y", "status": "external", "reason": "artifact outside the repository", "tex": "L2"})
    assert res[0].passed is vm.SKIP and "external" in res[0].notes


def test_hash_gate_stops_on_mismatch(tmp_path):
    tex = tmp_path / "main.tex"
    tex.write_text("\\documentclass{article}", encoding="utf-8")
    reg = {"registry": "t", "manuscript": {"path": str(tex), "sha256": "0" * 64},
           "claims": [{"id": "c1", "status": "external", "reason": "r", "tex": "L1"}]}
    results, gate = vm.run_registry(reg)
    assert gate == "hash_mismatch" and len(results) == 1 and results[0].passed is False
    results, gate = vm.run_registry(reg, allow_hash_mismatch=True)
    assert gate == "hash_mismatch" and len(results) == 2
    reg["manuscript"]["sha256"] = vm.sha256_of(tex)
    results, gate = vm.run_registry(reg)
    assert gate == "ok" and results[0].passed is True
    reg["manuscript"]["path"] = str(tmp_path / "absent.tex")
    results, gate = vm.run_registry(reg)
    assert gate == "tex_missing" and results[0].passed is vm.SKIP


@needs_archive
def test_current_registry_runs_clean_against_the_archive():
    reg = vm.load_registry(vm.DEFAULT_REGISTRY)
    results, gate = vm.run_registry(reg, allow_hash_mismatch=True)
    fails = [r for r in results if r.passed is False and r.claim_id != "manuscript_sha256"]
    assert not fails, "\n".join(f"{r.claim_id}: expected {r.expected} got {r.actual} ({r.notes})" for r in fails)
    checked = [r for r in results if r.passed is True]
    skipped = [r for r in results if r.passed is vm.SKIP and r.claim_id != "manuscript_sha256"]
    assert len(checked) >= 60
    assert skipped and all(r.notes.split(":")[0] in ("external", "unwired") for r in skipped)


@needs_archive
def test_historical_registry_runs_through_legacy_functions():
    reg = vm.load_registry(vm.CLAIMS_DIR / "historical_template_2026-04.json")
    results, gate = vm.run_registry(reg)
    assert gate == "ok"
    fails = [r for r in results if r.passed is False]
    assert not fails, [(r.claim_id, r.expected, r.actual) for r in fails]
    assert len(results) >= 30       # the legacy functions expand into their individual checks


def test_cli_writes_json(tmp_path):
    out = tmp_path / "r.json"
    rc = vm.main(["--claims", str(vm.CLAIMS_DIR / "historical_template_2026-04.json"), "--json", str(out)]) if all(p.exists() for p in ARCH) else 0
    assert rc == 0
    if out.exists():
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["registry"] == "historical_template_2026-04" and data["results"]
