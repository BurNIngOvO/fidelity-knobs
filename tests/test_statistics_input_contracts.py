"""Invalid/contradictory evidence must not masquerade as a zero response.

These are independent failure cases discovered in the final code audit, plus
an explicit-input analysis smoke that cannot fall back to old archive files.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3 import checkpoint as ck
from step3 import compute_significance_grid as sig
from step3 import compute_v4_dr as dr
from step3.data_utils import extract_per_seed_curves, load_all_results


def _record(auc=.8):
    return {"knob_id": 1, "knob_name": "timing_jitter", "level": 0., "seed": 42,
            "attack_hash": "toy", "attacks": {"A": {"timing": {"roc_auc": auc}}},
            "attacks_unrounded": {"A": {"timing": auc + .00001}}}


def _jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


@pytest.mark.parametrize("field", ["attacks", "attacks_unrounded"])
def test_both_checkpoint_loaders_reject_contradictory_evidence(tmp_path, field):
    first, second = _record(), _record()
    second[field]["A"]["timing"] = {"roc_auc": .1} if field == "attacks" else .1
    cp = tmp_path / "checkpoint.jsonl"
    _jsonl(cp, [first, second])
    before = cp.read_bytes()
    for loader in [ck.load_checkpoint_file, sig.load_checkpoint_rows]:
        with pytest.raises(ValueError, match="[Dd]ivergent"):
            loader(cp)
    assert cp.read_bytes() == before


def test_identical_checkpoint_duplicates_preserve_historical_counts(tmp_path):
    first, second = _record(), _record()
    second["elapsed_s"] = 123.4
    cp = tmp_path / "checkpoint.jsonl"
    _jsonl(cp, [first, second])
    keys, rows, stats = ck.load_checkpoint_file(cp)
    assert len(keys) == 1 and len(rows) == 2 and stats["n_duplicate_rows"] == 1
    assert sig.load_checkpoint_rows(cp) == [second]


def test_distinct_attack_hashes_cannot_overwrite_same_significance_cell():
    first, second = _record(), _record(.1)
    second["attack_hash"] = "different-input-selection"
    with pytest.raises(ValueError, match="Conflicting results"):
        sig.build_seed_auc([first, second])


@pytest.mark.parametrize("a,b", [
    ([.7, np.nan, .72], [.8, .8, .8]), ([.7, np.inf], [.8, .8]),
    ([], []), ([.7], [.8, .8]), ([[.7, .7]], [[.8, .8]]),
])
def test_invalid_paired_observations_are_not_deterministic(a, b):
    with pytest.raises(ValueError, match="paired_tests"):
        sig.paired_tests(a, b)


def _per_seed():
    targets = {"timing", "timing_ks", "timing_gmm"}
    return {"car_hacking": {"1": {bl: {str(seed): {"levels": [0., .25, .5, .75, 1.],
        "mean_auc": [.8 - (.3 if bl in targets else .1) * lv for lv in [0., .25, .5, .75, 1.]]}
        for seed in [42, 123, 456]} for bl in dr.V4_BASELINES}}}


def test_missing_endpoint_is_incomplete_not_a_zero_target_response():
    ps = _per_seed()
    nr = {("car_hacking", bl): False for bl in dr.V4_BASELINES}
    complete = dr.compute_diagonal_ratio_with_ci_v4(ps, nr, delta_rule="endpoint")["1"]["car_hacking"]
    assert complete["dr_mean"] == .5625
    for c in ps["car_hacking"]["1"]["timing"].values():
        c["levels"] = c["levels"][:-1]
        c["mean_auc"] = c["mean_auc"][:-1]
    invalid = dr.compute_diagonal_ratio_with_ci_v4(ps, nr, delta_rule="endpoint")["1"]["car_hacking"]
    assert invalid["dr_mean"] is None and invalid["n_seeds"] == 0
    assert invalid["n_seeds_invalid_curve"] == 3
    assert {x["timing"] for x in invalid["invalid_curve_seeds"].values()} == {"no_endpoint"}


@pytest.mark.parametrize("values,levels,status", [
    ([.8, np.nan], [0., 1.], "invalid_values"),
    ([.8, np.inf], [0., 1.], "invalid_values"),
    ([.8, 1.1], [0., 1.], "invalid_values"),
    ([.8, .7], [0.], "length_mismatch"),
    ([.8, .7], [0., 0.], "invalid_levels"),
    ([.8, .7], [0., np.nan], "invalid_levels"),
])
def test_invalid_response_curve_status_is_explicit(values, levels, status):
    assert dr.delta_from_curve(values, levels)[2] == status
    with pytest.raises(ValueError, match="curve status"):
        dr._compute_deltas({"timing": {"mean_auc": values, "levels": levels}}, ["timing"])


def test_nonfinite_scalar_is_rejected_before_curve_aggregation():
    data = {"car_hacking": {"results": {"1": {"levels": {"0.0": {"seeds": {
        "42": {"A": {"timing": {"roc_auc": "nan"}}}}}}}}}}
    with pytest.raises(ValueError, match="Non-finite"):
        extract_per_seed_curves(data, baselines=["timing"])


def _raw_result():
    ps = _per_seed()["car_hacking"]["1"]
    return {"results": {"1": {"knob_name": "timing_jitter", "levels": {
        str(lv): {"seeds": {seed: {"A": {bl: {"roc_auc": ps[bl][seed]["mean_auc"][i]}
        for bl in dr.V4_BASELINES}} for seed in ["42", "123", "456"]}}
        for i, lv in enumerate([0., .25, .5, .75, 1.])}}}}


def test_explicit_results_analysis_never_reads_unrequested_archive(tmp_path, monkeypatch):
    source = tmp_path / "fresh.json"
    source.write_text(json.dumps(_raw_result()), encoding="utf-8")
    inputs = dr.parse_results_args([f"car_hacking={source}"])
    data, receipt = dr.load_dr_inputs(inputs)
    assert set(data) == {"car_hacking"} and receipt["mode"] == "explicit_results"

    def no_archive(*args, **kwargs):
        raise AssertionError("Explicit analysis read an archived dependency")
    monkeypatch.setattr(dr, "load_all_results", no_archive)
    monkeypatch.setattr(dr, "compare_v3_v4_dr", no_archive)
    out = tmp_path / "fresh_analysis"
    dr.main(out_dir=out, results_paths=inputs)
    summary = json.loads((out / "diagonal_ratio_summary_v4.json").read_text())
    assert summary["dr_with_ci"]["1"]["car_hacking"]["dr_mean"] == .5625
    assert not any(key.startswith("mirgu|") for key in summary["near_random_map"])
    sources = summary["_metadata"]["input_sources"]["datasets"]
    assert set(sources) == {"car_hacking"}
    assert sources["car_hacking"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    provenance = json.loads((out / "analysis_inputs.json").read_text())
    assert provenance["input_sources"]["datasets"] == sources


def test_missing_explicit_result_is_error_even_when_archive_exists(tmp_path):
    with pytest.raises(FileNotFoundError):
        dr.load_dr_inputs({"car_hacking": tmp_path / "absent.json"})


def test_duplicate_or_unknown_explicit_dataset_is_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        dr.parse_results_args(["road=a.json", "road=b.json"])
    with pytest.raises(ValueError, match="Expected"):
        dr.parse_results_args(["road-no-equals"])


@pytest.mark.parametrize("payload", [[], {}, {"results": {}}, {"results": []}])
def test_explicit_results_reject_missing_grid(tmp_path, payload):
    source = tmp_path / "invalid.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing nonempty results grid"):
        dr.load_dr_inputs({"road": source})


def test_shared_loader_explicit_subset_never_fills_from_archive(tmp_path):
    source = tmp_path / "fresh.json"
    payload = {"results": {"selected_new_run": {}}}
    source.write_text(json.dumps(payload), encoding="utf-8")
    assert load_all_results(v4=True, paths={"road": source}) == {"road": payload}


def test_shared_loader_missing_explicit_input_fails_instead_of_skipping(tmp_path):
    with pytest.raises(FileNotFoundError, match="Explicit"):
        load_all_results(v4=True, paths={"car_hacking": tmp_path / "missing.json"})


@pytest.mark.parametrize("paths", [{}, {"unknown": "unused.json"}])
def test_shared_loader_rejects_empty_or_unknown_explicit_selection(paths):
    with pytest.raises(ValueError, match="Explicit result paths"):
        load_all_results(v4=True, paths=paths)
