"""Phase 2.1 — the manuscript DR estimators reproduce the archived paper_figures JSONs exactly
(plan v2 §2.1; MG-04 / MG-02). Inputs: the archived step3_results.json files (read-only).
Comparisons at the precision stored on disk. Skipped when the archive is absent."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402

PF = paths.OUTPUTS_ROOT / "paper_figures"
NEEDED = [PF / "diagonal_ratio_summary_v4.json", PF / "dr_threshold_sensitivity_v4.json",
          PF / "dr_bootstrap_ci_v4.json", PF / "diagonal_ratio_4probe_v4.json"]


def _round_entry(entry):
    """Mirror compute_v4_dr.save_results: floats rounded to 4 dp, None kept, rest verbatim."""
    clean = {}
    for k, v in entry.items():
        if isinstance(v, float):
            clean[k] = round(v, 4)
        elif isinstance(v, np.floating):
            clean[k] = round(float(v), 4)
        elif v is None:
            clean[k] = None
        else:
            clean[k] = v
    return clean


def _rt(obj):
    return json.loads(json.dumps(obj, default=str))


def _archived_subset(mine, arch):
    """Recursively restrict *mine* to the keys present in *arch* (new provenance keys are allowed)."""
    if isinstance(arch, dict) and isinstance(mine, dict):
        return {k: _archived_subset(mine.get(k), v) for k, v in arch.items()}
    return mine


@pytest.fixture(scope="module")
def archive():
    if not all(p.exists() for p in NEEDED):
        pytest.skip("archived DR JSONs not present")
    from step3.data_utils import load_all_results, extract_curves, extract_per_seed_curves, extract_per_attack_curves
    from step3.compute_v4_dr import V4_BASELINES, compute_near_random_map
    data = load_all_results(v4=True)
    assert set(data) == {"car_hacking", "mirgu", "road"}
    curves = extract_curves(data, baselines=V4_BASELINES, metric="roc_auc")
    per_seed = extract_per_seed_curves(data, baselines=V4_BASELINES)
    per_atk = extract_per_attack_curves(data, baselines=V4_BASELINES)
    nr_map = compute_near_random_map(curves)
    return data, curves, per_seed, per_atk, nr_map


def test_near_random_map(archive):
    from step3.compute_v4_dr import V4_BASELINES
    _, _, _, _, nr_map = archive
    arch = json.loads(NEEDED[0].read_text(encoding="utf-8"))["near_random_map"]
    mine = {f"{ds}|{bl}": bool(nr_map.get((ds, bl), False))
            for ds in ["car_hacking", "mirgu", "road"] for bl in V4_BASELINES}
    assert mine == arch


def test_aggregate_dr(archive):
    from step3.compute_v4_dr import compute_diagonal_ratio_v4
    _, curves, _, _, nr_map = archive
    arch = json.loads(NEEDED[0].read_text(encoding="utf-8"))["aggregate_dr"]
    table = compute_diagonal_ratio_v4(curves, nr_map)
    mine = _rt({kid: {ds: _round_entry(e) for ds, e in d.items()} for kid, d in table.items()})
    assert mine == arch


def test_dr_with_ci_manuscript_estimator(archive):
    from step3.compute_v4_dr import compute_diagonal_ratio_with_ci_v4
    _, _, per_seed, _, nr_map = archive
    arch = json.loads(NEEDED[0].read_text(encoding="utf-8"))["dr_with_ci"]
    table = compute_diagonal_ratio_with_ci_v4(per_seed, nr_map)
    mine = _rt({kid: {ds: _round_entry(e) for ds, e in d.items()} for kid, d in table.items()})
    assert _archived_subset(mine, arch) == arch
    assert mine["1"]["car_hacking"]["dr_mean"] == 0.4971      # the manuscript's headline DR
    cell = mine["1"]["car_hacking"]                              # Phase 2.4 provenance keys
    assert cell["delta_rule"] == "max_over_grid" and len(cell["retained_seeds"]) == cell["n_seeds"]
    assert cell["n_seeds_missing_probe"] == 0 and cell["n_seeds_no_level0"] == 0
    assert cell["n_norm_undefined"] == 0 and cell["n_weighted_undefined"] == 0


def test_per_attack_dr(archive):
    from step3.compute_v4_dr import compute_per_attack_dr_v4
    _, _, _, per_atk, nr_map = archive
    arch = json.loads(NEEDED[0].read_text(encoding="utf-8"))["per_attack_dr"]
    table = compute_per_attack_dr_v4(per_atk, nr_map)
    mine = {}
    for kid, ds_dict in table.items():
        mine[kid] = {}
        for ds, atk_dict in ds_dict.items():
            if atk_dict:
                mine[kid][ds] = {a: _round_entry(e) for a, e in atk_dict.items()}
    assert _archived_subset(_rt(mine), arch) == arch


def test_threshold_sensitivity(archive):
    from step3.compute_v4_dr import threshold_sensitivity_analysis
    _, curves, per_seed, _, _ = archive
    arch = json.loads(NEEDED[1].read_text(encoding="utf-8"))
    sens = threshold_sensitivity_analysis(curves, per_seed)
    mine = {str(t): {"nr_map": {str(k): bool(v) for k, v in d["nr_map"].items()},
                     "dr_table": {kid: {ds: (round(v, 4) if v is not None else None)
                                        for ds, v in dd.items()} for kid, dd in d["dr_table"].items()}}
            for t, d in sens.items()}
    assert set(mine) == set(arch)
    for t in arch:
        assert mine[t]["dr_table"] == arch[t]["dr_table"], t
        assert {str(k): v for k, v in mine[t]["nr_map"].items()} == {str(k): v for k, v in arch[t]["nr_map"].items()}, t
    # B-12: the per-seed estimator is now evaluated at every threshold; at 0.55 it is the manuscript table
    ci = json.loads(NEEDED[0].read_text(encoding="utf-8"))["dr_with_ci"]
    assert sens[0.55]["dr_ci"]["1"]["car_hacking"]["dr_mean"] == round(ci["1"]["car_hacking"]["dr_mean"], 4)


def test_bootstrap_ci_seeded(archive):
    from step3.compute_v4_dr import bootstrap_ci_analysis
    _, _, per_seed, _, nr_map = archive
    arch = json.loads(NEEDED[2].read_text(encoding="utf-8"))
    boot = bootstrap_ci_analysis(per_seed, nr_map, n_boot=1000)
    mine = _rt({kid: {ds: _round_entry(e) for ds, e in d.items()} for kid, d in boot.items()})
    assert mine == arch


def _first_five_seeds(data):
    """ASM-02: diagonal_ratio_4probe_v4.json was computed from the five-seed grids before the
    ten-seed rebuild (its own description says '5 seeds'); it reproduces exactly from the seeds
    42/123/456/789/1024 of the current archive and differs on all ten. No script or manuscript
    table reads it."""
    import copy
    keep = {"42", "123", "456", "789", "1024"}
    d = copy.deepcopy(data)
    for ds in d:
        for k in d[ds]["results"]:
            for lv in d[ds]["results"][k]["levels"]:
                s = d[ds]["results"][k]["levels"][lv]["seeds"]
                d[ds]["results"][k]["levels"][lv]["seeds"] = {sk: v for sk, v in s.items() if sk in keep}
    return d


def test_four_probe_dr(archive):
    from step3.data_utils import extract_curves, extract_per_seed_curves
    from step3.compute_4probe_dr import BASELINES_4, compute_nr_map, compute_aggregate_dr, compute_dr_with_ci
    data = _first_five_seeds(archive[0])
    arch = json.loads(NEEDED[3].read_text(encoding="utf-8"))
    curves = extract_curves(data, baselines=BASELINES_4)
    per_seed = extract_per_seed_curves(data, baselines=BASELINES_4)
    nr_map = compute_nr_map(curves)
    assert {f"{ds}|{bl}": bool(v) for (ds, bl), v in sorted(nr_map.items())} == arch["near_random_map"]
    assert _rt(compute_aggregate_dr(curves, nr_map)) == arch["aggregate_dr"]
    assert _rt(compute_dr_with_ci(per_seed, nr_map)) == arch["dr_with_ci"]
