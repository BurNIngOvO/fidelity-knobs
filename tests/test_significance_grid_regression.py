"""Compare the single-knob grid from stored-precision checkpoints with the historical archive.

New provenance fields are allowed. Three per-attack probability fields may differ by one
adjacent float as observed in Actions run 44679734864. Skips if the archive is absent.
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402

ARCH = paths.OUTPUTS_ROOT / "reviewer" / "02_significance" / "significance_grid_v4.json"


def _subset(mine, arch):
    if isinstance(arch, dict) and isinstance(mine, dict):
        return {k: _subset(mine.get(k), v) for k, v in arch.items()}
    if isinstance(arch, list) and isinstance(mine, list):
        return [_subset(m, a) for m, a in zip(mine, arch)] + mine[len(arch):]
    return mine


def _assert_per_attack_cells(current, archived):
    assert len(current) == len(archived)
    for row, expected in zip(current, archived):
        assert expected.keys() <= row.keys()
        cell = tuple(expected[key] for key in ("dataset", "knob", "level", "baseline", "attack"))
        for field, value in expected.items():
            actual = row[field]
            assert type(actual) is type(value), (cell, field, actual, value)
            if field in ("p_t", "p_t_bh_L1", "tost_p") and isinstance(value, float) and 0.0 < value < 1.0:
                assert 0.0 < actual < 1.0 and actual == math.nextafter(value, actual), (cell, field, actual, value)
            else:
                assert actual == value, (cell, field, actual, value)


def _rt(o):
    return json.loads(json.dumps(o, default=str))


@pytest.mark.parametrize("ds", ["car_hacking", "mirgu", "road"])
def test_single_knob_grid_matches_archive(ds):
    if not ARCH.exists():
        pytest.skip("archived significance grid not present")
    import contextlib
    import io
    from step3.compute_significance_grid import load_near_random_map, run_single_knob_grid
    archived = json.loads(ARCH.read_text(encoding="utf-8"))["single_knob"][ds]
    nr_map, _ = load_near_random_map()
    with contextlib.redirect_stdout(io.StringIO()):
        mine = _rt(run_single_knob_grid(ds, nr_map))
    for block in ("cells", "summary_L1", "near_random_excluded", "n_checkpoint_rows"):
        assert _subset(mine[block], archived[block]) == archived[block], block
    _assert_per_attack_cells(mine["per_attack_cells"], archived["per_attack_cells"])
    assert all(c["contrast_policy"] == "sd_zero" for c in mine["cells"])
    tested = [c for c in mine["cells"] if c["test_status"] == "tested"]
    assert tested and min(c["sd_delta"] for c in tested) > 1e-9      # the atol_1e-9 policy would reclassify nothing
