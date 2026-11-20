"""Phase 2.1 — the pre-specified significance grid recomputed from the archived checkpoints equals
outputs/reviewer/02_significance/significance_grid_v4.json (single-knob block; stored precision).
New provenance keys (contrast_policy) are allowed; every archived key must match. Skipped without
the archive."""
import json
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
    for block in ("cells", "per_attack_cells", "summary_L1", "near_random_excluded", "n_checkpoint_rows"):
        assert _subset(mine[block], archived[block]) == archived[block], block
    assert all(c["contrast_policy"] == "sd_zero" for c in mine["cells"])
    tested = [c for c in mine["cells"] if c["test_status"] == "tested"]
    assert tested and min(c["sd_delta"] for c in tested) > 1e-9      # the atol_1e-9 policy would reclassify nothing
