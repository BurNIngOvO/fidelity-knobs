"""Phase 2.1 — the shared assembly reproduces the archived step3_results.json from the archived
checkpoints (plan v2 §2.1; MG-07, ASM-01). Exact comparison at stored precision; skipped if the
archive is absent (fresh checkout without outputs).

ASM-01 (found 2026-09-24 while pinning): the archived ``v4_aggregates.weighted_mean_curves`` blocks
were produced by the even-per-category weighting of commit d304479; the current default is the
per-attack frame weighting of the 2026-04-17 C1 fix. No script reads ``weighted_mean_curves``.
Both are pinned here: ``weighting="legacy_category"`` reproduces the archive byte-for-byte and the
default is documented to differ only in that block.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402
from step3.checkpoint import load_checkpoint_file  # noqa: E402
from step3.main import assemble_results  # noqa: E402
from step3.utils import clean_json  # noqa: E402

DATASETS = ["car_hacking", "mirgu", "road"]


class _Cfg:
    def __init__(self, name, display):
        self.name, self.display_name = name, display


def _assemble(ds, tmp_path, weighting):
    folder = paths.OUTPUTS_ROOT / ds / "step3_v4"
    cp, res = folder / "step3_checkpoint.jsonl", folder / "step3_results.json"
    if not (cp.exists() and res.exists()):
        pytest.skip("archive not present")
    archived = json.loads(res.read_text(encoding="utf-8"))
    _, records, stats = load_checkpoint_file(cp)
    out = assemble_results(_Cfg(ds, archived["_metadata"]["dataset"]), records, True, tmp_path,
                           requested={}, provenance={"mode": "assemble"}, weighting=weighting)
    return archived, json.loads(json.dumps(clean_json(out))), stats


@pytest.mark.parametrize("ds", DATASETS)
def test_assembly_reproduces_archive_under_legacy_weighting(ds, tmp_path):
    archived, out, stats = _assemble(ds, tmp_path, "legacy_category")
    assert out["results"] == archived["results"]
    assert out["degradation_curves"] == archived["degradation_curves"]
    assert out["summary_heatmap"] == archived["summary_heatmap"]
    assert out["v4_aggregates"] == archived["v4_aggregates"]
    meta = out["_metadata"]
    assert meta["random_seeds"] == archived["_metadata"]["random_seeds"]
    assert meta["knobs_run"] == archived["_metadata"]["knobs_run"]
    assert meta["n_rows"] == stats["n_rows"] and meta["n_unique_keys"] == stats["n_unique_keys"]
    assert meta["v4_aggregates_weighting"] == "legacy_category"
    written = json.loads((tmp_path / "step3_results.json").read_text(encoding="utf-8"))
    assert written["degradation_curves"] == archived["degradation_curves"]


@pytest.mark.parametrize("ds", DATASETS)
def test_default_frame_weighting_differs_only_in_weighted_curves(ds, tmp_path):
    archived, out, _ = _assemble(ds, tmp_path, "frame")
    assert out["results"] == archived["results"]
    assert out["degradation_curves"] == archived["degradation_curves"]
    assert out["summary_heatmap"] == archived["summary_heatmap"]
    agg, arch_agg = out["v4_aggregates"], archived["v4_aggregates"]
    assert agg["per_category_curves"] == arch_agg["per_category_curves"]
    assert agg["category_heatmap"] == arch_agg["category_heatmap"]
    assert agg["weighted_mean_curves"] != arch_agg["weighted_mean_curves"]   # ASM-01, documented
    assert out["_metadata"]["v4_aggregates_weighting"] == "frame"
