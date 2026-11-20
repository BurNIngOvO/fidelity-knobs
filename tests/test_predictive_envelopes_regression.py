"""Phase 2.1/2.5 — the ported predictive-validation and fidelity-envelope producers reproduce the
archived JSONs the manuscript cites (D-01, MG-14/RF-06). --check mode writes nothing."""
import contextlib
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402

ARCH_PRED = paths.OUTPUTS_ROOT / "paper_figures" / "predictive_validation_metrics.json"
ARCH_ENV = paths.OUTPUTS_ROOT / "_entry15_envelope_values.json"


def test_predictive_validation_identical_to_archive():
    if not ARCH_PRED.exists():
        pytest.skip("archive not present")
    from step3 import compute_predictive_validation as pv
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        ok = pv.main(check=True)
    assert ok, buf.getvalue()[-2000:]
    import json
    assert json.loads(ARCH_PRED.read_text())["overall_mae"] == pytest.approx(0.0423, abs=5e-5)   # manuscript MAE


def test_fidelity_envelopes_identical_to_archive():
    if not ARCH_ENV.exists():
        pytest.skip("archive not present")
    from step3 import compute_fidelity_envelopes as fe
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        ok = fe.main(check=True)
    assert ok, buf.getvalue()[-2000:]


def test_runs_folder_untouched_by_check(tmp_path):
    before = sorted(p.name for p in paths.RUNS_ROOT.glob("compute_*")) if paths.RUNS_ROOT.exists() else []
    from step3 import compute_predictive_validation as pv
    with contextlib.redirect_stdout(io.StringIO()):
        pv.main(check=True)
    after = sorted(p.name for p in paths.RUNS_ROOT.glob("compute_*")) if paths.RUNS_ROOT.exists() else []
    assert before == after
