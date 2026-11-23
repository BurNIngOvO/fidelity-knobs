"""Phase 2.1/2.5 — the ported predictive-validation and fidelity-envelope producers reproduce the
archived JSONs the manuscript cites (D-01, MG-14/RF-06). --check mode writes nothing."""
import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core import paths  # noqa: E402

ARCH_PRED = paths.OUTPUTS_ROOT / "paper_figures" / "predictive_validation_metrics.json"
ARCH_ENV = paths.OUTPUTS_ROOT / "_entry15_envelope_values.json"


def test_predictive_validation_matches_archive():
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


def test_runs_folder_untouched_by_check(tmp_path, monkeypatch):
    from step3 import compute_predictive_validation as pv

    source = tmp_path / "curves.json"
    flat_curve = [{"level": 0.0, "mean": 0.75}, {"level": 0.25, "mean": 0.75}]
    source.write_text(json.dumps({"degradation_curves": {pv.KNOBS[1]: {
        "timing": flat_curve, "payload_pct": flat_curve,
    }}}), encoding="utf-8")
    outputs = tmp_path / "outputs"
    archived = outputs / "paper_figures" / "predictive_validation_metrics.json"
    archived.parent.mkdir(parents=True)
    expected = {"overall_mae": 0.0, "held_out_mae": 0.0, "in_sample_mae": 0.0,
                "n_held_out": 1, "per_knob": {"K1": {"mae": 0.0, "n": 1}}}
    archived.write_text(json.dumps(expected), encoding="utf-8")
    monkeypatch.setattr(pv, "DATASETS", {"car_hacking": str(source)})
    monkeypatch.setattr(pv, "OUTPUTS_ROOT", outputs)
    monkeypatch.setattr(paths, "RUNS_ROOT", outputs / "runs")
    with contextlib.redirect_stdout(io.StringIO()):
        assert pv.main(check=True)
    assert not paths.RUNS_ROOT.exists()
