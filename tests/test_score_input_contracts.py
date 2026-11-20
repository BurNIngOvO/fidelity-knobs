"""Failure policies that protect score ranks and the chronological data contract."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core.dataset_config import FileEntry
from configs.car_hacking import CarHackingConfig
from step2.main import SequenceIDS, evaluate_scores
from step2.utils import load_file_arrays, load_benign_arrays, validate_frame_arrays


@pytest.mark.parametrize("smoothing", [0., 1e-6])
def test_unknown_transition_ranks_above_deterministic_seen_transition(smoothing):
    model = SequenceIDS(smoothing=smoothing)
    model.fit(np.array([1, 2, 1, 2, 1, 2], dtype=np.int32))
    scores = model.score(np.array([1, 2, 3], dtype=np.int32))
    assert scores[1] == -math.log(1. + smoothing)
    assert scores[2] == model.floor_score > scores[1]
    assert roc_auc_score([0, 1], scores[1:]) == 1.


def test_nondegenerate_transition_formula_and_floor_unchanged():
    model = SequenceIDS()
    model.fit(np.array([1, 2, 1, 3, 1, 2, 1], dtype=np.int32))
    expected = -math.log(1/3 + model.smoothing)
    assert model.floor_score == 1.5 * expected
    scores = model.score(np.array([1, 2, 1, 3, 99], dtype=np.int32))
    np.testing.assert_array_equal(scores, [0., -math.log(2/3 + model.smoothing),
                                         -math.log(1. + model.smoothing), expected,
                                         1.5 * expected])


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("auc_only", [False, True])
def test_scientific_evaluation_rejects_nonfinite_scores(nonfinite, auc_only):
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_scores([0, 1, 0, 1], [0., 1., nonfinite, .2], auc_only=auc_only)


def test_legacy_mapping_requires_an_explicit_policy_and_preserves_old_values():
    labels = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([.1, .5, np.nan, np.inf, -np.inf, .4])
    with pytest.warns(UserWarning, match="explicit legacy"):
        result = evaluate_scores(labels, scores, nonfinite_policy="legacy", auc_only=True)
    assert result["n_nonfinite_scores"] == 3
    assert result["roc_auc_unrounded"] == roc_auc_score(labels, [.1, .5, 0., 1., 0., .4])


def test_finite_scores_keep_auc_and_rounding_with_either_policy():
    labels = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([-.5, -.5, -.4, -.3, -.2, -.1])
    current = evaluate_scores(labels, scores)
    assert current == evaluate_scores(labels, scores, nonfinite_policy="legacy")
    assert current["roc_auc_unrounded"] == roc_auc_score(labels, scores)
    assert current["roc_auc"] == round(roc_auc_score(labels, scores), 4)
    assert current["n_nonfinite_scores"] == 0


@pytest.mark.parametrize("labels,scores", [([0, 1], [0.]), ([[0, 1]], [[0., 1.]]),
                                          ([-1, 1], [0., 1.])])
def test_evaluation_rejects_misaligned_or_nonbinary_labels(labels, scores):
    with pytest.raises(ValueError):
        evaluate_scores(labels, scores)


def frames(ts=(0., .001, .001), labels=(0, 0, 0)):
    return (np.asarray(ts, dtype=float), np.array([1, 2, 1], dtype=np.int32),
            np.array([2, 2, 2], dtype=np.int8), np.arange(24, dtype=np.uint8).reshape(3, 8),
            np.array(labels, dtype=np.int8))


def test_input_contract_keeps_equal_timestamps_values_and_row_order():
    original = frames()
    actual = validate_frame_arrays(original, require_benign=True)
    assert all(a is b for a, b in zip(actual, original))
    for a, b in zip(actual, original):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("ts", [(1., .5, 2.), (0., np.nan, 2.), (0., np.inf, 2.)])
def test_input_contract_rejects_time_violations_instead_of_sorting(ts):
    original = frames(ts=ts)
    before = original[0].copy()
    with pytest.raises(ValueError, match="timestamps"):
        validate_frame_arrays(original)
    np.testing.assert_array_equal(original[0], before)


@pytest.mark.parametrize("labels", [(0, 1, 0), (0, -1, 0)])
def test_benign_input_cannot_hide_positive_or_unknown_labels(labels):
    with pytest.raises(ValueError, match="non-benign or unknown"):
        validate_frame_arrays(frames(labels=labels), require_benign=True)


def test_input_contract_rejects_misaligned_rows_and_bad_payload_shape():
    original = frames()
    with pytest.raises(ValueError, match="aligned"):
        validate_frame_arrays((*original[:3], original[3][:-1], original[4]))
    with pytest.raises(ValueError, match="aligned"):
        validate_frame_arrays((*original[:3], original[3][:, :7], original[4]))


def test_loader_rejects_nonfinite_and_backwards_csv_timestamps(tmp_path):
    cfg = CarHackingConfig(data_root=tmp_path, output_root=tmp_path)
    for name, timestamps in (("nan", ["0.0", "nan"]), ("backwards", ["1.0", "0.5"])):
        p = tmp_path / f"{name}.csv"
        p.write_text("".join(f"{ts},0100,1,01,R\n" for ts in timestamps), encoding="utf-8")
        fe = FileEntry(path=p, role="attack", label_source="inline")
        with pytest.raises(ValueError, match="timestamps"):
            load_file_arrays(cfg, fe)


def test_benign_loader_checks_labels_before_a_split(tmp_path):
    p = tmp_path / "misdeclared_benign.csv"
    p.write_text("0.0,0100,1,01,R\n0.1,0100,1,02,T\n", encoding="utf-8")
    cfg = CarHackingConfig(data_root=tmp_path, output_root=tmp_path)
    fe = FileEntry(path=p, role="benign", label_source="inline")
    cfg.get_benign_files = lambda: [fe]
    with pytest.raises(ValueError, match="non-benign or unknown"):
        load_benign_arrays(cfg)


def test_step2_invalid_benign_input_stops_before_results_are_written(tmp_path, monkeypatch):
    import step2.main as main
    cfg = CarHackingConfig(data_root=tmp_path, output_root=tmp_path)
    def invalid(*args, **kwargs):
        raise ValueError("timestamps must be finite")
    monkeypatch.setattr(main, "load_benign_arrays", invalid)
    with pytest.raises(RuntimeError, match="cannot load valid benign"):
        main.run_step2(cfg, out_dir=tmp_path / "invalid_run")
    assert not (tmp_path / "invalid_run" / "step2_results.json").exists()


def test_step2_invalid_scores_propagate_with_protocol_context(tmp_path, monkeypatch):
    import step2.main as main
    class InvalidSequence:
        def fit(self, ids): pass
        def score(self, ids): return np.full(len(ids), np.nan)
    n = 20
    benign = (np.arange(n, dtype=float), np.ones(n, dtype=np.int32),
              np.ones(n, dtype=np.int8), np.zeros((n, 8), dtype=np.uint8),
              np.zeros(n, dtype=np.int8))
    attack = (np.arange(4, dtype=float), np.ones(4, dtype=np.int32),
              np.ones(4, dtype=np.int8), np.zeros((4, 8), dtype=np.uint8),
              np.array([0, 1, 0, 1], dtype=np.int8))
    monkeypatch.setattr(main, "load_file_arrays", lambda *a, **k: attack)
    monkeypatch.setattr(main, "RANDOM_SEEDS", [42])
    cfg = CarHackingConfig(data_root=tmp_path, output_root=tmp_path)
    fe = FileEntry(path=tmp_path / "faulty.csv", role="attack", attack_type="faulty", label_source="inline")
    defs = {"sequence": {"class": InvalidSequence, "fidelity_dimension": "sequence", "description": "fault injection"}}
    with pytest.raises(RuntimeError, match="faulty/sequence/seed=42"):
        main.run_baselines_on_attack(cfg, fe, benign_data=benign, baseline_defs=defs)


@pytest.mark.parametrize("return_raw", [False, True])
def test_lstm_unfitted_and_short_scoring_fail_explicitly(return_raw):
    torch = pytest.importorskip("torch")
    from step2.lstm_ids import LSTMIDS
    model = LSTMIDS(window_size=4)
    ts = np.arange(6, dtype=float)
    ids = np.ones(6, dtype=np.int32)
    payload = np.zeros((6, 8), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="fitted"):
        model.score(ts, ids, payload, return_raw=return_raw)
    model.model = torch.nn.Identity()
    model.device = torch.device("cpu")
    with pytest.raises(ValueError, match="complete scoring window"):
        model.score(ts[:3], ids[:3], payload[:3], return_raw=return_raw)


def test_lstm_failed_short_refit_invalidates_old_model_without_training():
    torch = pytest.importorskip("torch")
    from step2.lstm_ids import LSTMIDS
    model = LSTMIDS(window_size=4)
    model.model = torch.nn.Identity()
    with pytest.raises(ValueError, match="complete training window"):
        model.fit(np.arange(3.), np.ones(3, dtype=np.int32), np.zeros((3, 8), dtype=np.uint8))
    assert model.model is None


def test_lstm_supported_return_raw_contract_without_training():
    torch = pytest.importorskip("torch")
    from step2.lstm_ids import LSTMIDS
    model = LSTMIDS(window_size=4)
    model.model = torch.nn.Identity()
    model.device = torch.device("cpu")
    ts = np.arange(8, dtype=float)
    ids = np.ones(8, dtype=np.int32)
    payload = np.zeros((8, 8), dtype=np.uint8)
    scores, raw = model.score(ts, ids, payload, return_raw=True)
    np.testing.assert_array_equal(scores, np.zeros(8))
    np.testing.assert_array_equal(raw, np.zeros(8))
    np.testing.assert_array_equal(scores, model.score(ts, ids, payload))
