"""Meaningful parity checks for reuse that changes execution cost, not scores."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step2.main import HybridIDS, HybridTimingIDS, HybridFrequencyIDS, HybridPayloadIDS, evaluate_scores
from step3.main import train_all_baselines, score_model
from step3.revision_followup.common import hybrid_features


def streams():
    rng = np.random.default_rng(481)
    train = (np.cumsum(rng.uniform(.0001, .001, 550)), rng.integers(1, 6, 550),
             rng.integers(0, 256, (550, 8), dtype=np.uint8))
    test = (np.cumsum(rng.uniform(.0001, .002, 470)), rng.integers(1, 8, 470),
            rng.integers(0, 256, (470, 8), dtype=np.uint8))
    return train, test


@pytest.mark.parametrize("model_class", [HybridIDS, HybridTimingIDS, HybridFrequencyIDS, HybridPayloadIDS])
def test_cached_features_preserve_raw_scores(model_class):
    train, test = streams()
    old = model_class(random_state=42)
    new = model_class(random_state=42)
    old.fit(*train)
    new.fit(*train, window_features=hybrid_features(*train))
    expected = old.score(*test)
    actual = new.score(*test, window_features=hybrid_features(*test))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(new.score(*test), expected)


def test_selected_probe_training_matches_all_probes():
    train, test = streams()
    all_models = train_all_baselines(*train, seed=123, v4=True)
    selected = train_all_baselines(*train, seed=123, v4=True,
                                  baseline_names=["hybrid_timing", "payload", "timing_gmm"],
                                  hybrid_features=hybrid_features(*train))
    assert list(selected) == ["payload", "hybrid_timing", "timing_gmm"]
    for name, model in selected.items():
        np.testing.assert_array_equal(score_model(name, model, *test), score_model(name, all_models[name], *test))


def test_auc_only_explicit_legacy_replay_uses_original_cleaning_and_rounding():
    labels = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([0.1, 0.5, np.nan, np.inf, -np.inf, 0.4])
    with pytest.warns(UserWarning, match="explicit legacy"):
        full = evaluate_scores(labels, scores, nonfinite_policy="legacy")
    with pytest.warns(UserWarning, match="explicit legacy"):
        auc_only = evaluate_scores(labels, scores, auc_only=True, nonfinite_policy="legacy")
    assert full['roc_auc'] == auc_only['roc_auc']
    assert round(auc_only['roc_auc_unrounded'], 4) == full['roc_auc']


def test_bad_feature_shape_rejected():
    train, _ = streams()
    with pytest.raises(ValueError, match="shape"):
        HybridIDS().fit(*train, window_features=np.zeros((1, 22)))
