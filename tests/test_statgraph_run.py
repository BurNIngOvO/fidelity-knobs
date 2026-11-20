"""Meaningful checks of node loss, fixed test scoring and omission ordering."""
import sys
from pathlib import Path

import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="optional StatGraph/deep dependency")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.statgraph.run import masked_loss, pack_graphs, measure, window_scores, evaluate
from torch.utils.data import DataLoader


def test_deleted_nodes_are_compacted_before_graph_and_loss():
    split = {"ids": np.array([[1, 2, 1, 3]]),
             "payload": np.zeros((1, 4, 8), dtype=np.uint8),
             "node_labels": np.array([[0, 1, 2, 0]])}
    data = pack_graphs(split, np.array([[True, False, True, False]]))
    x, a, y = data.tensors
    assert y.tolist() == [[0, 2, -100, -100]]
    assert a[0, 0, 1] > 0  # new adjacent surviving frames
    logits = torch.randn(1, 4, 3, requires_grad=True)
    loss = masked_loss(logits, y)
    expected = torch.nn.functional.cross_entropy(logits[0, :2], torch.tensor([0, 2]))
    assert loss.item() == pytest.approx(expected.detach().item())
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 2:]) == 0


def test_empty_training_graph_has_zero_loss_and_gradient():
    logits = torch.randn(1, 3, 6, requires_grad=True)
    loss = masked_loss(logits, torch.full((1, 3), -100))
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(logits.grad) == 0


def test_window_score_and_capture_macro_are_not_pooled_frame_metrics():
    probs = np.array([[[.9, .1], [.8, .2]], [[.4, .6], [.1, .9]],
                      [[.9, .1], [.7, .3]], [[.6, .4], [.5, .5]]])
    split = {"window_labels": np.array([0, 1, 0, 1]),
             "node_labels": np.array([[0, 0], [0, 1], [0, 0], [1, 0]]),
             "capture_index": np.array([10, 10, 11, 11])}
    np.testing.assert_allclose(window_scores(probs), [.2, .9, .3, .5])
    result = measure(split, probs)
    assert result["window_auc"] == 1
    assert result["macro_capture_auc"] == 1
    assert result["node_auc"] < 1


def test_evaluation_disables_dropout_and_does_not_update_parameters():
    from step3.statgraph.model import StatGraphGCN
    model = StatGraphGCN(dropout=.9)
    split = {"ids": np.array([[1, 1, 2, 2]]),
             "payload": np.zeros((1, 4, 8), dtype=np.uint8),
             "node_labels": np.array([[0, 0, 1, 1]])}
    loader = DataLoader(pack_graphs(split), batch_size=1)
    before = [p.detach().clone() for p in model.parameters()]
    model.train()
    a, p = evaluate(model, loader, "cpu", predictions=True)
    b, q = evaluate(model, loader, "cpu", predictions=True)
    assert a == b
    np.testing.assert_array_equal(p, q)
    assert all(torch.equal(x, y) for x, y in zip(before, model.parameters()))
