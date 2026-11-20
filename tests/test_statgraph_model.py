"""Graph semantics and masked-node training for the StatGraph adaptation."""
import sys
from pathlib import Path

import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="optional StatGraph/deep dependency")
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.statgraph.model import StatGraphGCN, graph_features


def frames(ids):
    return np.array(ids, dtype=np.int64), np.zeros((len(ids), 8), dtype=np.uint8)


def test_hand_computed_features_and_binary_row_normalized_edges():
    ids, payload = frames([1, 2, 1, 3, 2])
    payload[0] = [0, 1, 2, 3, 127, 128, 254, 255]
    x, adj, valid = graph_features(ids, payload, window_size=6)
    np.testing.assert_allclose(x[:5, 0], ids / 4095)
    np.testing.assert_allclose(x[0, 1:9], payload[0] / 255)
    np.testing.assert_allclose(x[:5, 9:], np.tile([4 / 5, 1 / 5, 3 / 6], (5, 1)))
    neighbors = [[0, 1, 2], [0, 1, 2, 4], [0, 1, 2, 3], [2, 3, 4], [1, 3, 4]]
    expected = np.zeros((6, 6), dtype=np.float32)
    for node, connected in enumerate(neighbors):
        expected[node, connected] = 1 / len(connected)
    np.testing.assert_allclose(adj, expected)
    np.testing.assert_array_equal(adj > 0, adj.T > 0)
    np.testing.assert_array_equal(valid, [True] * 5 + [False])
    assert not x[5].any()


def test_directed_transition_counts_include_repeats_and_self_transitions():
    x, _, _ = graph_features(*frames([1, 1, 2, 1, 2]), window_size=5)
    # Directed pairs: (1,1) once, (1,2) twice, (2,1) once.
    np.testing.assert_allclose(x[:, 9:], np.tile([3 / 4, 2 / 4, 2 / 5], (5, 1)))


def test_same_id_history_is_limited_to_five_previous_occurrences():
    ids = [7, 1, 7, 2, 7, 3, 7, 4, 7, 5, 7, 6, 7, 8, 7]
    _, adj, _ = graph_features(*frames(ids))
    assert set(np.flatnonzero(adj[14])) == {4, 6, 8, 10, 12, 13, 14}
    assert adj[0, 14] == adj[2, 14] == 0
    assert adj[4, 14] > 0
    _, path, _ = graph_features(*frames(ids), same_id_history=0)
    assert set(np.flatnonzero(path[14])) == {13, 14}


def test_omission_compacts_frames_and_rebuilds_all_features_and_edges():
    ids, payload = frames([1, 9, 2, 1, 9, 2])
    payload[:, 0] = np.arange(6)
    keep = np.array([True, False, True, True, False, True])
    before = ids.copy(), payload.copy(), keep.copy()
    result = graph_features(ids, payload, keep)
    expected = graph_features(ids[keep], payload[keep])
    for observed, reference in zip(result, expected):
        np.testing.assert_array_equal(observed, reference)
    for observed, reference in zip((ids, payload, keep), before):
        np.testing.assert_array_equal(observed, reference)
    np.testing.assert_allclose(result[0][:4, 9:], np.tile([2 / 14, 2 / 14, 2 / 15], (4, 1)))
    assert result[1][0, 1] > 0  # Newly adjacent surviving frames.


def test_singleton_and_extended_id_are_supported_with_fixed_scales():
    x, adj, valid = graph_features(*frames([0x1FFFFFFF]), window_size=1)
    assert x[0, 0] == np.float32(0x1FFFFFFF) / np.float32(4095)
    np.testing.assert_array_equal(x[0, 9:], [0, 0, 1])
    np.testing.assert_array_equal(adj, [[1]])
    assert valid.all()


@pytest.mark.parametrize("with_keep", [False, True])
def test_empty_graph_has_no_features_edges_or_logits(with_keep):
    ids, payload = frames([1, 2] if with_keep else [])
    x, adj, valid = graph_features(ids, payload, np.zeros(2, bool) if with_keep else None)
    assert not x.any() and not adj.any() and not valid.any()
    model = StatGraphGCN().eval()
    logits = model(torch.from_numpy(x)[None], torch.from_numpy(adj)[None])
    assert logits.shape == (1, 15, 6)
    assert torch.count_nonzero(logits).item() == 0


def test_padding_cannot_change_valid_logits_even_with_nonzero_padded_features():
    torch.manual_seed(71)
    x, adj, _ = graph_features(*frames([1, 2, 1]))
    x, adj = torch.from_numpy(x)[None], torch.from_numpy(adj)[None]
    model = StatGraphGCN().eval()
    full = model(x, adj)
    cropped = model(x[:, :3], adj[:, :3, :3])
    torch.testing.assert_close(full[:, :3], cropped)
    x[:, 3:] = 1e6
    torch.testing.assert_close(model(x, adj), full)
    assert torch.count_nonzero(full[:, 3:]).item() == 0


def test_batched_graphs_are_independent_and_masked_loss_backpropagates():
    torch.manual_seed(12)
    graphs = [graph_features(*frames(ids)) for ids in ([1, 2, 1], [6, 6, 7, 6, 7])]
    x, adj, valid = [torch.from_numpy(np.stack(values)) for values in zip(*graphs)]
    model = StatGraphGCN(dropout=0).eval()
    logits = model(x, adj)
    for i in range(2):
        torch.testing.assert_close(logits[i:i + 1], model(x[i:i + 1], adj[i:i + 1]))
    targets = torch.arange(valid.sum().item()) % 6
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    before = model.classifier.weight.detach().clone()
    model.train()
    loss = F.cross_entropy(model(x, adj)[valid], targets)
    loss.backward()
    assert torch.isfinite(loss)
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert model.conv1.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, model.classifier.weight)


@pytest.mark.parametrize("kwargs", [{"window_size": 0}, {"window_size": 1.5},
                                    {"same_id_history": -1}, {"same_id_history": True}])
def test_invalid_graph_parameters(kwargs):
    with pytest.raises(ValueError):
        graph_features(*frames([1]), **kwargs)


@pytest.mark.parametrize("ids,payload,keep", [
    (np.ones((2, 1), int), np.zeros((2, 8), int), None),
    (np.ones(16, int), np.zeros((16, 8), int), None),
    (np.array([-1]), np.zeros((1, 8), int), None),
    (np.array([1.5]), np.zeros((1, 8), int), None),
    (np.array([1]), np.zeros((1, 7), int), None),
    (np.array([1]), np.full((1, 8), 256), None),
    (np.array([1]), np.full((1, 8), np.nan), None),
    (np.array([1]), np.zeros((1, 8), int), np.array([1])),
    (np.array([1]), np.zeros((1, 8), int), np.array([True, False])),
])
def test_invalid_frame_inputs(ids, payload, keep):
    with pytest.raises(ValueError):
        graph_features(ids, payload, keep)
