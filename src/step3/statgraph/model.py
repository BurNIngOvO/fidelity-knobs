"""Independently implemented StatGraph-inspired small-window GCN.

This adaptation uses raw CAN IDs/bytes and three graph statistics, with fixed
scales (ID/4095, bytes/255, transition counts/(W-1), distinct IDs/W). It does
not use timestamps or fit a scaler. Edges are undirected and binary before
adding self-loops and row normalizing. Padding is outside the graph.
"""
from collections import Counter, defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def graph_features(ids, payload, keep=None, *, window_size=15, same_id_history=5):
    """Return ``(x[W,12], adj[W,W], valid[W])`` for at most W input frames.

    A boolean ``keep`` selects surviving frames before all features and edges
    are computed. Survivors retain their order and occupy the first N rows.
    The last three features repeat window-level directed-transition diversity,
    largest transition multiplicity, and ID diversity at every valid node.
    The scale 4095 is a fixed adaptation choice, not an extended-CAN ID bound.
    Empty windows are valid and return three entirely zero arrays.
    """
    for name, value, minimum in (("window_size", window_size, 1),
                                 ("same_id_history", same_id_history, 0)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    ids, payload = np.asarray(ids), np.asarray(payload)
    if ids.ndim != 1 or len(ids) > window_size:
        raise ValueError("ids must be one-dimensional with at most window_size frames")
    if ids.dtype.kind not in "iu" or np.any(ids < 0):
        raise ValueError("ids must contain nonnegative integers")
    if payload.shape != (len(ids), 8):
        raise ValueError("payload must have shape (number of frames, 8)")
    if payload.dtype.kind not in "iu" or np.any(payload < 0) or np.any(payload > 255):
        raise ValueError("payload must contain integer bytes in [0, 255]")
    if keep is not None:
        keep = np.asarray(keep)
        if keep.dtype != np.bool_ or keep.shape != ids.shape:
            raise ValueError("keep must be a boolean vector aligned with ids")
        ids, payload = ids[keep], payload[keep]

    count = len(ids)
    x = np.zeros((window_size, 12), dtype=np.float32)
    adj = np.zeros((window_size, window_size), dtype=np.float32)
    valid = np.arange(window_size) < count
    if not count:
        return x, adj, valid

    integer_ids = [int(cid) for cid in ids]
    transitions = Counter(zip(integer_ids[:-1], integer_ids[1:]))
    transition_scale = max(window_size - 1, 1)
    x[:count, 0] = ids.astype(np.float32) / 4095.0
    x[:count, 1:9] = payload.astype(np.float32) / 255.0
    x[:count, 9:] = (len(transitions) / transition_scale,
                     max(transitions.values(), default=0) / transition_scale,
                     len(set(integer_ids)) / window_size)

    history = defaultdict(list)
    for current, cid in enumerate(integer_ids):
        adj[current, current] = 1.0
        if current:
            adj[current, current - 1] = adj[current - 1, current] = 1.0
        if same_id_history:
            for previous in history[cid][-same_id_history:]:
                adj[current, previous] = adj[previous, current] = 1.0
        history[cid].append(current)
    adj[:count] /= adj[:count].sum(axis=1, keepdims=True)
    return x, adj, valid


class StatGraphGCN(nn.Module):
    """Two row-normalized GCN layers and a per-frame classification head.

    ``forward`` accepts floating tensors ``[B,W,12]`` and ``[B,W,W]`` and
    returns ``[B,W,num_classes]`` logits. Padded logits are zero, but callers
    must still use the returned graph mask to exclude padding from the loss.
    """

    def __init__(self, hidden_dim=32, dropout=0.5, num_classes=6):
        super().__init__()
        if hidden_dim < 1 or num_classes < 1 or not 0 <= dropout <= 1:
            raise ValueError("positive dimensions and dropout in [0, 1] are required")
        self.conv1 = nn.Linear(12, hidden_dim)
        self.conv2 = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = float(dropout)

    def forward(self, x, adj):
        if x.ndim != 3 or x.shape[-1] != 12:
            raise ValueError("x must have shape [batch, window_size, 12]")
        if adj.shape != (x.shape[0], x.shape[1], x.shape[1]):
            raise ValueError("adj must have shape [batch, window_size, window_size]")
        if not x.is_floating_point() or adj.dtype != x.dtype or adj.device != x.device:
            raise ValueError("x and adj must have matching floating dtypes and devices")
        valid = adj.sum(dim=-1, keepdim=True) > 0
        hidden = F.relu(self.conv1(torch.bmm(adj, x)))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        hidden = F.relu(self.conv2(torch.bmm(adj, hidden)))
        return self.classifier(hidden).masked_fill(~valid, 0.0)
