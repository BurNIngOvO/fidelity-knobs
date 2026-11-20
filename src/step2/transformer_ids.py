"""
Transformer Autoencoder IDS — Supplementary Deep-Learning Probe
===============================================================

Added for the TVT revision (reviewer R1-5: "evaluate newer architectures such
as Transformer / GNN"). Deliberately a like-for-like sibling of the LSTM probe
in ``lstm_ids.py``: identical 11-dimensional per-frame features, identical
window size, stride, training budget, optimiser and scoring/normalisation
rule, so that any difference in knob sensitivity is attributable to the
sequence model and not to the feature pipeline.

Architecture (bottlenecked sequence autoencoder, cf. CAN-AE-Transformer style
models)
    in_proj  : Linear(11 -> d_model) + learned positional embedding
    encoder  : n_layers x pre-norm TransformerEncoderLayer(d_model, n_heads)
    latent   : mean-pool over the window -> Linear(d_model -> d_model)  [bottleneck]
    decoder  : learned positional queries + latent, n_layers x TransformerEncoderLayer
    out_proj : Linear(d_model -> 11)
    loss     : MSE reconstruction; anomaly score = per-frame MSE averaged over
               overlapping windows, normalised by training-error statistics.

The bottleneck (one d_model vector per window) prevents the trivial identity
mapping a non-bottlenecked encoder–decoder would learn.

NOT integrated into the main 10-probe DR framework (same status as the LSTM).
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from step2.lstm_ids import LSTMIDS


class _TransformerAutoencoder(nn.Module):
    def __init__(self, input_size=11, d_model=64, n_heads=4, n_layers=2,
                 dim_ff=128, dropout=0.1, window_size=32):
        super().__init__()
        self.in_proj = nn.Linear(input_size, d_model)
        self.pos_enc = nn.Parameter(torch.zeros(1, window_size, d_model))
        self.dec_queries = nn.Parameter(torch.zeros(1, window_size, d_model))
        nn.init.normal_(self.pos_enc, std=0.02)
        nn.init.normal_(self.dec_queries, std=0.02)

        def _layer():
            return nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff,
                dropout=dropout, batch_first=True, norm_first=True)

        self.encoder = nn.TransformerEncoder(_layer(), num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.to_latent = nn.Linear(d_model, d_model)
        self.decoder = nn.TransformerEncoder(_layer(), num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, input_size)

    def forward(self, x):
        # x: (batch, window, input_size)
        h = self.in_proj(x) + self.pos_enc
        h = self.encoder(h)
        z = self.to_latent(h.mean(dim=1))                 # (batch, d_model)
        d = self.dec_queries + z.unsqueeze(1)             # broadcast latent
        d = self.decoder(d)
        return self.out_proj(self.out_norm(d))


class _TransformerPredictor(nn.Module):
    """Causal Transformer that predicts frame t from frames < t (next-frame model).

    ``forward`` returns a tensor aligned with the input: pred[:, t] is the
    prediction of x[:, t] from x[:, :t] for t >= 1, and pred[:, 0] = x[:, 0]
    (no context, zero error), so the inherited per-frame MSE scoring applies
    unchanged.
    """

    def __init__(self, input_size=11, d_model=64, n_heads=4, n_layers=2,
                 dim_ff=128, dropout=0.1, window_size=32):
        super().__init__()
        self.in_proj = nn.Linear(input_size, d_model)
        self.pos_enc = nn.Parameter(torch.zeros(1, window_size, d_model))
        nn.init.normal_(self.pos_enc, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, input_size)
        mask = torch.triu(torch.full((window_size, window_size), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, x):
        _, W, _ = x.shape
        h = self.in_proj(x) + self.pos_enc[:, :W]
        h = self.encoder(h, mask=self.causal_mask[:W, :W])   # h[:, t] sees x[:, :t+1]
        nxt = self.out_proj(self.out_norm(h))                 # nxt[:, t] predicts x[:, t+1]
        return torch.cat([x[:, :1], nxt[:, :-1]], dim=1)


class TransformerIDS(LSTMIDS):
    """Transformer autoencoder probe with the LSTMIDS fit/score interface.

    Feature extraction, windowing, subsampling, error normalisation and the
    ``score`` method are inherited unchanged from ``LSTMIDS``; only the model
    and the training loop differ.
    """

    def __init__(self, window_size=32, d_model=64, n_heads=4, n_layers=2,
                 dim_ff=128, dropout=0.1, n_epochs=30, lr=1e-3, batch_size=256,
                 max_train_frames=200_000, seed=42, sampling="windows",
                 max_train_windows=12_500):
        super().__init__(window_size=window_size, hidden_dim=d_model,
                         n_epochs=n_epochs, lr=lr, batch_size=batch_size,
                         max_train_frames=max_train_frames, seed=seed,
                         sampling=sampling, max_train_windows=max_train_windows)
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dim_ff = dim_ff
        self.dropout = dropout

    def _build_model(self):
        return _TransformerAutoencoder(
            input_size=11, d_model=self.d_model, n_heads=self.n_heads,
            n_layers=self.n_layers, dim_ff=self.dim_ff, dropout=self.dropout,
            window_size=self.window_size)

    def n_parameters(self):
        if self.model is None:
            self.model = self._build_model()
        return int(sum(p.numel() for p in self.model.parameters()))

    def fit(self, timestamps, can_ids, payloads):
        """Train on benign data. Mirrors LSTMIDS.fit step for step."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        windows = self._prepare_training_windows(timestamps, can_ids, payloads)
        if len(windows) == 0:
            print("  [Transformer] Warning: no windows created, skipping training")
            return

        self.model = self._build_model().to(self.device)

        tensor_x = torch.from_numpy(windows)
        dataset = TensorDataset(tensor_x, tensor_x)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                            drop_last=False)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.n_epochs):
            total_loss, n_batches = 0.0, 0
            for x_batch, _ in loader:
                x_batch = x_batch.to(self.device)
                recon = self.model(x_batch)
                loss = criterion(recon, x_batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    [Transformer] Epoch {epoch+1}/{self.n_epochs}  "
                      f"loss={total_loss / max(n_batches, 1):.6f}")

        self.model.eval()
        train_errors = []
        with torch.no_grad():
            for x_batch, _ in loader:
                x_batch = x_batch.to(self.device)
                recon = self.model(x_batch)
                mse = ((recon - x_batch) ** 2).mean(dim=2)
                train_errors.append(mse.cpu().numpy())
        all_errors = np.concatenate(train_errors, axis=0).flatten()
        self.train_err_mean = float(np.mean(all_errors))
        self.train_err_std = float(np.std(all_errors))
        print(f"    [Transformer] Training error stats: mean={self.train_err_mean:.6f}, "
              f"std={self.train_err_std:.6f}  (params={self.n_parameters():,})")


class TransformerPredictorIDS(TransformerIDS):
    """Next-frame-prediction Transformer probe (causal), same interface.

    Rationale: the LSTM probe's decoder is teacher-forced on the reversed input,
    so its reconstruction is a context-conditioned identity mapping; the
    bottlenecked Transformer autoencoder above is a much harder objective and
    sits at floor on all three datasets. Predicting each frame from its
    predecessors is the standard Transformer IDS formulation (cf. LSTM
    next-word prediction of Taylor et al., 2016) and gives an anomaly score for
    frames that break the learned bus dynamics.
    """

    def _build_model(self):
        return _TransformerPredictor(
            input_size=11, d_model=self.d_model, n_heads=self.n_heads,
            n_layers=self.n_layers, dim_ff=self.dim_ff, dropout=self.dropout,
            window_size=self.window_size)
