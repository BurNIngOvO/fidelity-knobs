"""
LSTM Autoencoder IDS — Supplementary Deep-Learning Probe
========================================================

Self-contained LSTM autoencoder for CAN bus intrusion detection.
Used as a supplementary sanity check (Appendix B) to verify that
degradation directions observed with classical probes generalise
to a deep-learning architecture.

NOT integrated into the main 10-baseline DR framework.

Architecture:
    Encoder: LSTM(input=11, hidden=64, 1 layer)
    Decoder: LSTM(input=11, hidden=64, 1 layer) + Linear(64, 11)
    Loss:    MSE reconstruction
    Features per frame: log(IAT+eps)(1) + norm_id(1) + payload_bytes/255(8) + dlc/8(1) = 11
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class _LSTMAutoencoder(nn.Module):
    """Encoder-decoder LSTM autoencoder for CAN frame sequences."""

    def __init__(self, input_size=11, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = nn.LSTM(input_size, hidden_dim, num_layers=1,
                               batch_first=True)
        self.decoder = nn.LSTM(input_size, hidden_dim, num_layers=1,
                               batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, input_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        # Encode: take final hidden state
        _, (h_n, c_n) = self.encoder(x)

        # Decode: use reversed input as decoder input, init with encoder state
        x_rev = torch.flip(x, dims=[1])
        dec_out, _ = self.decoder(x_rev, (h_n, c_n))

        # Project to input space
        recon = self.output_layer(dec_out)
        # Reverse back to match original ordering
        recon = torch.flip(recon, dims=[1])
        return recon


class LSTMIDS:
    """
    LSTM Autoencoder IDS with fit/score interface matching existing probes.

    Parameters
    ----------
    window_size : int
        Number of frames per sliding window.
    hidden_dim : int
        LSTM hidden dimension.
    n_epochs : int
        Training epochs.
    lr : float
        Adam learning rate.
    batch_size : int
        Mini-batch size.
    max_train_frames : int
        Subsample training data if larger.
    seed : int
        Random seed for initialisation, shuffling and the training subset draw.
    deterministic : bool
        If True, additionally request deterministic cuDNN kernels and disable the
        cuDNN autotuner (``torch.backends.cudnn.deterministic=True``,
        ``benchmark=False``, ``torch.use_deterministic_algorithms(True, warn_only=True)``).
        The archived deep-probe grids were run with the default ``False``: seeding
        alone does not promise bitwise-identical GPU results across runs (audit
        2026-09-24, CORE-10). CPU runs are deterministic either way.

    Scores (see :meth:`score`): the per-frame reconstruction error is z-normalised by
    the training-error mean and 3 x its std and then clipped to [0, 1]; frames beyond
    that range tie at 1.0, which can change rankings and hence AUC relative to the raw
    error (CORE-09). ``score(..., return_raw=True)`` also returns the unclipped error.
    """

    def __init__(self, window_size=32, hidden_dim=64, n_epochs=30, lr=1e-3,
                 batch_size=256, max_train_frames=200_000, seed=42,
                 sampling="windows", max_train_windows=12_500, deterministic=False):
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.max_train_frames = max_train_frames
        self.seed = seed
        self.deterministic = bool(deterministic)
        # "windows": build windows on the full contiguous stream, then keep a
        #            random subset of max_train_windows windows (default).
        # "frames":  legacy behaviour (results before 2026-09-02): keep a sorted
        #            random subset of max_train_frames frames BEFORE windowing,
        #            which stitches non-adjacent frames into windows and
        #            inflates IATs ~N/max_train_frames-fold. Kept only so the
        #            archived runs stay reproducible; do not use for new results.
        if sampling not in ("windows", "frames"):
            raise ValueError(f"sampling must be 'windows' or 'frames', got {sampling!r}")
        self.sampling = sampling
        self.max_train_windows = max_train_windows

        self.model = None
        self.device = None
        self.iat_mean = 0.0
        self.iat_std = 1.0
        self.max_id = 1
        self.train_err_mean = 0.0
        self.train_err_std = 1.0

    def _extract_features(self, timestamps, can_ids, payloads):
        """Extract 11-dimensional feature vector per frame.

        Features:
            [0]   log(IAT + 1e-6), normalised by training stats
            [1]   CAN ID as integer, normalised to [0,1] by max_id
            [2-9] 8 payload bytes, each / 255.0
            [10]  DLC / 8.0 (constant=1.0 for 8-byte payloads)
        """
        n = len(timestamps)
        features = np.zeros((n, 11), dtype=np.float32)

        # IAT (first frame = 0)
        iats = np.zeros(n, dtype=np.float64)
        iats[1:] = np.diff(timestamps)
        iats = np.clip(iats, 0, None)  # ensure non-negative
        log_iats = np.log(iats + 1e-6).astype(np.float32)
        features[:, 0] = (log_iats - self.iat_mean) / max(self.iat_std, 1e-9)

        # CAN ID normalised
        features[:, 1] = can_ids.astype(np.float32) / max(self.max_id, 1)

        # Payload bytes
        if payloads is not None and len(payloads) == n:
            features[:, 2:10] = payloads[:, :8].astype(np.float32) / 255.0

        # DLC (constant 8 for all datasets we use)
        features[:, 10] = 1.0

        return features

    def _make_windows(self, features, stride):
        """Create sliding windows from feature array.

        Returns: np.ndarray of shape (n_windows, window_size, n_features)
        """
        n = len(features)
        W = self.window_size
        if n < W:
            return np.empty((0, W, features.shape[1]), dtype=np.float32)

        n_windows = (n - W) // stride + 1
        windows = np.zeros((n_windows, W, features.shape[1]), dtype=np.float32)
        for i in range(n_windows):
            start = i * stride
            windows[i] = features[start:start + W]
        return windows

    def _fit_norm_stats(self, timestamps, can_ids):
        """IAT normalisation statistics and ID scale from the given stream."""
        iats = np.zeros(len(timestamps), dtype=np.float64)
        iats[1:] = np.diff(timestamps)
        iats = np.clip(iats, 0, None)
        log_iats = np.log(iats + 1e-6)
        self.iat_mean = float(np.mean(log_iats))
        self.iat_std = float(np.std(log_iats))
        self.max_id = int(np.max(can_ids)) if len(can_ids) > 0 else 1

    def _prepare_training_windows(self, timestamps, can_ids, payloads):
        """Training windows (n_windows, window_size, 11) under ``self.sampling``.

        Must be called after the RNGs are seeded (uses np.random for the
        subset draw so the legacy mode reproduces the archived runs exactly).
        """
        if self.sampling == "frames":                       # legacy, superseded
            n = len(timestamps)
            if n > self.max_train_frames:
                idx = np.sort(np.random.choice(n, self.max_train_frames, replace=False))
                timestamps, can_ids, payloads = timestamps[idx], can_ids[idx], payloads[idx]
            self._fit_norm_stats(timestamps, can_ids)
            features = self._extract_features(timestamps, can_ids, payloads)
            return self._make_windows(features, stride=16)

        # "windows": real contiguous sequences from the full stream
        self._fit_norm_stats(timestamps, can_ids)
        features = np.ascontiguousarray(self._extract_features(timestamps, can_ids, payloads))
        windows = self._make_windows_strided(features, stride=16)
        if len(windows) > self.max_train_windows:
            idx = np.sort(np.random.choice(len(windows), self.max_train_windows, replace=False))
            return np.array(windows[idx], dtype=np.float32)
        return np.array(windows, dtype=np.float32)

    def fit(self, timestamps, can_ids, payloads):
        """Train the LSTM autoencoder on benign data.

        Parameters
        ----------
        timestamps : ndarray, shape (N,)
        can_ids : ndarray, shape (N,)
        payloads : ndarray, shape (N, 8)

        Raises ValueError when no complete training window can be formed.
        An attempted refit invalidates the previous model before preparation.
        """
        self.model = None
        if len(timestamps) < self.window_size:
            raise ValueError("LSTMIDS.fit requires at least one complete training window")
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if self.deterministic:      # opt-in bitwise reproducibility on GPU (CORE-10)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:       # older torch without warn_only
                torch.use_deterministic_algorithms(True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        windows = self._prepare_training_windows(timestamps, can_ids, payloads)

        if len(windows) == 0:
            raise ValueError("LSTMIDS.fit requires at least one complete training window")

        # Build model
        self.model = _LSTMAutoencoder(input_size=11, hidden_dim=self.hidden_dim)
        self.model.to(self.device)

        # DataLoader
        tensor_x = torch.from_numpy(windows)
        dataset = TensorDataset(tensor_x, tensor_x)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                            drop_last=False)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        # Training loop
        self.model.train()
        for epoch in range(self.n_epochs):
            total_loss = 0.0
            n_batches = 0
            for x_batch, _ in loader:
                x_batch = x_batch.to(self.device)
                recon = self.model(x_batch)
                loss = criterion(recon, x_batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    [LSTM] Epoch {epoch+1}/{self.n_epochs}  loss={avg_loss:.6f}")

        # Compute training reconstruction error stats for normalisation
        self.model.eval()
        train_errors = []
        with torch.no_grad():
            for x_batch, _ in loader:
                x_batch = x_batch.to(self.device)
                recon = self.model(x_batch)
                # Per-frame MSE within each window
                mse = ((recon - x_batch) ** 2).mean(dim=2)  # (batch, seq_len)
                train_errors.append(mse.cpu().numpy())

        all_errors = np.concatenate(train_errors, axis=0).flatten()
        self.train_err_mean = float(np.mean(all_errors))
        self.train_err_std = float(np.std(all_errors))
        print(f"    [LSTM] Training error stats: mean={self.train_err_mean:.6f}, "
              f"std={self.train_err_std:.6f}")

    def _make_windows_strided(self, features, stride):
        """Create sliding windows using stride_tricks (zero-copy).

        Returns: np.ndarray of shape (n_windows, window_size, n_features)
        """
        n, n_feat = features.shape
        W = self.window_size
        if n < W:
            return np.empty((0, W, n_feat), dtype=np.float32)

        n_windows = (n - W) // stride + 1
        # Use stride_tricks for zero-copy windowing
        byte_stride = features.strides  # (row_bytes, col_bytes)
        shape = (n_windows, W, n_feat)
        strides = (byte_stride[0] * stride, byte_stride[0], byte_stride[1])
        windows = np.lib.stride_tricks.as_strided(features, shape=shape,
                                                   strides=strides)
        return windows

    def score(self, timestamps, can_ids, payloads, return_raw=False):
        """Score each frame by reconstruction error.

        Parameters
        ----------
        timestamps : ndarray, shape (N,)
        can_ids : ndarray, shape (N,)
        payloads : ndarray, shape (N, 8)
        return_raw : bool
            If True, return (scores, raw_scores) where raw_scores is the
            pre-normalisation per-frame mean reconstruction error.

        Returns
        -------
        scores : ndarray, shape (N,)
            ``clip((raw - train_err_mean) / max(3 * train_err_std, 1e-9), 0, 1)``.
            The clipping ties every frame whose error exceeds mean + 3 SD at 1.0
            (and every frame below the mean at 0.0); AUC computed on this array is
            therefore not the raw-error AUC (audit 2026-09-24, CORE-09). Callers
            that need a rank-preserving score should use ``return_raw=True``.
        raw_scores : ndarray, shape (N,), only if return_raw=True

        Raises
        ------
        RuntimeError
            If the model has not been successfully fitted.
        ValueError
            If the input cannot form a complete scoring window. A failed or
            unsupported score request never masquerades as an all-zero result.
        """
        n = len(timestamps)
        if self.model is None:
            raise RuntimeError("LSTMIDS must be successfully fitted before scoring")
        if n < self.window_size:
            raise ValueError("LSTMIDS.score requires at least one complete scoring window")

        features = self._extract_features(timestamps, can_ids, payloads)
        # Ensure contiguous for stride_tricks
        features = np.ascontiguousarray(features)

        self.model.eval()
        W = self.window_size

        # Use stride=4 for scoring: 8x faster than stride=1, still good coverage
        score_stride = 4
        score_accum = np.zeros(n, dtype=np.float64)
        score_count = np.zeros(n, dtype=np.float64)

        # Build all windows at once (zero-copy view)
        all_windows = self._make_windows_strided(features, stride=score_stride)
        n_windows = len(all_windows)

        if n_windows == 0:
            raise ValueError("LSTMIDS.score requires at least one complete scoring window")

        # Process in batches for GPU memory
        batch_size = 4096
        with torch.no_grad():
            for batch_start in range(0, n_windows, batch_size):
                batch_end = min(batch_start + batch_size, n_windows)
                # Copy the strided view into a contiguous array for torch
                batch = np.array(all_windows[batch_start:batch_end],
                                 dtype=np.float32)
                x = torch.from_numpy(batch).to(self.device)

                recon = self.model(x)
                # Per-frame MSE within each window: (batch, seq_len)
                mse = ((recon - x) ** 2).mean(dim=2).cpu().numpy()

                # Vectorized accumulation using np.add.at
                b_size = batch_end - batch_start
                starts = (np.arange(batch_start, batch_end) * score_stride)
                # Build index array: for each window j, frames [starts[j], starts[j]+W)
                offsets = np.arange(W)[None, :]  # (1, W)
                all_idx = starts[:, None] + offsets   # (b_size, W)
                np.add.at(score_accum, all_idx.ravel(),
                          mse.ravel().astype(np.float64))
                np.add.at(score_count, all_idx.ravel(),
                          np.ones(b_size * W, dtype=np.float64))

        # Average across overlapping windows
        valid = score_count > 0
        raw_scores = np.zeros(n, dtype=np.float64)
        raw_scores[valid] = score_accum[valid] / score_count[valid]

        # Normalise using training error stats
        normalised = (raw_scores - self.train_err_mean) / max(self.train_err_std * 3, 1e-9)
        scores = np.clip(normalised, 0.0, 1.0)

        if return_raw:
            return scores, raw_scores
        return scores
