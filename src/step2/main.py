"""
Step 2: Small-Scale IDS Baselines (Dataset-Agnostic)
====================================================
Implements 4 lightweight IDS baselines differentially sensitive to
different fidelity dimensions, for use with any DatasetConfig.

Baselines:
  1. Timing-based:   Per-ID IAT Gaussian z-score (sensitive to per-ID timing)
  2. Sequence-based:  ID bigram transition probability (sensitive to ID scheduling)
  3. Payload-based:   Per-ID byte range checker (sensitive to protocol compliance)
  4. Hybrid:          Feature vector + Isolation Forest (sensitive to multiple dims)

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/run.py --dataset car_hacking --step 2
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/run.py --dataset mirgu --step 2
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/run.py --dataset road --step 2

Expected runtime: ~5-30 min per dataset depending on size.
Memory: ~500MB-1.5GB peak.

Outputs: run_step2(..., out_dir=None) writes step2_results.json and checksums.json to
out_dir; when out_dir is None a v4 run goes to a new
outputs/runs/step2_result_v4_<timestamp>/<dataset>/ folder (outputs/<ds>/result_v4 is
frozen) and a non-v4 run keeps outputs/<ds>/step2 (audit 2026-09-24, Phase 1.3).

Dependencies: numpy, scikit-learn, scipy
"""

import os
import sys
import json
import math
import time as time_module
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import (
    step2_output_dir, load_file_arrays, load_benign_arrays,
    find_attack_intervals, split_train_test, compute_detection_delay,
    sha256_file, OUTPUTS_ROOT,
)
from core.paths import default_out_dir, guard_write, out_path  # audit 2026-09-24, Phase 1.3

warnings.filterwarnings('ignore', category=FutureWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEEDS = [42, 123, 456]
BUFFER_S = 2.0

# Sliding window size for hybrid baseline (in frames)
WINDOW_SIZE = 50

# n-gram order for sequence baseline (2 = bigram)
NGRAM_ORDER = 2


# ============================================================================
# Baseline 1: Timing-Based IDS (Per-ID IAT Anomaly)
# ============================================================================
class TimingIDS:
    """
    Per-ID inter-arrival time anomaly detector.

    Trains a Gaussian model (mean, std) on per-ID IATs from benign data.
    At test time, scores each frame by how anomalous its IAT is
    (z-score relative to the learned distribution).

    Primarily sensitive to: per-ID timing fidelity.

    Related work: Blevins et al. (2021) compare interval rules and Gaussian
    timing models. This probe uses an absolute per-ID z-score; it is not a
    reproduction of their full detector comparison.
    """

    def __init__(self, gap_clip_factor=10.0):
        self.id_stats = {}   # can_id -> (mean_iat, std_iat)
        self.gap_clip_factor = gap_clip_factor  # for MIRGU-style recording gaps

    def fit(self, timestamps, can_ids):
        """Learn per-ID IAT distributions from benign training data.

        Uses gap-clipped statistics: IATs exceeding gap_clip_factor * median
        are excluded. This handles recording gaps (e.g., MIRGU's 55s gap)
        without manual intervention.
        """
        unique_ids = np.unique(can_ids)
        for cid in unique_ids:
            mask = can_ids == cid
            ts_for_id = timestamps[mask]
            if len(ts_for_id) < 10:
                continue
            iats = np.diff(ts_for_id)
            if len(iats) == 0:
                continue

            # Gap-clipped statistics: remove IATs > 10x median
            median_iat = np.median(iats)
            if median_iat > 0:
                clip_threshold = self.gap_clip_factor * median_iat
                clipped = iats[iats <= clip_threshold]
                if len(clipped) > 5:
                    iats = clipped

            self.id_stats[cid] = (float(np.mean(iats)), max(float(np.std(iats)), 1e-9))

    def score(self, timestamps, can_ids):
        """Score each frame. Higher = more anomalous.

        Design note: Frames with unseen CAN IDs (not in training data) score 0.0
        by design. TimingIDS isolates per-ID *timing fidelity* — it cannot
        meaningfully score IDs that have no learned IAT distribution.  Attacks
        that inject novel IDs (e.g., DoS, Fuzzy in Car-Hacking) are outside
        TimingIDS's detection scope; those are caught by SequenceIDS and
        PayloadIDS instead.  Use the supplementary 'known_id_roc_auc' metric
        to evaluate TimingIDS's timing detection on in-scope frames only.
        """
        n = len(timestamps)
        scores = np.zeros(n)

        # Vectorized per-ID scoring: loop over unique IDs (~30-100),
        # not over all frames (millions)
        for cid, (mean, std) in self.id_stats.items():
            mask = can_ids == cid
            indices = np.where(mask)[0]
            if len(indices) < 2:
                continue
            ts_for_id = timestamps[indices]
            iats = np.diff(ts_for_id)
            z_scores = np.abs(iats - mean) / std
            scores[indices[1:]] = z_scores

        return scores


# ============================================================================
# Baseline 1b: Timing KS-Statistic IDS (Window-Level Distribution Comparison)
# ============================================================================
class TimingKSIDS:
    """
    Per-ID IAT distribution anomaly detector using the two-sample KS D statistic.

    Compares a centred local IAT window with the training IAT sample for the
    same CAN ID. Window scores are linearly interpolated to frame positions.
    No p-value or significance threshold is computed.

    The centred windows include future IATs, so this implementation scores
    recorded streams offline. The statistic compares empirical distributions
    without fitting a Gaussian model. Hodges (1958) is a statistical reference
    for the two-sample Smirnov test, rather than a CAN detector implementation.
    """

    def __init__(self, window_size=100, stride=50, gap_clip_factor=10.0,
                 min_frames=20, max_train_sample=500):
        self.window_size = window_size
        self.stride = stride  # compute KS D every N IATs, interpolate between
        self.gap_clip_factor = gap_clip_factor
        self.min_frames = min_frames
        self.max_train_sample = max_train_sample
        self.id_train_iats = {}   # can_id -> np.ndarray of training IATs (sorted)

    def fit(self, timestamps, can_ids):
        """Store per-ID sorted IAT distributions from benign training data."""
        unique_ids = np.unique(can_ids)
        rng = np.random.RandomState(42)
        for cid in unique_ids:
            mask = can_ids == cid
            ts_for_id = timestamps[mask]
            if len(ts_for_id) < self.min_frames:
                continue
            iats = np.diff(ts_for_id)
            if len(iats) == 0:
                continue

            # Gap-clipped: remove recording-gap IATs
            median_iat = np.median(iats)
            if median_iat > 0:
                clip_threshold = self.gap_clip_factor * median_iat
                clipped = iats[iats <= clip_threshold]
                if len(clipped) > 10:
                    iats = clipped

            # Bound the reference-sample size for KS-statistic computation
            if len(iats) > self.max_train_sample:
                idx = rng.choice(len(iats), self.max_train_sample, replace=False)
                iats = iats[idx]

            # Pre-sort for fast KS stat computation
            self.id_train_iats[cid] = np.sort(iats)

    @staticmethod
    def _ks_stat_fast(sorted_train, window_iats):
        """Compute KS statistic using pre-sorted training data.

        Much faster than scipy.stats.ks_2samp because:
        - Training data pre-sorted in fit()
        - No p-value computation (we use the statistic directly)
        - Vectorized with numpy searchsorted
        """
        sorted_test = np.sort(window_iats)
        n1 = len(sorted_train)
        n2 = len(sorted_test)

        # Merge and compute CDFs at all data points
        all_vals = np.concatenate([sorted_train, sorted_test])
        all_vals.sort()
        cdf1 = np.searchsorted(sorted_train, all_vals, side='right') / n1
        cdf2 = np.searchsorted(sorted_test, all_vals, side='right') / n2
        return np.max(np.abs(cdf1 - cdf2))

    def score(self, timestamps, can_ids):
        """Score recorded frames using centred-window KS D against training IATs.

        Uses stride-based computation with fast manual KS statistic:
        - KS D evaluated every `stride` IATs, linearly interpolated between
        - Training data pre-sorted and subsampled for speed
        - KS statistic (not p-value) used as anomaly score

        Frames with unseen CAN IDs score 0.0 (same design as TimingIDS).
        """
        n = len(timestamps)
        scores = np.zeros(n)
        half_w = self.window_size // 2

        for cid, sorted_train in self.id_train_iats.items():
            mask = can_ids == cid
            indices = np.where(mask)[0]
            if len(indices) < 3:
                continue
            ts_for_id = timestamps[indices]
            test_iats = np.diff(ts_for_id)
            n_iats = len(test_iats)
            if n_iats == 0:
                continue

            # Compute KS-stat at strided positions
            stride = max(1, min(self.stride, n_iats))
            anchor_positions = list(range(0, n_iats, stride))
            if anchor_positions[-1] != n_iats - 1:
                anchor_positions.append(n_iats - 1)

            anchor_scores = np.zeros(len(anchor_positions))
            for ai, pos in enumerate(anchor_positions):
                win_start = max(0, pos - half_w)
                win_end = min(n_iats, pos + half_w)
                window_iats = test_iats[win_start:win_end]

                if len(window_iats) < 5:
                    continue

                anchor_scores[ai] = self._ks_stat_fast(sorted_train, window_iats)

            # Interpolate to all positions
            iat_scores = np.interp(
                np.arange(n_iats),
                anchor_positions,
                anchor_scores,
            )

            # Assign scores to frame indices (offset by 1 as with TimingIDS)
            scores[indices[1:]] = iat_scores

        return scores


# ============================================================================
# Baseline 1c: Timing GMM IDS (Multi-Modal IAT Distribution)
# ============================================================================
class TimingGMMIDS:
    """
    Per-ID IAT anomaly detector using Gaussian mixture models fitted offline.

    Fits a mixture density to adjacent same-ID IATs in the supplied benign
    training stream and uses negative log-density as the anomaly score. The
    default fit uses three components; a failed fit falls back to an absolute
    z-score. Hamada et al. (2018) provide related work on online Gaussian
    mixture modelling of reception cycles; this is a separate offline probe.
    """

    def __init__(self, n_components=3, gap_clip_factor=10.0, min_frames=30):
        self.n_components = n_components
        self.gap_clip_factor = gap_clip_factor
        self.min_frames = min_frames
        self.id_gmms = {}   # can_id -> fitted GaussianMixture, or (mean, std) fallback
        # Fit diagnostics (audit 2026-09-24, CORE-08): the mean/std fallback changes the
        # scoring family for that ID, so its use is counted and reported instead of silent.
        self.n_fitted_gmm = 0
        self.n_fallback = 0
        self.fallback_ids = []
        self.n_skipped_short = 0

    def fit_diagnostics(self):
        """{'n_fitted_gmm', 'n_fallback', 'fallback_ids', 'n_skipped_short'} of the last fit()."""
        return {"n_fitted_gmm": self.n_fitted_gmm, "n_fallback": self.n_fallback,
                "fallback_ids": [int(c) for c in self.fallback_ids], "n_skipped_short": self.n_skipped_short}

    def fit(self, timestamps, can_ids):
        """Fit per-ID GMM on IAT distributions from benign training data.

        IDs with fewer than ``min_frames`` frames (or IATs) are skipped and score 0.
        If ``GaussianMixture.fit`` raises for an ID, that ID falls back to a (mean, std)
        z-score model; the count is kept in ``fit_diagnostics()`` and a warning is issued
        once per fit when any fallback occurred.
        """
        from sklearn.mixture import GaussianMixture

        self.n_fitted_gmm = 0
        self.n_fallback = 0
        self.fallback_ids = []
        self.n_skipped_short = 0
        unique_ids = np.unique(can_ids)
        for cid in unique_ids:
            mask = can_ids == cid
            ts_for_id = timestamps[mask]
            if len(ts_for_id) < self.min_frames:
                self.n_skipped_short += 1
                continue
            iats = np.diff(ts_for_id)
            if len(iats) < self.min_frames:
                self.n_skipped_short += 1
                continue

            # Gap-clipped statistics
            median_iat = np.median(iats)
            if median_iat > 0:
                clip_threshold = self.gap_clip_factor * median_iat
                clipped = iats[iats <= clip_threshold]
                if len(clipped) >= self.min_frames:
                    iats = clipped

            # Fit GMM (adapt n_components to data size). random_state is a fixed model seed
            # (probe randomness), distinct from the run seed that drives the knob operators.
            n_comp = min(self.n_components, max(1, len(iats) // 10))
            try:
                gmm = GaussianMixture(
                    n_components=n_comp,
                    covariance_type="full",
                    max_iter=100,
                    random_state=42,
                )
                gmm.fit(iats.reshape(-1, 1))
                self.id_gmms[cid] = gmm
                self.n_fitted_gmm += 1
            except Exception:
                # Fallback: store mean/std for z-score if GMM fails (counted, see fit_diagnostics)
                self.id_gmms[cid] = (float(np.mean(iats)), max(float(np.std(iats)), 1e-9))
                self.n_fallback += 1
                self.fallback_ids.append(cid)
        if self.n_fallback:
            warnings.warn(f"TimingGMMIDS: {self.n_fallback}/{self.n_fallback + self.n_fitted_gmm} IDs fell back to "
                          f"mean/std z-scores because GaussianMixture.fit raised (ids: "
                          f"{[int(c) for c in self.fallback_ids[:8]]}{'...' if self.n_fallback > 8 else ''})")

    def score(self, timestamps, can_ids):
        """Score each frame. Higher = more anomalous.

        For GMM-fitted IDs: -log_likelihood (negative log probability).
        For fallback IDs: z-score (same as TimingIDS).
        Unseen IDs: 0.0.
        """
        n = len(timestamps)
        scores = np.zeros(n)

        for cid, model in self.id_gmms.items():
            mask = can_ids == cid
            indices = np.where(mask)[0]
            if len(indices) < 2:
                continue
            ts_for_id = timestamps[indices]
            iats = np.diff(ts_for_id)

            if hasattr(model, 'score_samples'):
                # GMM: -log_likelihood
                log_probs = model.score_samples(iats.reshape(-1, 1))
                scores[indices[1:]] = -log_probs
            else:
                # Fallback: z-score
                mean, std = model
                z = np.abs(iats - mean) / std
                scores[indices[1:]] = z

        return scores


# ============================================================================
# Baseline 2: Sequence-Based IDS (ID N-Gram Transition Probability)
# ============================================================================
class SequenceIDS:
    """
    ID bigram transition probability anomaly detector.

    Learns the empirical transition matrix P(ID_next | ID_prev) from
    benign data. At test time, scores each frame by -log(P) of its
    transition (low probability = high anomaly score).

    Primarily sensitive to: ID scheduling / transition structure fidelity.

    Related work: Kalutarage et al. (2019) use conditional ID-transition
    probabilities for contextual anomaly detection. This probe uses bigrams
    and negative log-transition scores; its order and scoring aggregation
    differ from the published detector.
    """

    def __init__(self, smoothing=1e-6):
        self.transition_probs = {}  # (prev_id,) -> {next_id: prob}
        self.smoothing = smoothing
        self.floor_score = 0.0      # score for totally unknown transitions

    MAX_DISTINCT_IDS = 20000   # compact (n_ids x n_ids) table bound: 20000^2 floats = 3.2 GB

    def fit(self, can_ids):
        """Learn bigram transition probabilities from benign data.

        Audit 2026-09-24 (A-08): pairs are counted on a compact index of the IDs seen in
        training instead of the previous prev*100000+next encoding and (max_id+1)^2 score
        table, so extended (29-bit) identifiers work and memory is bounded by the number of
        distinct IDs. Scores are identical to the previous implementation.
        """
        # Vectorized bigram counting
        prev_ids = can_ids[:-1].astype(np.int64)
        next_ids = can_ids[1:].astype(np.int64)

        transition_counts = {}
        self._ids = np.unique(np.concatenate([prev_ids, next_ids])) if len(can_ids) > 1 else np.array([], dtype=np.int64)
        n_ids = len(self._ids)
        if n_ids > self.MAX_DISTINCT_IDS:
            raise ValueError(f"SequenceIDS: {n_ids} distinct CAN IDs exceed the compact-table bound "
                             f"{self.MAX_DISTINCT_IDS}")
        pi = np.searchsorted(self._ids, prev_ids)
        ni = np.searchsorted(self._ids, next_ids)
        pairs = pi * max(n_ids, 1) + ni
        unique_pairs, counts = np.unique(pairs, return_counts=True)
        for pair_key, count in zip(unique_pairs, counts):
            prev_id = int(self._ids[pair_key // max(n_ids, 1)])
            next_id = int(self._ids[pair_key % max(n_ids, 1)])
            if prev_id not in transition_counts:
                transition_counts[prev_id] = {}
            transition_counts[prev_id][next_id] = int(count)

        # Convert to probabilities
        self.transition_probs = {}
        all_log_scores = []
        for prev_id, counts_dict in transition_counts.items():
            total = sum(counts_dict.values())
            probs = {nid: c / total for nid, c in counts_dict.items()}
            self.transition_probs[prev_id] = probs
            for p in probs.values():
                if p > 0:
                    all_log_scores.append(-math.log(p + self.smoothing))

        # Keep the historical 1.5x rule when the maximum seen score is positive.
        # If every observed transition is deterministic, -log(1 + smoothing) is
        # nonpositive: multiplying it by 1.5 would rank an unseen transition as
        # *less* anomalous than a seen one. Only that degenerate floor changes.
        if all_log_scores:
            max_seen_score = max(all_log_scores)
            self.floor_score = max(max_seen_score * 1.5, 0.0)
            if self.floor_score <= max_seen_score:
                self.floor_score = float(np.nextafter(max_seen_score, np.inf))
        else:
            self.floor_score = 20.0

        # Compact score table over the training IDs (index = position in self._ids)
        self._max_id = int(self._ids.max()) + 1 if n_ids else 1   # kept for compatibility
        self._score_matrix = np.full((max(n_ids, 1), max(n_ids, 1)), self.floor_score, dtype=np.float64)
        for prev_id, probs in self.transition_probs.items():
            pi_ = int(np.searchsorted(self._ids, prev_id))
            for next_id, p in probs.items():
                self._score_matrix[pi_, int(np.searchsorted(self._ids, next_id))] = -math.log(p + self.smoothing)

    def score(self, can_ids):
        """Score each frame by negative log transition probability (vectorized).

        Transitions whose IDs or pair were never seen in training get floor_score (unchanged).
        """
        n = len(can_ids)
        scores = np.zeros(n)
        if n < 2:
            return scores

        prev_ids = can_ids[:-1].astype(np.int64)
        next_ids = can_ids[1:].astype(np.int64)
        n_ids = len(self._ids)
        result = np.full(n - 1, self.floor_score, dtype=np.float64)
        if n_ids:
            pi = np.minimum(np.searchsorted(self._ids, prev_ids), n_ids - 1)
            ni = np.minimum(np.searchsorted(self._ids, next_ids), n_ids - 1)
            known = (self._ids[pi] == prev_ids) & (self._ids[ni] == next_ids)
            result[known] = self._score_matrix[pi[known], ni[known]]
        scores[1:] = result

        return scores


# ============================================================================
# Baseline 3: Payload-Based IDS (Per-ID Byte Range Checker)
# ============================================================================
class PayloadIDS:
    """
    Per-ID byte range anomaly detector.

    Learns the valid range [min, max] for each byte position of each CAN ID
    from benign data. At test time, scores how far outside the range each
    byte is, summed across positions.

    Primarily sensitive to: protocol compliance / payload fidelity.

    This probe checks empirical byte bounds from the training data. It does
    not decode payload signals or implement the identifier-sequence method
    of Marchetti and Stabili (2017).
    """

    def __init__(self):
        self.id_byte_ranges = {}  # can_id -> (min_arr, max_arr) shape (8,)

    def fit(self, can_ids, payloads):
        """Learn per-ID byte ranges from benign data (vectorized)."""
        unique_ids = np.unique(can_ids)
        for cid in unique_ids:
            mask = can_ids == cid
            pay_for_id = payloads[mask]  # (N_cid, 8) uint8
            self.id_byte_ranges[cid] = (
                pay_for_id.min(axis=0).astype(np.float64),
                pay_for_id.max(axis=0).astype(np.float64),
            )

    def score(self, can_ids, payloads):
        """Score each frame by total byte range violation (vectorized)."""
        n = len(can_ids)
        scores = np.full(n, 255.0 * 8)  # default: unknown ID score
        pay_f64 = payloads.astype(np.float64)

        for cid, (min_vals, max_vals) in self.id_byte_ranges.items():
            mask = can_ids == cid
            if not np.any(mask):
                continue
            pay_cid = pay_f64[mask]  # (N_cid, 8)
            below = np.maximum(min_vals - pay_cid, 0)  # broadcasting
            above = np.maximum(pay_cid - max_vals, 0)
            scores[mask] = np.sum(below + above, axis=1)

        return scores


class PayloadPercentileIDS:
    """
    Payload range checker using percentile bounds [p2, p98] instead of [min, max].

    More robust than PayloadIDS: tolerates outlier frames in training data
    without collapsing byte ranges to [0, 255]. Produces more gradual
    dose-response under K4 payload degradation.
    """

    def __init__(self, low_pct=2, high_pct=98, min_frames=50):
        self.low_pct = low_pct
        self.high_pct = high_pct
        self.min_frames = min_frames
        self.id_byte_ranges = {}  # can_id -> (low_arr, high_arr) shape (8,)

    def fit(self, can_ids, payloads):
        """Learn per-ID byte percentile ranges from benign data."""
        unique_ids = np.unique(can_ids)
        for cid in unique_ids:
            mask = can_ids == cid
            pay_for_id = payloads[mask]  # (N_cid, 8) uint8
            if len(pay_for_id) >= self.min_frames:
                low = np.percentile(pay_for_id, self.low_pct, axis=0)
                high = np.percentile(pay_for_id, self.high_pct, axis=0)
            else:
                # Too few frames for stable percentiles — fall back to min/max
                low = pay_for_id.min(axis=0)
                high = pay_for_id.max(axis=0)
            self.id_byte_ranges[cid] = (
                low.astype(np.float64),
                high.astype(np.float64),
            )

    def score(self, can_ids, payloads):
        """Score each frame by total byte range violation (vectorized)."""
        n = len(can_ids)
        scores = np.full(n, 255.0 * 8)  # default: unknown ID score
        pay_f64 = payloads.astype(np.float64)

        for cid, (min_vals, max_vals) in self.id_byte_ranges.items():
            mask = can_ids == cid
            if not np.any(mask):
                continue
            pay_cid = pay_f64[mask]  # (N_cid, 8)
            below = np.maximum(min_vals - pay_cid, 0)  # broadcasting
            above = np.maximum(pay_cid - max_vals, 0)
            scores[mask] = np.sum(below + above, axis=1)

        return scores


# ============================================================================
# Baseline 4: Hybrid IDS (Isolation Forest on Multi-Feature Vector)
# ============================================================================
class HybridIDS:
    """
    Feature vector with Isolation Forest anomaly detector.

    Extracts per-window features combining bus-level timing, ID counts and
    pooled payload-byte statistics, then fits an Isolation Forest.

    Related work: Liu et al. (2008) introduce Isolation Forest; CAN feature
    families are discussed by Blevins et al. (2021), Cai et al. (2025) and
    Araujo-Filho et al. (2021). These references supply algorithm and feature
    context; this probe is not a reproduction of their detector pipelines.
    """

    def __init__(self, window_size=WINDOW_SIZE, random_state=42):
        self.window_size = window_size
        self.random_state = random_state
        self.model = None

    def _extract_features_batch(self, timestamps, can_ids, payloads, starts):
        """Extract feature vectors for multiple windows at once (vectorized)."""
        ws = self.window_size
        n_windows = len(starts)
        features = np.zeros((n_windows, 22), dtype=np.float64)  # 4+2+16=22

        pay_f64 = payloads.astype(np.float64)

        for idx, s in enumerate(starts):
            e = s + ws
            window_ts = timestamps[s:e]
            window_ids = can_ids[s:e]
            window_pay = pay_f64[s:e]

            # Timing features
            if len(window_ts) > 1:
                iats = np.diff(window_ts)
                features[idx, 0] = np.mean(iats)
                features[idx, 1] = np.std(iats)
                features[idx, 2] = np.min(iats)
                features[idx, 3] = np.max(iats)

            # ID-count features in a fixed-frame window (not rates per unit time)
            id_counts = np.bincount(window_ids, minlength=2048)
            features[idx, 4] = np.sum(id_counts > 0)
            features[idx, 5] = np.max(id_counts) / max(len(window_ids), 1)

            # Payload features
            if len(window_pay) > 0:
                features[idx, 6:14] = np.mean(window_pay, axis=0)
                features[idx, 14:22] = np.std(window_pay, axis=0)

        return features

    def fit(self, timestamps, can_ids, payloads, window_features=None):
        """Fit on the usual features, or an exact precomputed 22-column matrix."""
        n = len(timestamps)
        step = self.window_size // 2
        starts = list(range(0, n - self.window_size + 1, step))

        if not starts:
            return

        X = (self._extract_features_batch(timestamps, can_ids, payloads, starts)
             if window_features is None else window_features)
        if X.shape != (len(starts), 22):
            raise ValueError("Precomputed hybrid feature shape does not match windows")
        X = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)

        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.01,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model.fit(X)

    def score(self, timestamps, can_ids, payloads, window_features=None):
        """Score frames, optionally reusing features of the unchanged test stream."""
        n = len(timestamps)
        scores = np.zeros(n)

        if self.model is None:
            return scores

        step = self.window_size // 2
        starts = list(range(0, n - self.window_size + 1, step))

        if not starts:
            return scores

        # Batch feature extraction
        X = (self._extract_features_batch(timestamps, can_ids, payloads, starts)
             if window_features is None else window_features)
        if X.shape != (len(starts), 22):
            raise ValueError("Precomputed hybrid feature shape does not match windows")
        X = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)

        # Batch scoring (one call instead of N calls)
        raw_scores = -self.model.score_samples(X)

        # Map window scores back to frames
        for idx, s in enumerate(starts):
            e = min(s + self.window_size, n)
            scores[s:e] = np.maximum(scores[s:e], raw_scores[idx])

        return scores


# ============================================================================
# Hybrid Feature-Group Ablation Variants (v4)
# ============================================================================
class _HybridFeatureGroupIDS(HybridIDS):
    """Base for feature-group-restricted HybridIDS variants.

    Inherits windowing and feature extraction from HybridIDS, then slices
    the 22-dim feature matrix to a subset before fitting IsolationForest.
    Subclasses set FEATURE_SLICE to select the desired columns.
    """
    FEATURE_SLICE = slice(0, 22)  # overridden by subclasses

    def _compute_window_starts(self, n):
        """Compute overlapping window start indices (50% overlap)."""
        step = self.window_size // 2
        return list(range(0, n - self.window_size + 1, step))

    def fit(self, timestamps, can_ids, payloads, window_features=None):
        n = len(timestamps)
        starts = self._compute_window_starts(n)
        if not starts:
            return
        X = (self._extract_features_batch(timestamps, can_ids, payloads, starts)
             if window_features is None else window_features)
        if X.shape != (len(starts), 22):
            raise ValueError("Precomputed hybrid feature shape does not match windows")
        X = X[:, self.FEATURE_SLICE]
        X = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)
        self.model = IsolationForest(
            n_estimators=100, contamination=0.01,
            random_state=self.random_state, n_jobs=-1,
        )
        self.model.fit(X)

    def score(self, timestamps, can_ids, payloads, window_features=None):
        n = len(timestamps)
        scores = np.zeros(n)
        if self.model is None:
            return scores
        starts = self._compute_window_starts(n)
        if not starts:
            return scores
        X = (self._extract_features_batch(timestamps, can_ids, payloads, starts)
             if window_features is None else window_features)
        if X.shape != (len(starts), 22):
            raise ValueError("Precomputed hybrid feature shape does not match windows")
        X = X[:, self.FEATURE_SLICE]
        X = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)
        raw_scores = -self.model.score_samples(X)
        for idx, s in enumerate(starts):
            e = min(s + self.window_size, n)
            scores[s:e] = np.maximum(scores[s:e], raw_scores[idx])
        return scores


class HybridTimingIDS(_HybridFeatureGroupIDS):
    """HybridIDS restricted to timing features [0:4]."""
    FEATURE_SLICE = slice(0, 4)


class HybridFrequencyIDS(_HybridFeatureGroupIDS):
    """Separately fitted HybridIDS variant using ID-count features [4:6]."""
    FEATURE_SLICE = slice(4, 6)


class HybridPayloadIDS(_HybridFeatureGroupIDS):
    """HybridIDS restricted to payload features [6:22]."""
    FEATURE_SLICE = slice(6, 22)


# ============================================================================
# Evaluation Metrics
# ============================================================================
def evaluate_scores(labels, scores, timestamps=None, attack_name="", auc_only=False,
                    *, nonfinite_policy="raise"):
    """
    Compute all required evaluation metrics.
    Returns a dict of metrics. Scientific evaluation rejects non-finite scores
    by default. ``nonfinite_policy="legacy"`` explicitly reproduces the archived
    mapping (NaN/-inf -> 0, +inf -> twice the largest finite score); that mapping
    is retained for protocol replay and is not guaranteed to preserve rankings.
    """
    results = {}

    if nonfinite_policy not in ("raise", "legacy"):
        raise ValueError("nonfinite_policy must be 'raise' or 'legacy'")
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be aligned one-dimensional arrays")
    if not np.all(np.isin(labels, (0, 1))):
        raise ValueError("evaluation labels must contain only 0 (benign) and 1 (attack)")
    if timestamps is not None:
        timestamps = np.asarray(timestamps)
        if timestamps.ndim != 1 or timestamps.shape != labels.shape:
            raise ValueError("timestamps must be one-dimensional and aligned with labels")

    finite_mask = np.isfinite(scores)
    n_nonfinite = int(np.count_nonzero(~finite_mask))
    if n_nonfinite and nonfinite_policy == "raise":
        raise ValueError(f"evaluate_scores: {n_nonfinite} non-finite score(s) for "
                         f"{attack_name!r}; fix the score producer or explicitly request "
                         "nonfinite_policy='legacy' for an archived protocol replay")

    # Handle edge cases
    if len(np.unique(labels)) < 2:
        return {"error": "Only one class present in labels", "attack": attack_name}

    # Replace inf/nan in scores
    if np.any(finite_mask):
        max_finite = np.max(scores[finite_mask])
    else:
        max_finite = 1.0
    if n_nonfinite:
        warnings.warn(f"evaluate_scores: {n_nonfinite} non-finite score(s) for {attack_name!r} mapped "
                      "under explicit legacy policy (nan/-inf -> 0.0, +inf -> 2*max); "
                      "recorded as n_nonfinite_scores")
        scores = np.nan_to_num(scores, nan=0.0, posinf=max_finite * 2, neginf=0.0)
    results["n_nonfinite_scores"] = n_nonfinite

    # ROC-AUC
    try:
        roc_auc = roc_auc_score(labels, scores)
    except ValueError:
        roc_auc = float('nan')
    results["roc_auc"] = round(float(roc_auc), 4)
    results["roc_auc_unrounded"] = float(roc_auc)   # always available (audit A-11)
    if auc_only:
        # Reuse identical score cleaning and AUC semantics in focused ablations,
        # while avoiding unrelated PR/threshold/latency calculations.
        return results

    # PR-AUC
    try:
        precision, recall, pr_thresholds = precision_recall_curve(labels, scores)
        pr_auc = auc(recall, precision)
    except ValueError:
        pr_auc = float('nan')
    results["pr_auc"] = round(float(pr_auc), 4)

    # F1 at best threshold
    if not np.isnan(pr_auc):
        f1_scores = 2 * precision * recall / np.maximum(precision + recall, 1e-10)
        best_f1_idx = np.argmax(f1_scores)
        results["best_f1"] = round(float(f1_scores[best_f1_idx]), 4)
        results["best_f1_threshold"] = round(float(pr_thresholds[min(best_f1_idx, len(pr_thresholds)-1)]), 6)
    else:
        results["best_f1"] = float('nan')

    # FAR at TPR=0.95 and TPR=0.99
    attack_scores = scores[labels == 1]
    benign_scores = scores[labels == 0]

    for target_tpr in [0.95, 0.99]:
        if len(attack_scores) > 0:
            threshold = np.percentile(attack_scores, (1 - target_tpr) * 100)
            far = np.mean(benign_scores >= threshold) if len(benign_scores) > 0 else float('nan')
            actual_tpr = np.mean(attack_scores >= threshold)
        else:
            far = float('nan')
            actual_tpr = float('nan')
        results[f"far_at_tpr_{target_tpr}"] = round(float(far), 6)
        results[f"actual_tpr_at_{target_tpr}"] = round(float(actual_tpr), 4)

    # Detection delay
    if timestamps is not None and not np.isnan(roc_auc):
        best_threshold = results.get("best_f1_threshold", np.median(scores))
        delays = compute_detection_delay(timestamps, labels, scores, best_threshold)
        finite_delays = [d for d in delays if d != float('inf')]
        results["detection_delay_mean_s"] = round(float(np.mean(finite_delays)), 4) if finite_delays else float('inf')
        results["detection_delay_median_s"] = round(float(np.median(finite_delays)), 4) if finite_delays else float('inf')
        results["undetected_intervals"] = len(delays) - len(finite_delays)
        results["total_attack_intervals"] = len(delays)

    return results


# ============================================================================
# Baseline Registry
# ============================================================================
BASELINE_DEFS = {
    "timing": {
        "class": TimingIDS,
        "fidelity_dimension": "per-ID timing",
        "description": "Per-ID IAT Gaussian z-score anomaly detector",
        "scope_note": ("TimingIDS evaluates timing fidelity for known CAN IDs only. "
                       "Attacks injecting novel IDs (e.g., DoS/Fuzzy) fall outside its "
                       "scope — low AUC on such attacks is expected, not a model failure. "
                       "See 'known_id_roc_auc' for timing performance on in-scope frames."),
    },
    "sequence": {
        "class": SequenceIDS,
        "fidelity_dimension": "ID scheduling / transition structure",
        "description": "ID bigram transition probability anomaly detector",
    },
    "payload": {
        "class": PayloadIDS,
        "fidelity_dimension": "protocol compliance / payload range",
        "description": "Per-ID byte range checker",
    },
    "hybrid": {
        "class": HybridIDS,
        "fidelity_dimension": "multiple (timing + frequency + payload)",
        "description": "Isolation Forest on multi-feature windows",
    },
}

# v4 additional baselines (hybrid feature-group ablation variants)
V4_BASELINE_DEFS = {
    "hybrid_timing": {
        "class": HybridTimingIDS,
        "fidelity_dimension": "timing (via Isolation Forest)",
        "description": "Isolation Forest on timing features only [0:4]",
    },
    "hybrid_frequency": {
        "class": HybridFrequencyIDS,
        "fidelity_dimension": "frequency (via Isolation Forest)",
        "description": "Isolation Forest on ID-count features only [4:6]",
    },
    "hybrid_payload": {
        "class": HybridPayloadIDS,
        "fidelity_dimension": "payload (via Isolation Forest)",
        "description": "Isolation Forest on payload features only [6:22]",
    },
    "payload_pct": {
        "class": PayloadPercentileIDS,
        "fidelity_dimension": "protocol compliance / payload range (percentile)",
        "description": "Per-ID byte percentile [p2, p98] range checker",
    },
    "timing_ks": {
        "class": TimingKSIDS,
        "fidelity_dimension": "per-ID timing (distribution-free)",
        "description": "Centred-window KS D against training IAT distribution",
        "scope_note": ("Like TimingIDS, only evaluates timing fidelity for known CAN IDs. "
                       "Uses the two-sample KS D statistic without a p-value. "
                       "Centred windows use future IATs for offline scoring."),
    },
    "timing_gmm": {
        "class": TimingGMMIDS,
        "fidelity_dimension": "per-ID timing (multi-modal)",
        "description": "Per-ID GMM on IAT distribution (handles multi-modal timing)",
        "scope_note": ("Like TimingIDS, only evaluates timing fidelity for known CAN IDs. "
                       "Uses GMM instead of single Gaussian to handle bimodal IAT distributions."),
    },
}


# ============================================================================
# Train/Test Split Strategy
# ============================================================================
TRAIN_BENIGN_FRACTION = 0.8  # 80% of benign data for training


def rebase_attack_timestamps(holdout_ts, atk_ts, train_ts):
    """Rebase attack timestamps to follow holdout monotonically.

    Attack data comes from a different recording session than benign data,
    so raw concatenation produces a non-monotonic timeline with an artificial
    IAT discontinuity at the boundary. This rebasing shifts attack timestamps
    so the boundary IAT equals the median benign IAT (z-score ~0).

    Internal IATs within the attack data are preserved (constant offset).
    """
    if len(atk_ts) == 0 or len(holdout_ts) == 0:
        return atk_ts.copy()
    median_iat = float(np.median(np.diff(train_ts)))
    offset = holdout_ts[-1] + median_iat - atk_ts[0]
    return atk_ts + offset


def build_train_test_split(benign_data, attack_ts, attack_ids, attack_pay, attack_labels, seed):
    """
    Build a proper train/test split for IDS evaluation.

    Split strategy (correct for anomaly detection):
      - Training: 80% of benign data (temporal split, preserving sequence order)
      - Testing:  20% held-out benign + ALL attack frames

    This allows clean computation of:
      - TPR: fraction of attack frames correctly detected
      - FAR: fraction of held-out benign frames falsely flagged

    Returns: (train_ts, train_ids, train_pay,
              test_ts, test_ids, test_pay, test_labels,
              split_info_dict)
    """
    b_ts, b_ids, b_dlcs, b_pay, b_labels = benign_data

    n_benign = len(b_ts)
    n_train = int(n_benign * TRAIN_BENIGN_FRACTION)

    # Temporal split: first 80% for training, last 20% for test holdout
    # This preserves temporal structure (no leakage from future benign data)
    train_ts = b_ts[:n_train]
    train_ids = b_ids[:n_train]
    train_pay = b_pay[:n_train]

    holdout_ts = b_ts[n_train:]
    holdout_ids = b_ids[n_train:]
    holdout_pay = b_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)  # all benign = 0

    # Test set: held-out benign + all known-label attack frames
    # Exclude unknown labels (-1) from attack data
    known_mask = attack_labels >= 0
    atk_ts = attack_ts[known_mask]
    atk_ids = attack_ids[known_mask]
    atk_pay = attack_pay[known_mask]
    atk_labs = attack_labels[known_mask]

    # Rebase attack timestamps to follow holdout monotonically.
    # Without rebasing, the concatenated timeline has a non-monotonic jump
    # at the boundary (different recording sessions), producing artificial
    # IAT discontinuities that inflate timing-based anomaly scores.
    atk_ts_rebased = rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)

    test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
    test_ids = np.concatenate([holdout_ids, atk_ids])
    test_pay = np.concatenate([holdout_pay, atk_pay])
    test_labels = np.concatenate([holdout_labels, atk_labs])

    split_info = {
        "n_benign_total": n_benign,
        "n_benign_train": n_train,
        "n_benign_holdout": len(holdout_ts),
        "n_attack_in_test": int(np.sum(atk_labs == 1)),
        "n_benign_in_test": int(np.sum(atk_labs == 0)) + len(holdout_ts),
        "n_test_total": len(test_ts),
        "train_fraction": TRAIN_BENIGN_FRACTION,
    }

    return (train_ts, train_ids, train_pay,
            test_ts, test_ids, test_pay, test_labels,
            split_info)


# ============================================================================
# MIRGU Gap Detection and Clipping
# ============================================================================
def detect_recording_gaps(timestamps, threshold_factor=100.0, min_gap_s=1.0):
    """
    Detect large recording gaps in a timestamp sequence.

    A gap is defined as an IAT exceeding max(threshold_factor * median_iat, min_gap_s).
    Returns list of (gap_start_idx, gap_end_idx, gap_duration_s) tuples,
    where gap_start_idx is the last frame before the gap and gap_end_idx is
    the first frame after the gap.
    """
    if len(timestamps) < 2:
        return []

    iats = np.diff(timestamps)
    median_iat = np.median(iats)
    threshold = max(threshold_factor * median_iat, min_gap_s)

    gap_indices = np.where(iats > threshold)[0]
    gaps = []
    for idx in gap_indices:
        gap_duration = timestamps[idx + 1] - timestamps[idx]
        gaps.append((int(idx), int(idx + 1), float(gap_duration)))

    return gaps


def build_gap_exclusion_mask(n_frames, gaps, margin=500):
    """
    Build a boolean mask that excludes frames around recording gaps.

    For each gap at (start_idx, end_idx), excludes frames in
    [start_idx - margin, end_idx + margin].

    Returns: (mask, exclusion_info_dict)
      - mask: boolean array, True = include, False = exclude
    """
    mask = np.ones(n_frames, dtype=bool)
    exclusion_info = {"gaps": [], "total_excluded": 0}

    for gap_start, gap_end, gap_duration in gaps:
        exc_start = max(0, gap_start - margin)
        exc_end = min(n_frames, gap_end + margin)
        mask[exc_start:exc_end] = False
        n_excluded = int(np.sum(~mask[exc_start:exc_end]))
        exclusion_info["gaps"].append({
            "gap_start_idx": gap_start,
            "gap_end_idx": gap_end,
            "gap_duration_s": round(gap_duration, 4),
            "exclusion_start_idx": exc_start,
            "exclusion_end_idx": exc_end,
            "frames_excluded": exc_end - exc_start,
        })

    exclusion_info["total_excluded"] = int(np.sum(~mask))
    return mask, exclusion_info


def validate_timing_cvs(timestamps, can_ids, mask=None, expected_cv_range=(0.001, 0.07)):
    """
    Validate per-ID IAT coefficients of variation (CV) after gap-clipping.

    Returns: (cv_dict, validation_summary)
    """
    if mask is not None:
        ts = timestamps[mask]
        ids = can_ids[mask]
    else:
        ts = timestamps
        ids = can_ids

    id_timestamps = {}
    for i in range(len(ts)):
        cid = ids[i]
        if cid not in id_timestamps:
            id_timestamps[cid] = []
        id_timestamps[cid].append(ts[i])

    cvs = {}
    for cid, ts_list in id_timestamps.items():
        if len(ts_list) < 10:
            continue
        iats = np.diff(ts_list)
        if len(iats) == 0:
            continue
        mean_iat = np.mean(iats)
        std_iat = np.std(iats)
        if mean_iat > 0:
            cvs[cid] = float(std_iat / mean_iat)

    n_total = len(cvs)
    n_in_range = sum(1 for cv in cvs.values()
                     if expected_cv_range[0] <= cv <= expected_cv_range[1])
    n_high = sum(1 for cv in cvs.values() if cv > 0.1)

    summary = {
        "n_ids": n_total,
        "n_cvs_in_expected_range": n_in_range,
        "n_cvs_above_0.1": n_high,
        "pct_in_range": round(100 * n_in_range / max(n_total, 1), 1),
        "median_cv": round(float(np.median(list(cvs.values()))), 6) if cvs else None,
        "max_cv": round(float(max(cvs.values())), 6) if cvs else None,
    }

    return cvs, summary


# ============================================================================
# Run all baselines on one attack file
# ============================================================================
def run_baselines_on_attack(config, file_entry, benign_data=None,
                            timing_gap_mask=None, gap_info=None,
                            baseline_defs=None):
    """
    Run all 4 baselines on one attack file.

    Split strategy:
      - Training: 80% of benign data (temporal split from separate benign file)
      - Testing:  20% held-out benign + all labeled attack frames

    timing_gap_mask: optional boolean mask for benign TRAINING data, True=include.
        When provided, TimingIDS and HybridIDS train on gap-clipped timing data.
        PayloadIDS and SequenceIDS train on full data (gaps don't affect them).
    gap_info: optional dict with gap-clipping metadata for results.

    Returns results dict.
    """
    attack_type = file_entry.attack_type
    print(f"\n  Loading {attack_type} ({file_entry.path.name})...")
    timestamps, can_ids, dlcs, payloads, labels = load_file_arrays(config, file_entry)

    # Count known labels
    n_attack = int(np.sum(labels == 1))
    n_benign = int(np.sum(labels == 0))
    n_unknown = int(np.sum(labels == -1))
    print(f"    Loaded {len(timestamps):,} frames "
          f"({n_attack:,} attack, {n_benign:,} benign, {n_unknown:,} unknown)")

    # Skip files with no attack labels (all-U files)
    if n_attack == 0:
        print(f"    SKIPPED: No attack labels in {file_entry.path.name}")
        return {
            "attack_type": attack_type,
            "file": file_entry.path.name,
            "total_frames": len(timestamps),
            "n_attack": 0,
            "skipped": True,
            "skip_reason": "No attack labels (all-U or all-benign)",
        }

    if benign_data is None:
        print(f"    ERROR: No benign data provided for training")
        return {
            "attack_type": attack_type,
            "file": file_entry.path.name,
            "total_frames": len(timestamps),
            "n_attack": n_attack,
            "skipped": True,
            "skip_reason": "No benign data for training",
        }

    results = {
        "attack_type": attack_type,
        "file": file_entry.path.name,
        "total_frames": len(timestamps),
        "n_attack": n_attack,
        "n_benign": n_benign,
        "n_unknown": n_unknown,
        "n_attack_intervals": len(find_attack_intervals(labels)),
    }
    if gap_info is not None:
        results["timing_gap_clipping"] = gap_info
    results["baselines"] = {}

    active_defs = baseline_defs if baseline_defs is not None else BASELINE_DEFS
    for baseline_name, bdef in active_defs.items():
        print(f"\n  Running baseline: {baseline_name}")
        seed_results = []

        for seed in RANDOM_SEEDS:
            print(f"    Seed {seed}...")
            np.random.seed(seed)

            # Build proper train/test split
            (train_ts, train_ids, train_pay,
             test_ts, test_ids, test_pay, test_labels,
             split_info) = build_train_test_split(
                benign_data, timestamps, can_ids, payloads, labels, seed
            )

            print(f"    Train: {split_info['n_benign_train']:,} benign | "
                  f"Test: {split_info['n_benign_in_test']:,} benign + "
                  f"{split_info['n_attack_in_test']:,} attack")

            # Ensure test set has both classes
            unique_test_labels = np.unique(test_labels)
            if len(unique_test_labels) < 2:
                print(f"    WARNING: Test set has only one class for {attack_type}/{baseline_name}/seed={seed}")
                continue

            # Apply gap-clipping mask to training data for timing-sensitive baselines
            # The mask was computed on the full benign data; we need to truncate
            # it to the training portion (first TRAIN_BENIGN_FRACTION of benign)
            if timing_gap_mask is not None and (baseline_name in ("timing", "timing_ks", "timing_gmm") or baseline_name.startswith("hybrid")):
                n_train_benign = split_info["n_benign_train"]
                train_gap_mask = timing_gap_mask[:n_train_benign]
                gap_train_ts = train_ts[train_gap_mask]
                gap_train_ids = train_ids[train_gap_mask]
                gap_train_pay = train_pay[train_gap_mask]
                n_excluded = int(np.sum(~train_gap_mask))
                print(f"    Gap-clipping: {n_excluded:,} frames excluded from timing training")
            else:
                gap_train_ts = train_ts
                gap_train_ids = train_ids
                gap_train_pay = train_pay

            # Train and score
            if baseline_name in ("timing", "timing_ks", "timing_gmm"):
                model = bdef["class"]()
                model.fit(gap_train_ts, gap_train_ids)
                scores = model.score(test_ts, test_ids)

            elif baseline_name == "sequence":
                model = bdef["class"]()
                model.fit(train_ids)  # full data — gap doesn't affect ID transitions
                scores = model.score(test_ids)

            elif baseline_name in ("payload", "payload_pct"):
                model = bdef["class"]()
                model.fit(train_ids, train_pay)  # full data — gap doesn't affect payloads
                scores = model.score(test_ids, test_pay)

            elif baseline_name.startswith("hybrid"):
                model = bdef["class"](window_size=WINDOW_SIZE, random_state=seed)
                model.fit(gap_train_ts, gap_train_ids, gap_train_pay)
                scores = model.score(test_ts, test_ids, test_pay)

            else:
                print(f"    WARNING: Unknown baseline '{baseline_name}', skipping.")
                continue

            # Evaluate
            try:
                metrics = evaluate_scores(
                    test_labels, scores,
                    timestamps=test_ts,
                    attack_name=attack_type,
                )
            except ValueError as exc:
                raise RuntimeError(
                    f"Evaluation failed for {attack_type}/{baseline_name}/seed={seed}: {exc}"
                ) from exc

            # Supplementary metric: TimingIDS known-ID-only evaluation
            # Filters to frames whose CAN ID was seen in benign training,
            # showing TimingIDS's true timing detection capability without
            # contamination from novel-ID frames (which score 0.0 by design).
            if baseline_name in ("timing", "timing_ks", "timing_gmm"):
                # Each timing model stores known IDs differently
                if hasattr(model, 'id_stats'):
                    known_ids = set(model.id_stats.keys())
                elif hasattr(model, 'id_train_iats'):
                    known_ids = set(model.id_train_iats.keys())
                elif hasattr(model, 'id_gmms'):
                    known_ids = set(model.id_gmms.keys())
                else:
                    known_ids = set()
                known_mask = np.array([cid in known_ids for cid in test_ids])
                n_known = int(np.sum(known_mask))
                n_unknown = int(np.sum(~known_mask))
                metrics["known_id_frames"] = n_known
                metrics["unknown_id_frames"] = n_unknown

                if n_known > 0 and len(np.unique(test_labels[known_mask])) >= 2:
                    known_scores = scores[known_mask]
                    known_labels = test_labels[known_mask]
                    try:
                        metrics["known_id_roc_auc"] = round(
                            float(roc_auc_score(known_labels, known_scores)), 4
                        )
                    except ValueError:
                        metrics["known_id_roc_auc"] = float('nan')

                    # Also compute known-ID PR-AUC
                    try:
                        prec, rec, _ = precision_recall_curve(known_labels, known_scores)
                        metrics["known_id_pr_auc"] = round(float(auc(rec, prec)), 4)
                    except ValueError:
                        metrics["known_id_pr_auc"] = float('nan')
                else:
                    metrics["known_id_roc_auc"] = float('nan')
                    metrics["known_id_pr_auc"] = float('nan')
                    if n_known == 0:
                        metrics["known_id_note"] = "No known-ID frames in test set"
                    else:
                        metrics["known_id_note"] = "Only one class among known-ID frames"

            metrics["seed"] = seed
            metrics["split_info"] = split_info
            seed_results.append(metrics)

        # Aggregate across seeds
        if seed_results:
            agg = {}
            n_attempted_seeds = len(seed_results)
            metric_keys = [k for k in seed_results[0].keys()
                          if k not in ("seed", "split_info", "error",
                                       "attack", "undetected_intervals", "total_attack_intervals",
                                       "known_id_note")]
            for k in metric_keys:
                vals = []
                for r in seed_results:
                    v = r.get(k)
                    if v is not None and isinstance(v, (int, float)) and not (math.isnan(v) or math.isinf(v)):
                        vals.append(v)
                if vals:
                    agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
                    agg[f"{k}_std"] = round(float(np.std(vals)), 4)
            agg["n_seeds_attempted"] = n_attempted_seeds
            agg["n_seeds_valid"] = len([r for r in seed_results if "error" not in r])

            baseline_result = {
                "fidelity_dimension": bdef["fidelity_dimension"],
                "description": bdef["description"],
                "per_seed": seed_results,
                "aggregated": agg,
            }
            # Include scope note if defined (e.g., TimingIDS known-ID scope)
            if "scope_note" in bdef:
                baseline_result["scope_note"] = bdef["scope_note"]
            results["baselines"][baseline_name] = baseline_result
        else:
            results["baselines"][baseline_name] = {"error": "No valid seed results"}

    return results


# ============================================================================
# Main: Run Step 2 for a given DatasetConfig
# ============================================================================
def run_step2(config, output_subdir="step2", seeds=None, v4=False, out_dir=None):
    """
    Run all Step 2 baselines for a dataset.
    This is the entry point called from run.py.

    output_subdir: subdirectory name under config.output_root (default "step2");
        used only when out_dir is None and v4 is False
    seeds: list of random seeds (default: RANDOM_SEEDS = [42, 123, 456])
    v4: if True, include hybrid feature-group ablation variants (7 baselines)
    out_dir: explicit output folder (validated against the frozen archive). None and
        v4 -> new outputs/runs/step2_result_v4_<ts>/<dataset>/ (result_v4 is frozen);
        None and not v4 -> today's outputs/<ds>/<output_subdir> (not frozen)
    """
    global RANDOM_SEEDS
    if seeds is not None:
        RANDOM_SEEDS = seeds
    print("=" * 70)
    print(f"Step 2: IDS Baselines — {config.display_name}")
    print("=" * 70)
    t_start = time_module.time()

    if out_dir is not None or v4:
        out_dir = default_out_dir("step2_result_v4", out_dir, dataset=config.name)
        checksums_path = out_path(out_dir, "checksums.json")
    else:
        out_dir = config.output_root / output_subdir
        os.makedirs(guard_write(out_dir), exist_ok=True)
        checksums_path = guard_write(config.output_root / "checksums.json")

    # Pre-load benign data for training (80% train / 20% held-out test)
    print("\n  Pre-loading benign data...")
    try:
        benign_data = load_benign_arrays(config, max_frames=1_000_000)
        b_ts = benign_data[0]
        print(f"    Loaded {len(b_ts):,} benign frames from {config.get_benign_files()[0].path.name}")
    except Exception as e:
        raise RuntimeError(f"Step 2 cannot load valid benign training data: {e}") from e

    # Gap detection for timing-sensitive baselines (MIRGU, etc.)
    timing_gap_mask = None
    gap_info = None
    if benign_data is not None:
        b_ts, b_ids = benign_data[0], benign_data[1]
        gaps = detect_recording_gaps(b_ts)
        if gaps:
            print(f"\n  Recording gaps detected: {len(gaps)}")
            for g_start, g_end, g_dur in gaps:
                print(f"    Gap at frame {g_start:,}–{g_end:,}: {g_dur:.2f}s")
            timing_gap_mask, gap_info = build_gap_exclusion_mask(len(b_ts), gaps, margin=500)
            n_excluded = gap_info["total_excluded"]
            print(f"    Excluding {n_excluded:,} frames from timing training "
                  f"({100*n_excluded/len(b_ts):.1f}% of benign data)")

            # Validate per-ID IAT CVs post-clipping
            _, cv_summary = validate_timing_cvs(b_ts, b_ids, mask=timing_gap_mask)
            print(f"    Post-clipping CV validation: "
                  f"median={cv_summary['median_cv']}, "
                  f"max={cv_summary['max_cv']}, "
                  f"{cv_summary['pct_in_range']}% in [0.001, 0.07] range, "
                  f"{cv_summary['n_cvs_above_0.1']} IDs with CV > 0.1")
            gap_info["cv_validation"] = cv_summary
            gap_info["note"] = (
                "Gap-clipping applied to TimingIDS and HybridIDS timing training only. "
                "PayloadIDS and SequenceIDS train on full unmodified benign data."
            )
        else:
            print(f"\n  No recording gaps detected in benign data.")

    # Get attack files
    attack_files = config.get_attack_files()
    attack_types = config.get_attack_types()
    print(f"\n  Attack types to evaluate: {attack_types}")
    print(f"  Attack files: {len(attack_files)}")

    # Group files by attack type
    files_by_type = {}
    for fe in attack_files:
        if fe.attack_type not in files_by_type:
            files_by_type[fe.attack_type] = []
        files_by_type[fe.attack_type].append(fe)

    # Build active baseline definitions (v4 adds hybrid feature-group variants)
    if v4:
        active_baseline_defs = {**BASELINE_DEFS, **V4_BASELINE_DEFS}
        print(f"\n  v4 mode: {len(active_baseline_defs)} baselines "
              f"({list(active_baseline_defs.keys())})")
    else:
        active_baseline_defs = BASELINE_DEFS

    all_results = {}

    for attack_type in sorted(files_by_type.keys()):
        file_entries = files_by_type[attack_type]
        print(f"\n{'='*60}")
        print(f"Attack type: {attack_type} ({len(file_entries)} file(s))")
        print(f"{'='*60}")

        type_results = []
        for fe in file_entries:
            result = run_baselines_on_attack(
                config, fe, benign_data=benign_data,
                timing_gap_mask=timing_gap_mask, gap_info=gap_info,
                baseline_defs=active_baseline_defs,
            )
            type_results.append(result)

            # Print summary for this file
            if not result.get("skipped"):
                for bname, bresult in result.get("baselines", {}).items():
                    if "aggregated" in bresult:
                        agg = bresult["aggregated"]
                        roc = agg.get("roc_auc_mean", "N/A")
                        f1 = agg.get("best_f1_mean", "N/A")
                        print(f"    {bname:12s}: ROC-AUC={roc}, F1={f1}")

        # For attack types with multiple files, compute cross-file aggregation
        if len(type_results) > 1:
            all_results[attack_type] = {
                "attack_type": attack_type,
                "n_files": len(type_results),
                "per_file": type_results,
            }
        else:
            all_results[attack_type] = type_results[0]

    # Add metadata
    metadata = {
        "dataset": config.display_name,
        "code_version": "v4 — hybrid feature-group ablation variants" if v4
                        else "v3 — TimingIDS scope documented, known-ID supplementary metric, gap-clipping",
        "baselines": list(active_baseline_defs.keys()),
        "random_seeds": RANDOM_SEEDS,
        "train_benign_fraction": TRAIN_BENIGN_FRACTION,
        "window_size": WINDOW_SIZE,
        "ngram_order": NGRAM_ORDER,
        "output_subdir": output_subdir,
        "elapsed_s": round(time_module.time() - t_start, 1),
    }
    if gap_info is not None:
        metadata["timing_gap_clipping"] = gap_info
    # Named gap policy (audit 2026-09-24, CORE-05): Step 2 masks training frames inside detected
    # recording gaps for the timing-sensitive baselines; Step 3 records gap_policy = "none".
    metadata["gap_policy"] = ("timing_gap_mask: training frames inside detected recording gaps are excluded "
                              "for the timing-sensitive baselines (details in timing_gap_clipping)"
                              if gap_info is not None else "none")

    output_payload = {
        "_metadata": metadata,
        "results": all_results,
    }

    # Save results
    results_path = out_path(out_dir, "step2_results.json")
    with open(results_path, 'w') as f:
        json.dump(clean_json(output_payload), f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    # Update checksums (checksums_path was routed with out_dir above)
    if checksums_path.exists():
        with open(checksums_path, 'r') as f:
            checksums = json.load(f)
    else:
        checksums = {}

    for fpath in out_dir.glob("*"):
        if fpath.is_file():
            try:
                project_root = Path(__file__).resolve().parent.parent.parent
                rel = str(fpath.relative_to(project_root))
            except ValueError:
                rel = str(fpath)
            checksums[rel] = sha256_file(fpath)

    with open(checksums_path, 'w') as f:
        json.dump(checksums, f, indent=2)

    elapsed = time_module.time() - t_start
    print(f"\n{'='*70}")
    print(f"Step 2 complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"SUMMARY: {config.display_name} — Per-Attack Baseline Performance")
    print(f"{'='*70}")
    print(f"\n  {'Attack':<25s} {'Baseline':<12s} {'ROC-AUC':>10s} {'PR-AUC':>10s} {'F1':>10s} {'KnownID-AUC':>12s}")
    print(f"  {'-'*25} {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")

    for attack_type in sorted(all_results.keys()):
        ar = all_results[attack_type]
        # Handle single vs multi-file results
        if "per_file" in ar:
            # Use first file for summary (could aggregate across files)
            results_list = [r for r in ar["per_file"] if not r.get("skipped")]
            if not results_list:
                print(f"  {attack_type:<25s} (all files skipped)")
                continue
            baselines = results_list[0].get("baselines", {})
        else:
            if ar.get("skipped"):
                print(f"  {attack_type:<25s} (skipped: {ar.get('skip_reason', 'unknown')})")
                continue
            baselines = ar.get("baselines", {})

        for bname in active_baseline_defs.keys():
            bresult = baselines.get(bname, {})
            agg = bresult.get("aggregated", {})
            roc = agg.get("roc_auc_mean", "N/A")
            pr = agg.get("pr_auc_mean", "N/A")
            f1 = agg.get("best_f1_mean", "N/A")
            kid_auc = agg.get("known_id_roc_auc_mean", "")
            if isinstance(roc, float):
                roc = f"{roc:.4f}"
            if isinstance(pr, float):
                pr = f"{pr:.4f}"
            if isinstance(f1, float):
                f1 = f"{f1:.4f}"
            if isinstance(kid_auc, float):
                kid_auc = f"{kid_auc:.4f}"
            print(f"  {attack_type:<25s} {bname:<12s} {roc:>10s} {pr:>10s} {f1:>10s} {kid_auc:>12s}")

    return all_results


def clean_json(obj):
    """Recursively convert numpy types and handle nan/inf for JSON serialization."""
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_json(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, Path):
        return str(obj)
    return obj


# ============================================================================
# Standalone entry point (for backward compatibility / direct invocation)
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Step 2: IDS Baselines")
    parser.add_argument("--dataset", "-d", default="car_hacking",
                        choices=["car_hacking", "mirgu", "road"],
                        help="Dataset to evaluate")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from run import get_config

    config = get_config(args.dataset)
    run_step2(config)
