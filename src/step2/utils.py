"""
Step 2 utilities: Dataset-agnostic IDS baseline helpers.
Data loading, feature extraction, evaluation metrics.

Uses the DatasetConfig ABC and stream_frames from src/core/.
"""

import os
import sys
import math
import collections
import warnings
from pathlib import Path

import numpy as np

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

# Import core modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import core.paths  # noqa: F401  (frozen-archive write guard, audit 2026-09-24)
from core.dataset_config import DatasetConfig, FileEntry
from core.parsers import stream_frames, pad_data_to_8, sha256_file


def step2_output_dir(config):
    """Return the Step 2 output directory for a given dataset config."""
    out = config.output_root / "step2"
    os.makedirs(out, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Dataset-agnostic data loading
# ---------------------------------------------------------------------------
def validate_frame_arrays(arrays, *, require_benign=False, context="CAN input"):
    """Validate aligned frame arrays without sorting, retiming or relabelling.

    Timestamps must already be finite, nondecreasing seconds. Repeated timestamps
    are valid. A primary benign source must carry only label 0; mixed or unknown
    labels must not be converted to benign by a downstream chronological split.
    The returned arrays preserve the supplied values and row order.
    """
    if not isinstance(arrays, (tuple, list)) or len(arrays) != 5:
        raise ValueError(f"{context}: expected timestamps, IDs, DLCs, payloads and labels")
    ts, can_ids, dlcs, payloads, labels = tuple(np.asarray(a) for a in arrays)
    if (ts.ndim != 1 or can_ids.ndim != 1 or dlcs.ndim != 1
            or labels.ndim != 1 or payloads.ndim != 2 or payloads.shape[1] != 8
            or any(len(a) != len(ts) for a in (can_ids, dlcs, payloads, labels))):
        raise ValueError(f"{context}: frame arrays must have aligned rows and payload shape (N, 8)")
    if (not np.issubdtype(ts.dtype, np.number) or np.iscomplexobj(ts)
            or not np.all(np.isfinite(ts))):
        raise ValueError(f"{context}: timestamps must be finite real seconds")
    if np.any(ts[1:] < ts[:-1]):
        raise ValueError(f"{context}: timestamps must be nondecreasing; input order is preserved")
    if not np.all(np.isin(labels, (-1, 0, 1))):
        raise ValueError(f"{context}: labels must be -1 (unknown), 0 (benign) or 1 (attack)")
    if require_benign and len(ts) == 0:
        raise ValueError(f"{context}: primary benign input is empty")
    if require_benign and np.any(labels != 0):
        raise ValueError(f"{context}: primary benign input contains non-benign or unknown labels")
    return ts, can_ids, dlcs, payloads, labels


def load_file_arrays(config, file_entry, max_frames=None, cap_policy="lines"):
    """
    Load a file into numpy arrays using the DatasetConfig API.

    Returns: (timestamps, can_ids, dlcs, payloads(N,8), labels)
      - labels: int8 array  (1=attack, 0=benign, -1=unknown)

    Works for any dataset format (CSV, candump, etc.) as long as
    config.parse_line() returns (ts, can_id, dlc, data, label_str).
    """
    timestamps = []
    can_ids = []
    dlcs = []
    payloads = []
    labels = []

    for frame in stream_frames(file_entry.path, config, file_entry, max_frames=max_frames,
                               cap_policy=cap_policy):
        ts, can_id, dlc, data, label_str = frame
        timestamps.append(ts)
        can_ids.append(can_id)
        dlcs.append(dlc)
        payloads.append(pad_data_to_8(data, dlc))
        if label_str == 'T':
            labels.append(1)
        elif label_str == 'R':
            labels.append(0)
        else:
            labels.append(-1)  # 'U' or unknown

    labels_arr = np.array(labels, dtype=np.int8)
    n_unknown = int((labels_arr == -1).sum())
    if n_unknown and getattr(file_entry, "label_source", "") == "inline":
        # Audit 2026-09-24 (A-13): an inline-labelled file must not yield unknown labels; a
        # differently exported copy (e.g. eight padded data columns) parses as all-unknown.
        warnings.warn(f"{file_entry.path.name}: {n_unknown} of {len(labels_arr)} inline-labelled rows "
                      f"carry an unrecognised label and were marked unknown (-1); check the column layout")
    arrays = (
        np.array(timestamps, dtype=np.float64),
        np.array(can_ids, dtype=np.int32),
        np.array(dlcs, dtype=np.int8),
        np.array(payloads, dtype=np.uint8).reshape((-1, 8)),
        labels_arr,
    )
    return validate_frame_arrays(arrays, context=str(file_entry.path))


def load_benign_arrays(config, max_frames=None, cap_policy="lines"):
    """
    Load benign data from the primary benign file of a dataset.
    Uses the first benign file returned by config.get_benign_files().

    Returns: (timestamps, can_ids, dlcs, payloads(N,8), labels)
    All labels will be 0 (benign).
    """
    benign_files = config.get_benign_files()
    if not benign_files:
        raise ValueError(f"No benign files found for dataset '{config.name}'")

    # Use the first (typically longest/primary) benign file
    fe = benign_files[0]
    arrays = load_file_arrays(config, fe, max_frames=max_frames, cap_policy=cap_policy)
    return validate_frame_arrays(arrays, require_benign=True, context=str(fe.path))


# ---------------------------------------------------------------------------
# Train/test splitting
# ---------------------------------------------------------------------------
def find_attack_intervals(labels):
    """
    Find contiguous attack (label=1) intervals in a label array.
    Returns list of (start_idx, end_idx) tuples (inclusive).
    """
    is_attack = (labels == 1)
    if not np.any(is_attack):
        return []

    diff = np.diff(is_attack.astype(int))
    onsets = np.where(diff == 1)[0] + 1
    offsets = np.where(diff == -1)[0]

    if is_attack[0]:
        onsets = np.concatenate([[0], onsets])
    if is_attack[-1]:
        offsets = np.concatenate([offsets, [len(labels) - 1]])

    return list(zip(onsets.tolist(), offsets.tolist()))


def split_train_test(timestamps, labels, attack_intervals_ts, buffer_s=2.0):
    """
    Create train/test split masks based on attack intervals.

    train: benign frames outside buffer zones around attacks
    test:  everything inside buffer zones (benign + attack)

    attack_intervals_ts: list of (onset_ts, offset_ts) tuples in seconds.
    Frames with label=-1 (unknown) are excluded from both splits.
    """
    n = len(timestamps)
    train_mask = np.ones(n, dtype=bool)

    for onset_ts, offset_ts in attack_intervals_ts:
        buf_start = np.searchsorted(timestamps, onset_ts - buffer_s, side='left')
        buf_end = np.searchsorted(timestamps, offset_ts + buffer_s, side='right')
        train_mask[buf_start:buf_end] = False

    # Exclude unknown labels from training
    known_mask = (labels >= 0)
    train_mask = train_mask & (labels == 0) & known_mask
    test_mask = (~train_mask) & known_mask

    return train_mask, test_mask


def compute_detection_delay(timestamps, labels, scores, threshold):
    """
    Compute detection delay: time from attack onset to first detection.
    Returns list of delays (seconds) per attack interval.
    """
    intervals = find_attack_intervals(labels)
    delays = []

    for start_idx, end_idx in intervals:
        onset_ts = timestamps[start_idx]
        detected = False
        for i in range(start_idx, end_idx + 1):
            if scores[i] >= threshold:
                delays.append(float(timestamps[i] - onset_ts))
                detected = True
                break
        if not detected:
            delays.append(float('inf'))

    return delays
