"""
Dataset-agnostic streaming utilities.
The config object provides the parse_line function; this module provides
the streaming wrapper and common helpers.
"""

import hashlib
import os
import math
import collections
import numpy as np


def stream_frames(filepath, config, file_entry, max_frames=None, cap_policy="lines"):
    """
    Generator yielding (ts, can_id, dlc, data, label) from a file.
    Uses config.parse_line for format-specific parsing.

    max_frames: None or 0 = no cap. cap_policy (audit 2026-09-24, A-07 / CP-15):
      "lines"  -- stop after max_frames input LINES (the archived behaviour; blank or
                  unparseable lines count against the cap);
      "frames" -- stop after max_frames successfully parsed frames.
    On the archived main-grid inputs the two policies yield identical arrays
    (receipt work/receipts/step2_6_cap_policy.json).
    """
    if cap_policy not in ("lines", "frames"):
        raise ValueError(f"cap_policy must be 'lines' or 'frames', got {cap_policy!r}")
    n_yield = 0
    with open(filepath, 'r', errors='replace') as f:
        for i, line in enumerate(f):
            if max_frames and cap_policy == "lines" and i >= max_frames:
                break
            result = config.parse_line(line, file_entry)
            if result is not None:
                yield result
                n_yield += 1
                if max_frames and cap_policy == "frames" and n_yield >= max_frames:
                    break


def count_lines(filepath):
    """Count lines in a file efficiently."""
    count = 0
    with open(filepath, 'rb') as f:
        for _ in f:
            count += 1
    return count


def sha256_file(filepath):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_file_size_mb(filepath):
    return os.path.getsize(filepath) / (1024 * 1024)


def pad_data_to_8(data, dlc):
    """Pad data bytes to length 8."""
    padded = list(data) + [0] * (8 - len(data))
    return padded[:8]


def shannon_entropy(byte_values):
    """Shannon entropy of a list of byte values (0-255)."""
    if not byte_values:
        return 0.0
    counts = collections.Counter(byte_values)
    total = len(byte_values)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def jensen_shannon_divergence(p, q):
    """JSD between two probability distributions (numpy arrays)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p_sum, q_sum = p.sum(), q.sum()
    if p_sum == 0 or q_sum == 0:
        return float('nan')
    p, q = p / p_sum, q / q_sum
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = (a > 0) & (b > 0)
        return np.sum(a[mask] * np.log2(a[mask] / b[mask]))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)
