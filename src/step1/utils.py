"""
Step 1 utilities: Dataset examination for evaluation needs.
Includes parsing, streaming, and metric computation helpers.

Car-Hacking dataset specific — assumptions documented for later generalisation.
"""

import os
import sys
import json
import hashlib
import collections
import math
from pathlib import Path

import numpy as np

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
STEP1_OUT = OUTPUTS_ROOT / "step1"


def parse_attack_csv_line(line):
    """
    Parse one line of an attack CSV.
    Returns: (ts, can_id, dlc, data_bytes, label)
    - ts: float (epoch seconds)
    - can_id: int
    - dlc: int
    - data_bytes: list[int] length = dlc
    - label: str ('R' or 'T')

    Car-Hacking specific: label is always the last field after data bytes.
    """
    parts = line.strip().split(',')
    ts = float(parts[0])
    can_id = int(parts[1], 16)
    dlc = int(parts[2])
    data = [int(parts[3 + i], 16) for i in range(dlc)]
    label = parts[3 + dlc]
    return ts, can_id, dlc, data, label


def parse_normal_txt_line(line):
    """
    Parse one line of normal_run_data.txt.
    Returns: (ts, can_id, dlc, data_bytes, label='R')
    """
    parts = line.split()
    if len(parts) < 7:
        return None
    ts = float(parts[1])
    can_id = int(parts[3], 16)
    dlc = int(parts[6])
    data = [int(parts[7 + i], 16) for i in range(dlc)]
    return ts, can_id, dlc, data, 'R'


def stream_frames(filepath, parser_fn, max_frames=None):
    """
    Generator that yields (ts, can_id, dlc, data, label) from a file.
    """
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            if max_frames and i >= max_frames:
                break
            line = line.strip()
            if not line:
                continue
            try:
                result = parser_fn(line)
                if result is not None:
                    yield result
            except (ValueError, IndexError):
                continue


def pad_data_to_8(data, dlc):
    """
    Pad data bytes to length 8 for uniform processing.
    Pads with 0x00 for DLC < 8.
    """
    padded = list(data) + [0] * (8 - len(data))
    return padded[:8]


def shannon_entropy(byte_values):
    """Compute Shannon entropy of a list of byte values (0-255)."""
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
    """
    Compute Jensen-Shannon divergence between two probability distributions.
    p, q: numpy arrays (will be normalised).
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    # Normalise
    p_sum = p.sum()
    q_sum = q.sum()
    if p_sum == 0 or q_sum == 0:
        return float('nan')
    p = p / p_sum
    q = q / q_sum

    m = 0.5 * (p + q)

    # KL divergence with safe log
    def kl(a, b):
        mask = (a > 0) & (b > 0)
        return np.sum(a[mask] * np.log2(a[mask] / b[mask]))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def sha256_file(filepath):
    """SHA-256 hash of file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
