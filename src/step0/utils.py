"""
Shared utilities for Car-Hacking dataset analysis.
Step 0: Repo Discovery utilities.
"""

import os
import hashlib
import json
import time
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT  # Dataset files are in the project root
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

def get_file_size_mb(filepath):
    """Return file size in MB."""
    return os.path.getsize(filepath) / (1024 * 1024)

def sha256_file(filepath, chunk_size=8192):
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def count_lines(filepath):
    """Count lines in a file efficiently."""
    count = 0
    with open(filepath, 'rb') as f:
        for _ in f:
            count += 1
    return count

def parse_attack_csv_line(line):
    """
    Parse a line from an attack CSV file.
    Format: timestamp,can_id_hex,dlc,d0,d1,...,d7,label
    Label: R = normal, T = attack (injected)

    Note: DLC < 8 means fewer data bytes are present.
    """
    parts = line.strip().split(',')
    ts = float(parts[0])
    can_id = int(parts[1], 16)
    dlc = int(parts[2])
    # Data bytes follow DLC; number of data bytes = dlc
    data = [int(x, 16) for x in parts[3:3+dlc]]
    label = parts[3+dlc]  # R or T
    return ts, can_id, dlc, data, label

def parse_normal_txt_line(line):
    """
    Parse a line from normal_run_data.txt.
    Format: Timestamp: <ts>        ID: <id>    000    DLC: <dlc>    d0 d1 ... d7
    No label column (all normal traffic).
    """
    parts = line.split()
    if len(parts) < 7:
        return None
    ts = float(parts[1])
    can_id = int(parts[3], 16)
    # parts[4] is '000' (flags field, skip)
    dlc = int(parts[6])
    data = [int(x, 16) for x in parts[7:7+dlc]]
    return ts, can_id, dlc, data, 'R'  # All normal

def estimate_memory_mb(n_rows, bytes_per_row=80):
    """Estimate memory for loading n_rows into a pandas DataFrame."""
    # Rough estimate: 80 bytes per row for the CSV schema
    # (float64 ts + int32 id + int8 dlc + 8 int8 data + object label)
    return (n_rows * bytes_per_row) / (1024 * 1024)

def epoch_to_datestr(ts):
    """Convert Unix epoch to human-readable UTC string."""
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ts))
