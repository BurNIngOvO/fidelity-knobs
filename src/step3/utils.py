"""
Step 3 utilities: output paths, representative attack selection,
numpy-safe JSON serialization.
"""

import hashlib
import os
import sys
import json
import math
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.parsers import sha256_file
import core.paths  # noqa: F401  (frozen-archive write guard, audit 2026-09-24)


def step3_output_dir(config, v4=False):
    """Return the Step 3 output directory for a given dataset config."""
    subdir = "step3_v4" if v4 else "step3"
    out = config.output_root / subdir
    os.makedirs(out, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Representative attack subsets  (qualitative: easy / medium / hard + diverse categories)
# ---------------------------------------------------------------------------
REPRESENTATIVE_ATTACKS = {
    "car_hacking": None,   # Use ALL 4 — already small
    "mirgu": [
        "DoS_attack",                    # injection        (easy)
        "Gear_shifter_attack_1",         # fabrication      (easy-medium)
        "EMS_replay_attack",             # replay           (medium)
        "ID_160_suspension_attack",      # suspension       (medium-hard)
        "Break_and_fog_light_attack",    # fabrication      (hard / near-random)
    ],
    "road": [
        "fuzzing_attack_1",              # fuzzing          (easy)
        "reverse_light_off_attack_1",    # fabrication      (medium)
        "max_speedometer_attack_1",      # fabrication      (medium)
        "correlated_signal_attack_1",    # correlated sig.  (hard)
        "reverse_light_on_attack_1",     # fabrication      (hard)
    ],
}


# ---------------------------------------------------------------------------
# Attack category labels (mechanism-based, used for v4 stratified reporting)
# ---------------------------------------------------------------------------
ATTACK_CATEGORIES = {
    # Car-Hacking
    "DoS":                       "unknown_id",
    "Fuzzy":                     "unknown_id",
    "gear":                      "known_id_fabrication",
    "RPM":                       "known_id_fabrication",
    # MIRGU (representative)
    "DoS_attack":                "unknown_id",
    "Gear_shifter_attack_1":     "known_id_fabrication",
    "EMS_replay_attack":         "replay",
    "ID_160_suspension_attack":  "suspension",
    "Break_and_fog_light_attack": "known_id_fabrication",
    # ROAD (representative)
    "fuzzing_attack_1":          "unknown_id",
    "reverse_light_off_attack_1": "known_id_fabrication",
    "max_speedometer_attack_1":  "known_id_fabrication",
    "correlated_signal_attack_1": "correlated_signal",
    "reverse_light_on_attack_1": "known_id_fabrication",
}


def get_attack_category(attack_name):
    """Look up attack category. Returns 'uncategorized' for unmapped attacks."""
    return ATTACK_CATEGORIES.get(attack_name, "uncategorized")


def get_representative_attacks(config, attack_files, override=None):
    """Filter attack FileEntry list to the representative subset.

    Parameters
    ----------
    config : DatasetConfig
    attack_files : list[FileEntry]
    override : list[str] or None
        If given, use these attack type names instead of the built-in list.

    Returns
    -------
    list[FileEntry]
    """
    subset_names = override or REPRESENTATIVE_ATTACKS.get(config.name)
    if subset_names is None:
        return attack_files          # use all (e.g. Car-Hacking)
    selected = [fe for fe in attack_files if fe.attack_type in subset_names]
    # warn about missing types
    found_types = {fe.attack_type for fe in selected}
    missing = set(subset_names) - found_types
    if missing:
        print(f"  WARNING: representative attacks not found in dataset: {missing}")
    return selected


# ---------------------------------------------------------------------------
# Knob constants — re-exported from constants.py for backward compatibility
# ---------------------------------------------------------------------------
from step3.constants import KNOB_APPLICABILITY, KNOB_NAMES  # noqa: F401


# ---------------------------------------------------------------------------
# Checkpoint helpers  (JSONL format — one JSON object per line)
# ---------------------------------------------------------------------------
def checkpoint_path(config, v4=False, seed_suffix=None):
    """Path to the JSONL checkpoint file.

    Parameters
    ----------
    seed_suffix : int or None
        If set, returns a seed-specific checkpoint file
        (e.g. step3_checkpoint_seed42.jsonl) for parallel-safe writes.
    """
    name = "step3_checkpoint"
    if seed_suffix is not None:
        name += f"_seed{seed_suffix}"
    return step3_output_dir(config, v4=v4) / f"{name}.jsonl"


def attack_subset_hash(attack_names):
    """Compute a short hash of the sorted attack name list.

    Used as part of checkpoint keys to prevent reuse of results
    computed on a different attack subset.
    """
    key = "|".join(sorted(attack_names))
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def load_checkpoint(config, v4=False, seed_suffix=None):
    """Load completed (knob, level, seed, attack_hash) combos from JSONL checkpoint.

    Returns
    -------
    done_keys : set of (knob_id, level, seed, attack_hash) tuples
    records   : list of dicts (full result records)
    """
    from step3.checkpoint import load_checkpoint_file  # path-based core (audit 2026-09-24)
    done_keys, records, _stats = load_checkpoint_file(
        checkpoint_path(config, v4=v4, seed_suffix=seed_suffix))
    return done_keys, records


def merge_seed_checkpoints(config, seeds, v4=False):
    """Merge per-seed checkpoint files into the main checkpoint file.

    Reads step3_checkpoint_seed{N}.jsonl for each seed, appends to
    step3_checkpoint.jsonl (with dedup guard), then deletes the seed files.

    Returns the total number of NEW records merged.
    """
    # Audit 2026-09-24 (A-04, CP-05): the whole batch is validated before anything is written;
    # a divergent duplicate raises and keeps every seed file; the merge is atomic (temp + replace).
    from step3.checkpoint import merge_seed_checkpoint_files
    result = merge_seed_checkpoint_files(
        checkpoint_path(config, v4=v4),
        [checkpoint_path(config, v4=v4, seed_suffix=seed) for seed in seeds])
    return result["n_merged"]


def append_checkpoint(config, record, v4=False, seed_suffix=None):
    """Append one result record to the JSONL checkpoint file.

    Uses flush + fsync to ensure the line is fully written to disk,
    preventing truncated JSON lines if the process crashes mid-write.

    Enforces a uniqueness invariant on the 4-tuple
    ``(knob_id, level, seed, attack_hash)``. If a row with that key already
    exists in the checkpoint:

    * and the existing row's ``attacks`` block is bit-identical to the new
      record's ``attacks`` (compared after numpy-cleaning), the call warns
      to stderr and returns without writing — preventing accidental
      duplicate appends from re-runs.
    * but the existing row's ``attacks`` differs, ``ValueError`` is raised.
      Silently overwriting divergent metrics would mask real disagreement
      between runs and is exactly the failure mode the audit surfaced.
    """
    from step3.checkpoint import append_checkpoint_file  # path-based core (audit 2026-09-24)
    append_checkpoint_file(checkpoint_path(config, v4=v4, seed_suffix=seed_suffix), record)


# ---------------------------------------------------------------------------
# Numpy-safe JSON serialization
# ---------------------------------------------------------------------------
def clean_json(obj):
    """Recursively convert numpy types and handle nan/inf for JSON."""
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
