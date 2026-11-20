"""Small helpers for the opt-in matched-stream TSTR follow-up.

The original runner owns generation, fitting, scoring and statistics. This module
only separates randomness, checks shared temporal streams, and freezes provenance.
The only write here (the local freeze manifest) is validated through core.paths.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from core.paths import out_path  # audit 2026-09-24, Phase 1.3

ROOT = Path(__file__).resolve().parents[3]
PAYLOAD_DOMAIN = 9137
TEMPORAL_PROBES = frozenset(("timing", "sequence", "timing_ks", "timing_gmm",
                             "hybrid_timing", "hybrid_frequency"))


def random_streams(seed, temporal, faithful, coherent, block_size, matched=False):
    """Preserve legacy P0 draws exactly; isolate P1 draws from temporal draws."""
    key = [seed, int(temporal), 0 if matched else int(faithful),
           0 if matched else int(coherent), block_size]
    temporal_rng = np.random.default_rng(key)
    payload_rng = (np.random.default_rng([seed, PAYLOAD_DOMAIN, 1, block_size])
                   if matched and faithful else temporal_rng)
    return temporal_rng, payload_rng


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(values):
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def temporal_fingerprint(ts, ids, seams):
    return {name: array_hash(array) for name, array in
            (("timestamps", ts), ("ids", ids), ("seams", seams))}


def hybrid_window_features(ts, ids, pay):
    """Use the original extractor and starts; return its full 22-column matrix."""
    from step2.main import HybridIDS, WINDOW_SIZE
    starts = list(range(0, len(ts) - WINDOW_SIZE + 1, WINDOW_SIZE // 2))
    return HybridIDS(window_size=WINDOW_SIZE)._extract_features_batch(ts, ids, pay, starts)


class MatchedStreamAudit:
    """Fail before model fitting if a P/coherence cell changes its temporal stream."""

    def __init__(self):
        self.references = {}

    def register(self, seed, temporal, fingerprint):
        key = (int(seed), bool(temporal))
        reference = self.references.setdefault(key, fingerprint)
        if reference != fingerprint:
            raise ValueError(f"matched temporal-stream violation for seed,T={key}")
        return fingerprint


def freeze_parameters(args):
    names = ("dataset", "seeds", "fold", "block_size", "variants", "benign_max_frames",
             "attack_frame_cap", "matched_stream", "cache_matched_scores", "smoke")
    return {name: getattr(args, name) for name in names}


def freeze_inputs(args, config, frozen_status):
    """Hash raw files and numerical dependencies before loading/evaluating data."""
    source_paths = [Path(__file__), ROOT / "src/step3/run_tstr_case_study.py",
                    ROOT / "src/step3/main.py", ROOT / "src/step3/utils.py",
                    ROOT / "src/step3/constants.py", ROOT / "src/step2/main.py",
                    ROOT / "src/step2/utils.py", ROOT / "src/configs/car_hacking.py",
                    ROOT / "src/core/dataset_config.py", ROOT / "src/core/parsers.py",
                    Path(args.protocol), Path(frozen_status)]
    data_paths = [entry.path for entry in config.get_files()]
    return {
        "parameters": freeze_parameters(args),
        "files": {str(path.resolve()): file_hash(path) for path in source_paths + data_paths},
        "environment": {"python": platform.python_version(),
                        **{package: importlib.metadata.version(package) for package in
                           ("numpy", "scipy", "scikit-learn")}},
    }


def prepare_freeze(args, config, frozen_status):
    """Create once, or verify an existing local freeze without silently updating it."""
    manifest_path = Path(args.freeze_manifest)
    current = freeze_inputs(args, config, frozen_status)
    if args.freeze_only:
        if manifest_path.exists():
            raise ValueError(f"local freeze already exists: {manifest_path}")
        manifest_path = out_path(manifest_path.parent, manifest_path.name)
        manifest_path.write_text(json.dumps({"kind": "local follow-up protocol freeze",
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(), **current}, indent=2) + "\n",
            encoding="utf-8")
    else:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, value in current.items():
            if previous.get(name) != value:
                raise ValueError(f"local freeze mismatch in {name}; do not mix protocol versions")
    return file_hash(manifest_path)


def matching_cached_probes(done, seed, fingerprint):
    """Reuse only current-run score summaries for identical temporal inputs and seed."""
    for (source_seed, variant), record in done.items():
        if source_seed == seed and record.get("temporal_fingerprint") == fingerprint:
            probes = {name: value for name, value in record["probes"].items()
                      if name in TEMPORAL_PROBES}
            return probes, {name: {"seed": seed, "variant": variant,
                                   "reason": "identical temporal inputs; same run and model seed"}
                            for name in probes}
    return {}, {}
