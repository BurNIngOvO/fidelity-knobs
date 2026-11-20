"""Shared data, provenance and exact-feature caching for follow-up controls.

Dataset parsing, probe fitting/scoring and statistical tests remain in the
existing modules. This file only connects those components and records inputs.

CAMPAIGN_ROOT is the archived follow-up campaign: a read-only reference input.
The shared writers (write_json, freeze, append_record) validate their target
through core.paths.guard_write; new outputs go to run folders under outputs/runs/.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import platform
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from step2.main import HybridIDS, WINDOW_SIZE, TRAIN_BENIGN_FRACTION
from step2.main import evaluate_scores, rebase_attack_timestamps
from step2.utils import load_benign_arrays, load_file_arrays
from step3.constants import PROJECT_ROOT
from core.paths import guard_write  # frozen-archive write guard (audit 2026-09-24, Phase 1.3)
from step3.main import train_all_baselines, score_model
from step3.utils import get_representative_attacks
from step3.compute_significance_grid import paired_tests, bh_adjust, set_conclusion, is_constant_contrast

CAMPAIGN_ROOT = PROJECT_ROOT / "outputs/reviewer/13_followup_2026-09-07"
RANDOM_PROBES = {"hybrid", "hybrid_timing", "hybrid_frequency", "hybrid_payload"}
FEATURE_SLICES = {"hybrid": slice(0, 22), "hybrid_timing": slice(0, 4),
                  "hybrid_frequency": slice(4, 6), "hybrid_payload": slice(6, 22)}


def write_json(path, value):
    path = guard_write(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, str(array.dtype))).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def freeze(output, protocol, inputs, sources):
    """Refuse a resume if any protocol, processed input or source has changed."""
    output = guard_write(Path(output))
    output.mkdir(parents=True, exist_ok=True)
    body = {"protocol": protocol, "inputs": inputs,
            "sources": {str(Path(p).resolve()): file_hash(p) for p in sources},
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                "scipy": importlib.import_module("scipy").__version__,
                "sklearn": importlib.import_module("sklearn").__version__,
                "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.getenv("MKL_NUM_THREADS")}}
    signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    path = output / "FREEZE.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing["signature"] != signature:
            raise ValueError(f"Frozen campaign changed; use a new output directory: {output}")
    else:
        body.update(signature=signature, frozen_utc=datetime.now(timezone.utc).isoformat(),
                    note="Local protocol freeze before new training; not external preregistration.")
        write_json(path, body)
        write_json(output / "protocol.json", protocol)
    return signature


def config_for(dataset):
    classes = {"car_hacking": "CarHackingConfig", "mirgu": "MirguConfig", "road": "RoadConfig"}
    module = importlib.import_module(f"configs.{dataset}")
    return getattr(module, classes[dataset])()


def hybrid_features(ts, ids, payload):
    """Exact existing feature extractor, called once rather than per probe."""
    starts = list(range(0, len(ts) - WINDOW_SIZE + 1, WINDOW_SIZE // 2))
    return HybridIDS()._extract_features_batch(ts, ids, payload, starts)


@dataclass
class Dataset:
    name: str
    train: tuple
    tests: dict
    manifest: dict


def load_dataset(name, max_frames=1_000_000):
    """Use the archived main-grid split, representative files and score junction."""
    config = config_for(name)
    ts, ids, dlc, payload, labels = load_benign_arrays(config, max_frames=max_frames)
    if np.any(labels != 0):
        raise ValueError("Primary benign file contains non-benign/unknown labels")
    split = int(len(ts) * TRAIN_BENIGN_FRACTION)
    train = (ts[:split], ids[:split], dlc[:split], payload[:split])
    if np.any(np.diff(train[0]) < 0):
        raise ValueError("Training timestamps are not nondecreasing")
    tests = {}
    manifest = {"dataset": name, "benign_file": str(config.get_benign_files()[0].path),
                "loaded_frames": len(ts), "train_frames": split,
                "training_sha256": array_hash(*train), "tests": {}}
    for entry in get_representative_attacks(config, config.get_attack_files()):
        a_ts, a_ids, _, a_pay, a_labels = load_file_arrays(config, entry)
        keep = a_labels >= 0
        if not np.any(a_labels == 1):
            continue
        test = (np.concatenate([ts[split:], rebase_attack_timestamps(ts[split:], a_ts[keep], train[0])]),
                np.concatenate([ids[split:], a_ids[keep]]),
                np.concatenate([payload[split:], a_pay[keep]]),
                np.concatenate([np.zeros(len(ts) - split, dtype=np.int8), a_labels[keep]]))
        tests[entry.attack_type] = test
        manifest["tests"][entry.attack_type] = {"path": str(entry.path), "frames": len(test[0]),
                "positive_frames": int(np.sum(test[3] == 1)), "sha256": array_hash(*test)}
    if not tests:
        raise ValueError("No representative attacks with usable labels")
    return Dataset(name, train, tests, manifest)


class Evaluator:
    """Reuse exact test features and identical fitted-input evaluations.

    Cache keys include the effective training features, probe seed and the
    fixed test-stream manifest. No historical scores enter this new campaign.
    """
    def __init__(self, dataset, probes):
        self.dataset = dataset
        self.probes = list(probes)
        self.test_features = {}
        if any(name.startswith("hybrid") for name in probes):
            for name, (ts, ids, payload, _) in dataset.tests.items():
                self.test_features[name] = hybrid_features(ts, ids, payload)
        self.cache = {}
        self.total_fits = 0
        self.total_hits = 0

    def run(self, train, seed, source_key):
        ts, ids, _, payload = train
        features = hybrid_features(ts, ids, payload) if self.test_features else None
        keys = {}
        for name in self.probes:
            if name in FEATURE_SLICES:
                signature = array_hash(features[:, FEATURE_SLICES[name]])
            elif name in {"timing", "timing_ks", "timing_gmm"}:
                signature = array_hash(ts, ids)
            elif name == "sequence":
                signature = array_hash(ids)
            else:
                signature = array_hash(ids, payload)
            keys[name] = (name, seed if name in RANDOM_PROBES else None, signature)
        missing = [name for name in self.probes if keys[name] not in self.cache]
        np.random.seed(seed)
        models = train_all_baselines(ts, ids, payload, seed, v4=True,
                                     baseline_names=missing, hybrid_features=features)
        result = {}
        for name in self.probes:
            key = keys[name]
            if key in self.cache:
                result[name] = {**self.cache[key], "cache_hit": True}
                self.total_hits += 1
                continue
            model = models[name]
            per_attack = {}
            score_hashes = {}
            for attack, (test_ts, test_ids, test_pay, test_labels) in self.dataset.tests.items():
                if name in FEATURE_SLICES:
                    scores = model.score(test_ts, test_ids, test_pay,
                                         window_features=self.test_features[attack])
                else:
                    scores = score_model(name, model, test_ts, test_ids, test_pay)
                values = evaluate_scores(test_labels, scores, auc_only=True)
                auc = values["roc_auc_unrounded"]
                if not np.isfinite(auc):
                    raise ValueError(f"Nonfinite AUC: {source_key}/{name}/{attack}")
                per_attack[attack] = auc
                score_hashes[attack] = array_hash(scores)
            record = {"auc": float(np.mean(list(per_attack.values()))),
                      "per_attack": per_attack, "score_sha256": score_hashes,
                      "training_dependency_sha256": key[2], "source_key": source_key,
                      "cache_hit": False}
            self.cache[key] = record
            result[name] = record
            self.total_fits += 1
        return result


def paired_summary(values, reference, **metadata):
    """Use the existing tests; numerical noise below 1e-12 is descriptive."""
    values, reference = np.asarray(values), np.asarray(reference)
    differences = values - reference
    if len(differences) and is_constant_contrast(differences, "range_1e-12"):   # archived follow-up rule
        # Constant nonzero arrays can have floating-point sd > 0. Reuse the
        # existing deterministic template, then insert the observed effect.
        out = paired_tests(np.zeros(len(values)), np.zeros(len(values)))
        delta = float(np.mean(differences))
        out.update(mean_delta=delta, median_delta=delta, sd_delta=0.0,
                   ci95_lo=delta, ci95_hi=delta,
                   within_delta_descriptive=bool(abs(delta) < out["equiv_delta"]))
    else:
        out = paired_tests(values, reference)
    return {**metadata, **out}


def adjust_family(cells):
    """BH for differences; Holm for equivalence within each declared family."""
    bh_adjust(cells, "p_t", "p_t_bh", "significant_bh")
    valid = [c for c in cells if c.get("tost_p") is not None]
    if valid:
        p = np.array([c["tost_p"] for c in valid])
        order = np.argsort(p)
        adjusted = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
        for index, value in zip(order, adjusted):
            valid[index]["tost_p_holm"] = float(value)
            valid[index]["equivalent_tost"] = bool(value < 0.05)
    for cell in cells:
        set_conclusion(cell, "significant_bh")


def read_records(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [r["key"] for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate checkpoint keys: {path}")
    return rows


def append_record(path, row):
    with open(guard_write(path), "a", encoding="utf-8") as target:
        target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def resume_records(source_dir, signature, checkpoint):
    """Seed a fresh run folder's checkpoint from a previous run with an identical freeze.

    Rows are copied only when the source FREEZE.json signature equals the current
    one (same code, inputs and configuration); the existing key/dedup logic then
    applies unchanged. Used by the explicit --resume-from option (default: fresh run).
    """
    source_dir = Path(source_dir)
    previous = json.loads((source_dir / "FREEZE.json").read_text(encoding="utf-8"))
    if previous["signature"] != signature:
        raise ValueError(f"Resume source was frozen with different code/inputs/config: {source_dir}")
    rows = read_records(source_dir / "checkpoint.jsonl")
    for row in rows:
        append_record(checkpoint, row)
    return rows
