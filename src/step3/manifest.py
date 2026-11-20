"""Run manifest: the scientific identity of a Step 3 run (code audit 2026-09-24, plan v2 §2.2).

``build_run_manifest`` records everything that determines a cell's result apart from the grid
coordinates (knob, level, seed): dataset and input-file hashes, attack selection, preprocessing,
the full effective probe configuration, the RNG profile and the scoring policy, plus code and
environment provenance. ``incompatible_fields`` compares two manifests on the scientific fields
only; ``run_step3(mode="resume")`` refuses to reuse rows from a run whose manifest differs, and a
source without a schema-3 manifest is never resumed (fresh + compare_to is the replay path).
Schema 3 binds producer dependencies and the effective RNG profile, and rejects
environment changes during resume. Historical schema-2 runs remain readable for
assembly/comparison; their missing identity cannot be inferred retrospectively.
"""
from __future__ import annotations

import json
import hashlib
import inspect
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from core.paths import sha256_file, PROJECT_ROOT

SCHEMA_VERSION = 3
IDENTITY_FIELDS = ("dataset", "inputs", "attack_selection", "preprocessing", "probes", "rng_profile",
                   "scoring_policy", "v4", "rng_identity", "code", "environment")
CODE_FILES = ("src/step3/main.py", "src/step3/knobs.py", "src/step2/main.py", "src/step2/utils.py",
              "src/core/parsers.py", "src/core/dataset_config.py", "src/step3/rng.py",
              "src/step3/constants.py", "src/step3/data_utils.py", "src/step3/utils.py",
              "src/step3/checkpoint.py", "src/step3/manifest.py", "src/configs/paths.py")


def rng_identity(profile) -> dict:
    """Bind ordered effective rules, rather than only a possibly reused name."""
    from step3.rng import load_profile
    resolved = load_profile(profile) if isinstance(profile, (str, Path)) else profile
    content = {"name": resolved.name, "entries": resolved.entries}
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"name": resolved.name, "effective_sha256": hashlib.sha256(encoded).hexdigest(),
            "effective": json.loads(encoded),
            "source_sha256": sha256_file(resolved.path) if hasattr(resolved, "path") else None}


def producer_files(config) -> dict:
    """Include parser/config implementations as well as the fitted/scored path."""
    paths = {f: PROJECT_ROOT / f for f in CODE_FILES}
    for cls in type(config).__mro__:
        if cls is object:
            continue
        try:
            source = Path(inspect.getfile(cls)).resolve()
        except (TypeError, OSError):
            raise ValueError(f"Cannot fingerprint dataset configuration class {cls!r}") from None
        try:
            key = source.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            key = str(source)
        paths[key] = source
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise ValueError(f"Cannot fingerprint missing producer dependencies: {missing}")
    return {key: sha256_file(p) for key, p in sorted(paths.items())}


def parsed_array_identity(arrays) -> str:
    """Bind actual parsed values, including configuration-driven parser choices."""
    import numpy as np
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        if value.dtype.hasobject:
            raise ValueError("Parsed input identities cannot contain Python objects")
        header = json.dumps({"shape": value.shape, "dtype": value.dtype.str},
                            sort_keys=True, separators=(",", ":")).encode("ascii")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _versions():
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "sklearn"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


def _git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=PROJECT_ROOT, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def probe_config(v4: bool, window_size: int) -> dict:
    """Effective constructor arguments of the probes fitted by train_all_baselines."""
    base = {
        "timing": {"class": "TimingIDS", "gap_clip_factor": 10.0},
        "sequence": {"class": "SequenceIDS", "smoothing": 1e-6},
        "payload": {"class": "PayloadIDS"},
        "hybrid": {"class": "HybridIDS", "window_size": window_size, "random_state": "seed",
                   "n_estimators": 100, "contamination": 0.01},
    }
    if v4:
        base.update({
            "hybrid_timing": {"class": "HybridTimingIDS", "window_size": window_size, "random_state": "seed",
                              "n_estimators": 100, "contamination": 0.01, "feature_slice": [0, 4]},
            "hybrid_frequency": {"class": "HybridFrequencyIDS", "window_size": window_size, "random_state": "seed",
                                 "n_estimators": 100, "contamination": 0.01, "feature_slice": [4, 6]},
            "hybrid_payload": {"class": "HybridPayloadIDS", "window_size": window_size, "random_state": "seed",
                               "n_estimators": 100, "contamination": 0.01, "feature_slice": [6, 22]},
            "payload_pct": {"class": "PayloadPercentileIDS", "low_pct": 2, "high_pct": 98, "min_frames": 50},
            "timing_ks": {"class": "TimingKSIDS", "window_size": 100, "stride": 50, "gap_clip_factor": 10.0,
                          "min_frames": 20, "max_train_sample": 500, "subsample_seed": 42},
            "timing_gmm": {"class": "TimingGMMIDS", "n_components": 3, "gap_clip_factor": 10.0,
                           "min_frames": 30, "covariance_type": "full", "max_iter": 100, "random_state": 42,
                           "reg_covar": 1e-6, "iat_units": "seconds"},
        })
    return base


def build_run_manifest(config, *, v4, attack_names, benign_file, attack_files, rng_profile,
                       window_size, benign_cap=1_000_000, split_fraction=0.8, gap_policy="none",
                       hash_inputs=True, label_definitions=None, parsed_inputs=None) -> dict:
    def _h(p):
        return sha256_file(p) if hash_inputs else None
    rng_spec = rng_identity(rng_profile)
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": config.name,
        "v4": bool(v4),
        "inputs": {"benign": {"path": str(benign_file), "sha256": _h(benign_file)},
                   "attacks": {name: {"path": str(p), "sha256": _h(p)} for name, p in attack_files.items()},
                   "label_definitions": label_definitions, "parsed_arrays": parsed_inputs},
        "attack_selection": sorted(attack_names),
        "preprocessing": {"benign_cap_frames": benign_cap, "cap_policy": "lines",
                          "split_fraction": split_fraction, "gap_policy": gap_policy,
                          "label_policy": "R=0,T=1,else=-1 (unknown dropped)"},
        "probes": probe_config(v4, window_size),
        "rng_profile": rng_spec["name"],
        "rng_identity": rng_spec,
        "scoring_policy": {"auc_rounding_dp": 4, "nonfinite_scores": "raise; no implicit score cleaning",
                           "rebase": "attack timestamps shifted so the boundary gap equals the median training IAT"},
        "code": {"git_revision": _git_rev(),
                 "files": producer_files(config)},
        "environment": _versions(),
    }


def incompatible_fields(a: dict, b: dict) -> list:
    """Scientific identity fields on which two manifests differ (empty list = compatible)."""
    diffs = []
    for k in IDENTITY_FIELDS:
        # Git revision alone changes on documentation commits and does not
        # describe dirty working code. Compare the actual producer fingerprints.
        old = (a.get(k) or {}).get("files") if k == "code" else a.get(k)
        new = (b.get(k) or {}).get("files") if k == "code" else b.get(k)
        if old != new:
            diffs.append(k)
    return diffs


def environment_differences(a: dict, b: dict) -> dict:
    ea, eb = a.get("environment", {}), b.get("environment", {})
    return {k: (ea.get(k), eb.get(k)) for k in set(ea) | set(eb) if ea.get(k) != eb.get(k)}


def load_manifest(run_dir) -> dict | None:
    p = Path(run_dir) / "run_manifest.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    return m if m.get("schema_version") == SCHEMA_VERSION else None
