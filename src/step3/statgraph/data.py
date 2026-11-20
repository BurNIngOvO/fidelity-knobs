"""Frozen ROAD W15 membership, exact node labels, and matched training omissions.

Contiguous omission refers to selected benign occurrences of one ID within one
capture. It does not create an edge across windows or unselected raw-row gaps.
"""
from __future__ import annotations

import json
import os
from numbers import Integral, Real
from pathlib import Path
from types import ModuleType

import numpy as np

from step3.availability.transform import omission_masks
from step3.revision_followup.common import array_hash, file_hash

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_NPZ = Path(os.environ.get("FIDELITY_ROAD_PREPARED_NPZ",
                               REPOSITORY_ROOT / "outputs/runs/road_prepared/road_development.npz"))
WINDOW = 15
CLASS_IDS = (0, 2, 3, 4, 5, 6)
MODES = ("random", "contiguous")


def _external_reader(path, digest):
    """Load the verified external data-only adapter without writing bytecode."""
    path = Path(path)
    if file_hash(path) != digest:
        raise ValueError("External ROAD adapter source hash changed")
    module = ModuleType("_statgraph_frozen_road_data")
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def _hash_split(split):
    return array_hash(*(split[key] for key in sorted(split)))


def _remap(labels):
    labels = np.asarray(labels)
    if not np.isin(labels, CLASS_IDS).all():
        raise ValueError("Unexpected ROAD class")
    return np.searchsorted(CLASS_IDS, labels).astype(np.int64)


def load_data(npz_path=DEFAULT_NPZ):
    """Return read-only split arrays and a JSON-compatible verification manifest.

    Labels are recovered using the original integer-microsecond parser. The
    prepared float32 timestamps are retained; timestamps_us additionally records
    exact recording-relative microseconds. Both node/window labels use 0..5.
    """
    npz_path = Path(npz_path).resolve()
    sidecar = npz_path.with_suffix(".json")
    original = json.loads(sidecar.read_text(encoding="utf-8"))
    source = original["adapter_source"]
    if source.get("adapter_id") == "fidelity-road-w15-portable-v2":
        reader_path = REPOSITORY_ROOT / "external/road_transformer/scripts/road_data.py"
    else:
        reader_path = Path(source["path"])
        if not reader_path.is_absolute() and original.get("path_base") == "manifest_parent":
            reader_path = sidecar.parent / reader_path
    reader = _external_reader(reader_path, source["sha256"])
    arrays, original = reader.load_prepared(npz_path)
    source = original["adapter_source"]
    if (original["window_size"], original["stride"]) != (WINDOW, WINDOW):
        raise ValueError("Only frozen W15/S15 membership is supported")
    if tuple(original["represented_class_ids"]) != CLASS_IDS:
        raise ValueError("Unexpected represented ROAD classes")
    metadata_source = original["metadata_source"]
    if file_hash(metadata_source["path"]) != metadata_source["sha256"]:
        raise ValueError("ROAD metadata source hash changed")
    metadata = json.loads(Path(metadata_source["path"]).read_text(encoding="utf-8"))
    splits, covered = {}, {}
    for name in ("train", "val", "test"):
        labels = arrays[name + "_labels"]
        n = len(labels)
        shapes = {"timestamps": (n, WINDOW), "header": (n, WINDOW, 4),
                  "payload": (n, WINDOW, 8), "capture_index": (n,), "window_start": (n,)}
        if any(arrays[name + "_" + key].shape != shape for key, shape in shapes.items()):
            raise ValueError("Prepared array geometry changed")
        headers = arrays[name + "_header"]
        if not np.issubdtype(headers.dtype, np.integer) or np.any((headers < 0) | (headers > 15)):
            raise ValueError("Invalid CAN-ID nibbles")
        splits[name] = {
            "ids": (headers * np.array([4096, 256, 16, 1])).sum(axis=2).astype(np.int64),
            "payload": arrays[name + "_payload"], "timestamps": arrays[name + "_timestamps"],
            "timestamps_us": np.empty((n, WINDOW), dtype=np.int64),
            "node_labels": np.empty((n, WINDOW), dtype=np.int64),
            "window_labels": _remap(labels),
            "capture_index": arrays[name + "_capture_index"],
            "window_start": arrays[name + "_window_start"],
        }
        covered[name] = np.zeros(n, dtype=bool)
    captures, paths, hashes = {}, set(), set()
    for capture in original["captures"]:
        name, index = capture["split"], capture["capture_index"]
        if name not in splits or index in captures:
            raise ValueError("Duplicate or invalid capture membership")
        path = Path(capture["path"]).resolve()
        if path in paths or capture["sha256"] in hashes:
            raise ValueError("Captures overlap or reuse identical raw bytes")
        paths.add(path); hashes.add(capture["sha256"])
        expected_suffix = {"train": 1, "val": 2, "test": 3}[name]
        if not capture["capture_name"].endswith("_" + str(expected_suffix)):
            raise ValueError("Capture suffix disagrees with fixed split")
        frames, raw = reader._read_capture(path, metadata[capture["capture_name"]], capture["attack_class"])
        if raw["sha256"] != capture["sha256"]:
            raise ValueError("Raw capture source hash changed")
        split = splits[name]
        selected = np.flatnonzero(split["capture_index"] == index)
        starts = split["window_start"][selected]
        if not np.array_equal(starts, capture["selected_window_start_rows"]):
            raise ValueError("Selected raw-window membership changed")
        if (not np.issubdtype(starts.dtype, np.integer) or np.any(starts < 0)
                or np.any(starts % WINDOW) or np.any(np.diff(starts) < WINDOW)
                or np.any(starts + WINDOW > len(frames))):
            raise ValueError("Invalid or overlapping raw-window spans")
        selected_frames = [frames[int(row)] for start in starts for row in range(int(start), int(start) + WINDOW)]
        exact_ts = np.array([f[0] for f in selected_frames], dtype=np.int64).reshape(-1, WINDOW)
        ids = np.array([f[1] for f in selected_frames], dtype=np.int64).reshape(-1, WINDOW)
        payload = np.array([list(f[2]) for f in selected_frames], dtype=np.int64).reshape(-1, WINDOW, 8)
        labels = np.array([f[3] for f in selected_frames], dtype=np.int64).reshape(-1, WINDOW)
        if (not np.array_equal(ids, split["ids"][selected])
                or not np.array_equal(payload, split["payload"][selected])
                or not np.array_equal((exact_ts / 1_000_000).astype(np.float32), split["timestamps"][selected])):
            raise ValueError("Raw selected frames differ from frozen input features")
        if not np.array_equal(labels.max(axis=1), arrays[name + "_labels"][selected]):
            raise ValueError("Recovered node labels disagree with frozen window labels")
        split["timestamps_us"][selected] = exact_ts
        split["node_labels"][selected] = _remap(labels)
        covered[name][selected] = True
        captures[index] = {"name": capture["capture_name"], "split": name, "sha256": raw["sha256"]}
        del frames, selected_frames
    if not all(mask.all() for mask in covered.values()):
        raise ValueError("Prepared membership references an unverified capture")
    memberships = [set(split["capture_index"].tolist()) for split in splits.values()]
    if any(memberships[i] & memberships[j] for i in range(3) for j in range(i)):
        raise ValueError("Capture membership crosses splits")
    for split in splits.values():
        if not np.array_equal(split["node_labels"].max(axis=1), split["window_labels"]):
            raise ValueError("Mapped node/window labels disagree")
        for array in split.values():
            array.setflags(write=False)
    manifest = {
        "prepared_npz": str(npz_path), "prepared_npz_sha256": original["artifacts"]["npz_sha256"],
        "prepared_manifest_sha256": file_hash(sidecar), "adapter_source": source,
        "metadata_source": metadata_source, "raw_captures": list(captures.values()),
        "class_map": {str(old): new for new, old in enumerate(CLASS_IDS)},
        "window_size": WINDOW, "stride": WINDOW,
        "label_rule": "Inclusive integer-microsecond recording-relative interval AND ID AND full payload mask; original window membership retained.",
        "split_hashes": {name: _hash_split(split) for name, split in splits.items()},
        "array_hashes": {name: {key: array_hash(value) for key, value in split.items()} for name, split in splits.items()},
        "counts": {name: {"windows": len(split["ids"]), "nodes": split["ids"].size,
                          "positive_nodes": int(np.count_nonzero(split["node_labels"])),
                          "positive_windows": int(np.count_nonzero(split["window_labels"]))} for name, split in splits.items()},
        "source_hashes_and_membership_verified": True,
    }
    return splits, manifest


def make_masks(train, fraction, seed):
    """Keep masks on selected benign training records; protect positive windows.

    Window and capture boundaries remain explicit. The caller constructs each
    graph from that window's surviving nodes, skipping empty training graphs.
    """
    if (not isinstance(fraction, Real) or isinstance(fraction, (bool, np.bool_))
            or not np.isfinite(fraction) or not 0 <= fraction <= 1):
        raise ValueError("fraction must be finite and between zero and one")
    if not isinstance(seed, Integral) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    ids = train["ids"]
    if ids.ndim != 2 or ids.shape[1] != WINDOW or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
        raise ValueError("Expected nonnegative integer CAN IDs in W15 windows")
    if not np.array_equal(train["node_labels"].max(axis=1), train["window_labels"]):
        raise ValueError("Node/window labels disagree")
    before = _hash_split(train)
    masks = {mode: np.ones(ids.shape, dtype=bool) for mode in MODES}
    eligible = train["window_labels"] == 0
    captures = []
    for capture in np.unique(train["capture_index"]):
        selected = np.flatnonzero((train["capture_index"] == capture) & eligible)
        selected = selected[np.argsort(train["window_start"][selected], kind="stable")]
        if not len(selected):
            continue
        starts = train["window_start"][selected]
        if np.any(np.diff(starts) < WINDOW):
            raise ValueError("Eligible windows overlap in raw membership")
        selected_ids = ids[selected].ravel()
        capture_seed = int(np.random.SeedSequence([int(seed), int(capture)]).generate_state(1)[0])
        paired = omission_masks(selected_ids, fraction, capture_seed)
        raw_rows = (starts[:, None] + np.arange(WINDOW)).ravel()
        exact_ts = train["timestamps_us"][selected].ravel()
        per_id = []
        for can_id in np.unique(selected_ids):
            positions = np.flatnonzero(selected_ids == can_id)
            expected = min(int(np.floor(fraction * len(positions))), max(len(positions) - 2, 0))
            spans = []
            for mode in MODES:
                keep = paired[mode][positions]
                if not keep[0] or not keep[-1] or int((~keep).sum()) != expected:
                    raise ValueError("Per-ID matched count/anchor invariant failed")
                retained = positions[keep]
                spans.append(int(exact_ts[retained[-1]] - exact_ts[retained[0]]))
            if spans[0] != spans[1]:
                raise ValueError("Matched per-ID spans differ")
            per_id.append({"can_id": int(can_id), "eligible_count": len(positions),
                "removed_count_each_mode": expected, "retained_count_each_mode": len(positions) - expected,
                "first_raw_row": int(raw_rows[positions[0]]), "last_raw_row": int(raw_rows[positions[-1]]),
                "retained_span_us_each_mode": spans[0]})
        for mode in MODES:
            masks[mode][selected] = paired[mode].reshape(-1, WINDOW)
        captures.append({"capture_index": int(capture), "derived_seed": capture_seed,
                         "eligible_windows": len(selected), "eligible_frames": len(selected_ids), "per_id": per_id})
    modes = {}
    for mode, keep in masks.items():
        if not keep[~eligible].all():
            raise ValueError("Attack-containing window changed")
        removed = int((~keep).sum())
        modes[mode] = {"removed_frames": removed, "retained_frames": int(keep.sum()),
            "removed_fraction_eligible": removed / int(eligible.sum() * WINDOW) if eligible.any() else 0.,
            "removed_fraction_all_training": removed / ids.size if ids.size else 0.,
            "empty_windows": int(np.count_nonzero(~keep.any(axis=1))), "mask_sha256": array_hash(keep)}
    after = _hash_split(train)
    if before != after:
        raise ValueError("Original training arrays mutated")
    return masks, {"fraction": float(fraction), "seed": int(seed),
        "rng": "Per capture: SeedSequence([seed,capture_index]).generate_state(1)[0], then unchanged availability.omission_masks namespace 1096173897.",
        "scope": "Selected fully benign training-window records only; contiguous per-ID selected occurrence order within each capture; no graph edges across windows or unselected gaps.",
        "eligible_windows": int(eligible.sum()), "eligible_frames": int(eligible.sum() * WINDOW),
        "protected_attack_windows": int((~eligible).sum()), "captures": captures, "modes": modes,
        "input_sha256_before": before, "input_sha256_after": after, "input_unchanged": True,
        "matched_per_capture_id_counts_spans_anchors": True}
