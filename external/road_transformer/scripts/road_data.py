"""Fixed, bounded ROAD fabrication development data; no model execution.

Labels are DERIVED from the raw release's injection metadata. The local raw
fabrication logs do not carry per-frame labels. This is an adapted pilot, not
the author's missing preprocessed CSVs or an exact paper-result reproduction.
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any


SANDBOX_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SANDBOX_ROOT.parents[1]
DEFAULT_ROAD_ROOT = Path(os.environ.get("FIDELITY_ROAD_DATA_ROOT", REPOSITORY_ROOT / "data/road"))
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "outputs/runs/road_prepared"
DEFAULT_NPZ = DEFAULT_OUTPUT_DIR / "road_development.npz"
WINDOW_SIZE = 15
SPLIT_SUFFIX = {"train": 1, "val": 2, "test": 3}
DEFAULT_CAPS = {"train": 2000, "val": 1000, "test": 2000}
FAMILIES = (
    (2, "fuzzing_attack"),
    (3, "max_speedometer_attack"),
    (4, "reverse_light_on_attack"),
    (5, "reverse_light_off_attack"),
    (6, "correlated_signal_attack"),
)
CLASS_NAMES = {
    0: "normal",
    1: "max_engine_coolant_temp_attack (excluded)",
    2: "fuzzing_attack",
    3: "max_speedometer_attack",
    4: "reverse_light_on_attack",
    5: "reverse_light_off_attack",
    6: "correlated_signal_attack",
}
LINE_PATTERN = re.compile(
    r"^\((\d+)\.(\d{6})\)\s+can0\s+([0-9A-Fa-f]{1,3})#([0-9A-Fa-f]{16})$"
)


def _class_counts(values: Any) -> dict[str, int]:
    counts = Counter(int(v) for v in values)
    return {str(i): counts.get(i, 0) for i in range(7)}


def _microseconds(value: Any) -> int:
    scaled = Decimal(str(value)) * 1_000_000
    if scaled != scaled.to_integral_value():
        raise ValueError(f"Metadata timestamp exceeds microsecond precision: {value}")
    return int(scaled)


def _evenly_spaced_indices(length: int, cap: int) -> list[int]:
    """Select only by window ordinal, before consulting window labels."""
    if cap < 1:
        raise ValueError("Caps must be positive")
    if length <= cap:
        return list(range(length))
    if cap == 1:
        return [length // 2]
    return [i * (length - 1) // (cap - 1) for i in range(cap)]


def _read_capture(path: Path, metadata: dict, attack_class: int) -> tuple[list, dict]:
    start_us, end_us = map(_microseconds, metadata["injection_interval"])
    if start_us > end_us or metadata["modified"]:
        raise ValueError(f"Invalid fabrication metadata: {path.name}")
    target_id = metadata["injection_id"]
    target_id = None if target_id == "XXX" else int(target_id, 16)
    payload_mask = metadata["injection_data_str"].upper()
    if not re.fullmatch(r"[0-9A-FX]{16}", payload_mask):
        raise ValueError(f"Invalid full payload pattern: {path.name}")

    digest = hashlib.sha256()
    frames = []
    first_timestamp = None
    previous_timestamp = None
    ids = Counter()
    with path.open("rb") as source:
        for row_index, raw_line in enumerate(source):
            digest.update(raw_line)
            match = LINE_PATTERN.fullmatch(raw_line.decode("ascii").rstrip("\r\n"))
            if match is None:
                raise ValueError(f"Unsupported CAN frame at {path}:{row_index + 1}")
            seconds, fraction, id_hex, payload_hex = match.groups()
            timestamp = int(seconds) * 1_000_000 + int(fraction)
            can_id = int(id_hex, 16)
            if can_id > 0xFFF:
                raise ValueError(f"ID exceeds the release's three-hex-digit field at {path}:{row_index + 1}")
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError(f"Nonmonotone timestamp at {path}:{row_index + 1}")
            if first_timestamp is None:
                first_timestamp = timestamp
            previous_timestamp = timestamp
            relative_us = timestamp - first_timestamp
            payload_hex = payload_hex.upper()
            injected = (
                start_us <= relative_us <= end_us
                and (target_id is None or can_id == target_id)
                and all(a == "X" or a == b for a, b in zip(payload_mask, payload_hex))
            )
            frames.append(
                (relative_us, can_id, bytes.fromhex(payload_hex), attack_class if injected else 0)
            )
            ids[can_id] += 1
    if len(frames) < WINDOW_SIZE:
        raise ValueError(f"Capture has no full window: {path}")
    return frames, {
        "path": str(path.resolve()),
        "sha256": digest.hexdigest(),
        "size_bytes": path.stat().st_size,
        "n_frames": len(frames),
        "first_timestamp_us": first_timestamp,
        "last_timestamp_us": previous_timestamp,
        "duration_us": previous_timestamp - first_timestamp,
        "frame_class_counts": _class_counts(frame[3] for frame in frames),
        "unique_can_ids": len(ids),
        "min_can_id": min(ids),
        "max_can_id": max(ids),
        "release_sentinel_0xfff_frames": ids.get(0xFFF, 0),
        "id_above_0x7ff_counts": {f"0x{key:03X}": value for key, value in ids.items() if key > 0x7FF},
        "frame_filter": "none; retain all release three-hex-digit IDs, including 0xFFF, and eight-byte payloads",
        "label_definition": {
            "kind": "metadata-derived; not supplied per-frame labels",
            "injection_interval_us_inclusive": [start_us, end_us],
            "injection_id": metadata["injection_id"],
            "injection_payload_full_16_nibble_pattern": payload_mask,
            "condition": "inclusive recording-relative time AND ID AND full payload mask",
        },
    }


def build_arrays(road_root: Path = DEFAULT_ROAD_ROOT, caps: dict | None = None) -> tuple[dict, dict]:
    """Read only the 15 explicitly selected ROAD captures and return arrays/manifest.

    Arrays use keys train/val/test + _timestamps, _header, _payload, _labels,
    _capture_index, and _window_start. The last two identify each original raw
    row span [start, start + 15); row indices are zero based.
    """
    import numpy as np

    road_root = Path(road_root).resolve()
    if not road_root.is_dir():
        raise FileNotFoundError(f"ROAD directory not found: {road_root}")
    caps = dict(DEFAULT_CAPS if caps is None else caps)
    if set(caps) != set(SPLIT_SUFFIX) or any(type(v) is not int or v < 1 for v in caps.values()):
        raise ValueError("Caps must contain positive integer train, val, and test limits")
    metadata_path = road_root / "attacks" / "capture_metadata.json"
    metadata_bytes = metadata_path.read_bytes()
    all_metadata = json.loads(metadata_bytes)
    arrays = {}
    captures = []
    split_summaries = {}
    for split, suffix in SPLIT_SUFFIX.items():
        timestamps = []
        headers = []
        payloads = []
        labels = []
        capture_indices = []
        window_starts = []
        full_window_labels = []
        frame_labels = Counter()
        for attack_class, family in FAMILIES:
            name = f"{family}_{suffix}"
            path = road_root / "attacks" / f"{name}.log"
            frames, capture = _read_capture(path, all_metadata[name], attack_class)
            n_windows = len(frames) // WINDOW_SIZE
            selected = _evenly_spaced_indices(n_windows, caps[split])
            all_labels = [
                attack_class if any(frame[3] for frame in frames[i : i + WINDOW_SIZE]) else 0
                for i in range(0, n_windows * WINDOW_SIZE, WINDOW_SIZE)
            ]
            selected_labels = [all_labels[i] for i in selected]
            capture_index = len(captures)
            capture.update(
                capture_index=capture_index,
                capture_name=name,
                split=split,
                attack_class=attack_class,
                source_row_index_base=0,
                n_original_full_windows=n_windows,
                n_trailing_frames_discarded=len(frames) % WINDOW_SIZE,
                n_selected_windows=len(selected),
                original_window_class_counts=_class_counts(all_labels),
                selected_window_class_counts=_class_counts(selected_labels),
                selected_window_start_rows=[i * WINDOW_SIZE for i in selected],
            )
            captures.append(capture)
            full_window_labels.extend(all_labels)
            frame_labels.update(frame[3] for frame in frames)
            for i, window_label in zip(selected, selected_labels):
                start = i * WINDOW_SIZE
                window = frames[start : start + WINDOW_SIZE]
                timestamps.append([frame[0] / 1_000_000 for frame in window])
                headers.append(
                    [[(frame[1] >> shift) & 15 for shift in (12, 8, 4, 0)] for frame in window]
                )
                payloads.append([list(frame[2]) for frame in window])
                labels.append(window_label)
                capture_indices.append(capture_index)
                window_starts.append(start)
        split_arrays = {
            "timestamps": np.asarray(timestamps, dtype=np.float32),
            "header": np.asarray(headers, dtype=np.int64),
            "payload": np.asarray(payloads, dtype=np.int64),
            "labels": np.asarray(labels, dtype=np.int64),
            "capture_index": np.asarray(capture_indices, dtype=np.int64),
            "window_start": np.asarray(window_starts, dtype=np.int64),
        }
        if set(labels) != {0, 2, 3, 4, 5, 6}:
            raise ValueError(f"Expected represented classes missing after label-blind cap in {split}")
        for key, value in split_arrays.items():
            arrays[f"{split}_{key}"] = value
        split_summaries[split] = {
            "n_captures": len(FAMILIES),
            "n_frames": sum(frame_labels.values()),
            "original_frame_class_counts": {str(i): frame_labels.get(i, 0) for i in range(7)},
            "n_original_full_windows": len(full_window_labels),
            "original_window_class_counts": _class_counts(full_window_labels),
            "n_selected_windows": len(labels),
            "selected_window_class_counts": _class_counts(labels),
            "array_shapes": {key: list(value.shape) for key, value in split_arrays.items()},
        }

    source_paths = [capture["path"] for capture in captures]
    if len(set(source_paths)) != len(source_paths):
        raise AssertionError("Capture paths overlap between splits")
    source_hashes = [capture["sha256"] for capture in captures]
    if len(set(source_hashes)) != len(source_hashes):
        raise AssertionError("Byte-identical captures are reused between splits")
    for capture in captures:
        starts = capture["selected_window_start_rows"]
        if any(b - a < WINDOW_SIZE for a, b in zip(starts, starts[1:])):
            raise AssertionError("Selected raw frame spans overlap")

    manifest = {
        "schema_version": 1,
        "purpose": "bounded capture-disjoint ROAD fabrication development pilot",
        "scoring_performed_by_data_preparation": False,
        "road_root": str(road_root),
        "metadata_source": {"path": str(metadata_path), "sha256": hashlib.sha256(metadata_bytes).hexdigest()},
        "adapter_source": {"path": str(Path(__file__).resolve()), "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "class_names": {str(key): value for key, value in CLASS_NAMES.items()},
        "represented_class_ids": [0, 2, 3, 4, 5, 6],
        "upstream_output_class_count": 7,
        "excluded_coolant_class": "Only one capture; cannot populate capture-disjoint train/val/test. Output class 1 remains in the unchanged seven-class model head.",
        "split_rule": "capture suffix 1=train, 2=val, 3=test; five fabrication families only",
        "window_size": WINDOW_SIZE,
        "stride": WINDOW_SIZE,
        "window_label_rule": "family class if any metadata-derived injected frame is present; otherwise 0",
        "window_boundaries": "full windows from original raw row 0, within each capture; discard incomplete tail",
        "sampling_rule": "label-blind, evenly spaced original window ordinals; floor(i*(N-1)/(cap-1)); all if N<=cap",
        "per_capture_caps": caps,
        "feature_definition": {
            "timestamps": "recording-relative seconds, converted from exact integer microseconds to float32 once; matching TF FloatList precision",
            "header": "four hexadecimal CAN-ID nibbles, most significant first; int64",
            "payload": "eight unscaled raw byte values; int64",
            "can_id_filter": "retain all observed three-hex-digit IDs including release value 0xFFF; upstream helper 0x700 filtering is not adopted",
            "release_sentinel_adaptation": "0xFFF is retained as the raw release value to preserve original row contiguity; it is not described as a standard 11-bit identifier",
            "provenance": "capture_index indexes captures; window_start is zero-based raw row; each window uses 15 consecutive original rows",
        },
        "verified_data_invariants": {
            "capture_paths_disjoint": True,
            "capture_hashes_distinct": True,
            "raw_frame_spans_nonoverlapping": True,
            "timestamps_nondecreasing_per_capture": True,
            "all_payload_lengths_eight_bytes": True,
            "all_retained_ids_at_most_0xfff": True,
            "all_splits_contain_all_six_represented_classes": True,
        },
        "limitations": [
            "The local fabrication logs have no supplied per-frame labels; flags are derived from metadata using inclusive endpoints and the complete payload mask.",
            "All selected raw captures contain ID 0xFFF above the standard 11-bit range. This release value is retained and counted explicitly; no physical CAN-ID semantics are inferred for it.",
            "Official masquerade signal labels are a different representation; exploratory structural inspection found 0-2 endpoint label differences per aligned capture and imperfect exact timestamp joins. They are not transplanted into fabrication logs.",
            "One ROAD vehicle and repeated controlled attack scenarios do not establish cross-vehicle or deployment generalization.",
            "Class 1 (coolant) has no evaluation support; report represented-class metrics and disclose the unchanged seven-output head.",
            "This fixed capture split and bounded subset differ from the author's shuffled 80/20 preprocessed-window split.",
        ],
        "splits": split_summaries,
        "captures": captures,
    }
    return arrays, manifest


def prepare(
    road_root: Path = DEFAULT_ROAD_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    caps: dict | None = None,
) -> tuple[dict, dict]:
    """Build data and save NPZ plus its JSON provenance manifest inside this sandbox."""
    import numpy as np

    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Preserve existing preparation; select a new output directory: {output_dir}")
    arrays, manifest = build_arrays(road_root, caps)
    output_dir.mkdir(parents=True, exist_ok=False)
    npz_path = output_dir / "road_development.npz"
    json_path = output_dir / "road_development.json"
    np.savez_compressed(npz_path, **arrays)
    manifest["artifacts"] = {
        "npz": str(npz_path),
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "manifest": str(json_path),
    }
    # Paths are transport metadata, not scientific membership. Hashes and all array values
    # are unchanged by this serialization; the relocated adapter has its own source hash.
    manifest["schema_version"] = 2
    manifest["path_base"] = "manifest_parent"
    manifest["historical_adapter_sha256"] = "ee125691e4c854d7742518147e9f79e276e5752c13b193e5dc3aa0f813cefe5a"
    manifest["adapter_source"]["adapter_id"] = "fidelity-road-w15-portable-v2"
    try:
        manifest["road_root"] = os.path.relpath(road_root, output_dir)
    except ValueError:  # Windows corpora and outputs may be on different volumes.
        manifest["road_root"] = "@ROAD_ROOT@"
        manifest["requires_road_root_override"] = True
    manifest["metadata_source"].update(path="attacks/capture_metadata.json", path_base="road_root")
    manifest["adapter_source"].update(path="external/road_transformer/scripts/road_data.py",
                                      path_base="repository_root")
    for capture in manifest["captures"]:
        capture["relative_to_road_root"] = f"attacks/{capture['capture_name']}.log"
        capture.update(path=capture["relative_to_road_root"], path_base="road_root")
    manifest["artifacts"]["npz"] = npz_path.name
    manifest["artifacts"]["manifest"] = json_path.name
    json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Require readable outputs, including the saved array/hash binding, before success.
    loaded_arrays, loaded_manifest = load_prepared(npz_path, road_root=road_root)
    if loaded_manifest["splits"] != manifest["splits"]:
        raise AssertionError("Written manifest did not round-trip")
    if any(not np.array_equal(value, loaded_arrays[key]) for key, value in arrays.items()):
        raise AssertionError("Written arrays did not round-trip")
    return arrays, manifest


def resolve_manifest_paths(manifest, npz_path, road_root=None):
    """Resolve fresh relative sidecars; retain legacy producer/hash bindings unchanged."""
    import copy
    value = copy.deepcopy(manifest)
    base = Path(npz_path).resolve().parent
    portable = value.get("path_base") == "manifest_parent"

    def resolve(path):
        path = Path(path).expanduser()
        return (base / path).resolve() if portable and not path.is_absolute() else path.resolve()

    override = road_root if road_root is not None else os.environ.get("FIDELITY_ROAD_DATA_ROOT")
    if not portable and (override is None or "road_root" not in value):
        # Historical schema-1 sidecars keep their recorded producer/source paths.
        # They are not relabelled as portable schema-2 evidence.
        return value
    if value.get("requires_road_root_override") and override is None:
        raise ValueError("This cross-volume sidecar requires --road-root or FIDELITY_ROAD_DATA_ROOT")
    raw_root = Path(override).expanduser().resolve() if override is not None else resolve(value["road_root"])
    value["road_root"] = str(raw_root)
    value["metadata_source"]["path"] = str(raw_root / "attacks/capture_metadata.json")
    source = value["adapter_source"]
    source["path"] = str(Path(__file__).resolve() if source.get("adapter_id") ==
                         "fidelity-road-w15-portable-v2" else resolve(source["path"]))
    for capture in value["captures"]:
        capture["path"] = str(raw_root / capture.get("relative_to_road_root",
                                                    f"attacks/{capture['capture_name']}.log"))
    return value


def load_prepared(npz_path: Path = DEFAULT_NPZ, road_root=None) -> tuple[dict, dict]:
    import numpy as np

    npz_path = Path(npz_path).resolve()
    manifest = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
    if hashlib.sha256(npz_path.read_bytes()).hexdigest() != manifest["artifacts"]["npz_sha256"]:
        raise ValueError("Prepared NPZ hash disagrees with its manifest")
    manifest = resolve_manifest_paths(manifest, npz_path, road_root)
    source = manifest["adapter_source"]
    if hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Data adapter source changed; prepare new inputs rather than relabel the old producer")
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return arrays, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["prepare", "verify"], default="prepare")
    parser.add_argument("--road-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data", type=Path, default=DEFAULT_NPZ)
    args = parser.parse_args()
    if args.command == "verify":
        import numpy as np
        arrays, manifest = load_prepared(args.data, road_root=args.road_root)
        regenerated, check = build_arrays(Path(manifest["road_root"]), manifest["per_capture_caps"])
        if set(arrays) != set(regenerated) or any(not np.array_equal(value, regenerated[key])
                                                 for key, value in arrays.items()):
            raise ValueError("Prepared arrays differ from the recorded raw-window protocol")
        old = {c["capture_name"]: c["sha256"] for c in manifest["captures"]}
        if old != {c["capture_name"]: c["sha256"] for c in check["captures"]} or (
                manifest["metadata_source"]["sha256"] != check["metadata_source"]["sha256"]):
            raise ValueError("Raw captures or metadata changed after preparation")
        print(json.dumps({"status": "VERIFIED", "scoring_performed": False,
                          "prepared_npz": str(args.data.resolve()), "raw_captures": len(old)}))
        return
    _, manifest = prepare(args.road_root or DEFAULT_ROAD_ROOT, args.output_dir)
    print(json.dumps({"artifacts": manifest["artifacts"], "splits": manifest["splits"]}, indent=2))


if __name__ == "__main__":
    main()
