"""
Step 0: Dataset-Agnostic Repo Discovery
========================================
Enumerates all dataset files via config.get_files(), detects encoding,
creates dataset registry, and performs sanity checks.

Works with any DatasetConfig implementation.
"""

import json
import os
import sys
import time
import collections
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_config import DatasetConfig, FileEntry
from core.parsers import count_lines, sha256_file, get_file_size_mb, stream_frames


def epoch_to_datestr(ts):
    """Convert Unix epoch to human-readable UTC string."""
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ts))


def estimate_memory_mb(n_rows, bytes_per_row=80):
    """Estimate memory for loading n_rows into a DataFrame."""
    return (n_rows * bytes_per_row) / (1024 * 1024)


def analyze_file(config: DatasetConfig, file_entry: FileEntry):
    """
    Analyze a single dataset file and return metadata dict.
    Uses config.parse_line() for format-specific parsing.
    """
    filepath = file_entry.path
    fname = filepath.name
    size_mb = get_file_size_mb(filepath)

    print(f"  Analyzing {fname} ({size_mb:.1f} MB)...")

    n_lines = count_lines(filepath)

    # Collect stats by streaming
    unique_ids = set()
    dlc_counter = collections.Counter()
    label_counter = collections.Counter()
    first_ts = None
    last_ts = None
    first_rows = []
    last_rows = collections.deque(maxlen=5)
    parse_errors = 0
    line_num = 0

    # We need raw lines for first/last row display
    with open(filepath, 'r', errors='replace') as f:
        for i, raw_line in enumerate(f):
            raw = raw_line.strip()
            if not raw:
                continue

            line_num += 1
            if len(first_rows) < 5:
                first_rows.append(raw)
            last_rows.append(raw)

            try:
                result = config.parse_line(raw_line, file_entry)
                if result is None:
                    parse_errors += 1
                    continue
                ts, can_id, dlc, data, label = result

                can_id_hex = f"0x{can_id:03X}"
                unique_ids.add(can_id_hex)
                dlc_counter[dlc] += 1
                label_counter[label] += 1

                if first_ts is None:
                    first_ts = ts
                last_ts = ts

            except (ValueError, IndexError):
                parse_errors += 1

    duration_s = last_ts - first_ts if (first_ts and last_ts) else 0

    # Detect format from file extension / config
    ext = filepath.suffix.lower()
    if ext == '.csv':
        fmt = "CSV"
    elif ext == '.txt':
        fmt = "TXT (space-delimited)"
    elif ext == '.log':
        fmt = "LOG (candump format)"
    else:
        fmt = f"Unknown ({ext})"

    # Build notes
    notes = []
    if parse_errors > 0:
        notes.append(f"{parse_errors} lines could not be parsed")

    # Label info
    has_labels = file_entry.label_source == "inline"
    if file_entry.label_source == "metadata":
        n_intervals = len(file_entry.attack_intervals)
        notes.append(f"Labels from metadata ({n_intervals} attack intervals)")
    elif file_entry.label_source == "implicit_benign":
        notes.append("All frames assumed benign (no label column)")

    entry = {
        "filename": fname,
        "filepath": str(filepath),
        "size_mb": round(size_mb, 2),
        "format": fmt,
        "role": file_entry.role,
        "attack_type": file_entry.attack_type,
        "label_source": file_entry.label_source,
        "description": file_entry.description,
        "has_labels": has_labels,
        "label_distribution": dict(label_counter),
        "total_frames": n_lines,
        "parsed_frames": n_lines - parse_errors,
        "parse_errors": parse_errors,
        "time_span_seconds": round(duration_s, 2),
        "time_span_minutes": round(duration_s / 60, 1),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "first_timestamp_human": epoch_to_datestr(first_ts) if first_ts else None,
        "last_timestamp_human": epoch_to_datestr(last_ts) if last_ts else None,
        "timestamp_unit_guess": "seconds (Unix epoch)",
        "unique_ids": len(unique_ids),
        "unique_id_list": sorted(unique_ids),
        "dlc_distribution": {str(k): v for k, v in sorted(dlc_counter.items())},
        "estimated_memory_mb": round(estimate_memory_mb(n_lines), 1),
        "first_5_rows": first_rows,
        "last_5_rows": list(last_rows),
        "notes": notes,
    }

    # Add attack intervals if present
    if file_entry.attack_intervals:
        entry["attack_intervals_count"] = len(file_entry.attack_intervals)
        entry["attack_intervals_sample"] = [
            {"onset": onset, "offset": offset}
            for onset, offset in file_entry.attack_intervals[:5]
        ]

    return entry


def run_step0(config: DatasetConfig):
    """
    Execute Step 0 (Repo Discovery) for any dataset.
    Returns the registry dict.
    """
    print("=" * 70)
    print(f"Step 0: Repo Discovery -- {config.display_name}")
    print("=" * 70)

    # Ensure output directories
    step0_out = config.output_root / "step0"
    os.makedirs(step0_out, exist_ok=True)

    # Get all files from config
    file_entries = config.get_files()

    # Verify all files exist
    missing = [fe for fe in file_entries if not fe.path.exists()]
    if missing:
        for fe in missing:
            print(f"  WARNING: File not found: {fe.path}")
        file_entries = [fe for fe in file_entries if fe.path.exists()]

    print(f"  Found {len(file_entries)} dataset files.\n")

    # Analyze each file
    registry_entries = []
    for fe in file_entries:
        entry = analyze_file(config, fe)
        registry_entries.append(entry)

    # Compute totals
    total_frames = sum(e["total_frames"] for e in registry_entries)
    total_attack = sum(
        e["label_distribution"].get("T", 0)
        for e in registry_entries
    )
    total_benign = sum(
        e["label_distribution"].get("R", 0)
        for e in registry_entries
    )

    # All unique IDs across all files
    all_ids = set()
    for e in registry_entries:
        all_ids.update(e["unique_id_list"])

    # Benign vs attack file counts
    benign_files = [e for e in registry_entries if e["role"] == "benign"]
    attack_files = [e for e in registry_entries if e["role"] == "attack"]

    # Build registry
    registry = {
        "dataset_name": config.display_name,
        "config_name": config.name,
        "total_files": len(registry_entries),
        "benign_files": len(benign_files),
        "attack_files": len(attack_files),
        "total_frames": total_frames,
        "total_attack_frames": total_attack,
        "total_benign_frames": total_benign,
        "all_unique_ids": sorted(all_ids),
        "all_unique_ids_count": len(all_ids),
        "timestamp_unit": "seconds (Unix epoch)",
        "attack_types": config.get_attack_types(),
        "files": registry_entries,
    }

    # Write registry
    registry_path = config.output_root / "dataset_registry.json"
    with open(registry_path, 'w') as f:
        json.dump(registry, f, indent=2)
    print(f"\n  Dataset registry written to: {registry_path}")

    # Write first/last rows for visual inspection
    rows_path = step0_out / "first_last_rows.txt"
    with open(rows_path, 'w') as f:
        for entry in registry_entries:
            f.write(f"{'=' * 60}\n")
            f.write(f"File: {entry['filename']}\n")
            f.write(f"Role: {entry['role']}")
            if entry['attack_type']:
                f.write(f" ({entry['attack_type']})")
            f.write(f"\n")
            f.write(f"Format: {entry['format']}\n")
            f.write(f"Total frames: {entry['total_frames']:,}\n")
            f.write(f"Duration: {entry['time_span_seconds']:.1f}s ({entry['time_span_minutes']:.1f} min)\n")
            if entry['notes']:
                f.write(f"Notes: {'; '.join(entry['notes'])}\n")
            f.write(f"{'=' * 60}\n")
            f.write(f"\nFirst 5 rows:\n")
            for row in entry["first_5_rows"]:
                f.write(f"  {row}\n")
            f.write(f"\nLast 5 rows:\n")
            for row in entry["last_5_rows"]:
                f.write(f"  {row}\n")
            f.write(f"\n")
    print(f"  First/last rows written to: {rows_path}")

    # Compute checksums for output files
    checksums = {}
    for fpath in [registry_path, rows_path]:
        rel = fpath.name
        checksums[rel] = sha256_file(fpath)

    checksums_path = config.output_root / "checksums.json"
    with open(checksums_path, 'w') as f:
        json.dump(checksums, f, indent=2)
    print(f"  Checksums written to: {checksums_path}")

    # Print summary
    print(f"\n{'=' * 70}")
    print(f"STEP 0 SUMMARY — {config.display_name}")
    print(f"{'=' * 70}")
    print(f"  Files: {len(registry_entries)} ({len(benign_files)} benign + {len(attack_files)} attack)")
    print(f"  Total frames: {total_frames:,}")
    print(f"  Benign frames: {total_benign:,}")
    print(f"  Attack frames: {total_attack:,}")
    if total_frames > 0 and total_attack > 0:
        print(f"  Attack ratio: {100 * total_attack / total_frames:.1f}%")
    print(f"  Unique CAN IDs (all files): {len(all_ids)}")
    print(f"  Attack types: {config.get_attack_types()}")
    unique_dlcs = set()
    for e in registry_entries:
        unique_dlcs.update(int(k) for k in e["dlc_distribution"].keys())
    print(f"  DLC values seen: {sorted(unique_dlcs)}")
    print(f"{'=' * 70}")

    return registry
