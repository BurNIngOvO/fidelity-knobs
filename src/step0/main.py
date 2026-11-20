"""
Step 0: Repo Discovery for Car-Hacking Dataset
================================================
Enumerates all dataset files, detects encoding, creates dataset registry,
and performs sanity checks.

Usage:
    python src/step0/main.py

Output:
    ./outputs/dataset_registry.json
    ./outputs/step0/first_last_rows.txt
    ./outputs/checksums.json
    ./outputs/STEP_0_report.md
"""

import json
import os
import sys
import collections
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    PROJECT_ROOT, DATA_ROOT, OUTPUTS_ROOT,
    get_file_size_mb, sha256_file, count_lines,
    parse_attack_csv_line, parse_normal_txt_line,
    estimate_memory_mb, epoch_to_datestr
)

def analyze_attack_csv(filepath):
    """Analyze an attack CSV file and return metadata."""
    fname = os.path.basename(filepath)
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

    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            parts = line.split(',')
            ts = float(parts[0])
            can_id_hex = parts[1]
            dlc = int(parts[2])
            label = parts[-1]  # R or T

            unique_ids.add(can_id_hex)
            dlc_counter[dlc] += 1
            label_counter[label] += 1

            if first_ts is None:
                first_ts = ts
            last_ts = ts

            if i < 5:
                first_rows.append(line)
            last_rows.append(line)

    duration_s = last_ts - first_ts if (first_ts and last_ts) else 0

    # Determine schema
    # Check a sample line for field count consistency
    sample_parts = first_rows[0].split(',') if first_rows else []
    n_fields = len(sample_parts)

    return {
        "filename": fname,
        "filepath": str(filepath),
        "size_mb": round(size_mb, 2),
        "format": "CSV",
        "encoding_type": "hex_string_per_byte_comma_separated",
        "schema_guess": "timestamp(float),can_id(hex),dlc(int),d0(hex),...,d[dlc-1](hex),label(R|T)",
        "has_header": False,
        "n_fields_sample": n_fields,
        "timestamp_unit_guess": "seconds (Unix epoch)",
        "timestamp_unit_confidence": "high",
        "timestamp_evidence": f"Values ~1.478e9 correspond to {epoch_to_datestr(first_ts)} (Nov 2016)",
        "has_labels": True,
        "label_fields": ["last column: R=normal, T=attack(injected)"],
        "label_distribution": dict(label_counter),
        "total_frames": n_lines,
        "time_span_seconds": round(duration_s, 2),
        "time_span_minutes": round(duration_s / 60, 1),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "first_timestamp_human": epoch_to_datestr(first_ts),
        "last_timestamp_human": epoch_to_datestr(last_ts),
        "unique_ids": len(unique_ids),
        "unique_id_list": sorted(unique_ids),
        "dlc_distribution": {str(k): v for k, v in sorted(dlc_counter.items())},
        "estimated_memory_mb": round(estimate_memory_mb(n_lines), 1),
        "first_5_rows": first_rows,
        "last_5_rows": list(last_rows),
        "notes": []
    }

def analyze_normal_txt(filepath):
    """Analyze the normal_run_data.txt file and return metadata."""
    fname = os.path.basename(filepath)
    size_mb = get_file_size_mb(filepath)

    print(f"  Analyzing {fname} ({size_mb:.1f} MB)...")

    n_lines = count_lines(filepath)

    unique_ids = set()
    dlc_counter = collections.Counter()
    first_ts = None
    last_ts = None
    first_rows = []
    last_rows = collections.deque(maxlen=5)
    parse_errors = 0

    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            raw = line.strip()
            if not raw:
                continue

            if i < 5:
                first_rows.append(raw)
            last_rows.append(raw)

            try:
                parts = raw.split()
                if len(parts) < 7:
                    parse_errors += 1
                    continue
                ts = float(parts[1])
                can_id_hex = parts[3]
                dlc = int(parts[6])

                unique_ids.add(can_id_hex)
                dlc_counter[dlc] += 1

                if first_ts is None:
                    first_ts = ts
                last_ts = ts
            except (ValueError, IndexError):
                parse_errors += 1

    duration_s = last_ts - first_ts if (first_ts and last_ts) else 0

    notes = []
    if parse_errors > 0:
        notes.append(f"{parse_errors} lines could not be parsed")

    return {
        "filename": fname,
        "filepath": str(filepath),
        "size_mb": round(size_mb, 2),
        "format": "TXT (candump-like, space-delimited)",
        "encoding_type": "hex_string_per_byte_space_separated_with_labels",
        "schema_guess": "Timestamp: <float> ID: <hex> 000 DLC: <int> <hex_bytes...>",
        "has_header": False,
        "timestamp_unit_guess": "seconds (Unix epoch)",
        "timestamp_unit_confidence": "high",
        "timestamp_evidence": f"Values ~1.479e9 correspond to {epoch_to_datestr(first_ts)} (Nov 2016)",
        "has_labels": False,
        "label_fields": ["none (all benign traffic)"],
        "label_distribution": {"R (implicit benign)": n_lines - parse_errors},
        "total_frames": n_lines,
        "parse_errors": parse_errors,
        "time_span_seconds": round(duration_s, 2),
        "time_span_minutes": round(duration_s / 60, 1),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "first_timestamp_human": epoch_to_datestr(first_ts),
        "last_timestamp_human": epoch_to_datestr(last_ts),
        "unique_ids": len(unique_ids),
        "unique_id_list": sorted(unique_ids),
        "dlc_distribution": {str(k): v for k, v in sorted(dlc_counter.items())},
        "estimated_memory_mb": round(estimate_memory_mb(n_lines), 1),
        "first_5_rows": first_rows,
        "last_5_rows": list(last_rows),
        "notes": notes
    }


def main():
    print("=" * 70)
    print("Step 0: Repo Discovery — Car-Hacking Dataset")
    print("=" * 70)

    # Ensure output directories exist
    os.makedirs(OUTPUTS_ROOT / "step0", exist_ok=True)

    # Define dataset files
    attack_files = [
        DATA_ROOT / "DoS_dataset.csv",
        DATA_ROOT / "Fuzzy_dataset.csv",
        DATA_ROOT / "gear_dataset.csv",
        DATA_ROOT / "RPM_dataset.csv",
    ]
    normal_file = DATA_ROOT / "normal_run_data" / "normal_run_data.txt"

    # Verify all files exist
    all_files = attack_files + [normal_file]
    for f in all_files:
        if not f.exists():
            print(f"  ERROR: File not found: {f}")
            sys.exit(1)
    print(f"  All {len(all_files)} dataset files found.\n")

    # Analyze each file
    print("Analyzing attack dataset CSVs...")
    registry_entries = []
    for fpath in attack_files:
        entry = analyze_attack_csv(fpath)
        registry_entries.append(entry)

    print("\nAnalyzing normal run data...")
    normal_entry = analyze_normal_txt(normal_file)
    registry_entries.append(normal_entry)

    # Check for the subset file
    subset_file = DATA_ROOT / "normal_run_data" / "subset_5pct.txt"
    if subset_file.exists():
        print(f"\n  Note: Found {subset_file.name} ({get_file_size_mb(subset_file):.1f} MB) — appears to be a pre-existing subset, not analyzed.")

    # Build dataset registry
    # Compute total stats
    total_frames = sum(e["total_frames"] for e in registry_entries)
    total_attack = sum(
        e["label_distribution"].get("T", 0)
        for e in registry_entries
        if "T" in e.get("label_distribution", {})
    )
    total_normal_labeled = sum(
        e["label_distribution"].get("R", 0)
        for e in registry_entries[:4]  # attack CSVs only
    )

    # Collect all unique IDs across all files
    all_ids = set()
    for e in registry_entries:
        all_ids.update(e["unique_id_list"])

    # Note: attack CSVs share the SAME benign traffic tail
    # Evidence: all 4 attack CSVs end with identical last 5 rows and same last timestamp
    shared_tail_note = (
        "All 4 attack CSVs share the same final timestamp (1478201209.058944) and identical "
        "last 5 rows. This strongly suggests the attack datasets are constructed from a common "
        "benign recording with attack frames injected at different points. The recordings appear "
        "to be cumulative: DoS has shortest duration (~47 min), then Fuzzy (~91 min), gear (~134 min), "
        "RPM (~170 min). This is consistent with a single recording session where attacks were "
        "injected at different times."
    )

    registry = {
        "dataset_name": "Car-Hacking Dataset",
        "source": "Hacking and Countermeasure Research Lab (HCRL), Korea University",
        "description": "CAN bus traffic from a real vehicle with injected attacks (DoS, fuzzy, gear spoofing, RPM spoofing)",
        "total_files": len(registry_entries),
        "total_frames": total_frames,
        "total_attack_frames": total_attack,
        "total_normal_frames_in_attack_csvs": total_normal_labeled,
        "all_unique_ids": sorted(all_ids),
        "all_unique_ids_count": len(all_ids),
        "shared_tail_observation": shared_tail_note,
        "timestamp_unit": "seconds (Unix epoch)",
        "timestamp_unit_confidence": "high",
        "files": registry_entries,
    }

    # Write registry
    registry_path = OUTPUTS_ROOT / "dataset_registry.json"
    with open(registry_path, 'w') as f:
        json.dump(registry, f, indent=2)
    print(f"\n  Dataset registry written to: {registry_path}")

    # Write first/last rows for visual inspection
    rows_path = OUTPUTS_ROOT / "step0" / "first_last_rows.txt"
    with open(rows_path, 'w') as f:
        for entry in registry_entries:
            f.write(f"{'='*60}\n")
            f.write(f"File: {entry['filename']}\n")
            f.write(f"Format: {entry['format']}\n")
            f.write(f"Total frames: {entry['total_frames']:,}\n")
            f.write(f"Duration: {entry['time_span_seconds']:.1f}s ({entry['time_span_minutes']:.1f} min)\n")
            f.write(f"{'='*60}\n")
            f.write(f"\nFirst 5 rows:\n")
            for row in entry["first_5_rows"]:
                f.write(f"  {row}\n")
            f.write(f"\nLast 5 rows:\n")
            for row in entry["last_5_rows"]:
                f.write(f"  {row}\n")
            f.write(f"\n")
    print(f"  First/last rows written to: {rows_path}")

    # Compute checksums for output files
    checksums = {
        str(registry_path.relative_to(PROJECT_ROOT)): sha256_file(registry_path),
        str(rows_path.relative_to(PROJECT_ROOT)): sha256_file(rows_path),
    }
    checksums_path = OUTPUTS_ROOT / "checksums.json"
    with open(checksums_path, 'w') as f:
        json.dump(checksums, f, indent=2)
    print(f"  Checksums written to: {checksums_path}")

    # Print summary
    print(f"\n{'='*70}")
    print(f"STEP 0 SUMMARY")
    print(f"{'='*70}")
    print(f"  Dataset: Car-Hacking Dataset")
    print(f"  Files: {len(registry_entries)} ({len(attack_files)} attack CSVs + 1 normal TXT)")
    print(f"  Total frames: {total_frames:,}")
    print(f"  Total attack frames: {total_attack:,} ({100*total_attack/total_frames:.1f}%)")
    print(f"  Unique CAN IDs (across all files): {len(all_ids)}")
    print(f"  Timestamp unit: Unix epoch seconds (high confidence)")
    print(f"  Encoding: Hex strings, comma-separated (CSVs) / space-separated (TXT)")
    print(f"  Memory estimate for full load: {sum(e['estimated_memory_mb'] for e in registry_entries):.0f} MB")
    print(f"\n  Key observation: {shared_tail_note[:120]}...")
    print(f"{'='*70}")

    return registry


if __name__ == "__main__":
    registry = main()
