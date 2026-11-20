"""Path-based JSONL checkpoint helpers (code audit 2026-09-24, plan v2 Phases 1.3-1.4).

``step3.utils`` keeps the historical config-based API (``load_checkpoint``, ``append_checkpoint``,
``merge_seed_checkpoints``) as thin wrappers around these functions so that runs can target an
explicit run directory instead of the archived ``outputs/<ds>/step3_v4`` folder.

Record key: ``(knob_id, level, seed, attack_hash)``. Duplicate rows with byte-identical result
fields are tolerated (last record wins in loaders, as in the archive: 223 rows / 200 keys on
Car-Hacking); divergent duplicates are an error and are never written.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from step3.utils import clean_json  # numpy-safe serialisation (single implementation, V-02)

# Fields whose values define the scientific content of a row. Runtime metadata (elapsed_s) and
# provenance labels are excluded from the identical/divergent decision.
RESULT_FIELDS = ("attacks", "attacks_unrounded")


def record_key(rec: dict) -> tuple:
    return (rec.get("knob_id"), rec.get("level"), rec.get("seed"), rec.get("attack_hash"))


def _same_results(a: dict, b: dict) -> bool:
    return all(a.get(f) == b.get(f) for f in RESULT_FIELDS)


def load_checkpoint_file(path) -> tuple:
    """Return ``(done_keys, records, stats)`` for a JSONL checkpoint path (missing file -> empty)."""
    path = Path(path)
    done_keys, records, seen = set(), [], {}
    n_malformed = 0
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    n_malformed += 1
                    print(f"  WARNING: Skipping malformed checkpoint line {line_no} in {path.name}: {e}")
                    continue
                key = record_key(rec)
                if key in seen and not _same_results(seen[key], rec):
                    raise ValueError(
                        f"Duplicate checkpoint key {key} with divergent result fields "
                        f"at {path}:{line_no}; attacks/attacks_unrounded must agree")
                seen[key] = rec
                done_keys.add(key)
                records.append(rec)
    stats = {"path": str(path), "n_rows": len(records), "n_unique_keys": len(done_keys),
             "n_duplicate_rows": len(records) - len(done_keys), "n_malformed": n_malformed}
    if stats["n_duplicate_rows"]:
        print(f"  NOTE: {path.name}: {stats['n_rows']} rows / {stats['n_unique_keys']} unique keys "
              f"({stats['n_duplicate_rows']} duplicate rows; last record per key wins)")
    return done_keys, records, stats


def append_checkpoint_file(path, record: dict) -> bool:
    """Append one record; identical duplicate -> warn and skip (False); divergent -> ValueError."""
    path = Path(path)
    cleaned = clean_json(record)
    new_key = record_key(cleaned)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record_key(existing) != new_key:
                    continue
                if _same_results(existing, cleaned):
                    sys.stderr.write(f"WARNING: duplicate checkpoint key {new_key} "
                                     f"with identical metrics; skipping\n")
                    return False
                raise ValueError(
                    f"Duplicate checkpoint key {new_key} with divergent metrics: "
                    f"existing={existing.get('attacks')!r}, new={cleaned.get('attacks')!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(cleaned) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return True


def merge_seed_checkpoint_files(main_path, seed_paths, delete_seed_files: bool = True) -> dict:
    """Merge per-seed checkpoint files into ``main_path`` atomically.

    The whole batch is validated first: a seed row whose key already exists in the main file (or
    in an earlier seed file) must carry identical result fields, otherwise nothing is written,
    no seed file is deleted and ``ValueError`` lists the conflicting keys. The merged file is
    written to a temporary sibling, fsynced and moved into place with ``os.replace``; only then
    are the seed files removed.
    """
    main_path = Path(main_path)
    seed_paths = [Path(p) for p in seed_paths]
    main_lines, seen = [], {}
    if main_path.exists():
        with open(main_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                seen[record_key(rec)] = rec
                main_lines.append(s)
    new_lines, conflicts, n_identical = [], [], 0
    for sp in seed_paths:
        if not sp.exists():
            continue
        with open(sp, "r", encoding="utf-8") as sf:
            for line in sf:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                k = record_key(rec)
                if k in seen:
                    if _same_results(seen[k], rec):
                        n_identical += 1
                    else:
                        conflicts.append({"key": k, "seed_file": sp.name})
                else:
                    seen[k] = rec
                    new_lines.append(s)
    if conflicts:
        raise ValueError(f"{len(conflicts)} divergent checkpoint row(s) between seed files and "
                         f"{main_path.name}; nothing merged, seed files kept: {conflicts[:5]}")
    if new_lines:
        tmp = main_path.with_name(main_path.name + ".tmp")
        main_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            for s in main_lines + new_lines:
                f.write(s + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, main_path)
    if delete_seed_files:
        for sp in seed_paths:
            if sp.exists():
                sp.unlink()
    return {"n_merged": len(new_lines), "n_identical_skipped": n_identical,
            "n_seed_files": sum(1 for sp in seed_paths), "main": str(main_path)}


def compare_records(new: dict, ref: dict) -> dict:
    """Compare every stored metric of two records with the same key (values as stored, 4 dp)."""
    n_values = n_equal = 0
    mismatches = []
    ref_attacks = ref.get("attacks", {})
    for atk, probes in new.get("attacks", {}).items():
        if atk.startswith("_"):
            continue
        for probe, metrics in probes.items():
            if probe.startswith("_") or not isinstance(metrics, dict):
                continue
            for metric, value in metrics.items():
                n_values += 1
                ref_value = ref_attacks.get(atk, {}).get(probe, {}).get(metric, "<missing>")
                if ref_value == value:
                    n_equal += 1
                else:
                    mismatches.append({"attack": atk, "probe": probe, "metric": metric,
                                       "new": value, "reference": ref_value})
    return {"key": list(record_key(new)), "n_values": n_values, "n_equal": n_equal,
            "identical": n_values > 0 and n_equal == n_values, "mismatches": mismatches}
