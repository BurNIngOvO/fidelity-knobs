"""
Unknown-ID Diagnostic
=====================

For each dataset, counts how many attack frames contain CAN IDs not present
in the benign training data. Documents per-baseline unknown-ID scoring
mechanisms and flags cases where the unknown-ID mechanism may dominate
detection rather than genuine anomaly detection.

Output (audit 2026-09-24, Phase 1.3): unknown_id_diagnostic.json in the run folder
(--out-dir, default outputs/runs/unknown_id_diagnostic_<ts>/); outputs/paper_figures is frozen.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/unknown_id_diagnostic.py
"""

import sys
import io
import json
import time as time_module
from pathlib import Path

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

import numpy as np

# ---------------------------------------------------------------------------
# Path setup  (same as main.py)
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.utils import load_benign_arrays, load_file_arrays
from step2.main import TRAIN_BENIGN_FRACTION
from step3.utils import (
    clean_json, get_representative_attacks, REPRESENTATIVE_ATTACKS,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)


def get_config(dataset_name):
    if dataset_name == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig()
    elif dataset_name == "mirgu":
        from configs.mirgu import MirguConfig
        return MirguConfig()
    elif dataset_name == "road":
        from configs.road import RoadConfig
        return RoadConfig()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# ---------------------------------------------------------------------------
# Per-baseline unknown-ID scoring mechanisms
# ---------------------------------------------------------------------------
UNKNOWN_ID_MECHANISMS = {
    "TimingIDS": {
        "score": "0.0 (benign-like)",
        "logic": (
            "Initializes all scores to 0.0; only updates scores for IDs in "
            "self.id_stats (learned during fit). Unknown IDs remain at 0.0."
        ),
        "effect": "Unknown IDs are invisible — scored as maximally benign.",
    },
    "SequenceIDS": {
        "score": "floor_score (~1.5× max observed log-score)",
        "logic": (
            "ID transitions involving unknown IDs are out of the transition "
            "matrix range and assigned self.floor_score (max log-score × 1.5)."
        ),
        "effect": "Unknown IDs scored as anomalous via novel-transition penalty.",
    },
    "PayloadIDS": {
        "score": "2040.0 (255 × 8, max possible violation)",
        "logic": (
            "Initializes all scores to 255×8=2040; only overwrites for IDs in "
            "self.id_byte_ranges. Unknown IDs keep the maximum violation score."
        ),
        "effect": "Unknown IDs strongly inflate AUC — scored as maximally anomalous.",
    },
    "HybridIDS": {
        "score": "No explicit handling",
        "logic": (
            "22-dim feature vector from sliding windows. Unknown IDs affect "
            "id_counts and frequency features within the window. Isolation "
            "Forest scores the feature vector directly."
        ),
        "effect": "Unknown IDs influence window features; effect depends on IF model.",
    },
}


def run_diagnostic(out_dir=None):
    out_dir = default_out_dir("unknown_id_diagnostic", out_dir)
    datasets = ["car_hacking", "mirgu", "road"]

    results = {}

    for ds_name in datasets:
        print(f"\n{'='*60}")
        print(f"  Dataset: {ds_name}")
        print(f"{'='*60}")

        t0 = time_module.time()
        config = get_config(ds_name)

        # Load benign training data to get training ID set
        print("  Loading benign data...")
        b_ts, b_ids, b_dlcs, b_pay, b_labels = load_benign_arrays(
            config, max_frames=2_000_000
        )
        n_benign = len(b_ts)
        n_train = int(n_benign * TRAIN_BENIGN_FRACTION)
        train_ids = b_ids[:n_train]
        train_id_set = set(int(x) for x in np.unique(train_ids))
        print(f"  Training frames: {n_train:,}")
        print(f"  Unique training IDs: {len(train_id_set)}")

        # Load representative attack files
        attack_files = config.get_attack_files()
        rep_attacks = get_representative_attacks(config, attack_files)
        print(f"  Representative attacks: {len(rep_attacks)}")

        ds_results = {
            "n_training_frames": n_train,
            "n_unique_training_ids": len(train_id_set),
            "attacks": {},
        }

        for fe in rep_attacks:
            atk_name = fe.attack_type
            print(f"\n    Attack: {atk_name}")

            a_ts, a_ids, a_dlcs, a_pay, a_labels = load_file_arrays(
                config, fe, max_frames=500_000
            )
            n_total = len(a_ts)
            n_attack = int((a_labels == 1).sum())
            n_benign_in_file = int((a_labels == 0).sum())

            # Unknown IDs in the whole file
            unknown_mask = np.array(
                [int(x) not in train_id_set for x in a_ids], dtype=bool
            )
            n_unknown_total = int(unknown_mask.sum())

            # Unknown IDs among attack-labeled frames only
            attack_mask = (a_labels == 1)
            n_unknown_attack = int((unknown_mask & attack_mask).sum())

            pct_unknown_total = (
                100.0 * n_unknown_total / n_total if n_total > 0 else 0.0
            )
            pct_unknown_attack = (
                100.0 * n_unknown_attack / n_attack if n_attack > 0 else 0.0
            )

            # Which unknown IDs appear?
            unknown_ids_in_file = sorted(set(
                int(x) for x, u in zip(a_ids, unknown_mask) if u
            ))

            print(f"      Total frames: {n_total:,}")
            print(f"      Attack frames: {n_attack:,}")
            print(f"      Unknown-ID frames (total): {n_unknown_total:,} "
                  f"({pct_unknown_total:.1f}%)")
            print(f"      Unknown-ID frames (attack only): {n_unknown_attack:,} "
                  f"({pct_unknown_attack:.1f}%)")
            if unknown_ids_in_file:
                display_ids = unknown_ids_in_file[:10]
                suffix = f" ... +{len(unknown_ids_in_file)-10} more" if len(unknown_ids_in_file) > 10 else ""
                print(f"      Unknown IDs: {[hex(x) for x in display_ids]}{suffix}")

            ds_results["attacks"][atk_name] = {
                "total_frames": n_total,
                "attack_frames": n_attack,
                "benign_frames": n_benign_in_file,
                "unknown_id_frames_total": n_unknown_total,
                "unknown_id_frames_attack": n_unknown_attack,
                "pct_unknown_total": round(pct_unknown_total, 2),
                "pct_unknown_attack": round(pct_unknown_attack, 2),
                "n_unique_unknown_ids": len(unknown_ids_in_file),
            }

        dt = time_module.time() - t0
        print(f"\n  Done in {dt:.1f}s")
        results[ds_name] = ds_results

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print(f"\n\n{'='*80}")
    print("  SUMMARY: Unknown-ID Prevalence in Attack Files")
    print(f"{'='*80}")

    print(f"\n  {'Dataset':<14s} {'Attack':<35s} {'Atk frames':>10s} "
          f"{'Unk-ID atk':>10s} {'%':>6s}")
    print(f"  {'─'*14} {'─'*35} {'─'*10} {'─'*10} {'─'*6}")

    for ds_name in datasets:
        if ds_name not in results:
            continue
        for atk_name, atk_data in results[ds_name]["attacks"].items():
            print(f"  {ds_name:<14s} {atk_name:<35s} "
                  f"{atk_data['attack_frames']:>10,d} "
                  f"{atk_data['unknown_id_frames_attack']:>10,d} "
                  f"{atk_data['pct_unknown_attack']:>5.1f}%")

    # ------------------------------------------------------------------
    # Mechanism table
    # ------------------------------------------------------------------
    print(f"\n\n{'='*80}")
    print("  UNKNOWN-ID SCORING MECHANISMS PER BASELINE")
    print(f"{'='*80}")

    for bl_name, info in UNKNOWN_ID_MECHANISMS.items():
        print(f"\n  {bl_name}:")
        print(f"    Score: {info['score']}")
        print(f"    Logic: {info['logic']}")
        print(f"    Effect: {info['effect']}")

    # ------------------------------------------------------------------
    # Flag high-impact cases
    # ------------------------------------------------------------------
    print(f"\n\n{'='*80}")
    print("  HIGH-IMPACT CASES (unknown-ID mechanism may dominate detection)")
    print(f"{'='*80}")

    for ds_name in datasets:
        if ds_name not in results:
            continue
        for atk_name, atk_data in results[ds_name]["attacks"].items():
            pct = atk_data["pct_unknown_attack"]
            if pct > 10.0:
                print(f"\n  {ds_name} / {atk_name}:")
                print(f"    {pct:.1f}% of attack frames use unknown IDs")
                print(f"    → PayloadIDS: scores 2040 (max anomalous) for these frames")
                print(f"    → SequenceIDS: scores floor_score (anomalous) for transitions")
                print(f"    → TimingIDS: scores 0.0 (benign) — attack invisible")
                print(f"    WARNING: High AUC for PayloadIDS/SequenceIDS may reflect unknown-ID")
                print(f"      penalty rather than genuine payload/sequence anomaly detection")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    save_data = {
        "per_dataset": clean_json(results),
        "mechanisms": UNKNOWN_ID_MECHANISMS,
    }
    out_file = out_path(out_dir, "unknown_id_diagnostic.json")
    with open(out_file, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  Results saved to: {out_file}")

    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Unknown-ID prevalence diagnostic")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/unknown_id_diagnostic_<ts>/)")
    a = ap.parse_args()
    run_diagnostic(out_dir=a.out_dir)
