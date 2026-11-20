"""
Per-Attack ROC Curve Pairs: Level 0 vs Level 1
===============================================

For 5 selected (knob, dataset, baseline, attack) cells, re-runs the
ablation at level=0 and level=1 (seed=42), captures raw anomaly scores,
computes ROC curves via sklearn, and plots side-by-side paired curves.

This shows HOW detection degrades (curve collapse vs shift), not just the
AUC delta number.

Outputs (written to the run folder ``--out-dir``, default: a new
outputs/runs/gen_roc_curve_pairs_<timestamp>/; the archived copies under
outputs/paper_figures*/ are frozen — audit 2026-09-24, Phase 1.3):
  - fig15_roc_curve_pairs.{png,pdf}
  - roc_curve_pairs.json

Usage:
    python src/step3/gen_roc_curve_pairs.py [--out-dir DIR]
"""

import json
import sys
import io
import time as time_module
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.main import (
    TimingIDS, TimingKSIDS, TimingGMMIDS,
    SequenceIDS, PayloadIDS, PayloadPercentileIDS,
    HybridIDS, HybridTimingIDS, HybridFrequencyIDS, HybridPayloadIDS,
    TRAIN_BENIGN_FRACTION, WINDOW_SIZE,
    rebase_attack_timestamps,
)
from step2.utils import load_benign_arrays, load_file_arrays

from step3.main import degrade_training_data, score_model
from step3.rng import make_rng, load_profile  # RNG key rules + provenance profiles (audit 2026-09-24)
RNG_PROFILE = "reconstruction"   # seed-42 cells: the archived rule per cell (K1 verified legacy, K2/K4/K5 inferred)
from step3.utils import clean_json, checkpoint_path
from step3.checkpoint import load_checkpoint_file
from step3.constants import (
    PROJECT_ROOT, BASELINE_DISPLAY, KNOB_DISPLAY, DATASET_NAMES,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DPI = 300
SEED = 42

TARGET_CELLS = [
    {"knob": 1, "dataset": "car_hacking", "baseline": "timing_gmm",
     "attack": "DoS",
     "label": "K1 \u00d7 TimingGMMIDS\n(CH, DoS)"},
    {"knob": 4, "dataset": "car_hacking", "baseline": "hybrid_payload",
     "attack": "Fuzzy",
     "label": "K4 \u00d7 HybridPayIDS\n(CH, Fuzzy)"},
    {"knob": 2, "dataset": "car_hacking", "baseline": "sequence",
     "attack": "gear",
     "label": "K2 \u00d7 SequenceIDS\n(CH, Gear)"},
    {"knob": 2, "dataset": "mirgu", "baseline": "hybrid_frequency",
     "attack": "EMS_replay_attack",
     "label": "K2 \u00d7 HybridFreqIDS\n(MI, EMS Replay)"},
    {"knob": 5, "dataset": "car_hacking", "baseline": "hybrid_payload",
     "attack": "DoS",
     "label": "K5 \u00d7 HybridPayIDS\n(CH, DoS)"},
]


def load_config(ds_key):
    if ds_key == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig()
    elif ds_key == "mirgu":
        from configs.mirgu import MirguConfig
        return MirguConfig()
    elif ds_key == "road":
        from configs.road import RoadConfig
        return RoadConfig()
    raise ValueError(f"Unknown dataset: {ds_key}")


def train_single_baseline(baseline_name, train_ts, train_ids, train_pay,
                           seed):
    """Instantiate and train a single IDS baseline (not all 10)."""
    if baseline_name == "timing":
        m = TimingIDS(); m.fit(train_ts, train_ids)
    elif baseline_name == "timing_ks":
        m = TimingKSIDS(); m.fit(train_ts, train_ids)
    elif baseline_name == "timing_gmm":
        m = TimingGMMIDS(); m.fit(train_ts, train_ids)
    elif baseline_name == "sequence":
        m = SequenceIDS(); m.fit(train_ids)
    elif baseline_name == "payload":
        m = PayloadIDS(); m.fit(train_ids, train_pay)
    elif baseline_name == "payload_pct":
        m = PayloadPercentileIDS(); m.fit(train_ids, train_pay)
    elif baseline_name == "hybrid":
        m = HybridIDS(window_size=WINDOW_SIZE, random_state=seed)
        m.fit(train_ts, train_ids, train_pay)
    elif baseline_name == "hybrid_timing":
        m = HybridTimingIDS(window_size=WINDOW_SIZE, random_state=seed)
        m.fit(train_ts, train_ids, train_pay)
    elif baseline_name == "hybrid_frequency":
        m = HybridFrequencyIDS(window_size=WINDOW_SIZE, random_state=seed)
        m.fit(train_ts, train_ids, train_pay)
    elif baseline_name == "hybrid_payload":
        m = HybridPayloadIDS(window_size=WINDOW_SIZE, random_state=seed)
        m.fit(train_ts, train_ids, train_pay)
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")
    return m


def _archived_auc(config, knob_id, level, seed, atk_name, bl_name):
    """roc_auc stored in the archived step3_v4 checkpoint for this cell (last record per key)."""
    try:
        _, records, _ = load_checkpoint_file(checkpoint_path(config, v4=True))
    except Exception:  # noqa: BLE001
        return None
    for rec in reversed(records):
        if rec.get("knob_id") == knob_id and float(rec.get("level")) == float(level) and rec.get("seed") == seed:
            return rec.get("attacks", {}).get(atk_name, {}).get(bl_name, {}).get("roc_auc")
    return None


def compute_roc_for_cell(target):
    """Compute ROC curves at level=0 and level=1 for one cell."""
    knob_id = target["knob"]
    ds_key = target["dataset"]
    bl_name = target["baseline"]
    atk_name = target["attack"]
    label = target["label"]

    print(f"\n  Cell: {label.replace(chr(10), ' ')}")
    print(f"    Knob {knob_id}, {ds_key}, {bl_name}, {atk_name}")

    config = load_config(ds_key)

    # Load benign
    b_ts, b_ids, b_dlcs, b_pay, b_labels = load_benign_arrays(
        config, max_frames=1_000_000)
    n_train = int(len(b_ts) * TRAIN_BENIGN_FRACTION)

    train_ts = b_ts[:n_train]
    train_ids = b_ids[:n_train]
    train_dlcs = b_dlcs[:n_train]
    train_pay = b_pay[:n_train]

    holdout_ts = b_ts[n_train:]
    holdout_ids = b_ids[n_train:]
    holdout_pay = b_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)

    # Load single attack
    attack_files = config.get_attack_files()
    atk_fe = None
    for fe in attack_files:
        if fe.attack_type == atk_name:
            atk_fe = fe
            break
    if atk_fe is None:
        print(f"    ERROR: Attack '{atk_name}' not found")
        return None

    atk_ts, atk_ids, atk_dlcs, atk_pay, atk_labels = load_file_arrays(
        config, atk_fe)

    # Filter labels == -1 (ROAD unlabeled frames)
    valid = atk_labels >= 0
    atk_ts = atk_ts[valid]
    atk_ids = atk_ids[valid]
    atk_pay = atk_pay[valid]
    atk_labels = atk_labels[valid]

    n_attack = int((atk_labels == 1).sum())
    print(f"    {len(b_ts):,} benign, {len(atk_ts):,} attack frames "
          f"({n_attack:,} positive)")

    if n_attack == 0:
        print(f"    ERROR: No positive attack frames")
        return None

    # Build test set
    atk_ts_rebased = rebase_attack_timestamps(holdout_ts, atk_ts, train_ts)
    test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
    test_ids = np.concatenate([holdout_ids, atk_ids])
    test_pay = np.concatenate([holdout_pay, atk_pay])
    test_labels = np.concatenate([holdout_labels, atk_labels])

    results = {}
    for level in [0.0, 1.0]:
        t0 = time_module.time()

        # Degrade training data
        rng = make_rng(SEED, knob_id, level, load_profile(RNG_PROFILE).rule_for(ds_key, knob_id, SEED))
        deg_ts, deg_ids, deg_dlcs, deg_pay = degrade_training_data(
            knob_id, train_ts, train_ids, train_dlcs, train_pay, level, rng)

        # Train single baseline
        np.random.seed(SEED)
        model = train_single_baseline(bl_name, deg_ts, deg_ids, deg_pay, SEED)

        # Score
        scores = score_model(bl_name, model, test_ts, test_ids, test_pay)
        scores = np.nan_to_num(scores, nan=0.0, posinf=1e10, neginf=-1e10)

        # Compute ROC
        fpr, tpr, _ = roc_curve(test_labels, scores)
        auc_val = float(roc_auc_score(test_labels, scores))

        elapsed = time_module.time() - t0
        # D-06 (audit 2026-09-24): show the archived main-grid AUC for the same
        # (knob, level, seed) cell so the RNG-rule match is visible, never assumed.
        archived_auc = _archived_auc(config, knob_id, level, SEED, atk_name, bl_name)
        print(f"    Level {level:.1f}: AUC={auc_val:.4f} ({elapsed:.1f}s)"
              + (f"  archived={archived_auc:.4f}" if archived_auc is not None else "  archived=n/a"))

        results[level] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": auc_val,
            "archived_auc": archived_auc,
            "rng_rule": load_profile(RNG_PROFILE).resolve(ds_key, knob_id, SEED).rule,
        }

    return results


def generate_figure(all_results, out_dir=None):
    """Generate 1×5 ROC curve pairs figure into *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("gen_roc_curve_pairs", out_dir)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "pdf.fonttype": 42,
    })

    n = len(all_results)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4))
    if n == 1:
        axes = [axes]

    for idx, (target, roc_data) in enumerate(all_results):
        ax = axes[idx]

        if roc_data is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12)
            ax.set_title(target["label"], fontsize=9)
            continue

        # Level 0 (blue)
        r0 = roc_data[0.0]
        ax.plot(r0["fpr"], r0["tpr"], color="#1f77b4", lw=1.8,
                label=f'Level 0 (AUC={r0["auc"]:.3f})')

        # Level 1 (red)
        r1 = roc_data[1.0]
        ax.plot(r1["fpr"], r1["tpr"], color="#d62728", lw=1.8,
                label=f'Level 1 (AUC={r1["auc"]:.3f})')

        # Diagonal
        ax.plot([0, 1], [0, 1], "--", color="#999999", lw=0.8, alpha=0.7)

        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel("FPR")
        if idx == 0:
            ax.set_ylabel("TPR")
        ax.set_title(target["label"], fontsize=9, pad=6)
        ax.legend(loc="lower right", framealpha=0.9)
        ax.grid(True, alpha=0.2)

    fig.suptitle("ROC Curve Degradation: Level 0 vs Level 1",
                 fontsize=13, fontweight="bold", y=1.02)

    for ext in ("png", "pdf"):
        path = out_path(out_dir, f"fig15_roc_curve_pairs.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
        print(f"  Saved {path}")
    plt.close(fig)


def save_json(all_results, out_dir=None):
    """Save ROC data to JSON (FPR/TPR as lists) under *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("gen_roc_curve_pairs", out_dir)
    out = {}
    for target, roc_data in all_results:
        key = f"K{target['knob']}_{target['dataset']}_{target['baseline']}_{target['attack']}"
        if roc_data is None:
            out[key] = None
            continue
        cell = {}
        for level, data in roc_data.items():
            cell[str(level)] = {
                "fpr": data["fpr"].tolist(),
                "tpr": data["tpr"].tolist(),
                "auc": data["auc"],
            }
        out[key] = cell

    _res = load_profile(RNG_PROFILE)
    out["_metadata"] = {"seed": SEED, "rng_profile": _res.name,
                        "rng_rules": {f"{t['dataset']}|K{t['knob']}|{t['baseline']}": _res.resolve(t["dataset"], t["knob"], SEED).__dict__
                                      for t in TARGET_CELLS}}
    path = out_path(out_dir, "roc_curve_pairs.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Saved {path}")


def main(out_dir=None):
    """Re-run the five ROC cells; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    print("=" * 60)
    print("  ROC Curve Pairs Generator (Level 0 vs Level 1)")
    print("=" * 60)
    out_dir = default_out_dir("gen_roc_curve_pairs", out_dir)

    all_results = []
    # Group cells by dataset to avoid reloading benign data
    for target in TARGET_CELLS:
        roc_data = compute_roc_for_cell(target)
        all_results.append((target, roc_data))

    print("\nGenerating figure...")
    generate_figure(all_results, out_dir=out_dir)
    save_json(all_results, out_dir=out_dir)
    print("\nDone.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="ROC curve pairs, level 0 vs 1 (writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/gen_roc_curve_pairs_<ts>/)")
    ap.add_argument("--rng-profile", default=RNG_PROFILE, help="operator RNG rule profile: legacy (int(level*100), archived first-five-seed rows), current (round(level*10000)), reconstruction (per-cell archived rule with evidence) or a profile JSON path")
    _a = ap.parse_args()
    RNG_PROFILE = _a.rng_profile
    main(out_dir=_a.out_dir)
