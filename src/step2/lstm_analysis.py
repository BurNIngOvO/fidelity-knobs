"""
LSTM Consistency Analysis — Compare with Classical Probes
=========================================================

Loads LSTM supplementary results and existing Step 3 results,
computes Spearman rank correlations to verify degradation direction
consistency between LSTM and matched classical probes.

Matching:
    K1 → TimingIDS
    K2 → SequenceIDS
    K4 → PayloadIDS

Usage:
    python src/step2/lstm_analysis.py [--out-dir DIR]

Output:
    lstm_consistency.json in --out-dir (default: a new
    outputs/runs/lstm_analysis_<ts>/ run folder; legacy v1 deep-probe script,
    audit 2026-09-24). Reads the legacy lstm_supplement results and the frozen
    step3_v4 checkpoint.
    (+ printed formatted table)
"""

import argparse
import json
import sys
import io
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUTS = PROJECT_ROOT / "outputs"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# Knob-to-probe matching
KNOB_PROBE_MAP = {
    "1": "timing",      # K1 → TimingIDS
    "2": "sequence",    # K2 → SequenceIDS
    "4": "payload",     # K4 → PayloadIDS
}

KNOB_NAMES = {
    "1": "K1:timing_jitter",
    "2": "K2:id_scheduling",
    "4": "K4:payload_degrad",
}

LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]


def load_lstm_results():
    """Load LSTM experiment results."""
    path = OUTPUTS / "car_hacking" / "lstm_supplement" / "lstm_results.json"
    if not path.exists():
        raise FileNotFoundError(
            f"LSTM results not found at {path}. "
            f"Run lstm_experiment.py first."
        )
    with open(path) as f:
        return json.load(f)


def load_step3_results():
    """Load Step 3 v4 checkpoint results for Car-Hacking.

    Reads the JSONL checkpoint and extracts per-knob, per-level,
    per-attack AUC for the matched classical probes.
    """
    # Try v4 results first, fall back to v3
    ckpt_path = OUTPUTS / "car_hacking" / "step3_v4" / "step3_checkpoint.jsonl"
    if not ckpt_path.exists():
        ckpt_path = OUTPUTS / "car_hacking" / "step3" / "step3_checkpoint.jsonl"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Step 3 checkpoint not found. Tried step3_v4 and step3.")

    records = []
    with open(ckpt_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return records


def extract_classical_curve(records, knob_id_str, baseline_name, attack_name):
    """Extract mean AUC curve for a classical probe from Step 3 records.

    Returns list of (level, mean_auc) tuples sorted by level.
    """
    knob_id = int(knob_id_str)
    level_aucs = {}  # level -> [auc values across seeds]

    for rec in records:
        if rec.get("knob_id") != knob_id:
            continue
        lvl = rec["level"]
        attacks = rec.get("attacks", {})
        if attack_name not in attacks:
            continue
        baselines = attacks[attack_name]
        if baseline_name not in baselines:
            continue
        auc_val = baselines[baseline_name].get("roc_auc")
        if auc_val is None:
            continue
        level_aucs.setdefault(lvl, []).append(auc_val)

    curve = []
    for lvl in sorted(level_aucs.keys()):
        vals = level_aucs[lvl]
        curve.append((lvl, float(np.mean(vals))))

    return curve


def extract_lstm_curve(lstm_results, knob_id_str, attack_name):
    """Extract LSTM mean AUC curve for a knob-attack pair.

    Returns list of (level, mean_auc) tuples sorted by level.
    """
    ablation = lstm_results.get("ablation", {})
    knob_data = ablation.get(knob_id_str, {})

    curve = []
    for level in LEVELS:
        level_key = f"{level:.2f}"
        if level_key not in knob_data:
            continue
        atk_data = knob_data[level_key].get(attack_name, {})
        mean_auc = atk_data.get("mean_auc")
        if mean_auc is not None:
            curve.append((level, mean_auc))

    return curve


def compute_consistency(lstm_curve, classical_curve):
    """Compute Spearman correlation and direction match.

    Returns dict with rho, p_value, direction_match, lstm_delta, classical_delta.
    """
    if len(lstm_curve) < 3 or len(classical_curve) < 3:
        return {
            "rho": None, "p_value": None, "direction_match": None,
            "lstm_delta": None, "classical_delta": None,
            "note": "insufficient data points"
        }

    # Align on common levels
    lstm_dict = dict(lstm_curve)
    classical_dict = dict(classical_curve)
    common_levels = sorted(set(lstm_dict.keys()) & set(classical_dict.keys()))

    if len(common_levels) < 3:
        return {
            "rho": None, "p_value": None, "direction_match": None,
            "lstm_delta": None, "classical_delta": None,
            "note": "fewer than 3 common levels"
        }

    lstm_vals = [lstm_dict[l] for l in common_levels]
    classical_vals = [classical_dict[l] for l in common_levels]

    # Spearman on AUC values (should both decrease with increasing level)
    rho, p_val = spearmanr(lstm_vals, classical_vals)

    # Direction: both decrease from level 0 to max level
    lstm_delta = lstm_vals[-1] - lstm_vals[0]
    classical_delta = classical_vals[-1] - classical_vals[0]
    direction_match = (lstm_delta < -0.01 and classical_delta < -0.01) or \
                      (abs(lstm_delta) <= 0.01 and abs(classical_delta) <= 0.01)

    return {
        "rho": round(float(rho), 4),
        "p_value": round(float(p_val), 4),
        "direction_match": bool(direction_match),
        "lstm_delta": round(float(lstm_delta), 4),
        "classical_delta": round(float(classical_delta), 4),
        "common_levels": common_levels,
        "lstm_auc_curve": lstm_vals,
        "classical_auc_curve": classical_vals,
    }


def main(out_dir=None):
    print("=" * 70)
    print("LSTM Consistency Analysis — Car-Hacking")
    print("=" * 70)

    # Load data
    print("\nLoading LSTM results...")
    lstm_results = load_lstm_results()

    print("Loading Step 3 checkpoint...")
    step3_records = load_step3_results()
    print(f"  {len(step3_records)} checkpoint records loaded")

    # Get attack names from LSTM results
    attack_names = sorted(lstm_results["baseline"].keys())
    print(f"  Attacks: {attack_names}")

    # Compute consistency for each (knob, attack) pair
    consistency = {}

    print(f"\n{'Knob':<22} {'Attack':<8} {'rho':>6} {'p':>8} "
          f"{'LSTM_d':>8} {'Class_d':>8} {'Dir':>5}")
    print("-" * 75)

    for knob_id_str, baseline_name in KNOB_PROBE_MAP.items():
        knob_label = KNOB_NAMES[knob_id_str]
        consistency[knob_id_str] = {}

        for atk_name in attack_names:
            lstm_curve = extract_lstm_curve(lstm_results, knob_id_str, atk_name)
            classical_curve = extract_classical_curve(
                step3_records, knob_id_str, baseline_name, atk_name)

            result = compute_consistency(lstm_curve, classical_curve)
            consistency[knob_id_str][atk_name] = result

            rho = result.get("rho")
            p_val = result.get("p_value")
            lstm_d = result.get("lstm_delta")
            cls_d = result.get("classical_delta")
            dir_match = result.get("direction_match")

            rho_str = f"{rho:.3f}" if rho is not None else "N/A"
            p_str = f"{p_val:.4f}" if p_val is not None else "N/A"
            ld_str = f"{lstm_d:+.4f}" if lstm_d is not None else "N/A"
            cd_str = f"{cls_d:+.4f}" if cls_d is not None else "N/A"
            dir_str = "Y" if dir_match else ("N" if dir_match is not None else "?")

            print(f"{knob_label:<22} {atk_name:<8} {rho_str:>6} {p_str:>8} "
                  f"{ld_str:>8} {cd_str:>8} {dir_str:>5}")

    # Summary statistics
    print(f"\n{'=' * 70}")
    print("Summary:")
    all_rhos = []
    n_dir_match = 0
    n_total = 0
    for knob_id_str in KNOB_PROBE_MAP:
        for atk_name in attack_names:
            r = consistency[knob_id_str][atk_name]
            if r.get("rho") is not None:
                all_rhos.append(r["rho"])
                n_total += 1
                if r.get("direction_match"):
                    n_dir_match += 1

    if all_rhos:
        print(f"  Mean Spearman rho: {np.mean(all_rhos):.3f} "
              f"(range: {min(all_rhos):.3f} to {max(all_rhos):.3f})")
        print(f"  Direction match: {n_dir_match}/{n_total}")
    else:
        print("  No valid comparisons found.")

    # Save
    consistency_path = out_path(default_out_dir("lstm_analysis", out_dir), "lstm_consistency.json")

    output = {
        "knob_probe_mapping": {k: v for k, v in KNOB_PROBE_MAP.items()},
        "attack_names": attack_names,
        "consistency": consistency,
        "summary": {
            "mean_rho": round(float(np.mean(all_rhos)), 4) if all_rhos else None,
            "min_rho": round(float(min(all_rhos)), 4) if all_rhos else None,
            "max_rho": round(float(max(all_rhos)), 4) if all_rhos else None,
            "direction_match_rate": f"{n_dir_match}/{n_total}" if n_total > 0 else None,
        },
    }

    with open(consistency_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved to {consistency_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM consistency analysis (Car-Hacking)")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/lstm_analysis_<ts>/)")
    main(parser.parse_args().out_dir)
