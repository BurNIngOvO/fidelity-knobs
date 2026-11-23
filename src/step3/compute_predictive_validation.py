"""Predictive validation of the CDA framework (ported 2026-09-24, audit D-01 / MG-14).

Verbatim port of outputs/_entry13_predictive_validation.py (the producer of the archived
outputs/paper_figures/predictive_validation_metrics.json, 2026-06-23). Only path resolution,
the output destination (a run folder) and a --check mode were added; every computation is
unchanged. `python compute_predictive_validation.py --check` recomputes and compares with
the archived JSON without writing.

Original header:
Entry 13 — Predictive validation of CDA framework (user-requested, no-prose run).

Plan: hold out HybridFrequencyIDS + PayloadPercentileIDS. Fit a simple model
from (probe-architecture features, knob, dataset, level) -> predicted ΔAUC
using the remaining 8 probes. Evaluate MAE on the 2 held-out probes.

Input : outputs/{dataset}/step3_v4/step3_results.json  degradation_curves
Output: stdout only (summary tables + MAE stratifications)

Model: linear regression with probe × knob interaction features. If MAE > 0.10,
also try gradient boosted trees.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from core.paths import default_out_dir, out_path, OUTPUTS_ROOT  # noqa: E402

# Dataset registry
DATASETS = {
    "car_hacking": str(OUTPUTS_ROOT / "car_hacking" / "step3_v4" / "step3_results.json"),
    "mirgu":       str(OUTPUTS_ROOT / "mirgu" / "step3_v4" / "step3_results.json"),
    "road":        str(OUTPUTS_ROOT / "road" / "step3_v4" / "step3_results.json"),
}

# Probe architecture features: 4 binary flags.
# uses_timing: has timing features in its feature space
# uses_sequence: has sequence / ID-frequency features
# uses_payload: has payload / byte-value features
# is_hybrid: is a hybrid-architecture probe (full hybrid or hybrid-subset)
PROBE_FEATURES = {
    "timing":           {"t": 1, "s": 0, "p": 0, "h": 0},
    "sequence":         {"t": 0, "s": 1, "p": 0, "h": 0},
    "payload":          {"t": 0, "s": 0, "p": 1, "h": 0},
    "hybrid":           {"t": 1, "s": 1, "p": 1, "h": 1},
    "hybrid_timing":    {"t": 1, "s": 0, "p": 0, "h": 1},
    "hybrid_frequency": {"t": 0, "s": 1, "p": 0, "h": 1},  # HELD OUT
    "hybrid_payload":   {"t": 0, "s": 0, "p": 1, "h": 1},
    "payload_pct":      {"t": 0, "s": 0, "p": 1, "h": 0},  # HELD OUT
    "timing_ks":        {"t": 1, "s": 0, "p": 0, "h": 0},
    "timing_gmm":       {"t": 1, "s": 0, "p": 0, "h": 0},
}
HELD_OUT = {"hybrid_frequency", "payload_pct"}
PROBES = list(PROBE_FEATURES.keys())

# Knob names in degradation_curves keys
KNOBS = {
    1: "knob_1_timing_jitter",
    2: "knob_2_id_scheduling_permutation",
    3: "knob_3_burst_ablation",
    4: "knob_4_payload_degradation",
    5: "knob_5_cross_signal_decorrelation",
}
LEVELS = [0.25, 0.5, 0.75, 1.0]  # exclude 0.0 (ΔAUC = 0 by definition)


def load_cells():
    """Yield (dataset, probe, knob_id, level, delta_auc) rows."""
    for ds, path in DATASETS.items():
        r = json.load(open(path))
        curves = r["degradation_curves"]
        for knob_id, kname in KNOBS.items():
            if kname not in curves:
                continue  # K3 inapplicable on CH
            for probe in PROBES:
                if probe not in curves[kname]:
                    continue
                pts = {p["level"]: p["mean"] for p in curves[kname][probe]}
                if 0.0 not in pts:
                    continue
                auc0 = pts[0.0]
                for lvl in LEVELS:
                    if lvl not in pts:
                        continue
                    delta = pts[lvl] - auc0
                    yield ds, probe, knob_id, lvl, delta


def build_features(rows):
    """Feature matrix X and target y from (ds, probe, k, level, delta) rows.

    Features (33 total):
      - probe base (4):      t, s, p, h
      - knob one-hot (5):    K1..K5
      - dataset one-hot (3): CH, MI, RD
      - level (1):           continuous
      - probe×knob interaction (20): t×K1, t×K2,..., h×K5
    """
    dsi = {"car_hacking": 0, "mirgu": 1, "road": 2}
    X, y = [], []
    for ds, probe, k, lvl, delta in rows:
        pf = PROBE_FEATURES[probe]
        pbase = [pf["t"], pf["s"], pf["p"], pf["h"]]
        konehot = [1.0 if k == ki else 0.0 for ki in [1, 2, 3, 4, 5]]
        dsonehot = [1.0 if dsi[ds] == i else 0.0 for i in range(3)]
        interact = []
        for pi in pbase:
            for ki in konehot:
                interact.append(pi * ki)
        X.append(pbase + konehot + dsonehot + [lvl] + interact)
        y.append(delta)
    return np.array(X), np.array(y)


def linreg_fit_predict(X_train, y_train, X_test):
    """Ordinary least-squares with ridge regularisation (alpha=1e-3)."""
    alpha = 1e-3
    n, d = X_train.shape
    A = X_train.T @ X_train + alpha * np.eye(d)
    b = X_train.T @ y_train
    w = np.linalg.solve(A, b)
    return X_test @ w, w


def summarise_mae(probe_rows, y_true, y_pred, label):
    """MAE overall + stratified by level, dataset, knob."""
    err = np.abs(y_true - y_pred)
    mae = err.mean()
    print(f"\n=== {label}: MAE = {mae:.4f} over {len(err)} cells ===")

    # by level
    by_level = {}
    for (_, _, _, lvl, _), e in zip(probe_rows, err):
        by_level.setdefault(lvl, []).append(e)
    print(f"  by level L:   " + "  ".join(
        f"L={lvl}: {np.mean(es):.4f}" for lvl, es in sorted(by_level.items())))

    # by dataset
    by_ds = {}
    for (ds, _, _, _, _), e in zip(probe_rows, err):
        by_ds.setdefault(ds, []).append(e)
    print(f"  by dataset:   " + "  ".join(
        f"{ds}: {np.mean(es):.4f} (n={len(es)})" for ds, es in sorted(by_ds.items())))

    # by knob
    by_knob = {}
    for (_, _, k, _, _), e in zip(probe_rows, err):
        by_knob.setdefault(k, []).append(e)
    print(f"  by knob:      " + "  ".join(
        f"K{k}: {np.mean(es):.4f} (n={len(es)})" for k, es in sorted(by_knob.items())))

    # by probe
    by_probe = {}
    for (_, p, _, _, _), e in zip(probe_rows, err):
        by_probe.setdefault(p, []).append(e)
    print(f"  by probe:     " + "  ".join(
        f"{p}: {np.mean(es):.4f} (n={len(es)})" for p, es in sorted(by_probe.items())))

    return mae


def _mae_matches_archive(current, archived):
    if type(current) is not float or type(archived) is not float:
        return False
    if not math.isfinite(current) or not math.isfinite(archived):
        return False
    # Run 44679734864 differed by at most three adjacent binary64 values.
    boundary = archived
    for _ in range(3):
        boundary = math.nextafter(boundary, current)
    return boundary == current and f"{current:.4f}" == f"{archived:.4f}"


def _metrics_match_archive(current, archived):
    if not isinstance(archived, dict) or current.keys() != archived.keys():
        return False
    if type(archived["n_held_out"]) is not int or current["n_held_out"] != archived["n_held_out"]:
        return False
    for field in ("overall_mae", "held_out_mae", "in_sample_mae"):
        if not _mae_matches_archive(current[field], archived[field]):
            return False
    expected_knobs = archived["per_knob"]
    if not isinstance(expected_knobs, dict) or current["per_knob"].keys() != expected_knobs.keys():
        return False
    for knob, row in current["per_knob"].items():
        expected = expected_knobs[knob]
        if not isinstance(expected, dict) or row.keys() != expected.keys():
            return False
        if type(expected["n"]) is not int or row["n"] != expected["n"]:
            return False
        if not _mae_matches_archive(row["mae"], expected["mae"]):
            return False
    return True


def main(out_dir=None, check=False):
    all_rows = list(load_cells())
    train_rows = [r for r in all_rows if r[1] not in HELD_OUT]
    test_rows = [r for r in all_rows if r[1] in HELD_OUT]
    print(f"Train: {len(train_rows)} cells from 8 probes")
    print(f"Test:  {len(test_rows)} cells from 2 held-out probes")
    print(f"  test probes: {HELD_OUT}")

    X_train, y_train = build_features(train_rows)
    X_test, y_test = build_features(test_rows)

    # Sanity — training set MAE (in-sample):
    y_train_pred, w = linreg_fit_predict(X_train, y_train, X_train)
    train_mae = np.mean(np.abs(y_train - y_train_pred))
    print(f"\nIn-sample (training) MAE: {train_mae:.4f} — for reference only")

    # Held-out test MAE:
    y_test_pred, _ = linreg_fit_predict(X_train, y_train, X_test)
    overall = summarise_mae(test_rows, y_test, y_test_pred, "LinReg held-out")

    # Also report per-held-out-probe details:
    print("\n=== Per-held-out-probe predicted vs observed ΔAUC (sample) ===")
    for probe in sorted(HELD_OUT):
        print(f"\n  {probe}:")
        for ds in ["car_hacking", "mirgu", "road"]:
            for k in [1, 2, 3, 4, 5]:
                for lvl in LEVELS:
                    for i, (r_ds, r_p, r_k, r_l, _) in enumerate(test_rows):
                        if r_ds == ds and r_p == probe and r_k == k and r_l == lvl:
                            obs = y_test[i]
                            pred = y_test_pred[i]
                            if abs(obs) > 0.05 or abs(pred) > 0.05 or lvl == 1.0:
                                print(f"    {ds:11s} K{k} L={lvl}:  obs={obs:+.4f}  pred={pred:+.4f}  |err|={abs(obs-pred):.4f}")

    # If MAE > 0.10, also try gradient boosting
    if overall > 0.10:
        print("\n=== LinReg MAE > 0.10; trying gradient boosting ===")
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            gbr = GradientBoostingRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
            )
            gbr.fit(X_train, y_train)
            y_test_pred_gb = gbr.predict(X_test)
            summarise_mae(test_rows, y_test, y_test_pred_gb, "GBR held-out")
        except Exception as e:
            print(f"  GBR failed: {e}")

    # Dump headline metrics for downstream verification.
    # Captures the same MAE values printed above; per-knob breakdown matches
    # tab:predictive-mae in the manuscript.
    held_out_err = np.abs(y_test - y_test_pred)
    per_knob = {}
    for k in sorted({r[2] for r in test_rows}):
        idxs = [i for i, r in enumerate(test_rows) if r[2] == k]
        if not idxs:
            continue
        per_knob[f"K{k}"] = {
            "mae": float(np.mean(held_out_err[idxs])),
            "n": len(idxs),
        }

    metrics = {
        "overall_mae": float(overall),
        "held_out_mae": float(overall),
        "in_sample_mae": float(train_mae),
        "n_held_out": int(len(test_rows)),
        "per_knob": per_knob,
    }
    if check:
        archived_path = OUTPUTS_ROOT / "paper_figures" / "predictive_validation_metrics.json"
        archived = json.load(open(archived_path))
        matches = _metrics_match_archive(metrics, archived)
        status = "DIFFERENT"
        if matches:
            status = "IDENTICAL" if metrics == archived else "MATCH (within 3 ULP and same 4-decimal MAE)"
        print(f"\nCHECK against {archived_path}: {status}")
        if not matches:
            print(json.dumps({"recomputed": metrics, "archived": archived}, indent=1))
        print("\n=== End ===")
        return matches
    out_file = out_path(default_out_dir("compute_predictive_validation", out_dir),
                        "predictive_validation_metrics.json")
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics to {out_file}")

    print("\n=== End ===")
    return metrics


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Predictive validation MAE (archived DR curves -> run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/compute_predictive_validation_<ts>/)")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the archived JSON; write nothing")
    a = ap.parse_args()
    ok = main(out_dir=a.out_dir, check=a.check)
    if a.check:
        sys.exit(0 if ok else 1)
