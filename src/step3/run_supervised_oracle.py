"""
Supervised oracle sanity check for the deep-probe floor on CAN-MIRGU / ROAD
===========================================================================

The unsupervised deep probes (LSTM-AE, Transformer-AE, Transformer-NF) sit at AUC0 < 0.55 on
CAN-MIRGU and ROAD. Two readings are possible: (a) the probes are unsuited to those datasets,
or (b) the frame features / labels / attack alignment are broken. A supervised oracle on the SAME
11-feature frame representation (plus 32-frame rolling context) separates them: if the oracle is
clearly above chance, (b) is ruled out and the floor is a probe-competence fact; if the oracle is
also ≈ 0.5, the representation or labels must be inspected.

Protocol: for every representative attack file, a chronological 50/50 split of the labelled frames;
logistic regression and a histogram gradient-boosting classifier trained on the first half, AUC on
the second half. Car-Hacking is the positive control. Diagnostic only — never a detection result.

Output: supervised_oracle_check.json in the run folder (--out-dir, default
outputs/runs/run_supervised_oracle_<ts>/; audit 2026-09-24, Phase 1.3 -- the archived
outputs/reviewer/04_deep_probes copy is never touched).
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.lstm_ids import LSTMIDS                                # noqa: E402
from step2.utils import load_file_arrays                          # noqa: E402
from step3.utils import get_representative_attacks                # noqa: E402
from step3.constants import DATASET_NAMES                         # noqa: E402
from core.paths import default_out_dir, out_path                  # noqa: E402  (audit 2026-09-24, Phase 1.3)

MAX_FRAMES = 600_000
WINDOW = 32


def load_config(ds):
    if ds == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig()
    if ds == "mirgu":
        from configs.mirgu import MirguConfig
        return MirguConfig()
    from configs.road import RoadConfig
    return RoadConfig()


def frame_features(ts, ids, pay):
    """Same 11 per-frame features as the deep probes + rolling mean/std over 32 frames."""
    fe = LSTMIDS()
    iats = np.zeros(len(ts)); iats[1:] = np.clip(np.diff(ts), 0, None)
    log_iats = np.log(iats + 1e-6)
    fe.iat_mean, fe.iat_std, fe.max_id = float(log_iats.mean()), float(log_iats.std()), int(ids.max())
    x = fe._extract_features(ts, ids, pay).astype(np.float64)
    cs = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    cs2 = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x ** 2]), axis=0)
    n = len(x); idx = np.arange(n); lo = np.maximum(idx - WINDOW + 1, 0); cnt = (idx - lo + 1)[:, None]
    mean = (cs[idx + 1] - cs[lo]) / cnt
    var = np.clip((cs2[idx + 1] - cs2[lo]) / cnt - mean ** 2, 0, None)
    return np.hstack([x, mean, np.sqrt(var)])


def main(out_dir=None):
    out_dir = default_out_dir("run_supervised_oracle", out_dir)
    out_file = out_path(out_dir, "supervised_oracle_check.json")
    out = {"_note": "diagnostic only; chronological 50/50 split within each attack file; AUC on the second half",
           "datasets": {}}
    for ds in ["car_hacking", "mirgu", "road"]:
        cfg = load_config(ds)
        out["datasets"][ds] = {}
        for fe in get_representative_attacks(cfg, cfg.get_attack_files()):
            ts, ids, _, pay, lab = load_file_arrays(cfg, fe, max_frames=MAX_FRAMES)
            k = lab >= 0
            ts, ids, pay, lab = ts[k], ids[k], pay[k], lab[k]
            if (lab == 1).sum() < 200:
                continue
            X = frame_features(ts, ids, pay)
            h = len(X) // 2
            Xtr, ytr, Xte, yte = X[:h], lab[:h], X[h:], lab[h:]
            if ytr.min() == ytr.max() or yte.min() == yte.max():
                out["datasets"][ds][fe.attack_type] = {"note": "one class only in a half; skipped"}
                continue
            res = {"n_train": int(h), "n_test": int(len(X) - h), "attack_frac_test": float(yte.mean())}
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            lr.fit(Xtr, ytr); res["auc_logreg"] = float(roc_auc_score(yte, lr.predict_proba(Xte)[:, 1]))
            gb = HistGradientBoostingClassifier(max_iter=200, random_state=42)
            gb.fit(Xtr, ytr); res["auc_hgb"] = float(roc_auc_score(yte, gb.predict_proba(Xte)[:, 1]))
            out["datasets"][ds][fe.attack_type] = res
            print(f"  {DATASET_NAMES[ds]:12s} {fe.attack_type:30s} logreg {res['auc_logreg']:.3f}  hgb {res['auc_hgb']:.3f}")
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved {out_file}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Supervised oracle sanity check for the deep-probe floor")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/run_supervised_oracle_<ts>/)")
    a = ap.parse_args()
    main(out_dir=a.out_dir)
