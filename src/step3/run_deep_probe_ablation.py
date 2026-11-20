"""
Deep-Probe Knob Ablation — Transformer (and LSTM) generalisability runner
=========================================================================

Generalises ``run_lstm_ablation.py`` to any deep probe exposing the
``fit(ts, ids, pay)`` / ``score(ts, ids, pay)`` interface. Added for the TVT
revision (reviewer R1-5). The LSTM result files produced by
``run_lstm_ablation.py`` are left untouched: this runner writes
``deep_probe_{model}{tag}_checkpoint.jsonl`` / ``..._results.json`` to the run
folder (``--out-dir``, default ``outputs/runs/run_deep_probe_ablation_<ts>/<dataset>/``;
audit 2026-09-24, Phase 1.3). ``--resume-from DIR`` reuses DIR's checkpoint rows;
the archived outputs/reviewer/04_deep_probes campaign is never written to.

Grid (default): K1 (timing) and K4 (payload) x 5 levels x 5 seeds, matching the
published LSTM ablation so the two deep probes are directly comparable. Any
knob applicable to the dataset can be requested with ``--knobs``.

Modes
-----
  default   full grid on one dataset
  --pilot   level 0 only (floor-effect check, mirrors the LSTM Phase-1 pilot)
  --smoke   tiny configuration on a scratch tag; verifies the pipeline end to
            end in a couple of minutes without touching real outputs

Usage
-----
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/run_deep_probe_ablation.py --model transformer --dataset car_hacking
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/run_deep_probe_ablation.py --model transformer --dataset mirgu --pilot
"""

import argparse
import io
import json
import platform
import sys
import time as time_module
import warnings
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.lstm_ids import LSTMIDS                      # noqa: E402
from step2.transformer_ids import TransformerIDS, TransformerPredictorIDS  # noqa: E402
from step2.main import (                                # noqa: E402
    evaluate_scores, TRAIN_BENIGN_FRACTION, rebase_attack_timestamps,
)
from step2.utils import load_benign_arrays, load_file_arrays  # noqa: E402
from step3.main import degrade_training_data            # noqa: E402
from step3.rng import make_rng, load_profile  # RNG key rules + provenance profiles (audit 2026-09-24)
from step3.utils import (                               # noqa: E402
    step3_output_dir, get_representative_attacks, clean_json,
)
from step3.constants import (                           # noqa: E402
    DEFAULT_LEVELS, KNOB_NAMES, KNOB_APPLICABILITY, REVIEWER_ROOT, NEAR_RANDOM_THRESHOLD,
)
from core.paths import default_out_dir, out_path       # noqa: E402  (audit 2026-09-24, Phase 1.3)

DEFAULT_SEEDS = [42, 123, 456, 789, 1024]      # same 5 seeds as the LSTM ablation
DEEP_COMMON = dict(window_size=32, n_epochs=30, lr=1e-3, batch_size=256,
                   max_train_frames=200_000, max_train_windows=12_500)
MODEL_SPECIFIC = {
    "lstm": dict(hidden_dim=64),
    "transformer": dict(d_model=64, n_heads=4, n_layers=2, dim_ff=128, dropout=0.1),
    "transformer_nf": dict(d_model=64, n_heads=4, n_layers=2, dim_ff=128, dropout=0.1),
}
MODEL_CLASSES = {"lstm": LSTMIDS, "transformer": TransformerIDS,
                 "transformer_nf": TransformerPredictorIDS}
FLOOR_AUC = 0.60      # LSTM pilot criterion: mean AUC0 below this = floor effect


def load_config(ds_key):
    if ds_key == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig()
    if ds_key == "mirgu":
        from configs.mirgu import MirguConfig
        return MirguConfig()
    if ds_key == "road":
        from configs.road import RoadConfig
        return RoadConfig()
    raise ValueError(ds_key)


def build_model(name, seed, overrides):
    cfg = dict(DEEP_COMMON)
    cfg.update(MODEL_SPECIFIC[name])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if name not in MODEL_CLASSES:
        raise ValueError(name)
    return MODEL_CLASSES[name](seed=seed, **cfg), cfg


def set_all_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def n_params(model_obj):
    if hasattr(model_obj, "n_parameters"):
        return model_obj.n_parameters()
    if getattr(model_obj, "model", None) is not None:
        return int(sum(p.numel() for p in model_obj.model.parameters()))
    return None


def main():
    ap = argparse.ArgumentParser(description="Deep-probe knob ablation")
    ap.add_argument("--model", default="transformer", choices=list(MODEL_SPECIFIC))
    ap.add_argument("--dataset", default="car_hacking", choices=["car_hacking", "mirgu", "road"])
    ap.add_argument("--knobs", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--levels", type=float, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train-frames", type=int, default=None)
    ap.add_argument("--pilot", action="store_true", help="level 0 only (floor-effect check)")
    ap.add_argument("--smoke", action="store_true", help="tiny scratch run")
    ap.add_argument("--tag", default="", help="suffix for output filenames")
    ap.add_argument("--sampling", default="windows", choices=["windows", "frames"],
                    help="training-window construction: 'windows' (contiguous stream, "
                         "subsample windows; default) or 'frames' (legacy frame subsampling, "
                         "superseded 2026-09-02 — provenance runs only)")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: new outputs/runs/run_deep_probe_ablation_<ts>/<dataset>/)")
    ap.add_argument("--resume-from", default=None,
                    help="directory whose deep_probe_<model><tag>_checkpoint.jsonl is reused (default: fresh run)")
    ap.add_argument("--rng-profile", default="current", help="operator RNG rule profile: legacy (int(level*100), archived first-five-seed rows), current (round(level*10000)), reconstruction (per-cell archived rule with evidence) or a profile JSON path")
    args = ap.parse_args()

    knobs = [k for k in args.knobs if args.dataset in KNOB_APPLICABILITY[k]]
    dropped = sorted(set(args.knobs) - set(knobs))
    levels = args.levels or list(DEFAULT_LEVELS)
    seeds = args.seeds or list(DEFAULT_SEEDS)
    overrides = {"n_epochs": args.epochs, "max_train_frames": args.max_train_frames,
                 "sampling": args.sampling}
    tag = args.tag
    if args.sampling == "frames" and not tag:
        tag = "_legacyframes"
    attack_frame_cap = None
    if args.pilot:
        levels = [0.0]
        tag = tag or "_pilot"
    if args.smoke:
        levels = [0.0, 1.0]
        seeds = seeds[:1]
        overrides = {"n_epochs": 1, "max_train_frames": 20_000}
        tag = "_smoke"
        attack_frame_cap = 200_000

    config = load_config(args.dataset)
    out_dir = default_out_dir("run_deep_probe_ablation", args.out_dir, dataset=args.dataset)
    stem = f"deep_probe_{args.model}{tag}"
    checkpoint_path = out_path(out_dir, f"{stem}_checkpoint.jsonl")
    results_path = out_path(out_dir, f"{stem}_results.json")
    resume_ck = Path(args.resume_from) / checkpoint_path.name if args.resume_from else None

    print("=" * 70)
    print(f"Deep-probe ablation — {args.model} on {config.display_name}")
    print(f"  Knobs: {knobs} {'(dropped, not applicable: %s)' % dropped if dropped else ''}")
    print(f"  Levels: {levels}\n  Seeds: {seeds}\n  Overrides: {overrides}\n  Sampling: {args.sampling}")
    print(f"  Output: {results_path}")
    print("=" * 70)

    done_keys, done_records = set(), []
    if resume_ck is not None and resume_ck.exists():          # resume only when asked
        with open(resume_ck, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    done_keys.add((rec["knob"], float(rec["level"]), rec["seed"]))
                    done_records.append(rec)
        print(f"  Checkpoint: {len(done_keys)} combos already completed")

    print("\n  Loading benign data...")
    b_ts, b_ids, b_dlcs, b_pay, _ = load_benign_arrays(config, max_frames=1_000_000)
    n_train = int(len(b_ts) * TRAIN_BENIGN_FRACTION)
    train_ts, train_ids, train_dlcs, train_pay = (b_ts[:n_train], b_ids[:n_train],
                                                  b_dlcs[:n_train], b_pay[:n_train])
    holdout_ts, holdout_ids, holdout_pay = b_ts[n_train:], b_ids[n_train:], b_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)
    print(f"    {len(b_ts):,} benign frames -> train {n_train:,} / holdout {len(holdout_ts):,}")

    attack_files = config.get_attack_files()
    rep_attacks = get_representative_attacks(config, attack_files)
    attack_cache = {}
    print(f"\n  Representative attacks ({len(rep_attacks)}):")
    for fe in rep_attacks:
        atk_ts, atk_ids, _, atk_pay, atk_labels = load_file_arrays(config, fe)
        known = atk_labels >= 0
        atk_ts, atk_ids, atk_pay, atk_labels = (atk_ts[known], atk_ids[known],
                                                atk_pay[known], atk_labels[known])
        if attack_frame_cap is not None and len(atk_ts) > attack_frame_cap:
            first = int(np.argmax(atk_labels == 1))
            lo = max(0, first - attack_frame_cap // 4)
            sl = slice(lo, lo + attack_frame_cap)
            atk_ts, atk_ids, atk_pay, atk_labels = (atk_ts[sl], atk_ids[sl],
                                                    atk_pay[sl], atk_labels[sl])
        n_attack = int((atk_labels == 1).sum())
        if n_attack == 0:
            continue
        attack_cache[fe.attack_type] = {"ts": atk_ts, "ids": atk_ids, "pay": atk_pay,
                                        "labels": atk_labels, "n_attack": n_attack}
        print(f"    - {fe.attack_type}: {n_attack:,} attack frames / {len(atk_ts):,} total")

    grid = [(k, lv, s) for k in knobs for lv in levels for s in seeds
            if (k, lv, s) not in done_keys]
    total = len(grid) + len(done_keys)
    print(f"\n  Grid: {total} total, {len(grid)} remaining")

    level0_cache = {}
    for rec in done_records:                       # reuse level-0 from checkpoint
        if float(rec["level"]) == 0.0:
            level0_cache[rec["seed"]] = rec

    model_cfg = None
    t_start = time_module.time()
    for idx, (knob_id, level, seed) in enumerate(grid):
        if level == 0.0 and seed in level0_cache:
            src = level0_cache[seed]
            rng_rule = src.get("rng_rule")
            attack_results, fit_s, score_s, nparam = (src["attack_results"], src.get("fit_s"),
                                                      src.get("score_s"), src.get("n_params"))
            model_cfg = model_cfg or src.get("model_config")
            print(f"\n  [{idx+1}/{len(grid)}] K{knob_id} level=0.0 seed={seed} — reused from cache")
        else:
            print(f"\n  [{idx+1}/{len(grid)}] K{knob_id} ({KNOB_NAMES[knob_id]}) level={level} seed={seed}")
            rng_rule = load_profile(args.rng_profile).rule_for(args.dataset, knob_id, seed)
            rng = make_rng(seed, knob_id, level, rng_rule)
            if level == 0.0:
                deg = (train_ts.copy(), train_ids.copy(), train_dlcs.copy(), train_pay.copy())
            else:
                deg = degrade_training_data(knob_id, train_ts, train_ids, train_dlcs,
                                            train_pay, level, rng)
            deg_ts, deg_ids, _, deg_pay = deg

            set_all_seeds(seed)
            probe, model_cfg = build_model(args.model, seed, overrides)
            t0 = time_module.perf_counter()
            probe.fit(deg_ts, deg_ids, deg_pay)
            fit_s = time_module.perf_counter() - t0
            nparam = n_params(probe)

            attack_results, score_s = {}, {}
            for atk_name, atk in attack_cache.items():
                atk_ts_rebased = rebase_attack_timestamps(holdout_ts, atk["ts"], train_ts)
                test_ts = np.concatenate([holdout_ts, atk_ts_rebased])
                test_ids = np.concatenate([holdout_ids, atk["ids"]])
                test_pay = np.concatenate([holdout_pay, atk["pay"]])
                test_labels = np.concatenate([holdout_labels, atk["labels"]])
                try:
                    t1 = time_module.perf_counter()
                    scores = probe.score(test_ts, test_ids, test_pay)
                    score_s[atk_name] = time_module.perf_counter() - t1
                    metrics = evaluate_scores(test_labels, scores, timestamps=test_ts,
                                              attack_name=atk_name)
                    attack_results[atk_name] = {"roc_auc": metrics.get("roc_auc"),
                                                "pr_auc": metrics.get("pr_auc"),
                                                "n_test_frames": int(len(test_ts))}
                except Exception as exc:                       # noqa: BLE001
                    warnings.warn(f"{args.model} scoring failed on {atk_name}: {exc}")
                    attack_results[atk_name] = {"roc_auc": None, "pr_auc": None}
                auc = attack_results[atk_name]["roc_auc"]
                print(f"    {atk_name}: AUC = {auc:.4f}" if auc is not None else
                      f"    {atk_name}: FAILED")
            print(f"    fit {fit_s:.1f}s | score {sum(score_s.values()):.1f}s | params {nparam:,}")

        record = {"model": args.model, "knob": knob_id, "level": level, "seed": seed,
                  "dataset": args.dataset, "sampling": args.sampling,
                  "attack_results": attack_results,
                  "fit_s": fit_s, "score_s": score_s, "n_params": nparam,
                  "model_config": model_cfg, "rng_rule": rng_rule, "rng_profile": args.rng_profile}
        if level == 0.0:
            level0_cache[seed] = record
        done_records.append(record)
        with open(checkpoint_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(clean_json(record)) + "\n")

    elapsed_total = time_module.time() - t_start
    print(f"\n{'='*70}\n  Done: {len(grid)} new + {len(done_keys)} cached = {total} combos"
          f"  ({elapsed_total/60:.1f} min this run)")

    # ---- summary -----------------------------------------------------------
    attacks = sorted({a for r in done_records for a in r["attack_results"]})
    per_level = {}
    for knob_id in knobs:
        per_level[f"K{knob_id}"] = {}
        for level in levels:
            recs = [r for r in done_records if r["knob"] == knob_id and float(r["level"]) == level]
            if not recs:
                continue
            per_attack = {}
            for a in attacks:
                vals = [r["attack_results"][a]["roc_auc"] for r in recs
                        if r["attack_results"].get(a, {}).get("roc_auc") is not None]
                if vals:
                    per_attack[a] = {"mean_auc": float(np.mean(vals)),
                                     "std": float(np.std(vals)), "n_seeds": len(vals)}
            agg = [float(np.mean([r["attack_results"][a]["roc_auc"] for a in attacks
                                  if r["attack_results"].get(a, {}).get("roc_auc") is not None]))
                   for r in recs]
            per_level[f"K{knob_id}"][str(level)] = {
                "per_attack": per_attack, "mean_auc": float(np.mean(agg)),
                "std_auc": float(np.std(agg)), "n_seeds": len(agg)}
        lv0 = per_level[f"K{knob_id}"].get("0.0", {}).get("mean_auc")
        for lv, d in per_level[f"K{knob_id}"].items():
            d["mean_delta"] = (d["mean_auc"] - lv0) if lv0 is not None else None
            for a, pa in d["per_attack"].items():
                a0 = per_level[f"K{knob_id}"].get("0.0", {}).get("per_attack", {}).get(a, {}).get("mean_auc")
                pa["delta_auc"] = (pa["mean_auc"] - a0) if a0 is not None else None

    auc0 = per_level.get(f"K{knobs[0]}", {}).get("0.0", {}).get("mean_auc") if knobs else None
    summary = {
        "metadata": {
            "model": args.model, "dataset": args.dataset, "knobs": knobs, "levels": levels,
            "seeds": seeds, "sampling": args.sampling, "model_config": model_cfg,
            "rng_profile": args.rng_profile,
            "n_experiments": total,
            "n_trainings": sum(1 for r in done_records if r.get("fit_s") is not None
                               and not (float(r["level"]) == 0.0 and r["knob"] != knobs[0])),
            "elapsed_s_this_run": round(elapsed_total, 1),
            "fit_s_mean": float(np.mean([r["fit_s"] for r in done_records if r.get("fit_s")])),
            "score_s_mean_per_attack": float(np.mean([v for r in done_records
                                                      for v in (r.get("score_s") or {}).values()])),
            "n_params": next((r["n_params"] for r in done_records if r.get("n_params")), None),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
            "mode": "smoke" if args.smoke else ("pilot" if args.pilot else "grid"),
        },
        "auc0_mean": auc0,
        "floor_effect": (auc0 is not None and auc0 < FLOOR_AUC),
        "floor_threshold": FLOOR_AUC,
        "viable_threshold_campaign": NEAR_RANDOM_THRESHOLD,
        "viable_campaign": (auc0 is not None and auc0 >= NEAR_RANDOM_THRESHOLD),
        "per_level": per_level,
        "records": done_records,
    }
    for knob_id in knobs:
        d1 = per_level[f"K{knob_id}"].get("1.0", {}).get("mean_delta")
        if d1 is not None:
            summary[f"K{knob_id}_overall_delta"] = d1
            print(f"  K{knob_id} {args.model} overall dAUC (l=1.0 vs 0): {d1:+.4f}")
    if auc0 is not None:
        print(f"  AUC0 (mean over attacks & seeds) = {auc0:.4f}"
              f"  -> {'FLOOR EFFECT' if summary['floor_effect'] else 'viable'} (threshold {FLOOR_AUC})")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(clean_json(summary), fh, indent=2)
    print(f"\n  Results saved to {results_path}")


if __name__ == "__main__":
    main()
