"""
Payload-Drift Pilot — supplementary graded payload knob ("K4-drift" / signal drift)
==================================================================================

TVT revision, reviewer R1-2 ("signal drift") and the manuscript's own K4 caveat
(all-or-nothing byte randomisation is a worst-case bound). This pilot applies
``knobs.apply_payload_drift`` — a smooth, bounded, per-byte offset whose
amplitude is ``level`` x the byte's observed range — to the benign training
split, trains all ten classical probes (plus the two viable deep probes) and
scores every representative attack, exactly as the main grid does.

Level-0 references are taken from the archived main grid
(``step3_checkpoint.jsonl``, knob 1 / level 0.0, same seeds) and the deep-probe
result files; one level-0 cell is recomputed as a consistency check. K4's
archived dAUC at the same levels is placed side by side for comparison.

Nothing here touches the five-knob framework files (constants, DR, figures);
the output is a standalone JSON plus its checkpoint, written to the run folder
(--out-dir, default outputs/runs/run_payload_drift_pilot_<ts>/<dataset>/; audit 2026-09-24, Phase 1.3):

    <run>/payload_drift_pilot_results.json
    <run>/payload_drift_pilot_checkpoint.jsonl

--resume-from DIR reuses DIR/payload_drift_pilot_checkpoint.jsonl (required for --deep-only);
the archived main grid and deep-probe files are read only.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/run_payload_drift_pilot.py --dataset car_hacking --seeds 42 123 456
"""

import argparse
import io
import json
import os
import sys
import time as time_module
from collections import defaultdict
from pathlib import Path

import numpy as np

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.main import (                                        # noqa: E402
    evaluate_scores, TRAIN_BENIGN_FRACTION, rebase_attack_timestamps,
)
from step2.utils import load_benign_arrays, load_file_arrays      # noqa: E402
from step3.main import train_all_baselines, score_model           # noqa: E402
from step3.knobs import apply_payload_drift                       # noqa: E402
from step3.rng import make_rng, load_profile  # RNG key rules + provenance profiles (audit 2026-09-24)
from step3.utils import (                                         # noqa: E402
    step3_output_dir, get_representative_attacks, clean_json,
)
from step3.constants import (                                     # noqa: E402
    BASELINE_NAMES_V4, BASELINE_DISPLAY, NEAR_RANDOM_THRESHOLD, REVIEWER_ROOT,
)
from core.paths import default_out_dir, out_path                  # noqa: E402  (audit 2026-09-24, Phase 1.3)

DRIFT_KNOB_ID = 6          # only used to derive the RNG stream, mirrors main.py
DEEP_LEVEL0_FILES = {"lstm": "deep_probe_lstm_results.json",
                     "transformer_nf": "deep_probe_transformer_nf_results.json"}
DEEP_DIR = REVIEWER_ROOT / "04_deep_probes"          # corrected (window-sampled) deep-probe runs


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


def load_checkpoint_refs(out_dir, seeds, knob_id, levels):
    """{level: {seed: {attack: {probe: roc_auc}}}} from the archived main grid."""
    refs = defaultdict(dict)
    ck = out_dir / "step3_checkpoint.jsonl"
    with open(ck, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["knob_id"] != knob_id or float(r["level"]) not in levels or r["seed"] not in seeds:
                continue
            refs[float(r["level"])][r["seed"]] = {
                a: {bl: d[bl]["roc_auc"] for bl in BASELINE_NAMES_V4 if bl in d}
                for a, d in r["attacks"].items() if not a.startswith("_")}
    return refs


def load_deep_level0(deep_dir, seeds):
    """{probe: {seed: {attack: auc}}} at level 0 from the corrected deep-probe result files."""
    refs = {}
    for probe, stem in DEEP_LEVEL0_FILES.items():
        p = deep_dir / stem
        if not p.exists():                     # fall back to the pilot file (level 0 only)
            p = deep_dir / stem.replace("_results.json", "_pilot_results.json")
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        per_seed = {}
        for r in data["records"]:
            if float(r["level"]) == 0.0 and r["seed"] in seeds and r["seed"] not in per_seed:
                per_seed[r["seed"]] = {a: v["roc_auc"] for a, v in r["attack_results"].items()}
        if per_seed:
            refs[probe] = per_seed
    return refs


def build_deep(probe, seed):
    if probe == "lstm":
        from step2.lstm_ids import LSTMIDS
        return LSTMIDS(seed=seed)
    if probe == "transformer_nf":
        from step2.transformer_ids import TransformerPredictorIDS
        return TransformerPredictorIDS(seed=seed)
    raise ValueError(probe)


def drift_statistics(train_pay, train_ids, train_ts, levels, seed, rng_rule="current"):
    """How much the operator moves the bytes at each level (training split)."""
    out = {}
    base = train_pay.astype(np.int16)
    for level in levels:
        rng = make_rng(seed, DRIFT_KNOB_ID, level, rng_rule)
        deg = apply_payload_drift(train_pay, train_ids, train_ts, level, rng).astype(np.int16)
        diff = np.abs(deg - base)
        changed = diff > 0
        out[str(level)] = {
            "frac_bytes_changed": float(changed.mean()),
            "mean_abs_shift_changed_bytes": float(diff[changed].mean()) if changed.any() else 0.0,
            "max_abs_shift": int(diff.max()),
            "frac_frames_with_any_change": float(changed.any(axis=1).mean()),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Payload-drift pilot (supplementary knob variant)")
    ap.add_argument("--dataset", default="car_hacking", choices=["car_hacking", "mirgu", "road"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--levels", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--no-deep", action="store_true")
    ap.add_argument("--skip-sanity", action="store_true", help="skip the recomputed level-0 cell")
    ap.add_argument("--deep-only", action="store_true",
                    help="keep the classical-probe results in the checkpoint and recompute only the "
                         "deep-probe rows (used after the 2026-09-02 deep-probe sampling fix)")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/run_payload_drift_pilot_<ts>/<dataset>/)")
    ap.add_argument("--resume-from", default=None,
                    help="folder whose payload_drift_pilot_checkpoint.jsonl is reused (default: fresh run)")
    ap.add_argument("--rng-profile", default="current", help="operator RNG rule profile: legacy (int(level*100), archived first-five-seed rows), current (round(level*10000)), reconstruction (per-cell archived rule with evidence) or a profile JSON path")
    args = ap.parse_args()

    config = load_config(args.dataset)
    grid_dir = step3_output_dir(config, v4=True)             # archived main grid (references only)
    out_dir = default_out_dir("run_payload_drift_pilot", args.out_dir, dataset=args.dataset)
    ck_path = out_path(out_dir, "payload_drift_pilot_checkpoint.jsonl")
    res_path = out_path(out_dir, "payload_drift_pilot_results.json")
    resume_ck = Path(args.resume_from) / ck_path.name if args.resume_from else None
    seeds, levels = args.seeds, sorted(set(args.levels) - {0.0})
    deep_probes = [] if args.no_deep else list(DEEP_LEVEL0_FILES)

    print("=" * 70)
    print(f"PAYLOAD-DRIFT PILOT — {config.display_name}")
    print(f"  levels {levels} | seeds {seeds} | deep probes {deep_probes or 'none'}")
    print("=" * 70)

    # --- data (identical to the main grid) ---------------------------------
    b_ts, b_ids, b_dlcs, b_pay, _ = load_benign_arrays(config, max_frames=1_000_000)
    n_train = int(len(b_ts) * TRAIN_BENIGN_FRACTION)
    train_ts, train_ids, train_pay = b_ts[:n_train], b_ids[:n_train], b_pay[:n_train]
    holdout_ts, holdout_ids, holdout_pay = b_ts[n_train:], b_ids[n_train:], b_pay[n_train:]
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)
    print(f"  benign: train {n_train:,} / holdout {len(holdout_ts):,}")

    attack_cache = {}
    for fe in get_representative_attacks(config, config.get_attack_files()):
        atk_ts, atk_ids, _, atk_pay, atk_labels = load_file_arrays(config, fe)
        known = atk_labels >= 0
        if int((atk_labels[known] == 1).sum()) == 0:
            continue
        atk_ts_rebased = rebase_attack_timestamps(holdout_ts, atk_ts[known], train_ts)
        attack_cache[fe.attack_type] = (
            np.concatenate([holdout_ts, atk_ts_rebased]),
            np.concatenate([holdout_ids, atk_ids[known]]),
            np.concatenate([holdout_pay, atk_pay[known]]),
            np.concatenate([holdout_labels, atk_labels[known]]))
        print(f"  attack {fe.attack_type}: {len(attack_cache[fe.attack_type][0]):,} test frames")

    # --- operator footprint on the training split ---------------------------
    stats = drift_statistics(train_pay, train_ids, train_ts, levels, seeds[0],
                             rng_rule=load_profile(args.rng_profile).rule_for(args.dataset, DRIFT_KNOB_ID, seeds[0]))
    for lv, s in stats.items():
        print(f"  drift l={lv}: {s['frac_bytes_changed']*100:.1f}% bytes moved, mean |shift| "
              f"{s['mean_abs_shift_changed_bytes']:.1f}, max {s['max_abs_shift']}, "
              f"{s['frac_frames_with_any_change']*100:.1f}% frames touched")

    # --- references ----------------------------------------------------------
    level0_ref = load_checkpoint_refs(grid_dir, seeds, knob_id=1, levels={0.0}).get(0.0, {})
    k4_ref = load_checkpoint_refs(grid_dir, seeds, knob_id=4, levels=set(levels))
    deep_level0 = load_deep_level0(DEEP_DIR / args.dataset, seeds) if deep_probes else {}
    missing = [s for s in seeds if s not in level0_ref]
    if missing:
        print(f"  WARNING: no archived level-0 reference for seeds {missing}; they will be recomputed")

    # --- checkpoint ----------------------------------------------------------
    done = {}
    if resume_ck is not None and resume_ck.exists():          # resume only when asked
        with open(resume_ck, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    done[(float(r["level"]), r["seed"])] = r
    grid = [(lv, s) for lv in levels for s in seeds]
    if not args.skip_sanity:
        grid.append((0.0, seeds[0]))
    grid += [(0.0, s) for s in missing if (0.0, s) not in grid]
    todo = [g for g in grid if g not in done or (args.deep_only and deep_probes)]
    print(f"\n  cells: {len(grid)} total, {len(todo)} to run, {len(done)} cached"
          + (" (deep-only recompute)" if args.deep_only else ""))

    t_all = time_module.time()
    rewrite_checkpoint = False
    for idx, (level, seed) in enumerate(todo):
        t0 = time_module.time()
        rng = make_rng(seed, DRIFT_KNOB_ID, level,
                       load_profile(args.rng_profile).rule_for(args.dataset, DRIFT_KNOB_ID, seed))
        deg_pay = (apply_payload_drift(train_pay, train_ids, train_ts, level, rng)
                   if level > 0 else train_pay.copy())
        if args.deep_only and (level, seed) in done:
            rec = done[(level, seed)]                 # keep classical rows, redo deep rows
            rec["deep"] = {}
            rewrite_checkpoint = True
        else:
            np.random.seed(seed)
            models = train_all_baselines(train_ts, train_ids, deg_pay, seed, v4=True)
            rec = {"level": level, "seed": seed, "attacks": {}, "deep": {}}
            for a, (tts, tids, tpay, tlab) in attack_cache.items():
                rec["attacks"][a] = {}
                for bl, m in models.items():
                    sc = score_model(bl, m, tts, tids, tpay)
                    rec["attacks"][a][bl] = evaluate_scores(tlab, sc, timestamps=tts, attack_name=a).get("roc_auc")
        for probe in deep_probes:
            import torch
            torch.manual_seed(seed)
            dm = build_deep(probe, seed)
            dm.fit(train_ts, train_ids, deg_pay)
            rec["deep"][probe] = {}
            for a, (tts, tids, tpay, tlab) in attack_cache.items():
                sc = dm.score(tts, tids, tpay)
                rec["deep"][probe][a] = evaluate_scores(tlab, sc, timestamps=tts, attack_name=a).get("roc_auc")
        rec["elapsed_s"] = round(time_module.time() - t0, 1)
        rec["deep_sampling"] = "windows"
        done[(level, seed)] = rec
        if rewrite_checkpoint:
            # deep-only recompute: rewrite the whole file after EVERY cell, atomically (audit C-13)
            _tmp = ck_path.with_name(ck_path.name + ".tmp")
            with open(_tmp, "w", encoding="utf-8") as fh:
                for r in done.values():
                    fh.write(json.dumps(clean_json(r)) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(_tmp, ck_path)
        else:
            with open(ck_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(clean_json(rec)) + "\n")
        agg = {bl: np.mean([rec["attacks"][a][bl] for a in rec["attacks"]]) for bl in BASELINE_NAMES_V4}
        print(f"  [{idx+1}/{len(todo)}] l={level:.2f} seed={seed} ({rec['elapsed_s']}s) "
              f"payload={agg['payload']:.3f} h_pay={agg['hybrid_payload']:.3f} "
              f"pay_pct={agg['payload_pct']:.3f} t_gmm={agg['timing_gmm']:.3f}"
              + "".join(f" {p}={np.mean(list(rec['deep'][p].values())):.3f}" for p in rec["deep"]))
    print(f"  run time {(time_module.time() - t_all)/60:.1f} min")

    # --- level-0 references: archived, with recomputed cells as fallback ----
    def ref0(seed):
        if seed in level0_ref:
            return level0_ref[seed]
        r = done.get((0.0, seed))
        return r["attacks"] if r else None

    sanity = None
    if (0.0, seeds[0]) in done and seeds[0] in level0_ref:
        diffs = [abs(done[(0.0, seeds[0])]["attacks"][a][bl] - level0_ref[seeds[0]][a][bl])
                 for a in level0_ref[seeds[0]] for bl in BASELINE_NAMES_V4
                 if a in done[(0.0, seeds[0])]["attacks"]]
        sanity = {"seed": seeds[0], "n_values": len(diffs), "max_abs_diff": float(max(diffs)) if diffs else None}
        print(f"\n  level-0 sanity (seed {seeds[0]}): max |AUC diff| vs archived grid = {sanity['max_abs_diff']:.4f}")

    # --- summary --------------------------------------------------------------
    attacks = sorted(attack_cache)
    summary = {}
    for bl in BASELINE_NAMES_V4:
        auc0 = [np.mean([ref0(s)[a][bl] for a in attacks]) for s in seeds if ref0(s)]
        entry = {"display": BASELINE_DISPLAY[bl], "auc0_mean": float(np.mean(auc0)),
                 "near_random": bool(np.mean(auc0) < NEAR_RANDOM_THRESHOLD), "levels": {}}
        for lv in levels:
            d_agg, d_atk = [], defaultdict(list)
            for s in seeds:
                r = done.get((lv, s))
                if not r or not ref0(s):
                    continue
                d_agg.append(np.mean([r["attacks"][a][bl] for a in attacks]) - np.mean([ref0(s)[a][bl] for a in attacks]))
                for a in attacks:
                    d_atk[a].append(r["attacks"][a][bl] - ref0(s)[a][bl])
            k4 = []
            for s in seeds:
                r4 = k4_ref.get(lv, {}).get(s)
                if r4 and ref0(s):
                    k4.append(np.mean([r4[a][bl] for a in attacks]) - np.mean([ref0(s)[a][bl] for a in attacks]))
            entry["levels"][str(lv)] = {
                "drift_dAUC_mean": float(np.mean(d_agg)) if d_agg else None,
                "drift_dAUC_sd": float(np.std(d_agg, ddof=1)) if len(d_agg) > 1 else None,
                "drift_per_attack": {a: float(np.mean(v)) for a, v in d_atk.items()},
                "k4_dAUC_mean": float(np.mean(k4)) if k4 else None,
                "n_seeds": len(d_agg)}
        summary[bl] = entry
    deep_summary = {}
    for probe in deep_probes:
        ref = deep_level0.get(probe, {})
        auc0 = [np.mean(list(ref[s].values())) for s in seeds if s in ref]
        entry = {"auc0_mean": float(np.mean(auc0)) if auc0 else None, "levels": {}}
        for lv in levels:
            d = [np.mean(list(done[(lv, s)]["deep"][probe].values())) - np.mean(list(ref[s].values()))
                 for s in seeds if (lv, s) in done and s in ref and probe in done[(lv, s)]["deep"]]
            entry["levels"][str(lv)] = {"drift_dAUC_mean": float(np.mean(d)) if d else None, "n_seeds": len(d)}
        deep_summary[probe] = entry

    # --- print ----------------------------------------------------------------
    print("\n  dAUC (level vs 0) — payload drift (this pilot) | K4 full randomisation (archived grid)")
    hdr = f"  {'probe':22s} {'AUC0':>6s} " + " ".join(f"drift@{lv:<4}" for lv in levels) + " | " + " ".join(f"K4@{lv:<7}" for lv in levels)
    print(hdr)
    for bl in BASELINE_NAMES_V4:
        e = summary[bl]
        flag = " (NR)" if e["near_random"] else ""
        row = f"  {e['display'][:22]:22s} {e['auc0_mean']:6.3f} "
        row += " ".join(f"{(e['levels'][str(lv)]['drift_dAUC_mean'] or 0):+9.3f}" for lv in levels)
        row += " | " + " ".join(f"{(e['levels'][str(lv)]['k4_dAUC_mean'] if e['levels'][str(lv)]['k4_dAUC_mean'] is not None else float('nan')):+9.3f}" for lv in levels)
        print(row + flag)
    for probe, e in deep_summary.items():
        row = f"  {probe:22s} {e['auc0_mean'] if e['auc0_mean'] is not None else float('nan'):6.3f} "
        row += " ".join(f"{(e['levels'][str(lv)]['drift_dAUC_mean'] or 0):+9.3f}" for lv in levels)
        print(row + " | (deep probe)")

    out = {"_metadata": {"experiment": "payload_drift_pilot", "dataset": args.dataset,
                         "operator": "knobs.apply_payload_drift", "levels": levels, "seeds": seeds,
                         "deep_probes": deep_probes, "deep_sampling": "windows (corrected 2026-09-02)",
                         "rng_stream": "(seed, 6, round(level*1e4))", "rng_profile": args.rng_profile,
                         "level0_reference": "step3_checkpoint.jsonl knob 1 level 0.0 (same seeds)",
                         "k4_reference": "step3_checkpoint.jsonl knob 4 (same seeds/levels)",
                         "sanity_level0": sanity, "drift_statistics_train_split": stats},
           "probes": summary, "deep_probes": deep_summary,
           "records": [clean_json(r) for r in done.values()]}
    with open(res_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n  saved {res_path}")


if __name__ == "__main__":
    main()
