"""
Deep-probe campaign driver (corrected window-level sampling)
============================================================

Runs, in order, and logs everything under the run folder (--out-dir, default
outputs/runs/run_deep_probe_campaign_<ts>/; audit 2026-09-24, Phase 1.3 -- the archived
outputs/reviewer/04_deep_probes campaign is never written to):

  1. legacy check   — LSTM, Car-Hacking, seed 42, level 0, ``--sampling frames``;
                      compared with the archived lstm_ablation_results.json to
                      confirm the refactored code still reproduces the old run.
  2. pilots         — every (model, dataset): level 0, 3 seeds, corrected sampling.
  3. grids          — every (model, dataset) whose pilot AUC0 >= NEAR_RANDOM_THRESHOLD
                      (0.55, the framework's interpretability rule): all applicable
                      knobs x 5 levels x 10 seeds (5 on ROAD, as in the main grid).

Each stage is a subprocess call of run_deep_probe_ablation.py with
``--out-dir <run>/<dataset> --resume-from <run>/<dataset>`` so the per-cell
checkpoints of THIS run folder resume if the campaign is interrupted and
restarted with the same --out-dir. Summary: <run>/campaign_summary.json;
child logs: <run>/logs/*.log

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/run_deep_probe_campaign.py
"""

import io
import json
import subprocess
import sys
import time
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

from step3.constants import (                                   # noqa: E402
    OUTPUTS_ROOT, DEFAULT_SEEDS_V4, ROAD_SEEDS_V4, NEAR_RANDOM_THRESHOLD,
)
from core.paths import default_out_dir, out_path                # noqa: E402  (audit 2026-09-24, Phase 1.3)

PY = sys.executable
RUNNER = str(Path(__file__).resolve().parent / "run_deep_probe_ablation.py")
MODELS = ["lstm", "transformer", "transformer_nf"]
DATASETS = ["car_hacking", "mirgu", "road"]
PILOT_SEEDS = [42, 123, 456]


def run(args, log_name, out_dir, ds):
    """One runner subprocess; its files go to <out_dir>/<ds>/ (resuming that folder's own checkpoint)."""
    child = out_dir / ds
    cmd = args + ["--out-dir", str(child), "--resume-from", str(child)]
    log = out_path(out_dir, "logs", log_name)
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} :: {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.call([PY, RUNNER] + cmd, stdout=fh, stderr=subprocess.STDOUT,
                             cwd=str(OUTPUTS_ROOT.parent),
                             env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    return rc, round(time.time() - t0, 1)


def legacy_check(out_dir):
    rc, el = run(["--model", "lstm", "--dataset", "car_hacking", "--sampling", "frames",
                  "--pilot", "--seeds", "42", "--knobs", "1", "--tag", "_legacycheck"],
                 "legacy_check.log", out_dir, "car_hacking")
    new = json.load(open(out_dir / "car_hacking" / "deep_probe_lstm_legacycheck_results.json", encoding="utf-8"))
    old = json.load(open(OUTPUTS_ROOT / "car_hacking" / "step3_v4" / "lstm_ablation_results.json", encoding="utf-8"))
    ref = next(r for r in old["records"] if r["knob"] == 1 and float(r["level"]) == 0.0 and r["seed"] == 42)
    got = next(r for r in new["records"] if r["knob"] == 1 and float(r["level"]) == 0.0 and r["seed"] == 42)
    diffs = {a: abs(got["attack_results"][a]["roc_auc"] - ref["attack_results"][a]["roc_auc"])
             for a in ref["attack_results"]}
    out = {"rc": rc, "elapsed_s": el, "max_abs_diff_vs_archived": max(diffs.values()), "per_attack": diffs}
    print(f"[legacy check] rc={rc} max|dAUC| vs archived = {out['max_abs_diff_vs_archived']:.4f}")
    return out


def pilot(model, ds, out_dir):
    rc, el = run(["--model", model, "--dataset", ds, "--pilot", "--seeds", *map(str, PILOT_SEEDS)],
                 f"pilot_{model}_{ds}.log", out_dir, ds)
    res = json.load(open(out_dir / ds / f"deep_probe_{model}_pilot_results.json", encoding="utf-8"))
    per_attack = {a: v["mean_auc"] for a, v in res["per_level"]["K1"]["0.0"]["per_attack"].items()}
    out = {"rc": rc, "elapsed_s": el, "auc0": res["auc0_mean"], "per_attack": per_attack,
           "viable": res["auc0_mean"] >= NEAR_RANDOM_THRESHOLD}
    print(f"[pilot] {model:15s} {ds:12s} AUC0={res['auc0_mean']:.4f} "
          f"{'VIABLE' if out['viable'] else 'near-random'} ({el/60:.1f} min)")
    return out


def grid(model, ds, out_dir):
    seeds = ROAD_SEEDS_V4 if ds == "road" else DEFAULT_SEEDS_V4
    rc, el = run(["--model", model, "--dataset", ds, "--knobs", "1", "2", "3", "4", "5",
                  "--seeds", *map(str, seeds)], f"grid_{model}_{ds}.log", out_dir, ds)
    res = json.load(open(out_dir / ds / f"deep_probe_{model}_results.json", encoding="utf-8"))
    deltas = {k: v.get("1.0", {}).get("mean_delta") for k, v in res["per_level"].items()}
    out = {"rc": rc, "elapsed_s": el, "n_experiments": res["metadata"]["n_experiments"],
           "n_trainings": res["metadata"].get("n_trainings"), "auc0": res["auc0_mean"],
           "dAUC_level1": deltas}
    print(f"[grid] {model:15s} {ds:12s} AUC0={res['auc0_mean']:.4f} dAUC(l=1)={deltas} ({el/60:.1f} min)")
    return out


def main(out_dir=None):
    out_dir = default_out_dir("run_deep_probe_campaign", out_dir)
    summary_path = out_path(out_dir, "campaign_summary.json")
    summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "sampling": "windows",
               "viability_rule": f"pilot AUC0 >= {NEAR_RANDOM_THRESHOLD}",
               "viable_threshold": NEAR_RANDOM_THRESHOLD,
               "runner_floor_threshold_note": "run_deep_probe_ablation.py flags floor_effect at AUC0 < 0.60 (LSTM pilot rule); "
                                              "the grid gate here is the campaign rule above (audit C-06)",
               "out_dir": str(out_dir),
               "legacy_check": None, "pilots": {}, "grids": {}}

    def save():
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    summary["legacy_check"] = legacy_check(out_dir)
    save()
    for model in MODELS:
        for ds in DATASETS:
            summary["pilots"][f"{model}|{ds}"] = pilot(model, ds, out_dir)
            save()
    for model in MODELS:
        for ds in DATASETS:
            if summary["pilots"][f"{model}|{ds}"]["viable"]:
                summary["grids"][f"{model}|{ds}"] = grid(model, ds, out_dir)
                save()
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print(f"CAMPAIGN_DONE {summary['finished']} -> {summary_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Deep-probe campaign driver (legacy check, pilots, grids)")
    ap.add_argument("--out-dir", default=None,
                    help="run folder for logs, per-dataset child outputs and campaign_summary.json "
                         "(default: new outputs/runs/run_deep_probe_campaign_<ts>/)")
    a = ap.parse_args()
    main(out_dir=a.out_dir)
