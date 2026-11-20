"""
Runtime and Model-Complexity Measurement (TVT revision, items R1-6 / R2-3)
==========================================================================

Two independent sources are combined:

1. Fresh per-probe timing. For each dataset the undegraded (level-0) training
   split is used to time ``fit`` for each of the ten classical probes and the
   deep probes (LSTM / Transformer autoencoders), and ``score`` on each
   representative attack test set (benign holdout + attack file). Repeated with
   ``--repeats`` seeds; wall-clock via ``time.perf_counter``. Model size is
   recorded as the number of stored parameters / statistics.

2. Grid-level cost already logged by the experiment runners: ``elapsed_s`` per
   checkpoint cell in ``outputs/{dataset}/step3_v4/step3_checkpoint.jsonl``
   (one cell = one knob x level x seed = all 10 probes trained once and scored
   on all representative attacks), ``_metadata.elapsed_s`` of the interaction
   runs, and the deep-probe result files.

Outputs (audit 2026-09-24, Phase 1.3: run folder, --out-dir, default outputs/runs/measure_runtime_<ts>/)
-------
    <run>/runtime_table_v4.json
    <run>/runtime_table_v4.tex
``--cost-only`` reads the archived outputs/reviewer/05_runtime/runtime_table_v4.json (or --source-json)
and writes the recomputed copy to the run folder; the archived file is never modified.

Usage
-----
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/measure_runtime.py
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/measure_runtime.py --deep lstm,transformer --deep-datasets car_hacking
"""

import argparse
import io
import json
import os
import platform
import sys
import time as time_module
import traceback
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

from step2.main import (                                   # noqa: E402
    TimingIDS, TimingKSIDS, TimingGMMIDS, SequenceIDS, PayloadIDS, HybridIDS,
    HybridTimingIDS, HybridFrequencyIDS, HybridPayloadIDS, PayloadPercentileIDS,
    WINDOW_SIZE, TRAIN_BENIGN_FRACTION, rebase_attack_timestamps,
)
from step2.utils import load_benign_arrays, load_file_arrays   # noqa: E402
from step3.main import score_model                             # noqa: E402
from step3.utils import get_representative_attacks             # noqa: E402
from step3.constants import (                                  # noqa: E402
    OUTPUTS_ROOT, REVIEWER_ROOT, BASELINE_NAMES_V4, BASELINE_DISPLAY, DATASET_NAMES,
)
from core.paths import default_out_dir, out_path             # noqa: E402  (audit 2026-09-24, Phase 1.3)

SEEDS = [42, 123, 456]
DEEP_DISPLAY = {"lstm": "LSTM-AE (deep probe)", "transformer": "Transformer-AE (deep probe)",
                "transformer_nf": "Transformer-NF (deep probe)"}
ARCHIVED_DIR = REVIEWER_ROOT / "05_runtime"       # archived table: read-only source for --cost-only
DEEP_DIR = REVIEWER_ROOT / "04_deep_probes"       # archived deep-probe runs: read-only reference


def build_deep(name, seed, n_epochs):
    from step2.lstm_ids import LSTMIDS
    from step2.transformer_ids import TransformerIDS, TransformerPredictorIDS
    cls = {"lstm": LSTMIDS, "transformer": TransformerIDS, "transformer_nf": TransformerPredictorIDS}[name]
    return cls(seed=seed, n_epochs=n_epochs)          # sampling="windows" (corrected default)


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


def fit_one(name, train_ts, train_ids, train_pay, seed):
    """Replicates the constructor/fit branches of step3.main.train_all_baselines."""
    if name == "timing":
        m = TimingIDS(); m.fit(train_ts, train_ids)
    elif name == "timing_ks":
        m = TimingKSIDS(); m.fit(train_ts, train_ids)
    elif name == "timing_gmm":
        m = TimingGMMIDS(); m.fit(train_ts, train_ids)
    elif name == "sequence":
        m = SequenceIDS(); m.fit(train_ids)
    elif name == "payload":
        m = PayloadIDS(); m.fit(train_ids, train_pay)
    elif name == "payload_pct":
        m = PayloadPercentileIDS(); m.fit(train_ids, train_pay)
    elif name == "hybrid":
        m = HybridIDS(window_size=WINDOW_SIZE, random_state=seed); m.fit(train_ts, train_ids, train_pay)
    elif name == "hybrid_timing":
        m = HybridTimingIDS(window_size=WINDOW_SIZE, random_state=seed); m.fit(train_ts, train_ids, train_pay)
    elif name == "hybrid_frequency":
        m = HybridFrequencyIDS(window_size=WINDOW_SIZE, random_state=seed); m.fit(train_ts, train_ids, train_pay)
    elif name == "hybrid_payload":
        m = HybridPayloadIDS(window_size=WINDOW_SIZE, random_state=seed); m.fit(train_ts, train_ids, train_pay)
    else:
        raise ValueError(name)
    return m


def model_size(name, m):
    """Number of stored parameters/statistics and a human-readable description."""
    try:
        if name == "timing":
            return 2 * len(m.id_stats), f"per-ID (mu, sigma) for {len(m.id_stats)} IDs"
        if name == "timing_ks":
            n = sum(len(v) for v in m.id_train_iats.values())
            return int(n), f"stored reference IATs ({len(m.id_train_iats)} IDs, <= {m.max_train_sample}/ID)"
        if name == "timing_gmm":
            return 3 * m.n_components * len(m.id_gmms), f"{m.n_components}-component GMM per ID ({len(m.id_gmms)} IDs)"
        if name == "sequence":
            n = sum(len(v) for v in m.transition_probs.values())
            return int(n), f"bigram transition table ({n} entries)"
        if name in ("payload", "payload_pct"):
            return 16 * len(m.id_byte_ranges), f"per-ID byte bounds (8 x 2) for {len(m.id_byte_ranges)} IDs"
        if name.startswith("hybrid"):
            nodes = int(sum(est.tree_.node_count for est in m.model.estimators_))
            return nodes, f"Isolation Forest, {len(m.model.estimators_)} trees, {nodes} nodes"
        if name in DEEP_DISPLAY:
            n = int(sum(p.numel() for p in m.model.parameters()))
            return n, f"{n:,} trainable weights"
    except Exception as exc:                          # noqa: BLE001
        return None, f"n/a ({exc})"
    return None, "n/a"


def hardware_info():
    info = {"python": platform.python_version(), "os": platform.platform(),
            "cpu": platform.processor(), "cpu_logical_cores": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
    except Exception:                                 # noqa: BLE001
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:                                 # noqa: BLE001
        pass
    try:
        import sklearn
        info["sklearn"] = sklearn.__version__
    except Exception:                                 # noqa: BLE001
        pass
    try:
        import subprocess
        out = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True, timeout=10).stdout
        lines = [l.strip() for l in out.splitlines() if l.strip() and "Name" not in l]
        if lines:
            info["cpu"] = lines[0]
    except Exception:                                 # noqa: BLE001
        pass
    return info


def checkpoint_cost(ds):
    p = OUTPUTS_ROOT / ds / "step3_v4" / "step3_checkpoint.jsonl"
    if not p.exists():
        return None
    el, seen = [], set()
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["knob_id"], r["level"], r["seed"], r.get("attack_hash"))
            if key in seen:
                continue
            seen.add(key)
            if r.get("elapsed_s") is not None:
                el.append(float(r["elapsed_s"]))
    out = {"n_cells": len(seen), "cell_definition": "one knob x level x seed: degrade + train 10 probes + score all representative attacks"}
    measured = [e for e in el if e > 0]          # elapsed 0 = level-0 result reused from cache
    out["n_cells_cached"] = len(el) - len(measured)
    if measured:
        out.update({"elapsed_s_mean": float(np.mean(measured)), "elapsed_s_median": float(np.median(measured)),
                    "elapsed_s_min": float(np.min(measured)), "elapsed_s_max": float(np.max(measured)),
                    "elapsed_s_total": float(np.sum(measured)), "elapsed_h_total": float(np.sum(measured) / 3600),
                    "note": "statistics over measured cells only (cache hits excluded)"})
    ip = OUTPUTS_ROOT / ds / "step3_v4" / "knob_interaction_results.json"
    if ip.exists():
        with open(ip, encoding="utf-8") as fh:
            md = json.load(fh).get("_metadata", {})
        out["interaction_elapsed_s"] = md.get("elapsed_s")
        out["interaction_n_cells"] = len(md.get("combinations", [])) * len(md.get("levels", [])) * len(md.get("seeds", []))
    for stem, label in [(OUTPUTS_ROOT / ds / "step3_v4" / "lstm_ablation_results.json", "lstm_archived_superseded"),
                        (DEEP_DIR / ds / "deep_probe_lstm_results.json", "lstm"),
                        (DEEP_DIR / ds / "deep_probe_transformer_results.json", "transformer"),
                        (DEEP_DIR / ds / "deep_probe_transformer_nf_results.json", "transformer_nf")]:
        dp = stem
        if dp.exists():
            with open(dp, encoding="utf-8") as fh:
                data = json.load(fh)
            md = data.get("metadata", {})
            # elapsed_s in these files is the wall-clock of the LAST invocation
            # (runs resume from checkpoints), not the total cost of the grid.
            out[f"{label}_elapsed_s_last_run"] = md.get("elapsed_s", md.get("elapsed_s_this_run"))
            out[f"{label}_n_experiments"] = md.get("n_experiments")
            recs = data.get("records", [])
            fit = [r.get("fit_s") for r in recs if r.get("fit_s")]
            sc = [sum((r.get("score_s") or {}).values()) for r in recs if r.get("score_s")]
            if fit:
                out[f"{label}_fit_s_mean"] = float(np.mean(fit))
                out[f"{label}_score_s_mean"] = float(np.mean(sc)) if sc else None
                out[f"{label}_measured_total_s"] = float(np.sum(fit) + np.sum(sc))
    return out


def measure_dataset(ds, repeats, deep_models, deep_epochs):
    config = load_config(ds)
    print(f"\n{'='*70}\n{DATASET_NAMES[ds]}\n{'='*70}")
    t0 = time_module.perf_counter()
    b_ts, b_ids, b_dlcs, b_pay, _ = load_benign_arrays(config, max_frames=1_000_000)
    n_train = int(len(b_ts) * TRAIN_BENIGN_FRACTION)
    train_ts, train_ids, train_pay = b_ts[:n_train], b_ids[:n_train], b_pay[:n_train]
    holdout_ts, holdout_ids, holdout_pay = b_ts[n_train:], b_ids[n_train:], b_pay[n_train:]
    print(f"  benign loaded in {time_module.perf_counter()-t0:.1f}s: train {n_train:,} / holdout {len(holdout_ts):,}")

    tests = {}
    for fe in get_representative_attacks(config, config.get_attack_files()):
        atk_ts, atk_ids, _, atk_pay, atk_labels = load_file_arrays(config, fe)
        known = atk_labels >= 0
        if int((atk_labels[known] == 1).sum()) == 0:
            continue
        atk_ts_rebased = rebase_attack_timestamps(holdout_ts, atk_ts[known], train_ts)
        tests[fe.attack_type] = (np.concatenate([holdout_ts, atk_ts_rebased]),
                                 np.concatenate([holdout_ids, atk_ids[known]]),
                                 np.concatenate([holdout_pay, atk_pay[known]]))
        print(f"  test set {fe.attack_type}: {len(tests[fe.attack_type][0]):,} frames")

    per_model = {}
    names = list(BASELINE_NAMES_V4) + list(deep_models)
    for name in names:
        per_model[name] = {"fit_s": [], "score_s": {a: [] for a in tests},
                           "n_train_frames": int(n_train), "n_test_frames": {a: int(len(t[0])) for a, t in tests.items()}}
    for rep in range(repeats):
        seed = SEEDS[rep % len(SEEDS)]
        print(f"\n  --- repeat {rep+1}/{repeats} (seed {seed}) ---")
        for name in names:
            try:
                if name in DEEP_DISPLAY:
                    import torch
                    torch.manual_seed(seed)
                    m = build_deep(name, seed, deep_epochs)
                    t1 = time_module.perf_counter(); m.fit(train_ts, train_ids, train_pay)
                    fit_s = time_module.perf_counter() - t1
                    # corrected sampling trains on max_train_windows windows of the full stream
                    per_model[name]["n_train_frames_effective"] = int(n_train)
                    per_model[name]["n_train_windows"] = int(m.max_train_windows)
                else:
                    t1 = time_module.perf_counter(); m = fit_one(name, train_ts, train_ids, train_pay, seed)
                    fit_s = time_module.perf_counter() - t1
                per_model[name]["fit_s"].append(fit_s)
                if rep == 0:
                    per_model[name]["model_size"], per_model[name]["model_size_desc"] = model_size(name, m)
                sc_tot = 0.0
                for a, (tts, tids, tpay) in tests.items():
                    t2 = time_module.perf_counter()
                    if name in DEEP_DISPLAY:
                        m.score(tts, tids, tpay)
                    else:
                        score_model(name, m, tts, tids, tpay)
                    s = time_module.perf_counter() - t2
                    per_model[name]["score_s"][a].append(s)
                    sc_tot += s
                print(f"    {name:18s} fit {fit_s:8.2f}s | score total {sc_tot:8.2f}s")
            except Exception as exc:                  # noqa: BLE001
                per_model[name]["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
                print(f"    {name:18s} FAILED: {exc}")

    # aggregate
    agg = {}
    for name, d in per_model.items():
        if not d["fit_s"]:
            agg[name] = {"error": d.get("error", "no measurement")}
            continue
        all_scores = [s for a in d["score_s"] for s in d["score_s"][a]]
        n_test_total = sum(d["n_test_frames"].values())
        thr = [n_test_total / sum(d["score_s"][a][r] for a in d["score_s"])
               for r in range(len(d["fit_s"])) if all(len(d["score_s"][a]) > r for a in d["score_s"])]
        agg[name] = {
            "display": BASELINE_DISPLAY.get(name, DEEP_DISPLAY.get(name, name)),
            "fit_s_mean": float(np.mean(d["fit_s"])), "fit_s_sd": float(np.std(d["fit_s"], ddof=1)) if len(d["fit_s"]) > 1 else 0.0,
            "n_train_frames": d.get("n_train_frames_effective", d["n_train_frames"]),
            "train_throughput_frames_per_s": float(d.get("n_train_frames_effective", d["n_train_frames"]) / np.mean(d["fit_s"])),
            "score_s_total_mean": float(np.mean([sum(d["score_s"][a][r] for a in d["score_s"]) for r in range(len(d["fit_s"]))])),
            "n_test_frames_total": int(n_test_total),
            "inference_throughput_frames_per_s": float(np.mean(thr)) if thr else None,
            "inference_throughput_sd": float(np.std(thr, ddof=1)) if len(thr) > 1 else 0.0,
            "score_s_per_attack": {a: float(np.mean(v)) for a, v in d["score_s"].items() if v},
            "model_size": d.get("model_size"), "model_size_desc": d.get("model_size_desc"),
            "repeats": len(d["fit_s"]),
        }
    return {"n_train_frames": int(n_train), "n_holdout_frames": int(len(holdout_ts)),
            "attacks": {a: int(len(t[0])) for a, t in tests.items()}, "probes": agg,
            "grid_cost": checkpoint_cost(ds)}


def fmt_s(x):
    if x is None:
        return "--"
    return f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 1000 else f"{x:.0f}"


def fmt_kfps(x):
    return "--" if x is None else f"{x/1000:.0f}" if x >= 10000 else f"{x/1000:.1f}"


def write_latex(results, path, datasets):
    L = []
    L.append(r"\begin{table*}[!t]")
    L.append(r"\centering")
    hw = results["hardware"]
    L.append(r"\caption{Training wall-clock time and inference throughput of each probe on the undegraded ($\ell = 0$) training split, mean of %d repeats on one workstation (%s, %s; deep probes on %s). Training uses the 80\%% benign split (%s frames); throughput is measured over the benign holdout plus every representative attack file. Model size counts stored statistics (classical probes) or trainable weights (deep probes).}"
             % (results["_metadata"]["repeats"], hw.get("cpu", "CPU"), f"{hw.get('ram_gb', '?')}\\,GB RAM", hw.get("gpu") or "CPU",
                " / ".join(f"{results['datasets'][d]['n_train_frames']/1e3:.0f}k" for d in datasets if d in results["datasets"])))
    L.append(r"\label{tab:runtime}")
    L.append(r"\small")
    cols = "l" + "rr" * len(datasets) + "r"
    L.append(r"\begin{tabular}{@{}" + cols + "@{}}")
    L.append(r"\toprule")
    head = "Probe"
    for d in datasets:
        head += r" & \multicolumn{2}{c}{%s}" % DATASET_NAMES[d]
    head += r" & Model size \\"
    L.append(head)
    sub = ""
    for _ in datasets:
        sub += r" & Train (s) & Infer (kfps)"
    L.append(sub + r" & \\")
    L.append(r"\midrule")
    names = list(BASELINE_NAMES_V4) + [n for n in DEEP_DISPLAY
                                       if any(n in results["datasets"][d]["probes"] for d in datasets if d in results["datasets"])]
    for name in names:
        row = BASELINE_DISPLAY.get(name, DEEP_DISPLAY.get(name, name))
        size = None
        for d in datasets:
            p = results["datasets"].get(d, {}).get("probes", {}).get(name)
            if p and "fit_s_mean" in p:
                row += f" & {fmt_s(p['fit_s_mean'])} & {fmt_kfps(p['inference_throughput_frames_per_s'])}"
                size = size or p.get("model_size")
            else:
                row += " & -- & --"
        row += f" & {size:,}" if size else " & --"
        L.append(row + r" \\")
    L.append(r"\midrule")
    row = r"\emph{Full grid, per cell (10 probes)}"
    for d in datasets:
        gc = results["datasets"].get(d, {}).get("grid_cost") or {}
        row += f" & {fmt_s(gc.get('elapsed_s_mean'))} & --"
    row += r" & \\"
    L.append(row)
    row = r"\emph{Full grid, total (h)}"
    for d in datasets:
        gc = results["datasets"].get(d, {}).get("grid_cost") or {}
        row += f" & {gc.get('elapsed_h_total', float('nan')):.1f} & --"
    row += r" & \\"
    L.append(row)
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="car_hacking,mirgu,road")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--deep", default="lstm,transformer,transformer_nf", help="comma list or 'none'")
    ap.add_argument("--deep-datasets", default="car_hacking")
    ap.add_argument("--deep-epochs", type=int, default=30)
    ap.add_argument("--cost-only", action="store_true",
                    help="recompute grid_cost from checkpoints into a copy of the existing JSON (no re-timing)")
    ap.add_argument("--source-json", default=None,
                    help="JSON read by --cost-only (default: archived outputs/reviewer/05_runtime/runtime_table_v4.json)")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: new outputs/runs/measure_runtime_<ts>/)")
    args = ap.parse_args()
    datasets = [d for d in args.datasets.split(",") if d]
    deep = [] if args.deep == "none" else [d for d in args.deep.split(",") if d]
    deep_ds = set(args.deep_datasets.split(","))

    out_dir = default_out_dir("measure_runtime", args.out_dir)
    json_path = out_path(out_dir, "runtime_table_v4.json")
    tex_path = out_path(out_dir, "runtime_table_v4.tex")
    if args.cost_only:
        source = Path(args.source_json) if args.source_json else ARCHIVED_DIR / "runtime_table_v4.json"
        with open(source, encoding="utf-8") as fh:
            results = json.load(fh)
        for ds in datasets:
            if ds in results["datasets"]:
                results["datasets"][ds]["grid_cost"] = checkpoint_cost(ds)
                print(f"{ds}: grid_cost -> {json.dumps(results['datasets'][ds]['grid_cost'])}")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=str)
        write_latex(results, tex_path, datasets)
        print(f"Updated: {json_path}\nUpdated: {tex_path}")
        return
    results = {"_metadata": {"script": "src/step3/measure_runtime.py", "repeats": args.repeats,
                             "seeds": SEEDS[:args.repeats], "deep_epochs": args.deep_epochs,
                             "timer": "time.perf_counter wall-clock", "level": 0.0},
               "hardware": hardware_info(), "datasets": {}}
    print("Hardware:", json.dumps(results["hardware"]))
    for ds in datasets:
        results["datasets"][ds] = measure_dataset(ds, args.repeats, deep if ds in deep_ds else [], args.deep_epochs)
        with open(json_path, "w", encoding="utf-8") as fh:        # save after each dataset
            json.dump(results, fh, indent=2, default=str)
        print(f"  [saved {json_path}]")
    write_latex(results, tex_path, datasets)
    print(f"\nSaved: {json_path}\nSaved: {tex_path}")


if __name__ == "__main__":
    main()
