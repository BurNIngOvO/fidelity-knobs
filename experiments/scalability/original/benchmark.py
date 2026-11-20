"""Bounded input-size benchmark; reuse the paper's existing loaders and probes.

Run with the project's Python interpreter. Each measurement uses a fresh child
process. Scoring the same benign prefix is a resource measurement, not an IDS
accuracy evaluation. Nothing in the frozen detection experiments is modified.
"""
from pathlib import Path
import argparse
import csv
import gc
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
THREAD_ENV = {k: "1" for k in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT")}
os.environ.update(THREAD_ENV)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import psutil
from threadpoolctl import threadpool_info, threadpool_limits
from step3.measure_runtime import fit_one, load_config, model_size, score_model
from step2.utils import load_benign_arrays
from step2.main import TRAIN_BENIGN_FRACTION
from step3.revision_followup.common import array_hash, file_hash

SIZES = (50_000, 200_000, 791_096)
PROBES = ("timing_gmm", "sequence", "hybrid")
SEED = 42
SAMPLE_SECONDS = 0.01


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def measured(call):
    """Wall time and sampled working-set RSS, including beginning/end samples."""
    process = psutil.Process()
    gc.collect()
    baseline = process.memory_info().rss
    samples = [baseline]
    stop = threading.Event()

    def monitor():
        while not stop.wait(SAMPLE_SECONDS):
            samples.append(process.memory_info().rss)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    start = time.perf_counter()
    value = call()
    elapsed = time.perf_counter() - start
    samples.append(process.memory_info().rss)
    stop.set()
    monitor_thread.join()
    return value, {"seconds": elapsed, "baseline_rss_bytes": baseline,
                   "peak_rss_bytes": max(samples),
                   "additional_peak_rss_bytes": max(samples) - baseline,
                   "rss_samples": len(samples)}


def worker(probe, n, repeat):
    # Each file contains exactly this prefix, so larger arrays do not inflate
    # the smaller-input worker's memory baseline. Loading is outside the timer.
    with np.load(OUT / f"input_{n}.npz") as archive:
        ts, ids, payload = (archive[k] for k in ("timestamps", "ids", "payload"))
    for array in (ts, ids, payload):
        array.flags.writeable = False
    expected = json.loads((OUT / "protocol.json").read_text())["prefix_sha256"][str(n)]
    assert array_hash(ts, ids, payload) == expected
    np.random.seed(SEED)
    with threadpool_limits(limits=1):
        model, fit = measured(lambda: fit_one(probe, ts, ids, payload, SEED))
        scores, score = measured(lambda: score_model(probe, model, ts, ids, payload))
        pools = threadpool_info()
    assert len(scores) == n and np.isfinite(scores).all()
    assert array_hash(ts, ids, payload) == expected
    assert not psutil.Process().children(recursive=True)
    result = {"probe": probe, "frames": n, "repeat": repeat, "seed": SEED,
              "pid": os.getpid(), "fit": fit, "score": score,
              "score_sha256": array_hash(scores), "input_sha256": expected,
              "model_size": model_size(probe, model), "threadpools": pools}
    if hasattr(model, "fit_diagnostics"):
        result["fit_diagnostics"] = model.fit_diagnostics()
    write_json(OUT / "trials" / f"{probe}_{n}_{repeat}.json", result)


def prepare():
    config = load_config("car_hacking")
    ts, ids, dlc, payload, labels = load_benign_arrays(config, max_frames=1_000_000)
    split = int(len(ts) * TRAIN_BENIGN_FRACTION)
    assert split == SIZES[-1] and np.all(labels == 0)
    training_hash = array_hash(ts[:split], ids[:split], dlc[:split], payload[:split])
    archived = json.loads((ROOT / "outputs/runs/availability_2026-10-02_parallel/car_hacking/FREEZE.json").read_text())
    assert training_hash == archived["inputs"]["training_sha256"]
    prefix_hashes = {}
    for n in SIZES:
        np.savez(OUT / f"input_{n}.npz", timestamps=ts[:n], ids=ids[:n], payload=payload[:n])
        prefix_hashes[str(n)] = array_hash(ts[:n], ids[:n], payload[:n])
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Car-Hacking primary benign file, first 1000000 physical lines, chronological 80% training split",
        "loaded_frames": len(ts), "training_frames": split,
        "full_training_sha256_ts_ids_dlc_payload": training_hash,
        "source_file": str(config.get_benign_files()[0].path),
        "source_file_sha256": file_hash(config.get_benign_files()[0].path),
        "prefix_sha256": prefix_hashes, "sizes": SIZES, "probes": PROBES,
        "repeats": 3, "fixed_model_seed": SEED,
        "scoring": "Same benign prefix as fit; computational cost only, no detection metric or generalization claim.",
        "measurement": "Fresh process per probe/size/repeat. Fit includes construction and feature extraction; score includes feature extraction and frame-score assembly. Imports and disk loading excluded. No precomputed features.",
        "memory": "Process resident working-set bytes (psutil RSS), sampled every 10 ms plus beginning/end. Pre-fit baseline includes interpreter/libraries/input arrays; pre-score baseline additionally includes the fitted model and allocator-retained memory. Additional peak is sampled peak minus the respective baseline. Short-lived peaks may be missed.",
        "threads": THREAD_ENV, "threadpoolctl_limit": 1,
        "run_order": "27 cells shuffled with Python random.Random(20261003); executed sequentially",
        "scope": "One workstation and three lengths, illustrative input-size sensitivity rather than asymptotic, multi-vehicle, or embedded real-time validation."
    }
    write_json(OUT / "protocol.json", protocol)
    import scipy
    import sklearn
    import joblib
    cpu_name = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip()
    hardware = {"os": platform.platform(), "cpu": cpu_name or platform.processor(),
                "logical_cores": psutil.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
                "ram_bytes": psutil.virtual_memory().total, "python": sys.version,
                "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "psutil": psutil.__version__,
                "joblib": joblib.__version__}
    source_names = ["src/step3/measure_runtime.py", "src/step2/main.py", "src/step2/utils.py",
                    "src/step3/main.py", "src/configs/car_hacking.py", "src/core/parsers.py",
                    "src/step3/revision_followup/common.py", "src/core/paths.py"]
    sources = {name: file_hash(ROOT / name) for name in source_names}
    sources[str(Path(__file__).relative_to(ROOT))] = file_hash(__file__)
    write_json(OUT / "FREEZE.json", {"protocol": protocol, "hardware": hardware, "sources": sources})


def summarize():
    rows = [json.loads(path.read_text()) for path in sorted((OUT / "trials").glob("*.json"))]
    assert len(rows) == 27
    assert len({(r["probe"], r["frames"], r["repeat"]) for r in rows}) == 27
    flat = []
    for row in rows:
        for phase in ("fit", "score"):
            flat.append({k: row[k] for k in ("probe", "frames", "repeat", "seed", "pid")} |
                        {"phase": phase} | row[phase])
    with (OUT / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)
    summary = []
    for probe in PROBES:
        for n in SIZES:
            cells = [r for r in rows if r["probe"] == probe and r["frames"] == n]
            assert len(cells) == 3 and len({r["score_sha256"] for r in cells}) == 1
            for phase in ("fit", "score"):
                values = [r[phase] for r in cells]
                record = {"probe": probe, "frames": n, "phase": phase, "repeats": 3}
                for field in ("seconds", "baseline_rss_bytes", "peak_rss_bytes", "additional_peak_rss_bytes"):
                    samples = [r[field] for r in values]
                    record.update({field + "_mean": float(np.mean(samples)),
                                   field + "_sd": float(np.std(samples, ddof=1)),
                                   field + "_min": min(samples), field + "_max": max(samples)})
                summary.append(record)
    write_json(OUT / "results.json", {"complete": True, "trials": rows, "summary": summary})
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3, metavar=("PROBE", "FRAMES", "REPEAT"))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], int(args.worker[1]), int(args.worker[2]))
        return
    if args.summarize:
        summarize()
        return
    if (OUT / "FREEZE.json").exists():
        raise RuntimeError("Existing frozen run: use a new directory instead of overwriting measurements")
    (OUT / "trials").mkdir(exist_ok=True)
    prepare()
    order = [(p, n, r) for p in PROBES for n in SIZES for r in (1, 2, 3)]
    random.Random(20261003).shuffle(order)
    write_json(OUT / "run_order.json", order)
    start = time.perf_counter()
    for index, (probe, n, repeat) in enumerate(order, 1):
        completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", probe, str(n), str(repeat)],
                                   capture_output=True, text=True, timeout=120, env=dict(os.environ))
        (OUT / "trials" / f"{probe}_{n}_{repeat}.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
        completed.check_returncode()
        print(f"{index}/27 completed: {probe} {n} repeat {repeat}; elapsed {time.perf_counter()-start:.1f}s", flush=True)
    summarize()


if __name__ == "__main__":
    main()
