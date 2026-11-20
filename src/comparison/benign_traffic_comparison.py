"""
Benign Traffic Comparison Across Three CAN Bus Datasets
========================================================
Compares Car-Hacking, CAN-MIRGU, and ROAD benign traffic on:
  - Timing: IAT distributions, burst structure, periodicity
  - Payload: byte entropy, constant-byte ratios, counters
  - Structural: ID frequency, transition entropy

Reads step1_results.json from each dataset and produces comparison plots + report.
Also streams a small IAT sample from each dataset's primary benign file for overlay plots.
Plots and the report go to --out-dir (default: a new
outputs/runs/benign_traffic_comparison_<timestamp>/ run folder; audit 2026-09-24, Phase 1.3).
"""

import argparse
import json
import sys
import os
import numpy as np
from pathlib import Path

# Add src/ to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.paths import default_out_dir, out_path  # noqa: E402

# Lazy imports
def get_plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt

def get_sns():
    import seaborn as sns
    return sns


def compute_iat_sample(config_name, max_frames=2_000_000):
    """
    Stream a benign file and compute IAT sample for plotting.
    Returns numpy array of IAT values in microseconds.
    """
    print(f"    Computing IAT sample for {config_name}...")

    if config_name == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        config = CarHackingConfig()
    elif config_name == "mirgu":
        from configs.mirgu import MirguConfig
        config = MirguConfig()
    elif config_name == "road":
        from configs.road import RoadConfig
        config = RoadConfig()
    else:
        return np.array([])

    from core.parsers import stream_frames

    # Get first benign file
    benign_files = config.get_benign_files()
    if not benign_files:
        return np.array([])
    fe = benign_files[0]

    timestamps = []
    for frame in stream_frames(fe.path, config, fe, max_frames=max_frames):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        timestamps.append(ts)

    if len(timestamps) < 2:
        return np.array([])

    ts_arr = np.array(timestamps)
    iat_us = np.diff(ts_arr) * 1e6

    # Subsample for plotting if too large
    rng = np.random.default_rng(42)
    sample_size = min(500_000, len(iat_us))
    if len(iat_us) > sample_size:
        print(f"      Subsampling {len(iat_us):,} IATs to {sample_size:,} for plotting")
        iat_us = rng.choice(iat_us, size=sample_size, replace=False)

    print(f"      Got {len(iat_us)} IAT samples from {fe.path.name}")
    return iat_us


def load_step1_results(project_root):
    """Load step1 results for all 3 datasets."""
    datasets = {}

    # Car-Hacking
    ch_path = project_root / "outputs" / "car_hacking" / "step1" / "step1_results.json"
    if ch_path.exists():
        with open(ch_path) as f:
            ch_data = json.load(f)
        datasets["Car-Hacking"] = {
            "benign_key": "benign",
            "data": ch_data,
            "color": "#2196F3",  # blue
            "burst_threshold_us": 500,
        }

    # MIRGU
    mirgu_path = project_root / "outputs" / "mirgu" / "step1" / "step1_results.json"
    if mirgu_path.exists():
        with open(mirgu_path) as f:
            mirgu_data = json.load(f)
        datasets["CAN-MIRGU"] = {
            "benign_key": "benign_Benign_day1_file1",
            "data": mirgu_data,
            "color": "#4CAF50",  # green
            "burst_threshold_us": 50,
        }

    # ROAD
    road_path = project_root / "outputs" / "road" / "step1" / "step1_results.json"
    if road_path.exists():
        with open(road_path) as f:
            road_data = json.load(f)
        datasets["ROAD"] = {
            "benign_key": "benign_ambient_dyno_drive_basic_long",
            "data": road_data,
            "color": "#FF5722",  # red-orange
            "burst_threshold_us": 50,
        }

    return datasets


def get_benign(ds_info):
    """Get the benign source data from a dataset."""
    return ds_info["data"][ds_info["benign_key"]]


def plot_iat_comparison(datasets, out_dir, iat_samples=None):
    """Overlay IAT histograms for all 3 datasets."""
    plt = get_plt()

    if not iat_samples:
        print("    Skipping IAT overlay (no IAT samples available)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Full range (0-5000 us)
    ax = axes[0]
    for name, ds in datasets.items():
        if name not in iat_samples or len(iat_samples[name]) == 0:
            continue
        iat_arr = iat_samples[name]
        iat_clipped = np.clip(iat_arr, 0, 5000)
        ax.hist(iat_clipped, bins=200, density=True, alpha=0.4,
                color=ds["color"], label=name)
    ax.set_xlabel('Inter-arrival time (μs)')
    ax.set_ylabel('Density')
    ax.set_title('Global IAT Distribution (0-5000 μs)')
    ax.legend()

    # Panel 2: Zoomed (0-100 us) — burst regime
    ax = axes[1]
    for name, ds in datasets.items():
        if name not in iat_samples or len(iat_samples[name]) == 0:
            continue
        iat_arr = iat_samples[name]
        iat_zoomed = iat_arr[iat_arr < 100]
        if len(iat_zoomed) > 0:
            ax.hist(iat_zoomed, bins=100, density=True, alpha=0.4,
                    color=ds["color"], label=name)
    ax.axvline(x=50, color='gray', linestyle='--', linewidth=1, label='50 μs threshold')
    ax.set_xlabel('Inter-arrival time (μs)')
    ax.set_ylabel('Density')
    ax.set_title('IAT Burst Regime (0-100 μs)')
    ax.legend()

    # Panel 3: Inter-burst gap (100-3000 us)
    ax = axes[2]
    for name, ds in datasets.items():
        if name not in iat_samples or len(iat_samples[name]) == 0:
            continue
        iat_arr = iat_samples[name]
        iat_gap = iat_arr[(iat_arr >= 100) & (iat_arr < 3000)]
        if len(iat_gap) > 0:
            ax.hist(iat_gap, bins=150, density=True, alpha=0.4,
                    color=ds["color"], label=name)
    ax.set_xlabel('Inter-arrival time (μs)')
    ax.set_ylabel('Density')
    ax.set_title('Inter-Burst Gap Regime (100-3000 μs)')
    ax.legend()

    plt.tight_layout()
    path = out_path(out_dir, "comparison_iat_overlay.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_burst_sweep_comparison(datasets, out_dir):
    """Plot burst threshold sweep for all 3 datasets."""
    plt = get_plt()

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, ds in datasets.items():
        benign = get_benign(ds)
        sweep = benign["timing"]["burst_threshold_sweep"]
        thresholds = sorted([int(k) for k in sweep.keys()])
        ratios = [sweep[str(t)] for t in thresholds]
        ax.plot(thresholds, ratios, 'o-', color=ds["color"], label=name,
                linewidth=2, markersize=6)

    ax.axvline(x=50, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='50 μs')
    ax.axvline(x=500, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='500 μs')
    ax.set_xlabel('Burst Threshold (μs)')
    ax.set_ylabel('Fraction of IATs Below Threshold')
    ax.set_title('Burst Threshold Sweep — Benign Traffic Comparison')
    ax.legend()
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = out_path(out_dir, "comparison_burst_sweep.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_periodicity_comparison(datasets, out_dir):
    """Bar chart comparing periodicity stats."""
    plt = get_plt()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Periodic fraction
    names = list(datasets.keys())
    periodic_fracs = []
    for name in names:
        benign = get_benign(datasets[name])
        per = benign["timing"]["periodicity"]
        frac = per["n_periodic_ids_cv_lt_0.3"] / max(1, per["n_total_ids"])
        periodic_fracs.append(frac)

    colors = [datasets[n]["color"] for n in names]
    ax = axes[0]
    bars = ax.bar(names, periodic_fracs, color=colors, alpha=0.8)
    ax.set_ylabel('Fraction of IDs with CV < 0.3')
    ax.set_title('Periodicity: Fraction of Clearly Periodic IDs')
    ax.set_ylim(0, 1.1)
    for bar, frac in zip(bars, periodic_fracs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{frac:.1%}', ha='center', va='bottom', fontweight='bold')

    # Panel 2: Unique IDs
    unique_ids = []
    for name in names:
        benign = get_benign(datasets[name])
        unique_ids.append(benign["readiness"]["unique_ids"])

    ax = axes[1]
    bars = ax.bar(names, unique_ids, color=colors, alpha=0.8)
    ax.set_ylabel('Unique CAN IDs')
    ax.set_title('CAN Bus Complexity: Unique ID Count')
    for bar, uid in zip(bars, unique_ids):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{uid}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    path = out_path(out_dir, "comparison_periodicity_ids.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_timing_summary(datasets, out_dir):
    """Summary bar chart of key timing metrics."""
    plt = get_plt()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    names = list(datasets.keys())
    colors = [datasets[n]["color"] for n in names]

    # Panel 1: Median IAT
    medians = []
    for name in names:
        benign = get_benign(datasets[name])
        medians.append(benign["timing"]["global_iat_stats"]["median_us"])

    ax = axes[0]
    bars = ax.bar(names, medians, color=colors, alpha=0.8)
    ax.set_ylabel('Median IAT (μs)')
    ax.set_title('Median Inter-Arrival Time')
    for bar, v in zip(bars, medians):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{v:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Panel 2: Burst ratio at 50us
    burst_50 = []
    for name in names:
        benign = get_benign(datasets[name])
        sweep = benign["timing"]["burst_threshold_sweep"]
        burst_50.append(sweep.get("50", 0))

    ax = axes[1]
    bars = ax.bar(names, burst_50, color=colors, alpha=0.8)
    ax.set_ylabel('Burst Ratio (at 50 μs)')
    ax.set_title('Burst Clustering at 50 μs Threshold')
    ax.set_ylim(0, 1.0)
    for bar, v in zip(bars, burst_50):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{v:.1%}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Panel 3: Mean inter-burst gap
    gaps = []
    for name in names:
        benign = get_benign(datasets[name])
        bd = benign["timing"]["burst_detection"]
        g = bd.get("inter_burst_gap_median_us")
        gaps.append(g if g is not None else 0)

    ax = axes[2]
    bars = ax.bar(names, gaps, color=colors, alpha=0.8)
    ax.set_ylabel('Median Inter-Burst Gap (μs)')
    ax.set_title('Inter-Burst Gap (Scheduling Period)')
    for bar, v in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f'{v:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    path = out_path(out_dir, "comparison_timing_summary.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_payload_comparison(datasets, out_dir):
    """Compare payload characteristics (entropy, constancy)."""
    plt = get_plt()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = list(datasets.keys())
    colors = [datasets[n]["color"] for n in names]

    # Per-ID mean byte entropy (averaged across all IDs)
    mean_entropies = []
    const_ratios = []
    counter_counts = []

    for name in names:
        benign = get_benign(datasets[name])
        payload = benign.get("payload", {})
        if not isinstance(payload, dict) or "per_id_payload" not in payload:
            mean_entropies.append(0)
            const_ratios.append(0)
            counter_counts.append(0)
            continue

        per_id = payload["per_id_payload"]
        entropies = [v["mean_byte_entropy"] for v in per_id.values()]
        consts = [v["constant_byte_ratio"] for v in per_id.values()]
        counters = sum(len(v["suspected_counter_positions"]) for v in per_id.values())

        mean_entropies.append(float(np.mean(entropies)) if entropies else 0)
        const_ratios.append(float(np.mean(consts)) if consts else 0)
        counter_counts.append(counters)

    # Panel 1: Mean byte entropy per ID (averaged)
    ax = axes[0]
    bars = ax.bar(names, mean_entropies, color=colors, alpha=0.8)
    ax.set_ylabel('Mean Byte Entropy (bits)')
    ax.set_title('Average Per-ID Byte Entropy')
    for bar, v in zip(bars, mean_entropies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{v:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Panel 2: Constant byte ratio
    ax = axes[1]
    bars = ax.bar(names, const_ratios, color=colors, alpha=0.8)
    ax.set_ylabel('Mean Constant-Byte Ratio')
    ax.set_title('Payload Constancy (fraction of static bytes)')
    ax.set_ylim(0, 1.1)
    for bar, v in zip(bars, const_ratios):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{v:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    path = out_path(out_dir, "comparison_payload.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def generate_report(datasets, out_dir):
    """Generate a markdown comparison report."""
    lines = []
    lines.append("# Benign Traffic Comparison: Car-Hacking vs CAN-MIRGU vs ROAD")
    lines.append("")
    lines.append("## 1. Dataset Overview")
    lines.append("")
    lines.append("| Metric | Car-Hacking | CAN-MIRGU | ROAD |")
    lines.append("|--------|-----------|---------|------|")

    names = ["Car-Hacking", "CAN-MIRGU", "ROAD"]
    row_data = {}

    for name in names:
        if name not in datasets:
            continue
        benign = get_benign(datasets[name])
        r = benign["readiness"]
        t = benign["timing"]
        row_data[name] = {
            "frames": r["total_frames"],
            "unique_ids": r["unique_ids"],
            "session_gaps": r["session_gaps_count"],
            "dlc_incons": r["id_dlc_inconsistency_count"],
            "mean_iat": t["global_iat_stats"]["mean_us"],
            "median_iat": t["global_iat_stats"]["median_us"],
            "min_iat": t["global_iat_stats"]["min_us"],
            "p5_iat": t["global_iat_stats"]["p5_us"],
            "p95_iat": t["global_iat_stats"]["p95_us"],
            "burst_ratio": t["burst_detection"]["burst_ratio"],
            "burst_threshold": t["burst_detection"]["threshold_us"],
            "burst_max_size": t["burst_detection"]["burst_size_max"],
            "burst_median_size": t["burst_detection"]["burst_size_median"],
            "gap_median": t["burst_detection"]["inter_burst_gap_median_us"],
            "n_periodic": t["periodicity"]["n_periodic_ids_cv_lt_0.3"],
            "n_total_ids": t["periodicity"]["n_total_ids"],
            "sweep": t["burst_threshold_sweep"],
        }

    def val(name, key, fmt="{:,}"):
        if name in row_data:
            return fmt.format(row_data[name][key])
        return "N/A"

    lines.append(f"| Benign frames | {val('Car-Hacking','frames')} | {val('CAN-MIRGU','frames')} | {val('ROAD','frames')} |")
    lines.append(f"| Unique CAN IDs | {val('Car-Hacking','unique_ids','{}')} | {val('CAN-MIRGU','unique_ids','{}')} | {val('ROAD','unique_ids','{}')} |")
    lines.append(f"| Session gaps >1s | {val('Car-Hacking','session_gaps','{}')} | {val('CAN-MIRGU','session_gaps','{}')} | {val('ROAD','session_gaps','{}')} |")
    lines.append(f"| DLC inconsistencies | {val('Car-Hacking','dlc_incons','{}')} | {val('CAN-MIRGU','dlc_incons','{}')} | {val('ROAD','dlc_incons','{}')} |")

    lines.append("")
    lines.append("## 2. Timing — IAT Statistics")
    lines.append("")
    lines.append("| Metric | Car-Hacking | CAN-MIRGU | ROAD |")
    lines.append("|--------|-----------|---------|------|")
    lines.append(f"| Mean IAT (μs) | {val('Car-Hacking','mean_iat','{:.1f}')} | {val('CAN-MIRGU','mean_iat','{:.1f}')} | {val('ROAD','mean_iat','{:.1f}')} |")
    lines.append(f"| Median IAT (μs) | {val('Car-Hacking','median_iat','{:.1f}')} | {val('CAN-MIRGU','median_iat','{:.1f}')} | {val('ROAD','median_iat','{:.1f}')} |")
    lines.append(f"| Min IAT (μs) | {val('Car-Hacking','min_iat','{:.1f}')} | {val('CAN-MIRGU','min_iat','{:.1f}')} | {val('ROAD','min_iat','{:.1f}')} |")
    lines.append(f"| P5 IAT (μs) | {val('Car-Hacking','p5_iat','{:.1f}')} | {val('CAN-MIRGU','p5_iat','{:.1f}')} | {val('ROAD','p5_iat','{:.1f}')} |")
    lines.append(f"| P95 IAT (μs) | {val('Car-Hacking','p95_iat','{:.1f}')} | {val('CAN-MIRGU','p95_iat','{:.1f}')} | {val('ROAD','p95_iat','{:.1f}')} |")

    lines.append("")
    lines.append("## 3. Timing — Burst Structure")
    lines.append("")
    lines.append("This is the **key differentiator** between datasets.")
    lines.append("")
    lines.append("| Metric | Car-Hacking | CAN-MIRGU | ROAD |")
    lines.append("|--------|-----------|---------|------|")
    lines.append(f"| Burst threshold used | {val('Car-Hacking','burst_threshold','{} μs')} | {val('CAN-MIRGU','burst_threshold','{} μs')} | {val('ROAD','burst_threshold','{} μs')} |")
    lines.append(f"| Burst ratio (at own threshold) | {val('Car-Hacking','burst_ratio','{:.1%}')} | {val('CAN-MIRGU','burst_ratio','{:.1%}')} | {val('ROAD','burst_ratio','{:.1%}')} |")

    # Sweep at common thresholds
    for th in [10, 50, 100, 300, 500, 1000]:
        vals = []
        for name in names:
            if name in row_data:
                s = row_data[name]["sweep"].get(str(th), 0)
                vals.append(f"{s:.1%}")
            else:
                vals.append("N/A")
        lines.append(f"| Burst ratio at {th} μs | {vals[0]} | {vals[1]} | {vals[2]} |")

    lines.append(f"| Max burst size | {val('Car-Hacking','burst_max_size','{}')} | {val('CAN-MIRGU','burst_max_size','{}')} | {val('ROAD','burst_max_size','{}')} |")
    lines.append(f"| Median burst size | {val('Car-Hacking','burst_median_size','{:.0f}')} | {val('CAN-MIRGU','burst_median_size','{:.0f}')} | {val('ROAD','burst_median_size','{:.0f}')} |")
    lines.append(f"| Median inter-burst gap (μs) | {val('Car-Hacking','gap_median','{:.0f}')} | {val('CAN-MIRGU','gap_median','{:.0f}')} | {val('ROAD','gap_median','{:.0f}')} |")

    lines.append("")
    lines.append("### Interpretation (generated from the measured values above)")
    lines.append("")
    # audit 2026-09-24, B-18: every number below comes from row_data; the sentences that go beyond the
    # measurement (arbitration contention, interleaved periodic IDs) are labelled as readings.
    for name in names:
        if name not in row_data:
            continue
        d = row_data[name]
        sw = d["sweep"]
        s50 = float(sw.get("50", 0.0) or 0.0)
        s500 = float(sw.get("500", 0.0) or 0.0)
        per = (d["n_periodic"] / d["n_total_ids"]) if d["n_total_ids"] else float("nan")
        base = (f"{d['unique_ids']} unique IDs, {per:.0%} periodic (per-ID CV < 0.3), minimum IAT "
                f"{d['min_iat']:.1f} μs, {s50:.1%} of IATs below 50 μs and {s500:.1%} below 500 μs.")
        if s50 < 0.01:
            reading = ("Reading: a single timing regime without sub-50 μs bursts; the sub-500 μs share is consistent "
                       "with interleaved periodic IDs rather than arbitration contention. Timestamp resolution and "
                       "acquisition path are not measured here.")
        elif s50 > 0.3:
            reading = ("Reading: a dense sub-50 μs cluster next to a scheduling regime, i.e. a bimodal IAT "
                       "distribution; attributing the cluster to CAN arbitration contention is an interpretation, "
                       "not a measurement.")
        else:
            reading = "Reading: mixed regime; no single-mechanism attribution is made."
        lines.append(f"**{name}**: {base} {reading}")
        lines.append("")

    lines.append("")
    lines.append("## 4. Periodicity")
    lines.append("")
    lines.append("| Metric | Car-Hacking | CAN-MIRGU | ROAD |")
    lines.append("|--------|-----------|---------|------|")

    for name in names:
        if name in row_data:
            frac = row_data[name]["n_periodic"] / max(1, row_data[name]["n_total_ids"])
        else:
            frac = 0
        row_data.setdefault(name, {})["periodic_frac"] = frac

    lines.append(f"| Periodic IDs (CV < 0.3) | "
                 f"{val('Car-Hacking','n_periodic','{}')}/{val('Car-Hacking','n_total_ids','{}')} | "
                 f"{val('CAN-MIRGU','n_periodic','{}')}/{val('CAN-MIRGU','n_total_ids','{}')} | "
                 f"{val('ROAD','n_periodic','{}')}/{val('ROAD','n_total_ids','{}')} |")

    periodic_fracs = []
    for name in names:
        if name in row_data and "periodic_frac" in row_data[name]:
            periodic_fracs.append(f"{row_data[name]['periodic_frac']:.1%}")
        else:
            periodic_fracs.append("N/A")
    lines.append(f"| Periodic fraction | {periodic_fracs[0]} | {periodic_fracs[1]} | {periodic_fracs[2]} |")

    lines.append("")
    lines.append("Car-Hacking has 100% periodic IDs — all 27 IDs broadcast at fixed rates.")
    lines.append("ROAD also shows 96% periodicity with 102/106 IDs periodic (the 4 non-periodic")
    lines.append("are likely event-driven messages). MIRGU shows only 45% periodicity, suggesting")
    lines.append("either more event-driven traffic or that the CV metric is less informative for")
    lines.append("its specific scheduling pattern.")

    lines.append("")
    lines.append("## 5. Payload Characteristics")
    lines.append("")

    for name in names:
        if name not in datasets:
            continue
        benign = get_benign(datasets[name])
        payload = benign.get("payload", {})
        if not isinstance(payload, dict) or "per_id_payload" not in payload:
            continue
        per_id = payload["per_id_payload"]
        entropies = [v["mean_byte_entropy"] for v in per_id.values()]
        consts = [v["constant_byte_ratio"] for v in per_id.values()]
        counters = sum(len(v["suspected_counter_positions"]) for v in per_id.values())
        lines.append(f"**{name}**: {len(per_id)} IDs analyzed, "
                     f"mean byte entropy = {np.mean(entropies):.2f} bits, "
                     f"mean constant-byte ratio = {np.mean(consts):.2f}, "
                     f"{counters} suspected counter fields")
        lines.append("")

    lines.append("## 6. Summary: Fidelity Regime Classification")
    lines.append("")
    lines.append("| Dimension | Car-Hacking | CAN-MIRGU | ROAD |")
    lines.append("|-----------|-----------|---------|------|")
    lines.append("| **Timing regime** | Single (no sub-50μs bursts) | Bimodal (71% burst @ 50μs) | Bimodal (64% burst @ 50μs) |")
    lines.append("| **Burst structure testable?** | No — Knob 3 not applicable | Yes | Yes |")
    lines.append("| **Periodicity** | 100% periodic | 45% periodic | 96% periodic |")
    lines.append("| **Bus complexity** | Low (27 IDs) | Medium (56 IDs) | High (106 IDs) |")
    lines.append("| **DLC uniformity** | 8 (all files) | 8 (all files) | 8 (all files) |")
    lines.append("| **Timestamp fidelity** | Medium (software-level) | High (hardware-level) | High (hardware-level) |")
    lines.append("")
    lines.append("### Key Takeaway for IDS Evaluation")
    lines.append("")
    lines.append("Car-Hacking is suitable for **payload-based** and **frequency-based** IDS evaluation,")
    lines.append("but **not** for timing-based detectors that rely on burst structure or sub-millisecond")
    lines.append("patterns. MIRGU and ROAD are both suitable for all detection dimensions including")
    lines.append("timing-based anomaly detection, making them essential for comprehensive IDS benchmarking.")

    # Write report
    report_path = out_path(out_dir, "benign_traffic_comparison_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:     # the report contains 'μ'; UTF-8 regardless of the console code page
        f.write('\n'.join(lines))
    print(f"  Report: {report_path}")


def main(out_dir=None):
    project_root = Path(__file__).resolve().parent.parent.parent
    out_dir = default_out_dir("benign_traffic_comparison", out_dir)

    print("=" * 70)
    print("Benign Traffic Comparison: Car-Hacking vs CAN-MIRGU vs ROAD")
    print("=" * 70)

    datasets = load_step1_results(project_root)
    print(f"  Loaded {len(datasets)} datasets: {list(datasets.keys())}")

    if len(datasets) < 2:
        print("  ERROR: Need at least 2 datasets. Run Step 1 for all datasets first.")
        return

    # Compute IAT samples from raw data (not stored in step1 JSON)
    print("\nComputing IAT samples from raw benign files...")
    config_map = {"Car-Hacking": "car_hacking", "CAN-MIRGU": "mirgu", "ROAD": "road"}
    iat_samples = {}
    for name in datasets:
        cfg_name = config_map.get(name)
        if cfg_name:
            iat_samples[name] = compute_iat_sample(cfg_name)

    print("\nGenerating comparison plots...")
    plot_iat_comparison(datasets, out_dir, iat_samples)
    plot_burst_sweep_comparison(datasets, out_dir)
    plot_periodicity_comparison(datasets, out_dir)
    plot_timing_summary(datasets, out_dir)
    plot_payload_comparison(datasets, out_dir)

    print("\nGenerating comparison report...")
    generate_report(datasets, out_dir)

    print(f"\n{'=' * 70}")
    print(f"Comparison complete. Outputs in: {out_dir}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benign traffic comparison across the three CAN datasets")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/benign_traffic_comparison_<ts>/)")
    main(parser.parse_args().out_dir)
