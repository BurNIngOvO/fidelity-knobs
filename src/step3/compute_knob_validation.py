"""
Step 3 — Knob Validation Metrics (Selectivity Profile)
=======================================================

Proves each knob actually changes its intended fidelity dimension by
computing before/after statistics on degraded data.  Produces a
"selectivity profile": primary target dimension shows large monotonic
change; off-target dimensions stay flat near zero.

NO IDS training — pure data statistics.  Runtime ~5 minutes.

Outputs (written to the run folder ``--out-dir``, default: a new
outputs/runs/compute_knob_validation_<timestamp>/; the archived copies under
outputs/paper_figures*/ are frozen — audit 2026-09-24, Phase 1.3):
  - knob_validation_metrics.json
  - fig_knob_validation.{png,pdf}
  - knob_validation_table.tex

Usage:
    python src/step3/compute_knob_validation.py [--out-dir DIR]
"""

import inspect
import json
import sys
import io
import time as time_module
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy import stats as scipy_stats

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

from step3.main import degrade_training_data
from step3.rng import make_rng, load_profile  # RNG key rules + provenance profiles (audit 2026-09-24)
RNG_PROFILE = "legacy"   # archived knob_validation_metrics.json used (seed, knob, int(level*100))
from step2.utils import load_benign_arrays
from step3.constants import (
    PROJECT_ROOT, OUTPUTS_ROOT,
    DEFAULT_LEVELS, DEFAULT_SEEDS_V4,
    KNOB_NAMES, KNOB_APPLICABILITY, KNOB_DISPLAY,
    DATASET_NAMES, BASELINE_COLORS,
)
from step3.plot_utils import save_figure
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Helper: per-ID IATs
# ---------------------------------------------------------------------------
def _per_id_iats(timestamps, can_ids):
    """Return dict {can_id: array of IATs}."""
    result = {}
    unique_ids = np.unique(can_ids)
    for cid in unique_ids:
        mask = can_ids == cid
        ts = timestamps[mask]
        if len(ts) < 2:
            continue
        iats = np.diff(ts)
        iats = iats[iats > 0]  # filter exact duplicates
        if len(iats) > 0:
            result[cid] = iats
    return result


def _histogram_kl(p_values, q_values, n_bins=100):
    """KL divergence between two sample distributions using histograms."""
    all_vals = np.concatenate([p_values, q_values])
    lo, hi = np.percentile(all_vals, [0.5, 99.5])
    if hi <= lo:
        return 0.0
    bins = np.linspace(lo, hi, n_bins + 1)
    p_hist, _ = np.histogram(p_values, bins=bins, density=True)
    q_hist, _ = np.histogram(q_values, bins=bins, density=True)
    # Add small epsilon to avoid log(0)
    eps = 1e-10
    p_hist = p_hist + eps
    q_hist = q_hist + eps
    p_hist = p_hist / p_hist.sum()
    q_hist = q_hist / q_hist.sum()
    return float(np.sum(p_hist * np.log(p_hist / q_hist)))


# ============================================================================
# Metric families
# ============================================================================

def compute_timing_metrics(orig_ts, orig_ids, deg_ts, deg_ids):
    """Timing dimension: per-ID IAT std ratio + KL divergence."""
    orig_iats = _per_id_iats(orig_ts, orig_ids)
    deg_iats = _per_id_iats(deg_ts, deg_ids)

    std_ratios = []
    kl_divs = []
    common_ids = set(orig_iats.keys()) & set(deg_iats.keys())

    for cid in common_ids:
        o = orig_iats[cid]
        d = deg_iats[cid]
        if len(o) < 5 or len(d) < 5:
            continue
        o_std = np.std(o)
        d_std = np.std(d)
        if o_std > 0:
            std_ratios.append(d_std / o_std)
        # KL divergence
        kl = _histogram_kl(o, d)
        kl_divs.append(kl)

    return {
        "iat_std_ratio": float(np.mean(std_ratios)) if std_ratios else 1.0,
        "iat_kl": float(np.mean(kl_divs)) if kl_divs else 0.0,
    }


def compute_scheduling_metrics(orig_ts, orig_ids, deg_ts, deg_ids):
    """Scheduling dimension: bigram transition entropy delta + local freq MAE."""
    def _bigram_entropy(ids):
        if len(ids) < 2:
            return 0.0
        bigrams = list(zip(ids[:-1], ids[1:]))
        counts = defaultdict(int)
        for bg in bigrams:
            counts[bg] += 1
        total = len(bigrams)
        probs = np.array([c / total for c in counts.values()])
        return float(-np.sum(probs * np.log2(probs + 1e-15)))

    def _local_freq(ts, ids, window_s=0.1):
        """Per-ID frame count in 100ms windows."""
        if len(ts) == 0:
            return {}
        t_min, t_max = ts.min(), ts.max()
        if t_max <= t_min:
            return {}
        n_windows = max(1, int((t_max - t_min) / window_s))
        window_edges = np.linspace(t_min, t_max, n_windows + 1)
        unique_ids = np.unique(ids)
        freq_map = {}
        for cid in unique_ids:
            mask = ids == cid
            cid_ts = ts[mask]
            counts, _ = np.histogram(cid_ts, bins=window_edges)
            freq_map[cid] = counts.astype(float)
        return freq_map

    # Bigram entropy
    # Sample to avoid slowdown on large datasets
    max_n = min(200000, len(orig_ids))
    h_orig = _bigram_entropy(orig_ids[:max_n])
    h_deg = _bigram_entropy(deg_ids[:max_n])

    # Local frequency MAE
    orig_freq = _local_freq(orig_ts[:max_n], orig_ids[:max_n])
    deg_freq = _local_freq(deg_ts[:max_n], deg_ids[:max_n])
    freq_maes = []
    for cid in set(orig_freq.keys()) & set(deg_freq.keys()):
        o = orig_freq[cid]
        d = deg_freq[cid]
        n = min(len(o), len(d))
        if n > 0:
            freq_maes.append(float(np.mean(np.abs(o[:n] - d[:n]))))

    return {
        "bigram_entropy_delta": float(h_deg - h_orig),
        "local_freq_mae": float(np.mean(freq_maes)) if freq_maes else 0.0,
    }


def compute_burst_metrics(orig_ts, orig_ids, deg_ts, deg_ids, threshold_us=50.0):
    """Burst dimension: burst ratio delta + bimodal gap delta."""
    threshold_s = threshold_us * 1e-6

    def _burst_stats(ts, ids):
        all_iats = []
        for cid in np.unique(ids):
            mask = ids == cid
            cid_ts = ts[mask]
            if len(cid_ts) < 2:
                continue
            iats = np.diff(cid_ts)
            iats = iats[iats > 0]
            all_iats.extend(iats.tolist())
        if not all_iats:
            return 0.0, 0.0
        all_iats = np.array(all_iats)
        burst_ratio = float(np.mean(all_iats < threshold_s))
        # Bimodal gap: distance between log-IAT modes
        log_iats = np.log10(all_iats[all_iats > 0] + 1e-12)
        if len(log_iats) < 20:
            return burst_ratio, 0.0
        hist, edges = np.histogram(log_iats, bins=50)
        centers = (edges[:-1] + edges[1:]) / 2
        # Find two highest peaks
        sorted_idx = np.argsort(hist)[::-1]
        if len(sorted_idx) >= 2:
            peak1 = centers[sorted_idx[0]]
            peak2 = centers[sorted_idx[1]]
            gap = abs(peak1 - peak2)
        else:
            gap = 0.0
        return burst_ratio, gap

    orig_br, orig_gap = _burst_stats(orig_ts, orig_ids)
    deg_br, deg_gap = _burst_stats(deg_ts, deg_ids)

    return {
        "burst_ratio_delta": float(deg_br - orig_br),
        "bimodal_gap_delta": float(deg_gap - orig_gap),
    }


def compute_payload_metrics(orig_pay, orig_ids, deg_pay, deg_ids):
    """Payload dimension: byte range ratio + payload entropy delta."""
    unique_ids = np.unique(orig_ids)

    range_ratios = []
    entropy_deltas = []

    for cid in unique_ids:
        o_mask = orig_ids == cid
        d_mask = deg_ids == cid
        o_p = orig_pay[o_mask]
        d_p = deg_pay[d_mask]
        if len(o_p) < 5 or len(d_p) < 5:
            continue

        # Byte range: mean across 8 bytes
        o_ranges = o_p.max(axis=0).astype(float) - o_p.min(axis=0).astype(float)
        d_ranges = d_p.max(axis=0).astype(float) - d_p.min(axis=0).astype(float)
        # Avoid division by zero for constant bytes
        valid = o_ranges > 0
        if valid.any():
            ratios = d_ranges[valid] / o_ranges[valid]
            range_ratios.append(float(np.mean(ratios)))

        # Per-byte Shannon entropy
        def _byte_entropy(pay):
            ents = []
            for col in range(pay.shape[1]):
                vals, counts = np.unique(pay[:, col], return_counts=True)
                probs = counts / counts.sum()
                ent = -np.sum(probs * np.log2(probs + 1e-15))
                ents.append(ent)
            return np.mean(ents)

        o_ent = _byte_entropy(o_p)
        d_ent = _byte_entropy(d_p)
        entropy_deltas.append(d_ent - o_ent)

    return {
        "byte_range_ratio": float(np.mean(range_ratios)) if range_ratios else 1.0,
        "payload_entropy_delta": float(np.mean(entropy_deltas)) if entropy_deltas else 0.0,
    }


def compute_cross_signal_metrics(orig_pay, orig_ids, deg_pay, deg_ids):
    """Cross-signal dimension: cross-byte MI delta + temporal autocorrelation delta."""
    unique_ids = np.unique(orig_ids)

    mi_deltas = []
    autocorr_deltas = []

    for cid in unique_ids:
        o_mask = orig_ids == cid
        d_mask = deg_ids == cid
        o_p = orig_pay[o_mask].astype(float)
        d_p = deg_pay[d_mask].astype(float)
        if len(o_p) < 20 or len(d_p) < 20:
            continue

        # Cross-byte correlation (proxy for MI — faster than actual MI)
        # Use mean absolute pairwise correlation across byte columns
        def _mean_abs_corr(pay):
            if pay.shape[0] < 5:
                return 0.0
            # Only use columns with variance
            stds = pay.std(axis=0)
            active = np.where(stds > 0)[0]
            if len(active) < 2:
                return 0.0
            corr_matrix = np.corrcoef(pay[:, active].T)
            # Mean of off-diagonal absolute values
            n = corr_matrix.shape[0]
            mask = ~np.eye(n, dtype=bool)
            return float(np.mean(np.abs(corr_matrix[mask])))

        o_corr = _mean_abs_corr(o_p)
        d_corr = _mean_abs_corr(d_p)
        mi_deltas.append(d_corr - o_corr)

        # Temporal autocorrelation (lag-1) averaged across bytes
        def _mean_autocorr(pay):
            autocorrs = []
            for col in range(pay.shape[1]):
                series = pay[:, col]
                if np.std(series) == 0:
                    continue
                ac = np.corrcoef(series[:-1], series[1:])[0, 1]
                if np.isfinite(ac):
                    autocorrs.append(ac)
            return float(np.mean(autocorrs)) if autocorrs else 0.0

        o_ac = _mean_autocorr(o_p)
        d_ac = _mean_autocorr(d_p)
        autocorr_deltas.append(d_ac - o_ac)

    return {
        "cross_byte_corr_delta": float(np.mean(mi_deltas)) if mi_deltas else 0.0,
        "temporal_autocorr_delta": float(np.mean(autocorr_deltas)) if autocorr_deltas else 0.0,
    }


# ============================================================================
# Main
# ============================================================================

METRIC_DIMENSIONS = ["timing", "scheduling", "burst", "payload", "cross_signal"]
METRIC_NAMES = {
    "timing": ["iat_std_ratio", "iat_kl"],
    "scheduling": ["bigram_entropy_delta", "local_freq_mae"],
    "burst": ["burst_ratio_delta", "bimodal_gap_delta"],
    "payload": ["byte_range_ratio", "payload_entropy_delta"],
    "cross_signal": ["cross_byte_corr_delta", "temporal_autocorr_delta"],
}

# Primary metric per dimension (used for selectivity figure)
PRIMARY_METRIC = {
    "timing": "iat_kl",
    "scheduling": "bigram_entropy_delta",
    "burst": "burst_ratio_delta",
    "payload": "payload_entropy_delta",
    "cross_signal": "cross_byte_corr_delta",
}

KNOB_TARGET = {
    1: "timing",
    2: "scheduling",
    3: "timing",  # K3 is a specialized timing knob (burst-regime IAT redistribution)
    4: "payload",
    5: "cross_signal",
}

KNOB_COLORS = {
    1: "#1f77b4",  # blue
    2: "#ff7f0e",  # orange
    3: "#2ca02c",  # green
    4: "#d62728",  # red
    5: "#9467bd",  # purple
}


def compute_all_metrics(orig, deg, orig_ids_for_pay, deg_ids_for_pay):
    """Compute all 5 metric families."""
    orig_ts, orig_ids, orig_dlcs, orig_pay = orig
    deg_ts, deg_ids, deg_dlcs, deg_pay = deg

    m = {}
    m.update(compute_timing_metrics(orig_ts, orig_ids, deg_ts, deg_ids))
    m.update(compute_scheduling_metrics(orig_ts, orig_ids, deg_ts, deg_ids))
    m.update(compute_burst_metrics(orig_ts, orig_ids, deg_ts, deg_ids))
    m.update(compute_payload_metrics(orig_pay, orig_ids, deg_pay, deg_ids))
    m.update(compute_cross_signal_metrics(orig_pay, orig_ids, deg_pay, deg_ids))
    return m


# ---------------------------------------------------------------------------
# LaTeX table -- manuscript layout (tables/knob_validation_table.tex, Overleaf 2026-09-23).
# Audit 2026-09-24, Phase 3.2 / B-09: the caption used to promise "means ± std across 3 seeds,
# averaged over 3 datasets" while the cells are means and K3 exists on two datasets only. The
# caption's seed count and applicability phrase, the K3 mark and the burst threshold in the
# footnote are now derived from the data and the code (parity checked against the metric
# bodies above on 2026-09-24).
# ---------------------------------------------------------------------------
TABLE_DIM_HEADERS = {"timing": "timing", "scheduling": "scheduling", "burst": "burst",
                     "payload": "payload", "cross_signal": r"\shortstack{cross-byte}"}
TABLE_ROW_MARKS = {3: "$^*$"}        # K3 carries the burst footnote
DS_LONG = {"car_hacking": "Car-Hacking", "mirgu": "CAN-MIRGU", "road": "ROAD"}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
                8: "eight", 9: "nine", 10: "ten"}
TABLE_FOOTNOTE = (
    r"Timing is per-ID IAT KL divergence; scheduling is the change in ID-bigram entropy; payload is the "
    r"change in byte entropy; cross-byte is the change in mean absolute correlation between nonconstant "
    r"byte columns within each ID, averaged over IDs. $^*$Burst is the change in the fraction of pooled, "
    r"strictly positive same-ID IATs below {burst_us}\,$\mu$s. K3 instead modifies adjacent bus-message "
    r"gaps, including zeros. A small change in this statistic does not establish preservation of "
    r"bus-level bursts.")


def _join_and(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def applicability_phrase(all_results, ds_keys, level="1.0"):
    """'three for K1, K2, K4 and K5; CAN-MIRGU and ROAD for K3' -- from the datasets that hold each knob."""
    groups = {}
    for knob_id in range(1, 6):
        present = tuple(ds for ds in ds_keys if all_results.get(ds, {}).get(str(knob_id), {}).get(level))
        groups.setdefault(present, []).append(knob_id)
    parts = []
    for present, knobs in sorted(groups.items(), key=lambda kv: -len(kv[0])):
        klist = _join_and(f"K{k}" for k in knobs)
        if len(present) == len(ds_keys):
            parts.append(f"{NUMBER_WORDS.get(len(present), str(len(present)))} for {klist}")
        elif present:
            parts.append(f"{_join_and(DS_LONG.get(ds, ds) for ds in present)} for {klist}")
        else:
            parts.append(f"no dataset for {klist}")
    return "; ".join(parts)


def build_knob_validation_table(all_results, ds_keys, seeds, level="1.0"):
    """LaTeX source of the selectivity table.

    Cell = mean over the applicable datasets of the per-dataset seed mean of the dimension's
    primary metric at *level* (the previous cell rule, unchanged). *all_results* has the shape
    ``{ds: {knob: {level: {metric: {"mean", "std"}}}}}`` -- the in-memory dict of :func:`main`
    or the ``results`` block of an archived ``knob_validation_metrics.json``.
    """
    n_seeds = NUMBER_WORDS.get(len(seeds), str(len(seeds)))
    burst_us = inspect.signature(compute_burst_metrics).parameters["threshold_us"].default
    caption = (r"Data-metric changes at $\ell=1$, averaged across " + n_seeds
               + " seeds and then across applicable datasets: " + applicability_phrase(all_results, ds_keys, level)
               + ". Cells report means only. Shading identifies the assigned metric; column scales differ.")
    lines = [
        "% Generated by src/step3/compute_knob_validation.py (audit 2026-09-24, Phase 3.2); cells, caption",
        "% and footnote are produced from the metrics dict / knob_validation_metrics.json.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\setlength{\tabcolsep}{5pt} % keep diagnostic columns within the column.",
        r"\caption{" + caption + "}",
        r"\label{tab:knob_validation}",
        r"\small",
        r"\begin{tabular}{l" + "r" * len(METRIC_DIMENSIONS) + "}",
        r"\toprule",
        "Knob & " + " & ".join(TABLE_DIM_HEADERS[d] for d in METRIC_DIMENSIONS) + r" \\",
        r"\midrule",
    ]
    for knob_id in range(1, 6):
        target_dim = KNOB_TARGET[knob_id]
        cells = [f"K{knob_id}" + TABLE_ROW_MARKS.get(knob_id, "")]
        for dim in METRIC_DIMENSIONS:
            primary = PRIMARY_METRIC[dim]
            vals = []
            for ds_key in ds_keys:
                m = all_results.get(ds_key, {}).get(str(knob_id), {}).get(level, {}).get(primary, {})
                if m:
                    vals.append(m["mean"])
            if vals:
                cell = f"{np.mean(vals):+.3f}"
                if dim == target_dim:
                    cell = r"\cellcolor{blue!10}\textbf{" + cell + "}"
            else:
                cell = "N/A"
            cells.append(cell)
        lines.append("  " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\vspace{0.3em}",
        "",
        "",
        r"{\footnotesize " + TABLE_FOOTNOTE.format(burst_us=f"{burst_us:g}") + "}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def write_knob_validation_table(all_results, ds_keys, seeds, out_dir, level="1.0"):
    tex_path = out_path(out_dir, "knob_validation_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(build_knob_validation_table(all_results, ds_keys, seeds, level))
    return tex_path


def write_table_from_json(metrics_json, out_dir=None):
    """Rebuild only ``knob_validation_table.tex`` from an existing ``knob_validation_metrics.json``
    (no data processing); records the source hash next to it."""
    from core.paths import sha256_file
    metrics_json = Path(metrics_json)
    out_dir = default_out_dir("compute_knob_validation", out_dir)
    with open(metrics_json, encoding="utf-8") as fh:
        data = json.load(fh)
    ds_keys = list(data["results"])
    tex_path = write_knob_validation_table(data["results"], ds_keys, data["seeds_used"], out_dir)
    note = {"source": str(metrics_json), "source_sha256": sha256_file(metrics_json),
            "seeds_used": data["seeds_used"], "datasets": ds_keys,
            "generated": time_module.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(out_path(out_dir, "knob_validation_table_source.json"), "w", encoding="utf-8") as fh:
        json.dump(note, fh, indent=1)
    return tex_path


def main(out_dir=None):
    """Compute the selectivity profile; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    print("=" * 72)
    print("KNOB VALIDATION METRICS — SELECTIVITY PROFILE")
    print("=" * 72)
    out_dir = default_out_dir("compute_knob_validation", out_dir)

    t_start = time_module.time()

    ds_keys = ["car_hacking", "mirgu", "road"]
    levels = DEFAULT_LEVELS  # [0.0, 0.25, 0.5, 0.75, 1.0]
    seeds = DEFAULT_SEEDS_V4[:3]  # 3 seeds sufficient for statistics

    all_results = {}

    for ds_key in ds_keys:
        ds_name = DATASET_NAMES.get(ds_key, ds_key)
        print(f"\n{'='*60}")
        print(f"  DATASET: {ds_name}")
        print(f"{'='*60}")

        config = load_config(ds_key)

        # Load benign data
        print("  Loading benign data...")
        benign_data = load_benign_arrays(config, max_frames=1_000_000)
        b_ts, b_ids, b_dlcs, b_pay, b_labels = benign_data
        print(f"    {len(b_ts):,} benign frames")

        # 80/20 split (same as main.py)
        n_train = int(len(b_ts) * 0.8)
        train_ts = b_ts[:n_train]
        train_ids = b_ids[:n_train]
        train_dlcs = b_dlcs[:n_train]
        train_pay = b_pay[:n_train]
        original = (train_ts, train_ids, train_dlcs, train_pay)

        # Applicable knobs for this dataset
        applicable = [k for k in sorted(KNOB_APPLICABILITY.keys())
                      if ds_key in KNOB_APPLICABILITY[k]]
        print(f"  Applicable knobs: {applicable}")

        ds_results = {}
        for knob_id in applicable:
            knob_name = KNOB_NAMES[knob_id]
            print(f"\n  K{knob_id} ({knob_name}):")

            knob_results = {}
            for level in levels:
                seed_metrics = []
                for seed in seeds:
                    rng = make_rng(seed, knob_id, level, load_profile(RNG_PROFILE).rule_for(ds_key, knob_id, seed))
                    deg_ts, deg_ids, deg_dlcs, deg_pay = degrade_training_data(
                        knob_id, train_ts, train_ids, train_dlcs, train_pay,
                        level, rng
                    )
                    degraded = (deg_ts, deg_ids, deg_dlcs, deg_pay)
                    m = compute_all_metrics(original, degraded, train_ids, deg_ids)
                    seed_metrics.append(m)

                # Average across seeds
                avg_metrics = {}
                for key in seed_metrics[0]:
                    vals = [sm[key] for sm in seed_metrics]
                    avg_metrics[key] = {
                        "mean": round(float(np.mean(vals)), 6),
                        "std": round(float(np.std(vals)), 6),
                    }

                knob_results[str(level)] = avg_metrics

                # Print primary target metric
                target_dim = KNOB_TARGET[knob_id]
                primary = PRIMARY_METRIC[target_dim]
                val = avg_metrics[primary]["mean"]
                print(f"    lv={level:.2f}: {primary}={val:+.4f}", end="")

                # Print all dimensions summary
                for dim in METRIC_DIMENSIONS:
                    pm = PRIMARY_METRIC[dim]
                    v = avg_metrics[pm]["mean"]
                    tag = "***" if dim == target_dim and abs(v) > 0.01 else ""
                    print(f"  {dim[:5]}={v:+.4f}{tag}", end="")
                print()

            ds_results[str(knob_id)] = knob_results

        all_results[ds_key] = ds_results

    # -----------------------------------------------------------------------
    # Save JSON
    # -----------------------------------------------------------------------
    json_out = {
        "description": "Knob validation selectivity profile",
        "levels": levels,
        "seeds_used": seeds,
        "rng_profile": RNG_PROFILE,
        "train_split_fraction": 0.8,          # literal used above (MG-13)
        "metric_truncation_frames": 200000,   # max_n cap in the metric helpers (MG-13)
        "metric_dimensions": METRIC_DIMENSIONS,
        "primary_metrics": PRIMARY_METRIC,
        "knob_targets": {str(k): v for k, v in KNOB_TARGET.items()},
        "results": all_results,
    }
    json_path = out_path(out_dir, "knob_validation_metrics.json")
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2, default=str)
    print(f"\n  Saved JSON: {json_path}")

    # -----------------------------------------------------------------------
    # Generate figure: line plots (metric vs level)
    # 5 rows (metric dimensions) × 5 cols (knobs)
    # -----------------------------------------------------------------------
    n_dims = len(METRIC_DIMENSIONS)
    n_knobs = 5

    fig, axes = plt.subplots(n_dims, n_knobs, figsize=(18, 14))
    fig.suptitle("Knob Selectivity Profile: Metric vs. Degradation Level",
                 fontsize=14, fontweight="bold", y=0.98)

    dim_labels = {
        "timing": "Timing\n(IAT KL-div)",
        "scheduling": "Scheduling\n(Bigram H Δ)",
        "burst": "Burst\n(Ratio Δ)",
        "payload": "Payload\n(Entropy Δ)",
        "cross_signal": "Cross-Signal\n(Corr Δ)",
    }

    for col, knob_id in enumerate(range(1, 6)):
        for row, dim in enumerate(METRIC_DIMENSIONS):
            ax = axes[row, col]
            primary = PRIMARY_METRIC[dim]

            for ds_key in ds_keys:
                ds_name = DATASET_NAMES.get(ds_key, ds_key)
                ds_data = all_results.get(ds_key, {})
                knob_data = ds_data.get(str(knob_id), {})

                if not knob_data:
                    # Knob not applicable (e.g., K3 on Car-Hacking)
                    continue

                lvs = []
                vals = []
                errs = []
                for lv in levels:
                    lv_data = knob_data.get(str(lv), {})
                    m = lv_data.get(primary, {})
                    if m:
                        lvs.append(lv)
                        vals.append(m["mean"])
                        errs.append(m["std"])

                if lvs:
                    color = {"car_hacking": "#d62728", "mirgu": "#1f77b4",
                             "road": "#2ca02c"}[ds_key]
                    ax.plot(lvs, vals, color=color, marker="o", markersize=3,
                            linewidth=1.5, label=ds_name)
                    ax.fill_between(lvs,
                                    [v - e for v, e in zip(vals, errs)],
                                    [v + e for v, e in zip(vals, errs)],
                                    alpha=0.15, color=color)

            # Highlight if this is the target dimension
            is_target = KNOB_TARGET[knob_id] == dim
            if is_target:
                ax.set_facecolor("#f0f7ff")

            ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
            ax.grid(True, alpha=0.2)
            ax.set_xlim(-0.05, 1.05)

            if row == 0:
                ax.set_title(f"K{knob_id}: {KNOB_NAMES[knob_id][:12]}",
                             fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel(dim_labels[dim], fontsize=8, fontweight="bold")
            if row == n_dims - 1:
                ax.set_xlabel("Level", fontsize=8)
            if row == 0 and col == n_knobs - 1:
                ax.legend(fontsize=6, loc="upper left")

    fig.tight_layout(rect=[0.02, 0.02, 1.0, 0.95])
    save_figure(fig, out_path(out_dir, "fig_knob_validation.png"), dpi=300)

    # PDF version
    fig2, axes2 = plt.subplots(n_dims, n_knobs, figsize=(18, 14))
    fig2.suptitle("Knob Selectivity Profile: Metric vs. Degradation Level",
                  fontsize=14, fontweight="bold", y=0.98)
    for col, knob_id in enumerate(range(1, 6)):
        for row, dim in enumerate(METRIC_DIMENSIONS):
            ax = axes2[row, col]
            primary = PRIMARY_METRIC[dim]
            for ds_key in ds_keys:
                ds_name = DATASET_NAMES.get(ds_key, ds_key)
                knob_data = all_results.get(ds_key, {}).get(str(knob_id), {})
                if not knob_data:
                    continue
                lvs, vals, errs = [], [], []
                for lv in levels:
                    m = knob_data.get(str(lv), {}).get(primary, {})
                    if m:
                        lvs.append(lv)
                        vals.append(m["mean"])
                        errs.append(m["std"])
                if lvs:
                    color = {"car_hacking": "#d62728", "mirgu": "#1f77b4",
                             "road": "#2ca02c"}[ds_key]
                    ax.plot(lvs, vals, color=color, marker="o", markersize=3,
                            linewidth=1.5, label=ds_name)
                    ax.fill_between(lvs,
                                    [v-e for v, e in zip(vals, errs)],
                                    [v+e for v, e in zip(vals, errs)],
                                    alpha=0.15, color=color)
            is_target = KNOB_TARGET[knob_id] == dim
            if is_target:
                ax.set_facecolor("#f0f7ff")
            ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
            ax.grid(True, alpha=0.2)
            ax.set_xlim(-0.05, 1.05)
            if row == 0:
                ax.set_title(f"K{knob_id}: {KNOB_NAMES[knob_id][:12]}", fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel(dim_labels[dim], fontsize=8, fontweight="bold")
            if row == n_dims - 1:
                ax.set_xlabel("Level", fontsize=8)
            if row == 0 and col == n_knobs - 1:
                ax.legend(fontsize=6, loc="upper left")
    fig2.tight_layout(rect=[0.02, 0.02, 1.0, 0.95])
    save_figure(fig2, out_path(out_dir, "fig_knob_validation.pdf"), dpi=300)

    # -----------------------------------------------------------------------
    # LaTeX table (level=1.0 snapshot)
    # -----------------------------------------------------------------------
    # manuscript layout; cells, caption and footnote derived from the data (see build_knob_validation_table)
    tex_path = write_knob_validation_table(all_results, ds_keys, seeds, out_dir)
    print(f"  Saved LaTeX: {tex_path}")

    elapsed = time_module.time() - t_start
    print(f"\n{'='*72}")
    print(f"DONE — Knob validation complete ({elapsed:.1f}s)")
    print(f"{'='*72}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Knob validation selectivity profile (writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/compute_knob_validation_<ts>/)")
    ap.add_argument("--rng-profile", default=RNG_PROFILE, help="operator RNG rule profile: legacy (int(level*100), archived first-five-seed rows), current (round(level*10000)), reconstruction (per-cell archived rule with evidence) or a profile JSON path")
    ap.add_argument("--table-from", default=None, metavar="METRICS_JSON",
                    help="only rebuild knob_validation_table.tex from an existing knob_validation_metrics.json (no data processing)")
    _a = ap.parse_args()
    RNG_PROFILE = _a.rng_profile
    if _a.table_from:
        print("  Saved LaTeX:", write_table_from_json(_a.table_from, out_dir=_a.out_dir))
    else:
        main(out_dir=_a.out_dir)
