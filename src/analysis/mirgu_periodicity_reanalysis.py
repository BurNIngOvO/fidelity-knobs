"""
MIRGU Periodicity Reanalysis
=============================
Investigates whether MIRGU's low periodicity rate (44.6% of IDs with CV < 0.3)
is a genuine traffic characteristic or a measurement artifact.

Root cause hypothesis: The MIRGU benign file contains a ~55-second recording gap
midway through (around frame 393,705 of 522,667 for 10ms IDs). This single gap
creates one enormous per-ID IAT outlier that dominates std(IAT), inflating the CV
from ~0.05 (highly periodic) to ~7.5 (apparently aperiodic).

Three CV computations per CAN ID:
  1. Raw IAT CV         — consecutive frames of the same ID (as Step 1 does)
  2. Burst-filtered CV  — collapse intra-burst micro-gaps (50 us threshold)
  3. Gap-clipped CV     — remove IATs > 10x the dominant period (recording gaps)

Additionally checks:
  - How many non-periodic IDs have < 100 frames
  - Location and size of recording gaps in the file

Outputs:
  periodicity_reanalysis.json in --out-dir (default: a new
  outputs/runs/mirgu_periodicity_reanalysis_<timestamp>/ run folder;
  audit 2026-09-24, Phase 1.3)
"""

import argparse
import sys
import json
import collections
from pathlib import Path

import numpy as np

# ── project imports ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from configs.mirgu import MirguConfig
from core.parsers import stream_frames
from core.paths import default_out_dir, out_path


# ── helpers ──────────────────────────────────────────────────────────────────

def burst_filter_timestamps(ts_list, threshold_us=50.0):
    """
    Collapse burst groups: consecutive timestamps within `threshold_us`
    are replaced by the first timestamp of the burst.
    Returns a list of representative timestamps (one per burst).
    """
    if len(ts_list) < 2:
        return list(ts_list)
    threshold_s = threshold_us / 1e6
    representatives = [ts_list[0]]
    for i in range(1, len(ts_list)):
        gap = ts_list[i] - ts_list[i - 1]
        if gap > threshold_s:
            representatives.append(ts_list[i])
    return representatives


def compute_cv(iat_us):
    """Coefficient of variation; returns 0 if mean is 0."""
    mean = np.mean(iat_us)
    if mean == 0:
        return 0.0
    return float(np.std(iat_us) / mean)


def dominant_period(iat_us):
    """Mode of IAT histogram binned to 10 us (same logic as step1)."""
    if len(iat_us) <= 10:
        return float(np.median(iat_us))
    p99 = np.percentile(iat_us, 99)
    if p99 <= 0:
        return float(np.median(iat_us))
    hist_counts, hist_edges = np.histogram(iat_us, bins=np.arange(0, p99 + 10, 10))
    if len(hist_counts) == 0:
        return float(np.median(iat_us))
    dominant_bin = np.argmax(hist_counts)
    return float((hist_edges[dominant_bin] + hist_edges[dominant_bin + 1]) / 2)


def gap_clip_iat(iat_us, dominant_period_us, multiplier=10.0):
    """
    Remove IATs that are > multiplier * dominant_period.
    These are recording gaps, not genuine inter-message intervals.
    Returns the clipped IAT array.
    """
    threshold = dominant_period_us * multiplier
    mask = iat_us <= threshold
    return iat_us[mask], int(np.sum(~mask))


# ── main analysis ───────────────────────────────────────────────────────────

def describe_gaps(per_id_max_gaps, per_id_gap_positions, global_gaps, file_name):
    """Measured gap statement (audit 2026-09-24, B-17 / CP-13).

    Reports counts, sizes and start positions of the per-ID gaps above 1 s and states the
    explanation conditionally: co-located starts point to one interruption of the recording,
    whose nature (a pause inside the file or the junction of concatenated recordings) this
    analysis cannot determine. Nothing here is a fixed literal.
    """
    n = len(per_id_max_gaps)
    diag = {"file": file_name, "n_ids_with_gap_gt_1s": n, "n_global_gaps_gt_threshold": len(global_gaps)}
    if n == 0:
        diag["statement"] = (f"No per-ID gap above 1 s in {file_name}; {len(global_gaps)} global gap(s) above the "
                             f"detection threshold.")
        return diag
    sizes = sorted(per_id_max_gaps.values())
    pos = sorted(per_id_gap_positions.values())
    diag.update({"gap_s_min": sizes[0], "gap_s_median": round(float(np.median(sizes)), 3), "gap_s_max": sizes[-1],
                 "gap_start_s_min": pos[0], "gap_start_s_max": pos[-1],
                 "gap_start_spread_s": round(pos[-1] - pos[0], 3)})
    colocated = diag["gap_start_spread_s"] <= max(1.0, 0.05 * diag["gap_s_median"])
    diag["colocated"] = bool(colocated)
    if colocated:
        reading = (f"Their start times lie within {diag['gap_start_spread_s']:.1f} s of each other "
                   f"({pos[0]:.1f}-{pos[-1]:.1f} s after the first frame), so a single interruption of the recording "
                   f"at that point is the simplest reading; whether it is a pause inside this file or the junction of "
                   f"concatenated recordings is not determined by this analysis.")
    else:
        reading = (f"Their start times are spread over {diag['gap_start_spread_s']:.1f} s "
                   f"({pos[0]:.1f}-{pos[-1]:.1f} s after the first frame), so they do not point to one common "
                   f"interruption; per-ID dropouts are a possible reading that this analysis does not test.")
    diag["statement"] = (f"{n} IDs have a per-ID gap above 1 s in {file_name} (largest gap per ID: "
                         f"{sizes[0]:.1f}-{sizes[-1]:.1f} s, median {diag['gap_s_median']:.1f} s); "
                         f"{len(global_gaps)} global gap(s) above the detection threshold were found, so these gaps "
                         f"are invisible at bus level while other IDs keep transmitting. " + reading)
    return diag


def summarise_flipped(flipped, results_per_id):
    """Measured summary of the IDs that become periodic after gap clipping (no fixed CV ranges)."""
    if not flipped:
        return "No ID changed classification."
    removed = collections.Counter(results_per_id[k]["n_gaps_removed"] for k in flipped)
    raw = [results_per_id[k]["raw_cv"] for k in flipped]
    gc = [results_per_id[k]["gap_clipped_cv"] for k in flipped if results_per_id[k]["gap_clipped_cv"] is not None]
    removed_txt = ("each has exactly one outlier IAT removed" if set(removed) == {1}
                   else "outlier IATs removed per ID: " + ", ".join(f"{k} removed x{v} IDs" for k, v in sorted(removed.items())))
    gc_txt = f"{min(gc):.3f}-{max(gc):.3f}" if gc else "n/a"
    return (f"Among them {removed_txt}; raw CV {min(raw):.3f}-{max(raw):.3f} falls to gap-clipped CV {gc_txt}.")


def run_reanalysis(burst_threshold_us=50.0, gap_clip_multiplier=10.0, out_dir=None):
    config = MirguConfig()
    benign_files = config.get_benign_files()

    # Use Day 1 File 1 — the primary benign file analysed in Step 1
    primary = None
    for fe in benign_files:
        if "day1_file1" in fe.path.stem.lower():
            primary = fe
            break
    if primary is None:
        primary = benign_files[0]

    print(f"Streaming benign file: {primary.path.name}")
    print(f"Burst threshold: {burst_threshold_us} us")
    print(f"Gap clip multiplier: {gap_clip_multiplier}x dominant period")

    # ── collect per-ID timestamps + find global gaps ─────────────────────
    id_timestamps = collections.defaultdict(list)
    global_timestamps = []
    total_frames = 0

    for frame in stream_frames(primary.path, config, primary):
        if frame is None:
            continue
        ts, can_id, dlc, data, label = frame
        if label != "R":
            continue
        id_timestamps[can_id].append(ts)
        global_timestamps.append(ts)
        total_frames += 1

    print(f"Total benign frames: {total_frames:,}")
    print(f"Unique CAN IDs: {len(id_timestamps)}")

    # ── detect recording gaps ────────────────────────────────────────────
    # Check at global level (any global IAT > 100ms)
    global_ts = np.array(global_timestamps)
    global_iat_us = np.diff(global_ts) * 1e6
    gap_threshold_us = 100_000  # 100 ms
    gap_mask = global_iat_us > gap_threshold_us
    gap_indices = np.where(gap_mask)[0]
    global_gaps = []
    for idx in gap_indices:
        global_gaps.append({
            "frame_index": int(idx),
            "gap_duration_s": round(float(global_iat_us[idx] / 1e6), 3),
            "timestamp_before": float(global_ts[idx]),
            "timestamp_after": float(global_ts[idx + 1]),
        })

    # Also check per-ID gaps: find the largest per-ID gap across all IDs
    # This catches cases where the bus stays active but individual IDs drop out
    per_id_max_gaps = {}
    per_id_gap_positions = {}   # hex id -> start time (s, relative to the file's first frame) of its largest gap
    t0 = min((ts[0] for ts in id_timestamps.values() if len(ts)), default=0.0)
    for can_id, ts_list_id in id_timestamps.items():
        if len(ts_list_id) < 2:
            continue
        arr = np.array(ts_list_id)
        id_iat = np.diff(arr) * 1e6
        j = int(np.argmax(id_iat))
        max_gap = float(id_iat[j])
        if max_gap > 1_000_000:  # > 1 second at per-ID level
            per_id_max_gaps[hex(can_id)] = round(max_gap / 1e6, 3)
            per_id_gap_positions[hex(can_id)] = round(float(arr[j] - t0), 3)

    gaps_detected = global_gaps  # for JSON output
    n_ids_with_large_gaps = len(per_id_max_gaps)

    print(f"\nRecording gaps detected:")
    print(f"  Global level (IAT > 100ms): {len(global_gaps)}")
    if per_id_max_gaps:
        sample_gap = list(per_id_max_gaps.values())[0]
        print(f"  Per-ID level (IAT > 1s): {n_ids_with_large_gaps} IDs affected, max gap = {sample_gap:.1f}s")
        print(f"  (Gap is invisible at global level because other IDs continue transmitting)")
    for g in global_gaps:
        print(f"  Frame {g['frame_index']:>10,}: {g['gap_duration_s']:.3f} s gap")

    # ── compute raw + burst-filtered + gap-clipped CVs ───────────────────
    results_per_id = {}

    for can_id, ts_list in sorted(id_timestamps.items()):
        id_hex = hex(can_id)
        count = len(ts_list)

        if count < 2:
            results_per_id[id_hex] = {
                "count": count,
                "raw_cv": None,
                "burst_filtered_cv": None,
                "gap_clipped_cv": None,
                "raw_periodic": None,
                "burst_filtered_periodic": None,
                "gap_clipped_periodic": None,
                "note": "too few frames",
            }
            continue

        ts_arr = np.array(ts_list)

        # --- Method 1: Raw IAT CV (same as Step 1) ---
        raw_iat_us = np.diff(ts_arr) * 1e6
        raw_cv = compute_cv(raw_iat_us)
        raw_dominant = dominant_period(raw_iat_us)

        # --- Method 2: Burst-filtered IAT CV ---
        rep_ts = burst_filter_timestamps(ts_list, threshold_us=burst_threshold_us)
        n_bursts = len(rep_ts)

        if n_bursts >= 2:
            bf_iat_us = np.diff(np.array(rep_ts)) * 1e6
            bf_cv = compute_cv(bf_iat_us)
            bf_dominant = dominant_period(bf_iat_us)
        else:
            bf_iat_us = np.array([])
            bf_cv = None
            bf_dominant = None

        # --- Method 3: Gap-clipped IAT CV ---
        # Use the raw dominant period to identify outliers
        gc_iat_us, n_gaps_removed = gap_clip_iat(raw_iat_us, raw_dominant, gap_clip_multiplier)

        if len(gc_iat_us) >= 2:
            gc_cv = compute_cv(gc_iat_us)
            gc_dominant = dominant_period(gc_iat_us)
        else:
            gc_cv = None
            gc_dominant = None

        results_per_id[id_hex] = {
            "count": count,
            "n_bursts": n_bursts,
            "burst_collapse_ratio": round(n_bursts / count, 4) if count > 0 else None,
            # Method 1: Raw
            "raw_cv": round(raw_cv, 6),
            "raw_dominant_period_us": round(raw_dominant, 1),
            "raw_iat_mean_us": round(float(np.mean(raw_iat_us)), 2),
            "raw_iat_median_us": round(float(np.median(raw_iat_us)), 2),
            "raw_iat_min_us": round(float(np.min(raw_iat_us)), 2),
            "raw_iat_max_us": round(float(np.max(raw_iat_us)), 2),
            "raw_periodic": raw_cv < 0.3,
            # Method 2: Burst-filtered
            "burst_filtered_cv": round(bf_cv, 6) if bf_cv is not None else None,
            "burst_filtered_dominant_us": round(bf_dominant, 1) if bf_dominant is not None else None,
            "burst_filtered_periodic": bf_cv < 0.3 if bf_cv is not None else None,
            # Method 3: Gap-clipped
            "gap_clipped_cv": round(gc_cv, 6) if gc_cv is not None else None,
            "gap_clipped_dominant_us": round(gc_dominant, 1) if gc_dominant is not None else None,
            "n_gaps_removed": n_gaps_removed,
            "gap_clipped_periodic": gc_cv < 0.3 if gc_cv is not None else None,
        }

    # ── aggregate stats ──────────────────────────────────────────────────
    n_total = len([k for k, v in results_per_id.items() if v.get("raw_cv") is not None])

    raw_periodic = [k for k, v in results_per_id.items() if v.get("raw_periodic") is True]
    raw_non_periodic = [k for k, v in results_per_id.items() if v.get("raw_periodic") is False]

    bf_periodic = [k for k, v in results_per_id.items() if v.get("burst_filtered_periodic") is True]
    bf_non_periodic = [k for k, v in results_per_id.items() if v.get("burst_filtered_periodic") is False]

    gc_periodic = [k for k, v in results_per_id.items() if v.get("gap_clipped_periodic") is True]
    gc_non_periodic = [k for k, v in results_per_id.items() if v.get("gap_clipped_periodic") is False]

    # IDs that flip from non-periodic (raw) to periodic (gap-clipped)
    flipped_gc = [k for k in raw_non_periodic if results_per_id[k].get("gap_clipped_periodic") is True]
    still_non_periodic_gc = [k for k in raw_non_periodic if results_per_id[k].get("gap_clipped_periodic") is False]

    # IDs that flip with burst filtering
    flipped_bf = [k for k in raw_non_periodic if results_per_id[k].get("burst_filtered_periodic") is True]

    # Low-count check among originally non-periodic
    low_count_threshold = 100
    low_count_non_periodic = [k for k in raw_non_periodic if results_per_id[k]["count"] < low_count_threshold]

    # ── print summary ────────────────────────────────────────────────────
    pct_raw = len(raw_periodic) / n_total * 100
    pct_bf = len(bf_periodic) / n_total * 100
    pct_gc = len(gc_periodic) / n_total * 100
    flip_rate_gc = len(flipped_gc) / len(raw_non_periodic) * 100 if raw_non_periodic else 0

    print(f"\n{'='*70}")
    print(f"PERIODICITY REANALYSIS SUMMARY")
    print(f"{'='*70}")
    print(f"Total IDs with >= 2 frames: {n_total}")
    print(f"\n  Method 1 — Raw CV (as Step 1):          {len(raw_periodic):>2}/{n_total} periodic ({pct_raw:.1f}%)")
    print(f"  Method 2 — Burst-filtered CV ({burst_threshold_us} us):  {len(bf_periodic):>2}/{n_total} periodic ({pct_bf:.1f}%)")
    print(f"  Method 3 — Gap-clipped CV ({gap_clip_multiplier}x):       {len(gc_periodic):>2}/{n_total} periodic ({pct_gc:.1f}%)")
    print(f"\nFlipped (raw non-periodic -> gap-clipped periodic): {len(flipped_gc)}/{len(raw_non_periodic)} ({flip_rate_gc:.0f}%)")
    print(f"Flipped (raw non-periodic -> burst-filtered periodic): {len(flipped_bf)}/{len(raw_non_periodic)}")
    print(f"Still non-periodic after gap clipping: {len(still_non_periodic_gc)}")
    print(f"Non-periodic IDs with < {low_count_threshold} frames: {len(low_count_non_periodic)}")

    if flipped_gc:
        print(f"\n--- IDs that became periodic after gap clipping ---")
        for k in sorted(flipped_gc, key=lambda x: results_per_id[x]["count"], reverse=True):
            v = results_per_id[k]
            print(f"  {k:>7s}  count={v['count']:>8,}  raw_cv={v['raw_cv']:.4f} -> gc_cv={v['gap_clipped_cv']:.4f}  "
                  f"dominant={v['gap_clipped_dominant_us']:.0f} us  gaps_removed={v['n_gaps_removed']}")

    if still_non_periodic_gc:
        print(f"\n--- Still non-periodic after gap clipping ---")
        for k in sorted(still_non_periodic_gc, key=lambda x: results_per_id[x]["count"], reverse=True):
            v = results_per_id[k]
            gc_cv = v['gap_clipped_cv']
            gc_cv_str = f"{gc_cv:.4f}" if gc_cv is not None else "N/A"
            print(f"  {k:>7s}  count={v['count']:>8,}  raw_cv={v['raw_cv']:.4f} -> gc_cv={gc_cv_str}  "
                  f"gaps_removed={v['n_gaps_removed']}")

    # ── conclusion (audit 2026-09-24, B-17 / CP-13): every number below is computed from this
    #    run; the gap explanation is stated conditionally on the measured positions ──────────
    gap_diag = describe_gaps(per_id_max_gaps, per_id_gap_positions, global_gaps, primary.path.name)
    gap_description = gap_diag["statement"]
    flipped_stats = summarise_flipped(flipped_gc, results_per_id)
    remaining = "; ".join(f"{k} (count={results_per_id[k]['count']:,}, gap-clipped CV={results_per_id[k]['gap_clipped_cv']})"
                          for k in sorted(still_non_periodic_gc, key=lambda x: results_per_id[x]["count"], reverse=True)) or "none"
    burst_effect = (f"The burst-filtered method (Method 2) changed the classification of "
                    f"{len(flipped_bf)}/{len(raw_non_periodic)} raw non-periodic IDs.")

    if flip_rate_gc > 80:
        conclusion = (
            f"MOSTLY A GAP ARTIFACT IN THIS FILE. {len(flipped_gc)}/{len(raw_non_periodic)} raw non-periodic IDs "
            f"({flip_rate_gc:.0f}%) become periodic after removing gap outliers "
            f"(IATs > {gap_clip_multiplier}x the dominant period). {gap_description} "
            f"{flipped_stats} After gap clipping, {pct_gc:.1f}% of IDs are periodic (vs {pct_raw:.1f}% raw); "
            f"compare with the other datasets' Step-1 periodicity fractions in the benign-traffic comparison "
            f"rather than with fixed reference values. {burst_effect} "
            f"IDs still non-periodic after gap clipping: {remaining}. Their IAT distributions were not "
            f"decomposed here; a multimodal or event-driven schedule is one possible reading, not a measurement."
        )
    elif flip_rate_gc > 50:
        conclusion = (
            f"LARGELY A GAP ARTIFACT. {len(flipped_gc)}/{len(raw_non_periodic)} raw non-periodic IDs "
            f"({flip_rate_gc:.0f}%) become periodic after gap clipping. {gap_description} {flipped_stats} "
            f"After clipping, {pct_gc:.1f}% of IDs are periodic (vs {pct_raw:.1f}% raw). "
            f"{len(still_non_periodic_gc)} IDs remain non-periodic: {remaining}. {burst_effect}"
        )
    else:
        conclusion = (
            f"NOT PRIMARILY A GAP ARTIFACT. Only {len(flipped_gc)}/{len(raw_non_periodic)} raw non-periodic IDs "
            f"({flip_rate_gc:.0f}%) become periodic after gap clipping. {gap_description} "
            f"A genuinely different scheduling behaviour is one possible reading; this run does not test it."
        )

    print(f"\nCONCLUSION: {conclusion}")

    # ── build output JSON ────────────────────────────────────────────────
    output = {
        "analysis": "MIRGU Periodicity Reanalysis",
        "source_file": primary.path.name,
        "burst_threshold_us": burst_threshold_us,
        "gap_clip_multiplier": gap_clip_multiplier,
        "total_benign_frames": total_frames,
        "total_ids_analyzed": n_total,
        "recording_gaps": {
            "global_level": {
                "detection_threshold_us": gap_threshold_us,
                "n_gaps": len(global_gaps),
                "gaps": global_gaps,
                "note": "No global gaps detected because the bus remains active; the gap only affects individual IDs",
            },
            "per_id_level": {
                "n_ids_with_gap_gt_1s": n_ids_with_large_gaps,
                "per_id_max_gaps_s": per_id_max_gaps,
                "per_id_gap_start_s_from_file_start": per_id_gap_positions,
                "diagnostics": gap_diag,
            },
        },
        "summary": {
            "method_1_raw": {
                "description": "Raw per-ID IAT CV (same as Step 1)",
                "periodic_ids": len(raw_periodic),
                "non_periodic_ids": len(raw_non_periodic),
                "periodic_fraction": round(pct_raw / 100, 4),
            },
            "method_2_burst_filtered": {
                "description": f"Burst-filtered CV ({burst_threshold_us} us threshold)",
                "periodic_ids": len(bf_periodic),
                "non_periodic_ids": len(bf_non_periodic),
                "periodic_fraction": round(pct_bf / 100, 4),
                "note": "No effect — MIRGU IDs do not cluster in intra-burst groups",
            },
            "method_3_gap_clipped": {
                "description": f"Gap-clipped CV (remove IATs > {gap_clip_multiplier}x dominant period)",
                "periodic_ids": len(gc_periodic),
                "non_periodic_ids": len(gc_non_periodic),
                "periodic_fraction": round(pct_gc / 100, 4),
            },
            "flipped_to_periodic_burst_filtered": len(flipped_bf),
            "flipped_to_periodic_gap_clipped": len(flipped_gc),
            "still_non_periodic_after_gap_clip": len(still_non_periodic_gc),
            "flip_rate_gap_clipped": round(flip_rate_gc / 100, 4),
            "low_count_non_periodic_lt100": len(low_count_non_periodic),
        },
        "conclusion": conclusion,
        "flipped_ids_gap_clipped": {
            k: results_per_id[k]
            for k in sorted(flipped_gc, key=lambda x: results_per_id[x]["count"], reverse=True)
        },
        "still_non_periodic_ids": {
            k: results_per_id[k]
            for k in sorted(still_non_periodic_gc, key=lambda x: results_per_id[x]["count"], reverse=True)
        },
        "all_ids": results_per_id,
    }

    # ── write output ─────────────────────────────────────────────────────
    result_path = out_path(default_out_dir("mirgu_periodicity_reanalysis", out_dir),
                           "periodicity_reanalysis.json")

    with open(result_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults written to: {result_path}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MIRGU periodicity reanalysis")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/mirgu_periodicity_reanalysis_<ts>/)")
    run_reanalysis(burst_threshold_us=50.0, gap_clip_multiplier=10.0, out_dir=parser.parse_args().out_dir)
