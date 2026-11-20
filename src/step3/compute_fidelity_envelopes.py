"""Acceptable fidelity envelopes (ported 2026-09-24, audit D-01 / MG-14 / RF-06).

Verbatim port of outputs/_entry15_envelope_compute.py (producer of the archived
outputs/_entry15_envelope_values.json). Only path resolution, the output destination (a run
folder) and a --check mode were added; every computation is unchanged.

Original header:
Entry 15 step 1 — acceptable fidelity envelope computation.

For each (knob, target-probe, dataset) with non-near-random baseline, find
the maximum level L at which |ΔAUC(L)| ≤ threshold, for thresholds
{0.02, 0.05, 0.10}, using linear interpolation between sampled L values.

Source: per-seed mean ΔAUC curves from
outputs/{dataset}/step3_v4/step3_results.json → degradation_curves
(Direction M: paper's per-seed authoritative estimator is `dr_mean`;
the degradation_curves[knob][probe] are already per-seed means averaged
across attacks per seed, then seed-averaged).

Output: stdout plaintext table. User spot-checks before .tex is rendered.

Edge cases:
- Baseline ΔAUC(L=0) must be 0 by construction — flagged if otherwise.
- Non-monotonic crossing: return FIRST crossing (conservative).
- Curve never exceeds threshold: "<=1.0".
- ROAD positive ΔAUC (paradox): positive is within-threshold → "<=1.0".
- K3 × Car-Hacking: inapplicable — "--".
- Near-random baseline: "--".
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from core.paths import default_out_dir, out_path, OUTPUTS_ROOT  # noqa: E402

LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
THRESHOLDS = [0.02, 0.05, 0.10]

DATASETS = {
    "car_hacking": str(OUTPUTS_ROOT / "car_hacking" / "step3_v4" / "step3_results.json"),
    "mirgu":       str(OUTPUTS_ROOT / "mirgu" / "step3_v4" / "step3_results.json"),
    "road":        str(OUTPUTS_ROOT / "road" / "step3_v4" / "step3_results.json"),
}

KNOBS = {
    1: ("knob_1_timing_jitter",              ["timing", "timing_ks", "timing_gmm"]),
    2: ("knob_2_id_scheduling_permutation",  ["sequence"]),
    3: ("knob_3_burst_ablation",             ["timing", "timing_ks", "timing_gmm"]),
    4: ("knob_4_payload_degradation",        ["payload"]),
    5: ("knob_5_cross_signal_decorrelation", []),   # pure negative control
}

# Load near-random map to filter inapplicable cells
dr = json.load(open(OUTPUTS_ROOT / "paper_figures" / "diagonal_ratio_summary_v4.json"))
NR_MAP = dr["near_random_map"]    # "dataset|baseline" -> True if near-random (excluded)


def envelope_for_curve(curve_pts, threshold):
    """Given list of {"level": ..., "mean": raw_auc_at_level}, compute ΔAUC
    by subtracting baseline AUC(L=0), then return max L with |ΔAUC| ≤ threshold.
    Uses linear interpolation between sampled levels.
    Returns a string representation for reporting."""
    raw = sorted(curve_pts, key=lambda p: p["level"])
    l0_raw = next((p for p in raw if abs(p["level"]) < 1e-6), None)
    if l0_raw is None:
        return "FLAG_NO_L0"
    auc0 = l0_raw["mean"]
    # Convert to DELTA-AUC (relative to baseline)
    pts = [{"level": p["level"], "mean": p["mean"] - auc0} for p in raw]
    l0 = pts[0]
    if abs(l0["mean"]) > 1e-9:
        return f"FLAG_BASELINE_SUBTRACT_ERR={l0['mean']:+.4f}"

    # Walk the curve, find first crossing from within-threshold to out-of-threshold
    prev = l0
    for p in pts[1:]:
        prev_within = abs(prev["mean"]) <= threshold
        curr_within = abs(p["mean"]) <= threshold
        if prev_within and curr_within:
            prev = p
            continue
        if prev_within and not curr_within:
            # Crossing — interpolate
            # |delta| crosses threshold between prev and p
            # Solve: |ΔAUC_prev + frac * (ΔAUC_p - ΔAUC_prev)| = threshold
            # ΔAUC is typically negative, so treat ΔAUC_prev, ΔAUC_p as signed:
            # If both same sign (both ≤ 0 typical): crossing when ΔAUC = -threshold
            d_prev = prev["mean"]
            d_curr = p["mean"]
            l_prev = prev["level"]
            l_curr = p["level"]
            # Find level L* where |linear interp| == threshold
            # Linear: d(L) = d_prev + (d_curr - d_prev) * (L - l_prev) / (l_curr - l_prev)
            # Solve d(L*) = ±threshold, pick the solution in [l_prev, l_curr]
            candidates = []
            for target in (threshold, -threshold):
                denom = d_curr - d_prev
                if abs(denom) < 1e-12:
                    continue
                frac = (target - d_prev) / denom
                if 0 <= frac <= 1:
                    candidates.append(l_prev + frac * (l_curr - l_prev))
            if not candidates:
                return f"FLAG_NO_CROSSING_FOUND_BETWEEN_L{l_prev}_L{l_curr}"
            # FIRST crossing (smallest L*) — conservative
            return f"{min(candidates):.3f}"
        if not prev_within and curr_within:
            # Re-entered within-threshold region. The FIRST crossing was
            # earlier. We should have returned then. Report as conservative.
            # (Shouldn't reach here if logic above is right.)
            return f"FLAG_NONMONOTONIC_REENTRY"
        # Both out of threshold — continue searching for possible re-entry
        # (but we already returned on first crossing, so should not reach here
        # if the baseline crossing was clean).
        prev = p

    # Never exceeded threshold
    return "<=1.0"


def main(out_dir=None, check=False):
    results = {}     # {(knob_id, probe, dataset, threshold): envelope_str}
    flags = []       # list of (knob_id, probe, dataset, threshold, flag_str)

    for knob_id, (kname, targets) in KNOBS.items():
        for probe in targets:
            for ds_name, ds_path in DATASETS.items():
                # K3 × CH inapplicable
                if knob_id == 3 and ds_name == "car_hacking":
                    for th in THRESHOLDS:
                        results[(knob_id, probe, ds_name, th)] = "--"
                    continue
                # near-random filter
                if NR_MAP.get(f"{ds_name}|{probe}", True):
                    for th in THRESHOLDS:
                        results[(knob_id, probe, ds_name, th)] = "--"
                    continue
                # Load curve
                try:
                    r = json.load(open(ds_path))
                    curve = r["degradation_curves"][kname][probe]
                except Exception as e:
                    for th in THRESHOLDS:
                        results[(knob_id, probe, ds_name, th)] = f"ERR:{e}"
                    continue
                for th in THRESHOLDS:
                    env = envelope_for_curve(curve, th)
                    results[(knob_id, probe, ds_name, th)] = env
                    if env.startswith("FLAG"):
                        flags.append((knob_id, probe, ds_name, th, env))

    # K5 has no target probes — record as row stating "no target, envelope = <=1.0 for any threshold"
    # Actually the spec says "K5 envelopes at threshold 0.10 should be "<=1.0" for essentially all cells".
    # K5 has no canonical target — but we can still report envelopes for each probe that isn't near-random.
    # The spec is ambiguous on K5: "K5 target-probe" — K5 has no target. Let me handle by reporting
    # K5 envelopes against the HybridIDS probe (the only non-paradigm-specific probe showing measurable K5 effect).

    print("=== Plaintext envelope dump ===\n")
    print(f"Column key: @0.02 / @0.05 / @0.10 (three threshold columns per dataset)")
    print(f"Cells:  level L (interpolated) OR '<=1.0' (never exceeded) OR '--' (inapplicable)\n")
    print(f"{'Knob':5s} {'Target Probe':22s} {'Dataset':13s} {'@0.02':>8s} {'@0.05':>8s} {'@0.10':>8s}")
    print("-" * 74)
    for knob_id, (kname, targets) in KNOBS.items():
        if not targets:
            continue  # handled separately below
        for probe in targets:
            for ds_name in ["car_hacking", "mirgu", "road"]:
                vals = [results.get((knob_id, probe, ds_name, th), "?") for th in THRESHOLDS]
                ds_disp = {"car_hacking": "Car-Hacking", "mirgu": "CAN-MIRGU", "road": "ROAD"}[ds_name]
                print(f"K{knob_id:<4} {probe:22s} {ds_disp:13s} " + " ".join(f"{v:>8s}" for v in vals))
        print()

    # K5 special section — non-paradigm-specific probe with measurable effect
    print("--- K5 (cross-signal decorrelation): no canonical target; probe with largest observed effect shown ---")
    # HybridIDS is the probe showing measurable K5 effects on MI (-0.018) and RD (+0.013).
    # Compute K5 envelopes for HybridIDS.
    kname = KNOBS[5][0]
    for ds_name, ds_path in DATASETS.items():
        probe = "hybrid"
        if NR_MAP.get(f"{ds_name}|{probe}", True):
            vals = ["--"] * 3
        else:
            try:
                r = json.load(open(ds_path))
                curve = r["degradation_curves"][kname][probe]
                vals = [envelope_for_curve(curve, th) for th in THRESHOLDS]
            except Exception as e:
                vals = [f"ERR:{e}"] * 3
        ds_disp = {"car_hacking": "Car-Hacking", "mirgu": "CAN-MIRGU", "road": "ROAD"}[ds_name]
        print(f"K5    hybrid (ref. probe)    {ds_disp:13s} " + " ".join(f"{v:>8s}" for v in vals))
    print()

    # Spot-check preview
    print("=== Spot-check against user's plausibility criteria ===")
    sc1 = results.get((1, "timing_gmm", "car_hacking", 0.05), "?")
    sc1_ok = "?"
    if sc1 not in ("--", "<=1.0") and not sc1.startswith("FLAG"):
        sc1_val = float(sc1)
        sc1_ok = "PASS" if 0.08 <= sc1_val <= 0.15 else f"OUT OF BAND ({sc1_val} not in [0.08, 0.15])"
    print(f"  (1) K1 × TimingGMMIDS × CH @0.05: {sc1}  — expected [0.08, 0.15]  — {sc1_ok}")

    # (2) K5 envelopes @0.10 should be "<=1.0" for essentially all cells
    k5_non_le10 = []
    kname = KNOBS[5][0]
    for ds_name, ds_path in DATASETS.items():
        for probe in ["timing","sequence","payload","hybrid","hybrid_timing","hybrid_frequency",
                      "hybrid_payload","payload_pct","timing_ks","timing_gmm"]:
            if NR_MAP.get(f"{ds_name}|{probe}", True):
                continue
            try:
                r = json.load(open(ds_path))
                curve = r["degradation_curves"][kname][probe]
                env = envelope_for_curve(curve, 0.10)
                if env != "<=1.0":
                    k5_non_le10.append((ds_name, probe, env))
            except Exception:
                pass
    print(f"  (2) K5 @0.10 non-'<=1.0' cells (expect essentially zero): {len(k5_non_le10)}")
    for item in k5_non_le10:
        print(f"        {item}")

    # (3) K3 × CH cells "--"
    k3_ch_cells = [results.get((3, p, "car_hacking", th)) for p in ["timing","timing_ks","timing_gmm"] for th in THRESHOLDS]
    k3_ch_ok = all(c == "--" for c in k3_ch_cells)
    print(f"  (3) K3 × CH cells all '--': {'PASS' if k3_ch_ok else f'FAIL: {k3_ch_cells}'}")

    # (4) ROAD near-random cells "--"
    road_nr = []
    for knob_id, (kname, targets) in KNOBS.items():
        for probe in targets:
            if NR_MAP.get(f"road|{probe}", True):
                for th in THRESHOLDS:
                    v = results.get((knob_id, probe, "road", th))
                    if v != "--":
                        road_nr.append((knob_id, probe, th, v))
    print(f"  (4) ROAD near-random cells all '--': {'PASS' if not road_nr else f'FAIL: {road_nr}'}")

    # Flags summary
    print("\n=== Any FLAG_ or ERR cells (inspect) ===")
    if flags:
        for f in flags:
            print(f"  {f}")
    else:
        print("  (none)")

    # Dump raw structured values for post-approval rendering
    serialisable = {f"K{k}|{p}|{ds}|th{th}": v for (k,p,ds,th), v in results.items()}
    if check:
        archived_path = OUTPUTS_ROOT / "_entry15_envelope_values.json"
        archived = json.loads(archived_path.read_text())
        same = json.loads(json.dumps(serialisable)) == archived
        print(f"\nCHECK against {archived_path}: {'IDENTICAL' if same else 'DIFFERENT'}")
        if not same:
            diff = {k: (serialisable.get(k), archived.get(k)) for k in set(serialisable) | set(archived)
                    if serialisable.get(k) != archived.get(k)}
            print(json.dumps(diff, indent=1))
        return same
    dump_path = out_path(default_out_dir("compute_fidelity_envelopes", out_dir), "envelope_values.json")
    dump_path.write_text(json.dumps(serialisable, indent=2))
    print(f"\n=== Structured dump written to {dump_path} (for table render) ===")
    return serialisable


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Fidelity envelopes at tau in {0.02, 0.05, 0.10} (archived curves -> run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/compute_fidelity_envelopes_<ts>/)")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the archived JSON; write nothing")
    a = ap.parse_args()
    ok = main(out_dir=a.out_dir, check=a.check)
    if a.check:
        sys.exit(0 if ok else 1)
