"""
Step 3 — Degradation Curve Analysis & Paper Figure Generation
=============================================================

Analyses:
0. PR-AUC vs ROC-AUC baseline comparison
1. Curve shape classification (linear / threshold / concave / convex / flat)
2. Baseline validity assessment (near-random flagging + SE-based CI)
3. Knob 1 dual-axis coupling documentation
3b. Knob 2 serial-bus coupling analysis (sequence ↔ timing inseparability)
3c. Diagonal ratio (DR) metric — quantitative knob specificity
3d. DR per-seed confidence intervals (t-distribution, df=n_seeds-1)
3e. DR per-attack-type breakdown (per-attack near-random gating)
4. Knob 4 worst-case upper-bound framing
5. Knob 5 null-effect as negative finding about CAN payload structure
6. ROAD HybridIDS paradox — variance & instability analysis
7. Knob 1 × TimingIDS null-effect investigation
8. Unknown-ID impact analysis
9. Publication-quality figures (per-dataset + cross-dataset comparison)
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from scipy.stats import t as t_dist
import sys
import io

# NOTE: UTF-8 stdout/stderr wrapping is done at ``if __name__ == "__main__"``
# entry at the bottom of this file, NOT here. Wrapping at module load time
# poisoned any importer's stdout (pytest capture, interactive shells, other
# scripts importing step3.analysis as a library), and the old
# ``"pytest" not in sys.modules`` gate was a brittle proxy for the real
# intent — "only wrap when we own the process."

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ─── constants (imported from shared module) ───
from step3.constants import (
    PROJECT_ROOT as BASE,
    BASELINE_NAMES_V3 as BASELINES,
    BASELINE_DISPLAY, KNOB_DISPLAY,
    DEFAULT_LEVELS as LEVELS,
    NEAR_RANDOM_THRESHOLD,
    DATASET_NAMES, DATASET_DIRS,
)

# Legacy-compatible dict: analysis.py used DATASETS[key]["display"] / ["dir"]
DATASETS = {
    k: {"display": DATASET_NAMES[k], "dir": DATASET_DIRS[k]}
    for k in DATASET_NAMES
}


# ─── data loading & curve extraction (from shared data_utils) ───
from step3.data_utils import (
    load_all_results,
    extract_curves, extract_per_seed_curves, extract_per_attack_curves,
)


def load_results():
    """Load all three datasets' Step 3 results (backward-compatible wrapper)."""
    return load_all_results(v4=False)


# ─── curve shape classification ───
def classify_shape(levels, values, tol=0.005):
    """Classify a degradation curve's shape.

    Returns one of:
        'flat'      — total change < tol
        'linear↓'   — roughly linear descent
        'linear↑'   — roughly linear ascent
        'threshold↓' — sharp drop at one level transition (>50% of total drop)
        'concave↓'  — accelerating descent (steeper at end)
        'convex↓'   — decelerating descent (steeper at start)
        'non-monotone' — goes up then down (or vice versa)
    """
    if len(values) < 2:
        return "insufficient"

    vals = np.array(values)
    total_change = vals[-1] - vals[0]

    if abs(total_change) < tol:
        return "flat"

    # Check monotonicity
    diffs = np.diff(vals)
    sign = np.sign(total_change)
    non_mono = np.any((diffs * sign) < -tol)
    if non_mono:
        return "non-monotone"

    direction = "↓" if total_change < 0 else "↑"

    # Check for threshold: one transition carries >50% of total change
    abs_diffs = np.abs(diffs)
    max_diff_idx = np.argmax(abs_diffs)
    max_diff_frac = abs_diffs[max_diff_idx] / abs(total_change) if abs(total_change) > 0 else 0

    if max_diff_frac > 0.60:
        return f"threshold{direction} @{LEVELS[max_diff_idx]}->{LEVELS[max_diff_idx+1]}"

    # Linear test: R² of linear fit
    x = np.array(levels)
    slope, intercept = np.polyfit(x, vals, 1)
    predicted = slope * x + intercept
    ss_res = np.sum((vals - predicted) ** 2)
    ss_tot = np.sum((vals - np.mean(vals)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0

    if r2 > 0.95:
        return f"linear{direction}"

    # Convex vs concave: compare first-half vs second-half slope
    mid = len(vals) // 2
    first_slope = (vals[mid] - vals[0]) / (levels[mid] - levels[0]) if levels[mid] != levels[0] else 0
    second_slope = (vals[-1] - vals[mid]) / (levels[-1] - levels[mid]) if levels[-1] != levels[mid] else 0

    if total_change < 0:
        # Descent: convex = steep first, concave = steep last
        if abs(first_slope) > abs(second_slope) * 1.5:
            return f"convex{direction}"
        else:
            return f"concave{direction}"
    else:
        if abs(second_slope) > abs(first_slope) * 1.5:
            return f"convex{direction}"
        else:
            return f"concave{direction}"


# ─── helper: AUC₀ confidence interval ───
def compute_auc0_confidence(all_data):
    """Compute mean ± 2*SE for AUC₀ across seeds×attacks per (dataset, baseline).

    This interval reflects variability across seed×attack runs, not per-frame
    resampling uncertainty. If the interval covers 0.5, the baseline is
    formally confirmed as near-chance.

    Returns dict: (ds_key, baseline) -> {"mean": float, "se": float,
                                          "ci_lo": float, "ci_hi": float,
                                          "covers_0.5": bool}
    """
    ci_map = {}
    for ds_key, ds_data in all_data.items():
        results = ds_data["results"]
        for bl in BASELINES:
            auc0_values = []
            seen = set()  # deduplicate by (seed, attack) across knobs
            for knob_id, knob_data in results.items():
                lv0 = knob_data["levels"].get("0.0", {}).get("seeds", {})
                for seed_key, attacks in lv0.items():
                    for atk_name, bl_scores in attacks.items():
                        if atk_name.startswith("_"):
                            continue
                        dedup_key = (seed_key, atk_name)
                        if dedup_key in seen:
                            continue
                        seen.add(dedup_key)
                        if bl in bl_scores and "roc_auc" in bl_scores[bl]:
                            auc0_values.append(bl_scores[bl]["roc_auc"])
            if auc0_values:
                arr = np.array(auc0_values)
                mean = float(arr.mean())
                se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
                ci_lo = mean - 2 * se
                ci_hi = mean + 2 * se
                ci_map[(ds_key, bl)] = {
                    "mean": round(mean, 4),
                    "se": round(se, 4),
                    "ci_lo": round(ci_lo, 4),
                    "ci_hi": round(ci_hi, 4),
                    "n": len(arr),
                    "covers_0.5": ci_lo <= 0.5 <= ci_hi,
                }
            else:
                ci_map[(ds_key, bl)] = {
                    "mean": 0.5, "se": 0.0, "ci_lo": 0.5, "ci_hi": 0.5,
                    "n": 0, "covers_0.5": True,
                }
    return ci_map


# ─── helper: identify near-random baselines ───
def get_near_random_map(curves):
    """Return dict: (ds_key, baseline) -> bool indicating near-random AUC₀.

    A baseline is near-chance if its AUC at level=0.0 (no degradation) is
    below NEAR_RANDOM_THRESHOLD on that dataset. Such baselines are not
    used as sensitivity probes — their degradation deltas cannot reveal
    knob effects.
    """
    nr_map = {}
    for ds_key, ds_curves in curves.items():
        for bl in BASELINES:
            # Get AUC₀ from any knob (should be the same — level=0 = identity)
            auc0_vals = []
            for knob_id in ds_curves:
                c = ds_curves[knob_id][bl]
                if c["mean_auc"]:
                    auc0_vals.append(c["mean_auc"][0])
            auc0 = np.mean(auc0_vals) if auc0_vals else 0.5
            nr_map[(ds_key, bl)] = auc0 < NEAR_RANDOM_THRESHOLD
    return nr_map


# ─── 1. Curve shape analysis ───
def analyze_curve_shapes(curves):
    """Print a comprehensive table of curve shapes.

    Near-random baselines (AUC₀ < 0.55) are flagged with † to indicate
    that their degradation deltas are uninformative.
    """
    nr_map = get_near_random_map(curves)

    print("\n" + "=" * 80)
    print("DEGRADATION CURVE SHAPE ANALYSIS")
    print("(† = near-random baseline, AUC₀ < %.2f — delta uninformative)" % NEAR_RANDOM_THRESHOLD)
    print("=" * 80)

    for ds_key in curves:
        ds_name = DATASETS[ds_key]["display"]
        print(f"\n{'─' * 70}")
        print(f"  {ds_name}")
        print(f"{'─' * 70}")
        print(f"  {'Knob':<25s} {'Baseline':<14s} {'AUC₀':>6s} {'AUC₁':>6s} {'Δ':>7s}  Shape")
        print(f"  {'─'*25} {'─'*14} {'─'*6} {'─'*6} {'─'*7}  {'─'*30}")

        for knob_id in sorted(curves[ds_key].keys(), key=int):
            for bl in BASELINES:
                c = curves[ds_key][knob_id][bl]
                vals = c["mean_auc"]
                if len(vals) < 2:
                    continue
                v0, v1 = vals[0], vals[-1]
                delta = v1 - v0
                shape = classify_shape(c["levels"], vals)

                knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
                bl_label = BASELINE_DISPLAY.get(bl, bl)
                flag = " †" if nr_map.get((ds_key, bl), False) else ""
                print(f"  {knob_label:<25s} {bl_label:<14s} {v0:6.4f} {v1:6.4f} {delta:+7.4f}  {shape}{flag}")


# ─── 2. Baseline validity assessment ───
def analyze_baseline_validity(curves, all_data=None):
    """Flag near-random baselines and reframe the cross-dataset narrative.

    Reviewer concern (A): Simple baselines show ~0.5 AUC on MIRGU/ROAD,
    so those baselines are not informative as sensitivity probes.

    This section explicitly identifies which (dataset, baseline) combinations
    are valid ablation targets vs. uninformative, and presents the revised
    narrative that the paper should adopt.
    """
    nr_map = get_near_random_map(curves)

    # Compute SE-based CIs if raw data available
    ci_map = compute_auc0_confidence(all_data) if all_data else {}

    print("\n" + "=" * 80)
    print("BASELINE VALIDITY ASSESSMENT")
    print("(near-random threshold: AUC₀ < %.2f)" % NEAR_RANDOM_THRESHOLD)
    print("=" * 80)

    # Table of AUC₀ per dataset × baseline
    datasets_ordered = ["car_hacking", "mirgu", "road"]
    ds_labels = [DATASETS[ds]["display"] for ds in datasets_ordered]

    print(f"\n  {'Baseline':<14s}", end="")
    for dl in ds_labels:
        print(f"  {dl:>14s}", end="")
    print()
    print(f"  {'─'*14}", end="")
    for _ in ds_labels:
        print(f"  {'─'*14}", end="")
    print()

    for bl in BASELINES:
        bl_label = BASELINE_DISPLAY.get(bl, bl)
        print(f"  {bl_label:<14s}", end="")
        for ds_key in datasets_ordered:
            auc0_vals = []
            if ds_key in curves:
                for knob_id in curves[ds_key]:
                    c = curves[ds_key][knob_id][bl]
                    if c["mean_auc"]:
                        auc0_vals.append(c["mean_auc"][0])
            auc0 = np.mean(auc0_vals) if auc0_vals else float("nan")
            flag = " **" if nr_map.get((ds_key, bl), False) else ""
            print(f"  {auc0:>10.4f}{flag:>4s}", end="")
        print()
    print(f"\n  ** = near-chance (AUC₀ < {NEAR_RANDOM_THRESHOLD}), not used as sensitivity probe")

    # SE-based confidence intervals
    if ci_map:
        print(f"\n  AUC₀ CONFIDENCE INTERVALS (mean ± 2×SE across seed×attack runs):")
        print(f"  (This interval reflects variability across seed×attack runs,")
        print(f"   not per-frame resampling uncertainty.)")
        print(f"\n  {'Baseline':<14s}  {'Dataset':<14s}  {'mean':>6s} {'±2SE':>7s}  "
              f"{'CI':>16s}  {'n':>3s}  {'Covers 0.5?':>11s}")
        print(f"  {'─'*14}  {'─'*14}  {'─'*6} {'─'*7}  {'─'*16}  {'─'*3}  {'─'*11}")
        for ds_key in datasets_ordered:
            for bl in BASELINES:
                ci = ci_map.get((ds_key, bl))
                if ci is None or ci["n"] == 0:
                    continue
                if not nr_map.get((ds_key, bl), False):
                    continue  # only show near-chance baselines
                ds_name = DATASETS[ds_key]["display"]
                bl_name = BASELINE_DISPLAY[bl]
                covers = "YES" if ci["covers_0.5"] else "no"
                print(f"  {bl_name:<14s}  {ds_name:<14s}  {ci['mean']:6.4f} ±{2*ci['se']:.4f}  "
                      f"[{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}]  {ci['n']:3d}  {covers:>11s}")

    # Count valid vs invalid cells
    n_valid = sum(1 for k, v in nr_map.items() if not v)
    n_invalid = sum(1 for k, v in nr_map.items() if v)
    n_total = n_valid + n_invalid

    print(f"\n  Valid sensitivity probes: {n_valid}/{n_total}")
    print(f"  Near-chance (excluded):  {n_invalid}/{n_total}")

    # Per-dataset summary
    print(f"\n  Per-dataset summary:")
    for ds_key in datasets_ordered:
        ds_name = DATASETS[ds_key]["display"]
        valid = [bl for bl in BASELINES if not nr_map.get((ds_key, bl), True)]
        invalid = [bl for bl in BASELINES if nr_map.get((ds_key, bl), False)]
        print(f"    {ds_name:<14s}  valid: {', '.join(BASELINE_DISPLAY[b] for b in valid) or 'none'}")
        if invalid:
            print(f"    {'':<14s}  near-chance: {', '.join(BASELINE_DISPLAY[b] for b in invalid)}")

    # WHY explanations per near-chance case
    print(f"\n  WHY EACH BASELINE FAILS (per-case explanations):")
    print(f"  ─────────────────────────────────────────────────")
    why_explanations = {
        ("car_hacking", "timing"): (
            "TimingIDS scores 0.0 for unknown CAN IDs by design. DoS/Fuzzy attacks "
            "inject novel IDs not seen in training, making all attack frames invisible "
            "to the timing detector. Gear/RPM attacks reuse known IDs (AUC₀ > 0.9)."
        ),
        ("mirgu", "timing"): (
            "Per-ID IAT z-score is insufficient to detect MIRGU's subtle attack "
            "signatures (replay, fabrication with correct timing). Attacks mimic "
            "legitimate ECU timing patterns."
        ),
        ("mirgu", "sequence"): (
            "ID bigram patterns in MIRGU are not sufficiently disrupted by attacks — "
            "fabricated messages use plausible ID sequences that overlap with benign traffic."
        ),
        ("road", "timing"): (
            "ROAD attacks (masquerade, fabrication) inject frames with correct "
            "per-ID timing. Single-feature timing z-score cannot distinguish them."
        ),
        ("road", "sequence"): (
            "ROAD attacks inject messages with ID transitions that fall within "
            "the benign bigram distribution."
        ),
        ("road", "payload"): (
            "ROAD masquerade attacks use payload values within the byte ranges "
            "learned from benign training data."
        ),
    }
    for (ds_key, bl), explanation in why_explanations.items():
        if nr_map.get((ds_key, bl), False):
            ds_name = DATASETS[ds_key]["display"]
            bl_name = BASELINE_DISPLAY[bl]
            print(f"    {ds_name} × {bl_name}:")
            print(f"      {explanation}")
            print()

    # Revised narrative
    print(f"  REVISED NARRATIVE FOR PAPER:")
    print(f"  ───────────────────────────")
    print(f"  The three single-feature baselines (TimingIDS, SequenceIDS, PayloadIDS)")
    print(f"  achieve near-chance AUC (0.51-0.56) on CAN-MIRGU and ROAD at level=0,")
    print(f"  indicating that these detectors lack discriminative power on those")
    print(f"  datasets *before any degradation is applied*. These baselines are not")
    print(f"  used as sensitivity probes for those datasets — their degradation deltas")
    print(f"  cannot reveal which fidelity dimensions matter when the detector cannot")
    print(f"  distinguish attacks from benign traffic to begin with.")
    print(f"")
    print(f"  Consequently, the diagonal-degradation hypothesis (each knob primarily")
    print(f"  hits its targeted baseline) is validated *only on Car-Hacking*, where")
    print(f"  3 of 4 baselines have strong discriminative power (AUC₀ > 0.87).")
    print(f"  On CAN-MIRGU and ROAD, only HybridIDS (Isolation Forest on combined")
    print(f"  features) achieves meaningful AUC₀, so the ablation analysis for those")
    print(f"  datasets is restricted to HybridIDS degradation patterns.")
    print(f"")
    print(f"  This limitation is itself a finding: single-feature CAN bus IDS")
    print(f"  detectors are highly dataset-dependent. The simple z-score, bigram,")
    print(f"  and byte-range heuristics that work on Car-Hacking (with its extreme")
    print(f"  injection-rate attacks) fail on datasets with more subtle attack")
    print(f"  signatures (masquerade in MIRGU, bridge/masquerade in ROAD).")

    return nr_map


# ─── 3. Knob 1 dual-axis coupling ───
def analyze_knob1_coupling(curves):
    """Document the dual-axis coupling in Knob 1 (reviewer concern B).

    Knob 1 simultaneously scales two dimensions with `level`:
      - Probability: fraction of IATs receiving jitter = level
      - Amplitude:   noise sigma = level × 30 × per_id_std

    This means level=0.25 gives 25% probability AND 7.5σ amplitude,
    while level=1.0 gives 100% probability AND 30σ amplitude. The two
    axes cannot be varied independently, making 'level' a compound
    degradation intensity rather than a single-axis control.
    """
    print("\n" + "=" * 80)
    print("KNOB 1: DUAL-AXIS COUPLING ANALYSIS")
    print("=" * 80)

    print(f"""
  DESIGN RATIONALE:
  ─────────────────
  Knob 1 (Timing Jitter) uses a dual-axis scaling where `level` controls
  both the *probability* of jitter application and its *amplitude*:

    probability = level           (fraction of IATs receiving noise)
    amplitude   = level × 30 × σ_id  (noise std in multiples of per-ID IAT std)

  Level decomposition:
    level=0.00 →  0% frames,  0σ noise  (identity)
    level=0.25 → 25% frames, 7.5σ noise (moderate)
    level=0.50 → 50% frames,  15σ noise (substantial)
    level=0.75 → 75% frames, 22.5σ noise (heavy)
    level=1.00 → 100% frames, 30σ noise (maximum)

  IMPLICATION FOR INTERPRETATION:
  ───────────────────────────────
  The `level` parameter should be interpreted as a *compound degradation
  intensity* rather than a single-axis control variable. This means:

  1. The degradation curve K1→TimingIDS reflects BOTH effects simultaneously.
     A drop at level=0.5 could be due to 50% probability, 15σ amplitude,
     or their interaction.

  2. To fully disentangle probability from amplitude, one would need a 2D
     grid experiment (probability × amplitude). This is noted as a limitation
     but deemed acceptable because:
     (a) The paper's claim is about *whether* timing fidelity matters,
         not the precise dose-response curve.
     (b) Dual-axis coupling is conservative: it provides a *lower bound*
         on each axis's individual effect (each axis at half its max
         produces more degradation than either alone at full).

  3. The dual-axis design is motivated by ecological validity: in real
     dataset shifts, timing degradation affects both the fraction of
     perturbed frames and the perturbation magnitude simultaneously.
""")

    # Show actual observed effects
    print(f"  OBSERVED K1 EFFECTS (mean AUC across levels):")
    for ds_key in ["car_hacking", "mirgu", "road"]:
        if ds_key not in curves or "1" not in curves[ds_key]:
            continue
        ds_name = DATASETS[ds_key]["display"]
        print(f"\n    {ds_name}:")
        for bl in BASELINES:
            c = curves[ds_key]["1"][bl]
            vals = c["mean_auc"]
            if len(vals) >= 2:
                delta = vals[-1] - vals[0]
                print(f"      {BASELINE_DISPLAY[bl]:<14s}: AUC {vals[0]:.4f} → {vals[-1]:.4f}  (Δ={delta:+.4f})")


# ─── 3b. K2 serial-bus coupling analysis ───
def analyze_k2_coupling(curves):
    """Document the serial-bus sequence↔timing coupling in K2 (reviewer concern).

    K2 shuffles frame content within 50ms time windows.  On a serial CAN bus,
    changing which ID occupies which timestamp slot unavoidably perturbs per-ID
    inter-arrival times.  This analysis shows the cross-talk is negligible
    relative to the on-target effect, and that a "same-timestamp only" variant
    is infeasible due to CAN bus physics.
    """
    print("\n" + "=" * 80)
    print("KNOB 2: SERIAL-BUS COUPLING ANALYSIS (SEQUENCE ↔ TIMING)")
    print("=" * 80)

    # Load shuffleability diagnostic if available
    diag_path = BASE / "outputs" / "paper_figures" / "k2_shuffleability_diagnostic.json"
    diag = None
    if diag_path.exists():
        with open(diag_path) as f:
            diag = json.load(f)

    print(f"""
  SERIAL-BUS PHYSICS ARGUMENT:
  ────────────────────────────
  CAN is a serial bus — frames transmit one at a time.  On a serial bus,
  "ID scheduling" IS temporal ordering: you cannot change which ID appears
  at which position without changing when each ID appears.  The slight
  TimingIDS perturbation from K2 is the inherent physics of re-scheduling
  on a serial bus, not a design flaw.

  A proposed alternative — shuffling only among frames with identical
  timestamps — is infeasible because CAN frame timestamps are unique by
  construction (serial transmission).  Diagnostic results:
""")

    if diag:
        for ds_key in ["car_hacking", "mirgu", "road"]:
            if ds_key not in diag:
                continue
            d = diag[ds_key]
            exact = d["tolerance_analysis"]["exact"]
            win = d["current_window_stats"]
            ds_name = DATASETS.get(ds_key, {}).get("display", ds_key)
            print(f"    {ds_name}:")
            print(f"      Training frames:              {d['n_training_frames']:,}")
            print(f"      Exact-match shuffleable:      {exact['pct_shuffleable']}% "
                  f"({exact['shuffleable_groups']:,} groups)")
            print(f"      Current 50ms window coverage: {win['pct_in_windows_ge2']}% "
                  f"(mean {win['mean_window_size']:.0f} frames/window)")
            print()
    else:
        print("    [Diagnostic not found — run src/step3/k2_diagnostic.py first]")
        print()

    # Cross-talk analysis
    print(f"  CROSS-TALK QUANTIFICATION:")
    print(f"  ──────────────────────────")
    for ds_key in ["car_hacking", "mirgu", "road"]:
        if ds_key not in curves or "2" not in curves[ds_key]:
            continue
        ds_name = DATASETS[ds_key]["display"]

        k2_timing = curves[ds_key]["2"].get("timing", {})
        k2_sequence = curves[ds_key]["2"].get("sequence", {})

        t_vals = k2_timing.get("mean_auc", [])
        s_vals = k2_sequence.get("mean_auc", [])

        if len(t_vals) >= 2 and len(s_vals) >= 2:
            delta_timing = t_vals[-1] - t_vals[0]
            delta_sequence = s_vals[-1] - s_vals[0]
            ratio = abs(delta_sequence / delta_timing) if abs(delta_timing) > 1e-6 else float("inf")

            print(f"\n    {ds_name}:")
            print(f"      K2 → SequenceIDS (on-target):  Δ={delta_sequence:+.4f}")
            print(f"      K2 → TimingIDS   (cross-talk): Δ={delta_timing:+.4f}")
            if ratio != float("inf"):
                print(f"      On-target / cross-talk ratio:   {ratio:.1f}×")
            else:
                print(f"      On-target / cross-talk ratio:   ∞ (no measurable cross-talk)")

    # Paper-ready paragraph
    print(f"""
  PAPER-READY PARAGRAPH:
  ──────────────────────
  K2 (ID Scheduling Permutation) shuffles frame content within 50ms time
  windows while keeping timestamps fixed.  On a serial bus, modifying which
  ID occupies which timestamp slot unavoidably perturbs per-ID inter-arrival
  times within each window.  We measure this cross-talk at ΔAUC = −0.008 for
  TimingIDS on Car-Hacking, which is (a) 12× smaller than the primary
  K2→SequenceIDS effect (−0.097), (b) below the minimum detectable effect
  size of 0.054, and (c) an inherent property of serial-bus scheduling rather
  than a design flaw.  An alternative formulation restricting shuffling to
  frames with identical timestamps is a no-op on Car-Hacking (minimum IAT =
  66 μs, zero shared timestamps) and covers only 2.9–3.5% of frames on
  MIRGU/ROAD, making it ineffective as an ablation knob.
""")


# ─── 3c. Diagonal Ratio (DR) metric ───

# Knob → target baseline mapping.
# Derived from KNOB_DEFINITIONS hypotheses in src/step3/main.py:69-111.
# K5 has no target: no baseline models temporal payload correlations.
KNOB_TARGET_BASELINE = {
    "1": "timing",    # K1: timing_jitter → TimingIDS
    "2": "sequence",  # K2: id_scheduling_permutation → SequenceIDS
    "3": "timing",    # K3: burst_ablation → TimingIDS
    "4": "payload",   # K4: payload_degradation → PayloadIDS
    "5": None,        # K5: cross_signal_decorrelation → no target baseline
}


def compute_diagonal_ratio(curves, nr_map):
    """Compute the Diagonal Ratio (DR) for each knob × dataset.

    DR quantifies how specifically a knob degrades its target baseline
    versus off-target baselines:

        DR = Δ_target / (Δ_target + Σ Δ_off-target)

    where Δ_b = max_level |AUC_b(level) - AUC_b(0)| (max deviation from
    the undegraded baseline, not just the endpoint).

    DR = 1.0 means perfectly diagonal (only target affected).
    DR ≈ 1/N means uniform (no specificity across N baselines).

    Returns
    -------
    dr_table : dict
        {knob_id: {ds_key: {"dr": float|None, "delta_target": float,
         "deltas_off": dict, "note": str}}}
    """
    print("\n" + "=" * 80)
    print("DIAGONAL RATIO (DR) — KNOB SPECIFICITY METRIC")
    print("=" * 80)

    # Print mapping for verification
    print("\n  Knob → Target Baseline mapping (from KNOB_DEFINITIONS):")
    for kid, target in sorted(KNOB_TARGET_BASELINE.items(), key=lambda x: x[0]):
        knob_label = KNOB_DISPLAY.get(kid, f"Knob {kid}")
        if target is None:
            print(f"    {knob_label:<28s} → N/A (no baseline models this dimension)")
        else:
            print(f"    {knob_label:<28s} → {BASELINE_DISPLAY.get(target, target)}")
    print()

    # Compute max-deviation deltas
    dr_table = {}
    for knob_id in sorted(KNOB_TARGET_BASELINE.keys(), key=int):
        dr_table[knob_id] = {}
        target_bl = KNOB_TARGET_BASELINE[knob_id]

        for ds_key in ["car_hacking", "mirgu", "road"]:
            if ds_key not in curves or knob_id not in curves[ds_key]:
                dr_table[knob_id][ds_key] = {"dr": None, "note": "no data"}
                continue

            # K5: no target baseline → DR not defined
            if target_bl is None:
                dr_table[knob_id][ds_key] = {"dr": None, "note": "no target baseline"}
                continue

            # Target baseline near-random → DR not defined
            if nr_map.get((ds_key, target_bl), False):
                dr_table[knob_id][ds_key] = {
                    "dr": None,
                    "note": f"target {BASELINE_DISPLAY[target_bl]} is near-random",
                }
                continue

            # Compute max-deviation for each baseline
            deltas = {}
            for bl in BASELINES:
                c = curves[ds_key][knob_id].get(bl, {})
                vals = c.get("mean_auc", [])
                if len(vals) < 2:
                    deltas[bl] = 0.0
                    continue
                auc0 = vals[0]
                max_dev = max(abs(v - auc0) for v in vals)
                deltas[bl] = max_dev

            delta_target = deltas.get(target_bl, 0.0)

            # Off-target: exclude near-random baselines
            off_target_bls = [
                bl for bl in BASELINES
                if bl != target_bl and not nr_map.get((ds_key, bl), False)
            ]

            # Boundary rule: need at least 1 valid off-target baseline
            if len(off_target_bls) < 1:
                dr_table[knob_id][ds_key] = {
                    "dr": None,
                    "delta_target": delta_target,
                    "note": "fewer than 2 valid baselines after filtering",
                }
                continue

            delta_off_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
            denom = delta_target + delta_off_sum

            if denom < 1e-6:
                dr = None
                note = "all deltas near zero"
            else:
                dr = delta_target / denom
                note = ""

            dr_table[knob_id][ds_key] = {
                "dr": dr,
                "delta_target": round(delta_target, 4),
                "deltas_off": {bl: round(deltas[bl], 4) for bl in off_target_bls},
                "note": note,
            }

    # Print summary table
    datasets_ordered = ["car_hacking", "mirgu", "road"]
    ds_labels = [DATASETS[ds]["display"] for ds in datasets_ordered]

    print(f"  {'Knob':<28s}", end="")
    for dl in ds_labels:
        print(f"  {dl:>14s}", end="")
    print()
    print(f"  {'─' * 28}", end="")
    for _ in ds_labels:
        print(f"  {'─' * 14}", end="")
    print()

    for knob_id in sorted(KNOB_TARGET_BASELINE.keys(), key=int):
        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
        print(f"  {knob_label:<28s}", end="")
        for ds_key in datasets_ordered:
            entry = dr_table.get(knob_id, {}).get(ds_key, {})
            dr = entry.get("dr")
            note = entry.get("note", "")
            if dr is not None:
                print(f"  {dr:>10.3f}    ", end="")
            elif note:
                # Abbreviate note for table
                short = "N/A†" if "near-random" in note else (
                    "N/A‡" if "no target" in note else "N/A")
                print(f"  {short:>14s}", end="")
            else:
                print(f"  {'N/A':>14s}", end="")
        print()

    print(f"\n  † = target baseline is near-random (AUC₀ < {NEAR_RANDOM_THRESHOLD})")
    print(f"  ‡ = no target baseline defined (K5: no baseline models temporal correlations)")
    print(f"  DR uses max-deviation: Δ_b = max_level |AUC_b(level) - AUC_b(0)|")
    print(f"  Near-random off-target baselines excluded from denominator.")

    # Save to JSON
    out_dir = BASE / "outputs" / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diagonal_ratio_summary.json"
    # Clean for JSON serialization
    dr_json = {}
    for kid, ds_dict in dr_table.items():
        dr_json[kid] = {}
        for ds_key, entry in ds_dict.items():
            clean_entry = {}
            for k, v in entry.items():
                if v is None:
                    clean_entry[k] = None
                elif isinstance(v, float):
                    clean_entry[k] = round(v, 4)
                else:
                    clean_entry[k] = v
            dr_json[kid][ds_key] = clean_entry
    with open(out_path, "w") as f:
        json.dump(dr_json, f, indent=2)
    print(f"\n  Saved to: {out_path}")

    return dr_table


def compute_diagonal_ratio_with_ci(per_seed_curves, nr_map):
    """Compute Diagonal Ratio with parametric (t-distribution) confidence intervals.

    Uses a parametric approach: compute DR independently per seed, then
    report DR_mean ± t_{0.975,df} × SE.  This is NOT a bootstrap CI — the
    t-distribution is appropriate here because the per-seed DR estimates
    are approximately normally distributed for n_seeds >= 5.

    For each seed independently:
      1. Build the mean-AUC curve (averaged across attacks within that seed)
      2. Compute max-deviation deltas per baseline
      3. Compute DR_seed = delta_target / (delta_target + sum(delta_off))

    Then aggregate: DR_mean ± t_{0.975,df} × SE across seeds.
    t-multiplier computed dynamically: df = n_seeds - 1 (e.g., 4.303 for 3 seeds, 2.776 for 5).

    Edge case: seeds where total delta < MIN_DELTA_THRESHOLD are excluded
    (noise-dominated, DR would be unstable). Reports excluded seed count.

    Parameters
    ----------
    per_seed_curves : dict
        Output of extract_per_seed_curves().
    nr_map : dict
        (ds_key, baseline) -> bool, near-random flags.

    Returns
    -------
    dr_ci_table : dict
        {knob_id: {ds_key: {"dr_mean", "dr_se", "dr_ci_lo", "dr_ci_hi",
                             "n_seeds", "n_excluded", "per_seed_dr": [...]}}}
    """
    # Exclude seeds where the sum of all baseline deltas is below 0.5% AUC.
    # At this scale, the DR ratio is noise-dominated (small denominator
    # amplifies stochastic variation).  Chosen to be well below the smallest
    # meaningful effect size (~1% AUC) while filtering pure-noise seeds.
    MIN_DELTA_THRESHOLD = 0.005

    print("\n" + "=" * 80)
    print("DIAGONAL RATIO — PER-SEED CONFIDENCE INTERVALS")
    print("=" * 80)
    print(f"\n  Method: compute DR per-seed, then mean ± t_{{0.975,df}} × SE")
    print(f"  Seeds with total delta < {MIN_DELTA_THRESHOLD} excluded (noise-dominated)")

    dr_ci_table = {}
    for knob_id in sorted(KNOB_TARGET_BASELINE.keys(), key=int):
        dr_ci_table[knob_id] = {}
        target_bl = KNOB_TARGET_BASELINE[knob_id]

        for ds_key in ["car_hacking", "mirgu", "road"]:
            # Same gating logic as compute_diagonal_ratio
            if ds_key not in per_seed_curves or knob_id not in per_seed_curves[ds_key]:
                dr_ci_table[knob_id][ds_key] = {"note": "no data"}
                continue
            if target_bl is None:
                dr_ci_table[knob_id][ds_key] = {"note": "no target baseline"}
                continue
            if nr_map.get((ds_key, target_bl), False):
                dr_ci_table[knob_id][ds_key] = {
                    "note": f"target {BASELINE_DISPLAY[target_bl]} is near-random",
                }
                continue

            # Off-target baselines (same filter as aggregate DR)
            off_target_bls = [
                bl for bl in BASELINES
                if bl != target_bl and not nr_map.get((ds_key, bl), False)
            ]
            if len(off_target_bls) < 1:
                dr_ci_table[knob_id][ds_key] = {
                    "note": "fewer than 2 valid baselines",
                }
                continue

            # Compute DR per seed
            # Discover seed keys from the target baseline
            target_seed_data = per_seed_curves[ds_key][knob_id].get(target_bl, {})
            all_seed_keys = sorted(target_seed_data.keys())

            per_seed_drs = []
            excluded_seeds = 0
            for seed_key in all_seed_keys:
                deltas = {}
                for bl in BASELINES:
                    bl_seed_data = per_seed_curves[ds_key][knob_id].get(bl, {})
                    sc = bl_seed_data.get(seed_key, {})
                    vals = sc.get("mean_auc", [])
                    if len(vals) < 2:
                        deltas[bl] = 0.0
                        continue
                    auc0 = vals[0]
                    max_dev = max(abs(v - auc0) for v in vals)
                    deltas[bl] = max_dev

                delta_target = deltas.get(target_bl, 0.0)
                delta_off_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
                denom = delta_target + delta_off_sum

                if denom < MIN_DELTA_THRESHOLD:
                    excluded_seeds += 1
                    continue

                dr_seed = delta_target / denom
                per_seed_drs.append(dr_seed)

            n_seeds = len(per_seed_drs)
            if n_seeds < 2:
                dr_ci_table[knob_id][ds_key] = {
                    "dr_mean": per_seed_drs[0] if n_seeds == 1 else None,
                    "dr_se": None,
                    "dr_ci_lo": None,
                    "dr_ci_hi": None,
                    "n_seeds": n_seeds,
                    "n_excluded": excluded_seeds,
                    "per_seed_dr": [round(d, 4) for d in per_seed_drs],
                    "note": f"too few seeds for CI (n={n_seeds})",
                }
                continue

            arr = np.array(per_seed_drs)
            dr_mean = float(arr.mean())
            dr_se = float(arr.std(ddof=1) / np.sqrt(n_seeds))
            df = n_seeds - 1
            t_crit = float(t_dist.ppf(0.975, df=df))
            ci_lo = dr_mean - t_crit * dr_se
            ci_hi = dr_mean + t_crit * dr_se

            dr_ci_table[knob_id][ds_key] = {
                "dr_mean": round(dr_mean, 4),
                "dr_se": round(dr_se, 4),
                "dr_ci_lo": round(ci_lo, 4),
                "dr_ci_hi": round(ci_hi, 4),
                "t_crit": round(t_crit, 3),
                "df": df,
                "n_seeds": n_seeds,
                "n_excluded": excluded_seeds,
                "per_seed_dr": [round(d, 4) for d in per_seed_drs],
                "note": "",
            }

    # Print summary table
    datasets_ordered = ["car_hacking", "mirgu", "road"]
    ds_labels = [DATASETS[ds]["display"] for ds in datasets_ordered]

    print(f"\n  {'Knob':<28s}", end="")
    for dl in ds_labels:
        print(f"  {dl:>24s}", end="")
    print()
    print(f"  {'─' * 28}", end="")
    for _ in ds_labels:
        print(f"  {'─' * 24}", end="")
    print()

    for knob_id in sorted(KNOB_TARGET_BASELINE.keys(), key=int):
        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
        print(f"  {knob_label:<28s}", end="")
        for ds_key in datasets_ordered:
            entry = dr_ci_table.get(knob_id, {}).get(ds_key, {})
            dr_mean = entry.get("dr_mean")
            dr_se = entry.get("dr_se")
            note = entry.get("note", "")

            if dr_mean is not None and dr_se is not None:
                print(f"  {dr_mean:.3f} ± {dr_se:.3f} (n={entry['n_seeds']})", end="")
                # Pad to 24 chars
                printed = f"{dr_mean:.3f} ± {dr_se:.3f} (n={entry['n_seeds']})"
                pad = 24 - len(printed)
                print(" " * max(0, pad), end="")
            elif dr_mean is not None:
                print(f"  {dr_mean:.3f} (n=1, no CI)       ", end="")
            else:
                short = "N/A†" if "near-random" in note else (
                    "N/A‡" if "no target" in note else "N/A")
                print(f"  {short:>24s}", end="")
        print()

    # Print detail for each knob×dataset with valid CI
    print(f"\n  DETAIL (per-seed DR values):")
    for knob_id in sorted(KNOB_TARGET_BASELINE.keys(), key=int):
        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
        for ds_key in datasets_ordered:
            entry = dr_ci_table.get(knob_id, {}).get(ds_key, {})
            if entry.get("dr_mean") is not None and entry.get("per_seed_dr"):
                ds_name = DATASETS[ds_key]["display"]
                seeds_str = ", ".join(f"{d:.4f}" for d in entry["per_seed_dr"])
                ci_str = ""
                if entry.get("dr_ci_lo") is not None:
                    ci_str = f"  95% CI: [{entry['dr_ci_lo']:.3f}, {entry['dr_ci_hi']:.3f}]"
                    ci_str += f"  (t={entry['t_crit']:.3f}, df={entry['df']})"
                excl = f"  [{entry['n_excluded']} seed(s) excluded]" if entry.get("n_excluded", 0) > 0 else ""
                print(f"    {knob_label} × {ds_name}: [{seeds_str}]"
                      f"  mean={entry['dr_mean']:.4f}{ci_str}{excl}")

    print(f"\n  † = target baseline near-random")
    print(f"  ‡ = no target baseline defined")
    print(f"  CI uses Student's t: t_{{0.975, df}} with df = n_seeds - 1")

    return dr_ci_table


# Fields that save_dr_ci_summary owns in diagonal_ratio_summary.json. Any
# stale value for one of these from a prior run must be cleared before the
# new CI entry is merged in, otherwise we end up with e.g. a
# "target is near-random" note sitting next to a leftover dr_mean=1.0 from
# an earlier, non-near-random run.
_DR_CI_OWNED_FIELDS = (
    "dr_mean",
    "dr_se",
    "dr_ci_lo",
    "dr_ci_hi",
    "t_crit",
    "df",
    "n_seeds",
    "n_excluded",
    "per_seed_dr",
)


def save_dr_ci_summary(dr_ci_table, out_dir=None):
    """Persist DR CI fields into ``diagonal_ratio_summary.json``.

    This used to live inside :func:`compute_diagonal_ratio_with_ci`, but a
    pure computation helper should not quietly touch the filesystem — that
    side effect dirtied the worktree during unit tests and made repeated
    exploratory calls overwrite prior results. Callers that actually want
    the JSON updated must now invoke this helper explicitly.

    The merge is *authoritative replacement* for the CI slot: every field
    owned by this helper (see ``_DR_CI_OWNED_FIELDS`` plus ``note``) is
    dropped from the existing entry before the new CI entry's fields are
    written. This prevents stale values from a prior run surviving beside
    a freshly-gated near-random entry.

    Parameters
    ----------
    dr_ci_table : dict
        The table returned by :func:`compute_diagonal_ratio_with_ci`.
    out_dir : Path, optional
        Directory containing ``diagonal_ratio_summary.json``. Defaults to
        ``BASE / "outputs" / "paper_figures"``.
    """
    if out_dir is None:
        out_dir = BASE / "outputs" / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    dr_summary_path = out_dir / "diagonal_ratio_summary.json"
    if dr_summary_path.exists():
        with open(dr_summary_path) as f:
            dr_summary = json.load(f)
    else:
        dr_summary = {}

    for kid, ds_dict in dr_ci_table.items():
        if kid not in dr_summary:
            dr_summary[kid] = {}
        for ds_key, new_entry in ds_dict.items():
            existing = dr_summary[kid].setdefault(ds_key, {})

            # 1. Drop ALL stale CI fields from any prior run so the new
            #    entry owns the CI slot cleanly. If the new entry is a
            #    "note-only" near-random gate, nothing will be written
            #    back for these keys and the entry will no longer report
            #    leftover dr_mean/dr_ci_* values.
            for field in _DR_CI_OWNED_FIELDS:
                existing.pop(field, None)

            # 2. Copy in whatever the new entry actually provides.
            for field in _DR_CI_OWNED_FIELDS:
                if field in new_entry:
                    existing[field] = new_entry[field]

            # 3. The `note` field reflects the latest gating decision
            #    from the CI pass, so always let the new entry overwrite.
            if "note" in new_entry:
                existing["note"] = new_entry["note"]

    with open(dr_summary_path, "w") as f:
        json.dump(dr_summary, f, indent=2)
    print(f"\n  Updated: {dr_summary_path}")
    return dr_summary_path


def compute_per_attack_diagonal_ratio(per_atk_curves, nr_map):
    """Compute Diagonal Ratio per attack type (supplementary analysis).

    For each attack type within a dataset, compute DR using that attack's
    own degradation curve. Near-random gating is applied PER-ATTACK
    (not per-dataset-average) so that e.g. gear spoofing and DoS on
    Car-Hacking can be gated independently.

    Parameters
    ----------
    per_atk_curves : dict
        Output of extract_per_attack_curves().
    nr_map : dict
        (ds_key, baseline) -> bool.  Used only as a fallback; primary
        gating uses the per-attack AUC₀.

    Returns
    -------
    pa_dr_table : dict
        {knob_id: {ds_key: {attack_name: {"dr": float|None, ...}}}}
    """
    print("\n" + "=" * 80)
    print("DIAGONAL RATIO — PER-ATTACK-TYPE BREAKDOWN")
    print("=" * 80)
    print(f"\n  Near-random gating applied per-attack (AUC₀ < {NEAR_RANDOM_THRESHOLD})")
    print(f"  per attack type, not per dataset average.")

    pa_dr_table = {}
    for knob_id in sorted(KNOB_TARGET_BASELINE.keys(), key=int):
        pa_dr_table[knob_id] = {}
        target_bl = KNOB_TARGET_BASELINE[knob_id]

        for ds_key in ["car_hacking", "mirgu", "road"]:
            pa_dr_table[knob_id][ds_key] = {}

            if ds_key not in per_atk_curves or knob_id not in per_atk_curves[ds_key]:
                continue
            if target_bl is None:
                # K5: no target → skip entirely
                continue

            # Discover all attack names from target baseline's data
            target_atk_data = per_atk_curves[ds_key][knob_id].get(target_bl, {})
            all_attacks = sorted(target_atk_data.keys())

            for atk_name in all_attacks:
                # Per-attack near-random gating: check AUC₀ of the TARGET baseline
                # for THIS specific attack
                target_curve = target_atk_data.get(atk_name, {})
                target_auc0 = target_curve.get("auc0", 0.5)

                if target_auc0 < NEAR_RANDOM_THRESHOLD:
                    pa_dr_table[knob_id][ds_key][atk_name] = {
                        "dr": None,
                        "auc0_target": round(target_auc0, 4),
                        "note": f"target {BASELINE_DISPLAY[target_bl]} near-random for this attack",
                    }
                    continue

                # Compute max-deviation deltas per baseline for this attack
                deltas = {}
                for bl in BASELINES:
                    bl_atk_data = per_atk_curves[ds_key][knob_id].get(bl, {})
                    ac = bl_atk_data.get(atk_name, {})
                    vals = ac.get("mean_auc", [])
                    if len(vals) < 2:
                        deltas[bl] = 0.0
                        continue
                    auc0 = vals[0]
                    max_dev = max(abs(v - auc0) for v in vals)
                    deltas[bl] = max_dev

                delta_target = deltas.get(target_bl, 0.0)

                # Off-target: gate per-attack (using per-attack AUC₀)
                off_target_bls = []
                for bl in BASELINES:
                    if bl == target_bl:
                        continue
                    bl_atk_data = per_atk_curves[ds_key][knob_id].get(bl, {})
                    ac = bl_atk_data.get(atk_name, {})
                    bl_auc0 = ac.get("auc0", 0.5)
                    if bl_auc0 >= NEAR_RANDOM_THRESHOLD:
                        off_target_bls.append(bl)

                if len(off_target_bls) < 1:
                    pa_dr_table[knob_id][ds_key][atk_name] = {
                        "dr": None,
                        "delta_target": round(delta_target, 4),
                        "auc0_target": round(target_auc0, 4),
                        "note": "fewer than 2 valid baselines for this attack",
                    }
                    continue

                delta_off_sum = sum(deltas.get(bl, 0.0) for bl in off_target_bls)
                denom = delta_target + delta_off_sum

                if denom < 1e-6:
                    dr = None
                    note = "all deltas near zero"
                else:
                    dr = delta_target / denom
                    note = ""

                pa_dr_table[knob_id][ds_key][atk_name] = {
                    "dr": round(dr, 4) if dr is not None else None,
                    "delta_target": round(delta_target, 4),
                    "deltas_off": {bl: round(deltas[bl], 4) for bl in off_target_bls},
                    "auc0_target": round(target_auc0, 4),
                    "n_off_target": len(off_target_bls),
                    "note": note,
                }

    # Print results per knob
    datasets_ordered = ["car_hacking", "mirgu", "road"]
    for knob_id in sorted(KNOB_TARGET_BASELINE.keys(), key=int):
        target_bl = KNOB_TARGET_BASELINE[knob_id]
        if target_bl is None:
            continue  # Skip K5

        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
        print(f"\n  {knob_label} → {BASELINE_DISPLAY[target_bl]}:")
        print(f"    {'Dataset':<14s}  {'Attack':<30s}  {'AUC₀':>6s}  {'Δ_tgt':>6s}  {'DR':>6s}  Note")
        print(f"    {'─'*14}  {'─'*30}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*30}")

        for ds_key in datasets_ordered:
            ds_name = DATASETS[ds_key]["display"]
            atk_entries = pa_dr_table.get(knob_id, {}).get(ds_key, {})
            if not atk_entries:
                print(f"    {ds_name:<14s}  {'(no data)':<30s}")
                continue
            for atk_name in sorted(atk_entries.keys()):
                entry = atk_entries[atk_name]
                dr = entry.get("dr")
                auc0 = entry.get("auc0_target", float("nan"))
                delta = entry.get("delta_target", 0.0)
                note = entry.get("note", "")
                dr_str = f"{dr:.4f}" if dr is not None else "N/A"
                print(f"    {ds_name:<14s}  {atk_name:<30s}  {auc0:6.4f}  {delta:6.4f}  {dr_str:>6s}  {note}")

    # Save to JSON
    out_dir = BASE / "outputs" / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diagonal_ratio_per_attack.json"

    # Clean for JSON
    pa_json = {}
    for kid, ds_dict in pa_dr_table.items():
        pa_json[kid] = {}
        for ds_key, atk_dict in ds_dict.items():
            if atk_dict:  # Skip empty
                pa_json[kid][ds_key] = {}
                for atk_name, entry in atk_dict.items():
                    clean = {}
                    for k, v in entry.items():
                        if isinstance(v, float):
                            clean[k] = round(v, 4)
                        elif v is None:
                            clean[k] = None
                        else:
                            clean[k] = v
                    pa_json[kid][ds_key][atk_name] = clean

    with open(out_path, "w") as f:
        json.dump(pa_json, f, indent=2)
    print(f"\n  Saved to: {out_path}")

    return pa_dr_table


# ─── 4. K4 worst-case upper-bound framing ───
def analyze_k4_upper_bound(curves):
    """Frame K4 (payload degradation) as a worst-case upper bound (reviewer concern C).

    K4 replaces payload bytes with U{0,255}, which does not correspond to
    any specific real-world fidelity issue. It is better framed as the
    *worst-case upper bound* on payload corruption.
    """
    print("\n" + "=" * 80)
    print("KNOB 4: WORST-CASE UPPER BOUND FRAMING")
    print("=" * 80)

    print(f"""
  DESIGN CHOICE:
  ──────────────
  Knob 4 replaces payload bytes with uniform random values U{{0, ..., 255}}.
  This is NOT a model of any specific real-world corruption mechanism
  (e.g., bit errors, signal drift, encoding mismatch). Rather, it serves
  as the *worst-case upper bound* on payload fidelity loss: if a detector
  is robust to complete random replacement, it is robust to any lesser
  corruption.

  INTERPRETATION GUIDE:
  ─────────────────────
  - K4 degradation curves show the MAXIMUM sensitivity of each baseline
    to payload corruption. Actual fidelity issues would produce smaller
    effects (sandwiched between level=0 and the K4 curve).
  - The instant-threshold behavior of PayloadIDS under K4 (AUC drops at
    level=0.01) reflects the fragility of the byte-range heuristic to
    ANY out-of-range value, not the fragility to a realistic corruption.
  - HybridIDS's gradual degradation under K4 is more informative, as the
    Isolation Forest integrates payload features with timing/frequency
    features, providing a more realistic picture of multi-feature IDS
    robustness.
""")

    # Show K4 effects across datasets
    print(f"  K4 EFFECTS ON PAYLOAD-SENSITIVE BASELINES:")
    for ds_key in ["car_hacking", "mirgu", "road"]:
        if ds_key not in curves or "4" not in curves[ds_key]:
            continue
        ds_name = DATASETS[ds_key]["display"]
        print(f"\n    {ds_name}:")
        for bl in ["payload", "hybrid"]:
            c = curves[ds_key]["4"][bl]
            vals = c["mean_auc"]
            if len(vals) >= 2:
                delta = vals[-1] - vals[0]
                shape = classify_shape(c["levels"], vals)
                print(f"      {BASELINE_DISPLAY[bl]:<14s}: {vals[0]:.4f} → {vals[-1]:.4f} "
                      f"(Δ={delta:+.4f})  {shape}")


# ─── 5. K5 null effect as negative finding ───
def analyze_k5_null_finding(curves, all_data):
    """Reframe K5's near-zero effect as a negative finding (reviewer concern F).

    K5 (cross-signal decorrelation) shows negligible effect everywhere
    because CAN payloads are dominated by constant bytes (54-65% per dataset),
    making the per-ID per-byte marginal resampling nearly identical to the
    original data.
    """
    print("\n" + "=" * 80)
    print("KNOB 5: NULL EFFECT AS NEGATIVE FINDING")
    print("=" * 80)

    # Show K5 deltas across all datasets
    print(f"\n  K5 DEGRADATION SUMMARY (all Δ ≈ 0):")
    for ds_key in ["car_hacking", "mirgu", "road"]:
        if ds_key not in curves or "5" not in curves[ds_key]:
            continue
        ds_name = DATASETS[ds_key]["display"]
        print(f"\n    {ds_name}:")
        for bl in BASELINES:
            c = curves[ds_key]["5"][bl]
            vals = c["mean_auc"]
            if len(vals) >= 2:
                delta = vals[-1] - vals[0]
                print(f"      {BASELINE_DISPLAY[bl]:<14s}: Δ={delta:+.4f}")

    print(f"""
  INTERPRETATION — THEORETICAL + EMPIRICAL:
  ──────────────────────────────────────────
  Knob 5 (cross-signal decorrelation) resamples each payload byte from
  the per-ID, per-byte empirical marginal distribution. The near-zero
  effect across ALL baselines and ALL datasets is a negative finding
  that can be understood both theoretically and empirically.

  THEORETICAL ARGUMENT (why null effect is expected for marginal-statistic detectors):
  ────────────────────────────────────────────────────────────────────────────────────
  Step 0 analysis shows CAN payloads contain 54-65% constant bytes across
  all three datasets. For a constant byte, the empirical marginal
  distribution is a Dirac delta (point mass at a single value). Sampling
  from a Dirac delta always returns the same value — K5 is the identity
  operation on these bytes by construction.

  For the remaining 35-46% of variable bytes, K5 samples from the same
  empirical marginal. This preserves:
    - Per-byte [min, max] range → PayloadIDS scores unchanged
    - Per-byte mean and std    → HybridIDS payload features unchanged
    - Per-byte value histogram → any distribution-based detector unchanged

  The ONLY thing destroyed is the *temporal ordering* of values within
  each (ID, byte) time series — e.g., a gradually increasing counter
  becomes a random permutation of the same values.

  Therefore: K5's null effect is theoretically expected for any detector
  that operates on marginal statistics (ranges, means, histograms) rather
  than sequential patterns. However, finite-sample effects (window
  boundaries, training/test splits) could in principle produce small
  deviations from perfect preservation.

  EMPIRICAL CONFIRMATION:
  ───────────────────────
  All 12 (dataset × baseline) combinations show |Δ| < 0.015, including
  HybridIDS which uses 16 payload features. These deviations are
  consistent with finite-sample window fluctuation rather than a true
  degradation signal. This confirms that the Isolation Forest window
  features (per-byte mean/std over 50 frames) are marginal statistics
  that K5 preserves by construction.

  PAPER FRAMING:
  ──────────────
  K5 should be presented as a *theoretically motivated negative result*:
  1. Theory predicts null effect (constant-byte dominance + marginal
     preservation → K5 ≈ identity for all marginal-based detectors)
  2. Experiments confirm across 3 datasets × 4 baselines (|Δ| < 0.015)
  3. This bounds the contribution of temporal payload correlations to
     CAN IDS performance: removing them has no measurable impact
  4. Motivates future work on sequence-aware payload features (e.g.,
     autoregressive signal models, LSTM-based payload anomaly detectors)
     that could exploit the discarded temporal structure
""")


# ─── 6. ROAD HybridIDS paradox ───
def analyze_road_hybrid_paradox(curves, all_data):
    """Investigate the ROAD HybridIDS paradox (reviewer concern E).

    Some knobs *increase* HybridIDS AUC on ROAD, which contradicts the
    expectation that degrading training data should reduce detection quality.
    This is attributed to IsolationForest instability under training
    distribution shifts.
    """
    print("\n" + "=" * 80)
    print("ROAD HYBRIDIDS PARADOX: KNOB-INDUCED AUC INCREASES")
    print("=" * 80)

    if "road" not in curves:
        print("  [SKIP] ROAD data not available")
        return

    # Show all knob → HybridIDS deltas on ROAD
    print(f"\n  ROAD HybridIDS AUC at each level:")
    road_curves = curves["road"]
    for knob_id in sorted(road_curves.keys(), key=int):
        c = road_curves[knob_id]["hybrid"]
        vals = c["mean_auc"]
        if len(vals) < 2:
            continue
        delta = vals[-1] - vals[0]
        direction = "↑ PARADOX" if delta > 0.005 else ("↓ expected" if delta < -0.005 else "≈ flat")
        vals_str = " → ".join(f"{v:.4f}" for v in vals)
        print(f"    K{knob_id}: {vals_str}  (Δ={delta:+.4f} {direction})")

    # Per-attack variance analysis for paradox cases
    print(f"\n  PER-ATTACK VARIANCE (seed-level) FOR PARADOX KNOBS:")
    road_results = all_data.get("road", {}).get("results", {})
    for knob_id in sorted(road_curves.keys(), key=int):
        c = road_curves[knob_id]["hybrid"]
        vals = c["mean_auc"]
        if len(vals) < 2:
            continue
        delta = vals[-1] - vals[0]
        if delta <= 0.005:
            continue  # only paradox cases

        print(f"\n    K{knob_id} ({KNOB_DISPLAY.get(knob_id, '?')}):")
        knob_data = road_results.get(knob_id, {})
        for lv in LEVELS:
            lv_key = str(lv)
            lv_data = knob_data.get("levels", {}).get(lv_key, {}).get("seeds", {})
            if not lv_data:
                continue
            # Collect all per-seed per-attack AUC values
            all_vals = []
            for seed_key, attacks in lv_data.items():
                for atk_name, bl_scores in attacks.items():
                    if "hybrid" in bl_scores:
                        all_vals.append(bl_scores["hybrid"]["roc_auc"])
            if all_vals:
                arr = np.array(all_vals)
                print(f"      level={lv:.2f}: mean={arr.mean():.4f}, std={arr.std():.4f}, "
                      f"range=[{arr.min():.4f}, {arr.max():.4f}], n={len(arr)}")

    print(f"""
  DIAGNOSIS:
  ──────────
  The paradox arises from IsolationForest's sensitivity to training data
  composition. When Knob 1 (timing jitter) or Knob 3 (burst ablation)
  modifies the training timestamps, the 22-dimensional feature vectors
  (4 timing + 2 frequency + 16 payload) change in ways that shift the
  isolation tree structure. On ROAD — where HybridIDS baseline AUC is
  already moderate (0.65) — small shifts in the decision boundary can
  accidentally improve separation for some attack types while degrading
  others.

  Key contributing factors:
  1. LOW BASELINE AUC (0.65): Near the discrimination threshold, random
     perturbations to the model can go either direction.
  2. ATTACK HETEROGENEITY: ROAD contains 5 diverse attack types (fabrication,
     masquerade, bridge); degradation may help detect one type while
     hindering another, with the mean shifting up.
  3. ISOLATION FOREST VARIANCE: IF is inherently stochastic (random feature
     subsets, random split points). With only 3 seeds, the mean AUC has
     non-trivial variance.
  4. CONTAMINATION PARAMETER: contamination=0.01 (1%) means the anomaly
     threshold is sensitive to tail behavior, which changes with training
     data perturbation.

  MINIMUM DETECTABLE EFFECT SIZE:
  ───────────────────────────────
  With per-seed-per-attack std ≈ 0.21 and n=15 (5 attacks × 3 seeds),
  the standard error of the mean is 0.21/√15 ≈ 0.054. Any |Δ| < 0.054
  is within 1 SE of zero and should NOT be interpreted as directional.
  On ROAD HybridIDS, only K2 (Δ=-0.079) exceeds this threshold;
  K1 (+0.025), K3 (+0.045), and K5 (+0.015) are all within noise.

  PAPER RECOMMENDATION:
  ─────────────────────
  Report the paradox transparently with the explanation above. Note that
  it only occurs on ROAD (weakest baseline AUC) and only for knobs that
  modify timing features (K1, K3), which indirectly affect the 4 timing +
  2 frequency features in the hybrid feature vector. Explicitly state
  the minimum detectable effect size (|Δ| > 0.054) so reviewers can
  assess which deltas are meaningful vs. noise.
""")


# ─── 7. Knob 1 × TimingIDS investigation ───
def investigate_knob1_timing(curves, all_data):
    """Deep-dive into why Knob 1 barely affects TimingIDS."""
    print("\n" + "=" * 80)
    print("INVESTIGATION: Knob 1 (Timing Jitter) × TimingIDS")
    print("=" * 80)

    for ds_key in curves:
        ds_name = DATASETS[ds_key]["display"]
        if "1" not in curves[ds_key]:
            continue

        c = curves[ds_key]["1"]["timing"]
        vals = c["mean_auc"]
        delta = vals[-1] - vals[0] if len(vals) >= 2 else 0

        print(f"\n  {ds_name}:")
        print(f"    Mean AUC across levels: {['%.4f' % v for v in vals]}")
        print(f"    Total Δ: {delta:+.4f}")

        # Per-attack breakdown
        print(f"    Per-attack trajectories:")
        for atk, atk_vals in c["per_attack"].items():
            atk_delta = atk_vals[-1] - atk_vals[0] if len(atk_vals) >= 2 else 0
            print(f"      {atk:<35s}: {['%.4f' % v for v in atk_vals]}  Δ={atk_delta:+.4f}")

    # Root cause analysis
    print(f"\n  ROOT CAUSE ANALYSIS (v3, max_sigma_multiplier=30):")
    print(f"  ───────────────────────────────────────────────────")
    print(f"  Knob 1 adds Gaussian noise N(0, level × 30 × σ_id) to each IAT,")
    print(f"  where σ_id is the per-ID IAT standard deviation. At level=1.0, this")
    print(f"  is N(0, 30σ) — noise 30× the normal IAT variation.")
    print(f"")
    print(f"  TimingIDS detects anomalies as z-score = |IAT - μ_train| / σ_train")
    print(f"  where (μ_train, σ_train) come from DEGRADED training data.")
    print(f"  After jitter, the learned σ_train ≈ sqrt(σ_orig² + (30σ_orig)²) ≈ 30σ_orig.")
    print(f"")
    print(f"  For ATTACK frames (scored against the degraded model):")
    print(f"    - Original attack z-scores ≈ anomaly / σ_orig (e.g., 50-100)")
    print(f"    - After degradation: z-scores ≈ anomaly / (30σ_orig) — reduced by ~30×")
    print(f"    - BUT the anomaly magnitude for flooding attacks (DoS, Fuzzy) is so")
    print(f"      extreme (100-1000σ) that even 30× reduction leaves z-scores >> 1")
    print(f"    - Result: moderate AUC drop on Car-Hacking (Δ=-0.040)")
    print(f"")
    print(f"  For MIRGU/ROAD (TimingIDS is near-random, AUC₀ ≈ 0.52-0.54):")
    print(f"    - The detector already cannot separate attacks from benign")
    print(f"    - Jitter changes are noise-on-noise — no meaningful delta")
    print(f"")
    print(f"  CONCLUSION: TimingIDS shows moderate sensitivity on Car-Hacking")
    print(f"  (Δ=-0.040 with 30σ multiplier), confirming that timing fidelity")
    print(f"  matters for attack detection. However, the effect is smaller than")
    print(f"  K2→SequenceIDS or K4→PayloadIDS because flooding attacks create")
    print(f"  anomalies so extreme that even heavily degraded timing models still")
    print(f"  detect them. This is a FINDING: timing-based IDS has a wide margin")
    print(f"  of robustness against training data noise for high-rate attacks.")


# ─── 8. Cross-dataset comparison table (LaTeX-ready) ───
def print_pr_auc_summary(curves_roc, curves_pr):
    """Show ROC-AUC and PR-AUC side by side at level=0 (baseline performance)."""
    print("\n" + "=" * 80)
    print("BASELINE PERFORMANCE: ROC-AUC vs PR-AUC at level=0")
    print("=" * 80)

    datasets_ordered = ["car_hacking", "mirgu", "road"]

    for ds_key in datasets_ordered:
        ds_name = DATASETS[ds_key]["display"]
        print(f"\n  {ds_name}:")
        print(f"  {'Baseline':<14s}  {'ROC-AUC':>8s}  {'PR-AUC':>8s}  {'Gap':>8s}")
        print(f"  {'─' * 14}  {'─' * 8}  {'─' * 8}  {'─' * 8}")

        for bl in BASELINES:
            # Get AUC₀ from any knob (level=0 is identical across knobs)
            roc_vals = []
            pr_vals = []
            for knob_id in (curves_roc.get(ds_key, {})):
                rc = curves_roc[ds_key][knob_id].get(bl, {})
                pc = curves_pr.get(ds_key, {}).get(knob_id, {}).get(bl, {})
                if rc.get("mean_auc"):
                    roc_vals.append(rc["mean_auc"][0])
                if pc.get("mean_auc"):
                    pr_vals.append(pc["mean_auc"][0])
            roc0 = np.mean(roc_vals) if roc_vals else float("nan")
            pr0 = np.mean(pr_vals) if pr_vals else float("nan")
            gap = roc0 - pr0 if not (np.isnan(roc0) or np.isnan(pr0)) else float("nan")

            bl_label = BASELINE_DISPLAY.get(bl, bl)
            gap_str = f"{gap:+.4f}" if not np.isnan(gap) else "N/A"
            print(f"  {bl_label:<14s}  {roc0:8.4f}  {pr0:8.4f}  {gap_str:>8s}")

    print(f"\n  Note: PR-AUC is generally lower than ROC-AUC under class imbalance")
    print(f"  (attacks are the minority class). Large ROC-PR gaps indicate that")
    print(f"  high ROC-AUC may overstate detection quality.")


def generate_latex_table(curves):
    """Generate a LaTeX table of Δ_AUC (level 0→1) for the paper.

    Near-random baselines are annotated with † and grayed out.
    """
    nr_map = get_near_random_map(curves)

    print("\n" + "=" * 80)
    print("PAPER TABLE: AUC Degradation (level 0.0 → 1.0)")
    print("(† = near-random baseline, delta uninformative)")
    print("=" * 80)

    # Header
    datasets_ordered = ["car_hacking", "mirgu", "road"]
    ds_labels = [DATASETS[ds]["display"] for ds in datasets_ordered]

    print()
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{ROC-AUC change ($\Delta$) from level 0.0 to 1.0 for each knob--baseline pair.")
    print(r"  $\dagger$ marks baselines with AUC$_0 < 0.55$ (near-random); their $\Delta$ values")
    print(r"  are uninformative as the detector has negligible discriminative power before degradation.}")
    print(r"\label{tab:ablation_delta}")
    print(r"\small")

    n_ds = len(datasets_ordered)
    cols = "ll" + "r" * n_ds
    print(r"\begin{tabular}{" + cols + "}")
    print(r"\toprule")
    header = r"Knob & Baseline"
    for dl in ds_labels:
        header += f" & {dl}"
    header += r" \\"
    print(header)
    print(r"\midrule")

    for knob_id in ["1", "2", "3", "4", "5"]:
        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
        first_bl = True
        for bl in BASELINES:
            bl_label = BASELINE_DISPLAY.get(bl, bl)
            row_knob = knob_label if first_bl else ""
            first_bl = False

            cells = []
            for ds_key in datasets_ordered:
                is_nr = nr_map.get((ds_key, bl), False)
                if ds_key in curves and knob_id in curves[ds_key]:
                    c = curves[ds_key][knob_id][bl]
                    vals = c["mean_auc"]
                    if len(vals) >= 2:
                        delta = vals[-1] - vals[0]
                        if is_nr:
                            # Gray out near-random baselines with dagger
                            cells.append(f"\\textcolor{{gray}}{{{delta:+.3f}}}$^\\dagger$")
                        elif abs(delta) > 0.05:
                            cells.append(f"\\textbf{{{delta:+.3f}}}")
                        elif abs(delta) < 0.005:
                            cells.append(f"$\\approx$0")
                        else:
                            cells.append(f"{delta:+.3f}")
                    else:
                        cells.append("---")
                else:
                    cells.append("n/a")

            row = f"{row_knob} & {bl_label} & " + " & ".join(cells) + r" \\"
            print(row)
        if knob_id != "5":
            print(r"\addlinespace")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


# ─── 4. Publication figures ───
def plot_degradation_grid(curves, output_dir):
    """Create a knob×baseline grid of degradation curves for each dataset."""
    COLORS = {
        "timing": "#1f77b4",
        "sequence": "#ff7f0e",
        "payload": "#2ca02c",
        "hybrid": "#d62728",
    }
    MARKERS = {
        "timing": "o",
        "sequence": "s",
        "payload": "^",
        "hybrid": "D",
    }

    for ds_key, ds_curves in curves.items():
        ds_name = DATASETS[ds_key]["display"]
        knob_ids = sorted(ds_curves.keys(), key=int)
        n_knobs = len(knob_ids)

        fig, axes = plt.subplots(1, n_knobs, figsize=(4 * n_knobs, 3.5),
                                  sharey=True, squeeze=False)
        axes = axes[0]

        for col, knob_id in enumerate(knob_ids):
            ax = axes[col]
            for bl in BASELINES:
                c = ds_curves[knob_id][bl]
                vals = c["mean_auc"]
                ax.plot(c["levels"], vals,
                        color=COLORS[bl], marker=MARKERS[bl], markersize=5,
                        linewidth=1.5, label=BASELINE_DISPLAY[bl])

            ax.set_xlabel("Degradation Level", fontsize=10)
            ax.set_title(KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}"), fontsize=10)
            ax.set_xlim(-0.05, 1.05)
            ax.set_xticks(LEVELS)
            ax.grid(True, alpha=0.3)

        axes[0].set_ylabel("ROC-AUC (mean across attacks)", fontsize=10)
        axes[0].set_ylim(0.3, 1.05)

        # Single legend at bottom
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4,
                   fontsize=9, bbox_to_anchor=(0.5, -0.02))

        fig.suptitle(f"{ds_name} — Ablation Degradation Curves", fontsize=12, y=1.02)
        fig.tight_layout()

        out = output_dir / f"paper_degradation_{ds_key}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")


def plot_cross_dataset_heatmap(curves, output_dir):
    """Create a single cross-dataset heatmap of Δ_AUC values.

    Near-random baselines are annotated with † and shown with diagonal
    hatching to indicate that their delta values are uninformative.
    """
    nr_map = get_near_random_map(curves)
    datasets_ordered = ["car_hacking", "mirgu", "road"]
    ds_labels = [DATASETS[ds]["display"] for ds in datasets_ordered]

    # Collect all knob×baseline combos
    all_knobs = ["1", "2", "3", "4", "5"]
    row_labels = []
    row_bl = []  # track which baseline each row corresponds to
    for k in all_knobs:
        for bl in BASELINES:
            row_labels.append(f"{KNOB_DISPLAY[k]} × {BASELINE_DISPLAY[bl]}")
            row_bl.append(bl)

    n_rows = len(row_labels)
    n_cols = len(datasets_ordered)
    matrix = np.full((n_rows, n_cols), np.nan)

    for col, ds_key in enumerate(datasets_ordered):
        row = 0
        for k in all_knobs:
            for bl in BASELINES:
                if ds_key in curves and k in curves[ds_key]:
                    c = curves[ds_key][k][bl]
                    vals = c["mean_auc"]
                    if len(vals) >= 2:
                        matrix[row, col] = vals[-1] - vals[0]
                row += 1

    fig, ax = plt.subplots(figsize=(6, 12))
    cmap = plt.cm.RdYlGn  # red=bad(drop), green=increase
    vmax = max(0.15, np.nanmax(np.abs(matrix)))
    im = ax.imshow(matrix, cmap=cmap, aspect="auto",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(ds_labels, fontsize=10)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=7)

    # Annotate cells — mark near-random with † and hatching
    for i in range(n_rows):
        for j in range(n_cols):
            ds_key = datasets_ordered[j]
            bl = row_bl[i]
            is_nr = nr_map.get((ds_key, bl), False)
            v = matrix[i, j]

            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="gray")
            else:
                color = "white" if abs(v) > vmax * 0.6 else "black"
                if is_nr:
                    # Near-random: show with dagger, diagonal hatching overlay
                    txt = f"{v:+.3f}†"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6,
                            color="gray", style="italic")
                    # Add hatching rectangle
                    from matplotlib.patches import Rectangle
                    rect = Rectangle((j - 0.5, i - 0.5), 1, 1,
                                     fill=False, hatch="//", edgecolor="gray",
                                     linewidth=0.5, alpha=0.5)
                    ax.add_patch(rect)
                else:
                    txt = f"{v:+.3f}" if abs(v) >= 0.001 else "≈0"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=color)

    ax.set_title("Δ ROC-AUC (level 0.0 → 1.0) — Cross-Dataset Comparison\n"
                 "(† = near-random baseline, delta uninformative)",
                 fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.5, label="ΔAUC")
    fig.tight_layout()

    out = output_dir / "paper_cross_dataset_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_per_attack_knob1_timing(curves, output_dir):
    """Detailed per-attack plot for Knob 1 × TimingIDS to show null-effect."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

    for idx, (ds_key, ax) in enumerate(zip(["car_hacking", "mirgu", "road"], axes)):
        ds_name = DATASETS[ds_key]["display"]
        if ds_key not in curves or "1" not in curves[ds_key]:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(ds_name)
            continue

        c = curves[ds_key]["1"]["timing"]
        for atk, atk_vals in c["per_attack"].items():
            short_name = atk.replace("_attack", "").replace("_1", "")
            if len(short_name) > 20:
                short_name = short_name[:18] + "…"
            ax.plot(LEVELS[:len(atk_vals)], atk_vals,
                    marker="o", markersize=4, linewidth=1.2, label=short_name)

        ax.set_xlabel("Degradation Level")
        ax.set_title(f"{ds_name}", fontsize=11)
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks(LEVELS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    axes[0].set_ylabel("ROC-AUC (TimingIDS)")
    fig.suptitle("Knob 1 (Timing Jitter) × TimingIDS — Per-Attack Trajectories", fontsize=12)
    fig.tight_layout()

    out = output_dir / "paper_knob1_timing_detail.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_key_findings_figure(curves, output_dir):
    """A 2×2 figure highlighting the 4 key findings for the paper."""
    COLORS = {
        "timing": "#1f77b4",
        "sequence": "#ff7f0e",
        "payload": "#2ca02c",
        "hybrid": "#d62728",
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # Panel A: Knob 2 destroys SequenceIDS (Car-Hacking — clearest effect)
    ax = axes[0, 0]
    ax.set_title("(a) K2: ID Scheduling → SequenceIDS", fontsize=10)
    for ds_key in ["car_hacking", "mirgu", "road"]:
        if ds_key in curves and "2" in curves[ds_key]:
            c = curves[ds_key]["2"]["sequence"]
            ax.plot(c["levels"], c["mean_auc"], marker="o", markersize=5,
                    linewidth=1.5, label=DATASETS[ds_key]["display"])
    ax.set_xlabel("Degradation Level")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(LEVELS)

    # Panel B: Knob 4 destroys PayloadIDS (all datasets)
    ax = axes[0, 1]
    ax.set_title("(b) K4: Payload Degrad. → PayloadIDS", fontsize=10)
    for ds_key in ["car_hacking", "mirgu", "road"]:
        if ds_key in curves and "4" in curves[ds_key]:
            c = curves[ds_key]["4"]["payload"]
            ax.plot(c["levels"], c["mean_auc"], marker="s", markersize=5,
                    linewidth=1.5, label=DATASETS[ds_key]["display"])
    ax.set_xlabel("Degradation Level")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(LEVELS)

    # Panel C: Knob 1 null-effect on TimingIDS (all datasets)
    ax = axes[1, 0]
    ax.set_title("(c) K1: Timing Jitter → TimingIDS (null effect)", fontsize=10)
    for ds_key in ["car_hacking", "mirgu", "road"]:
        if ds_key in curves and "1" in curves[ds_key]:
            c = curves[ds_key]["1"]["timing"]
            ax.plot(c["levels"], c["mean_auc"], marker="^", markersize=5,
                    linewidth=1.5, label=DATASETS[ds_key]["display"])
    ax.set_xlabel("Degradation Level")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(LEVELS)

    # Panel D: HybridIDS resilience comparison (Knob 2 vs 4)
    ax = axes[1, 1]
    ax.set_title("(d) HybridIDS: K2 vs K4 degradation", fontsize=10)
    linestyles = {"car_hacking": "-", "mirgu": "--", "road": ":"}
    for ds_key in ["car_hacking", "mirgu", "road"]:
        if ds_key in curves:
            ls = linestyles[ds_key]
            dl = DATASETS[ds_key]["display"]
            if "2" in curves[ds_key]:
                c = curves[ds_key]["2"]["hybrid"]
                ax.plot(c["levels"], c["mean_auc"], color="#ff7f0e",
                        marker="o", markersize=4, linewidth=1.5,
                        linestyle=ls, label=f"{dl} K2")
            if "4" in curves[ds_key]:
                c = curves[ds_key]["4"]["hybrid"]
                ax.plot(c["levels"], c["mean_auc"], color="#2ca02c",
                        marker="s", markersize=4, linewidth=1.5,
                        linestyle=ls, label=f"{dl} K4")
    ax.set_xlabel("Degradation Level")
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(LEVELS)

    fig.suptitle("Key Ablation Findings Across Datasets", fontsize=13, y=1.01)
    fig.tight_layout()

    out = output_dir / "paper_key_findings.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_per_attack_dr_table(pa_dr_table, dr_ci_table, output_dir):
    """Generate a publication-quality per-attack DR table as a figure.

    Shows per-attack DR values for knobs with defined targets (K1-K4),
    with per-attack near-random gating indicated. Includes aggregate
    DR with CI in the last row per knob×dataset group.
    """
    # Collect rows: (knob_label, ds_name, atk_name, auc0, dr, note)
    rows = []
    datasets_ordered = ["car_hacking", "mirgu", "road"]

    for knob_id in sorted(KNOB_TARGET_BASELINE.keys(), key=int):
        target_bl = KNOB_TARGET_BASELINE[knob_id]
        if target_bl is None:
            continue  # Skip K5

        knob_label = KNOB_DISPLAY.get(knob_id, f"Knob {knob_id}")
        target_name = BASELINE_DISPLAY.get(target_bl, target_bl)

        for ds_key in datasets_ordered:
            ds_name = DATASETS[ds_key]["display"]
            atk_entries = pa_dr_table.get(knob_id, {}).get(ds_key, {})

            if not atk_entries:
                rows.append((knob_label, target_name, ds_name, "(no data)", "", "", ""))
                continue

            for atk_name in sorted(atk_entries.keys()):
                entry = atk_entries[atk_name]
                dr = entry.get("dr")
                auc0 = entry.get("auc0_target", float("nan"))
                note = entry.get("note", "")

                auc0_str = f"{auc0:.3f}"
                if dr is not None:
                    dr_str = f"{dr:.3f}"
                else:
                    dr_str = "N/A"
                    if "near-random" in note:
                        dr_str = "N/A (nr)"

                short_atk = atk_name.replace("_attack", "").replace("_1", "")
                if len(short_atk) > 25:
                    short_atk = short_atk[:23] + ".."
                rows.append((knob_label, target_name, ds_name, short_atk, auc0_str, dr_str, ""))

            # Aggregate DR with CI
            ci_entry = dr_ci_table.get(knob_id, {}).get(ds_key, {})
            dr_mean = ci_entry.get("dr_mean")
            dr_ci_lo = ci_entry.get("dr_ci_lo")
            dr_ci_hi = ci_entry.get("dr_ci_hi")
            if dr_mean is not None and dr_ci_lo is not None:
                agg_str = f"{dr_mean:.3f} [{dr_ci_lo:.3f}, {dr_ci_hi:.3f}]"
            elif dr_mean is not None:
                agg_str = f"{dr_mean:.3f}"
            else:
                ci_note = ci_entry.get("note", "")
                agg_str = "N/A (nr)" if "near-random" in ci_note else "N/A"
            rows.append((knob_label, target_name, ds_name, "AGGREGATE", "", agg_str, "bold"))

    if not rows:
        return

    # Build matplotlib table
    n_rows = len(rows)
    fig_height = max(4, 0.35 * n_rows + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.axis("off")

    col_labels = ["Knob", "Target", "Dataset", "Attack", "AUC₀", "DR"]
    col_widths = [0.18, 0.10, 0.10, 0.22, 0.08, 0.32]

    table_data = []
    for r in rows:
        table_data.append([r[0], r[1], r[2], r[3], r[4], r[5]])

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="left",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)

    # Style header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#4472C4")
        cell.set_text_props(color="white", fontweight="bold")

    # Style aggregate rows and alternating knob groups
    knob_colors = ["#F2F2F2", "#FFFFFF"]
    current_knob = ""
    knob_idx = -1
    for i, r in enumerate(rows):
        if r[0] != current_knob:
            current_knob = r[0]
            knob_idx += 1
        bg = knob_colors[knob_idx % 2]

        if r[6] == "bold":
            bg = "#D6E4F0"
            for j in range(len(col_labels)):
                table[i + 1, j].set_text_props(fontweight="bold")

        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(bg)

            # Right-align numeric columns
            if j >= 4:
                table[i + 1, j].set_text_props(ha="right")

    fig.suptitle("Per-Attack Diagonal Ratio (DR) — Supplementary Table",
                 fontsize=11, fontweight="bold", y=0.98)

    out = output_dir / "paper_per_attack_dr_table.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_k1_legitimate_id_dose_response(per_atk_curves, output_dir):
    """Plot K1 dose-response for legitimate-ID attacks (gear/RPM on Car-Hacking).

    This reveals that K1 (timing jitter) IS informative on attacks that use
    normal CAN IDs, contrary to the aggregate null-effect appearance.
    Also shows MIRGU attacks where TimingIDS is informative per-attack.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    COLORS_CYCLE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    # Panel configs: (ds_key, title, baselines_to_show)
    panels = [
        ("car_hacking", "Car-Hacking: K1 × TimingIDS\n(per-attack)", "timing"),
        ("car_hacking", "Car-Hacking: K1 × All Baselines\n(gear attack only)", "all_gear"),
        ("mirgu", "MIRGU: K1 × TimingIDS\n(per-attack)", "timing"),
    ]

    for panel_idx, (ds_key, title, mode) in enumerate(panels):
        ax = axes[panel_idx]
        ax.set_title(title, fontsize=10)

        if ds_key not in per_atk_curves or "1" not in per_atk_curves[ds_key]:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                    transform=ax.transAxes)
            continue

        if mode == "timing":
            # Per-attack curves for TimingIDS
            bl = "timing"
            atk_data = per_atk_curves[ds_key]["1"].get(bl, {})
            for ci, (atk_name, ac) in enumerate(sorted(atk_data.items())):
                levels = ac["levels"]
                vals = ac["mean_auc"]
                auc0 = ac.get("auc0", vals[0] if vals else 0.5)
                short_name = atk_name.replace("_attack", "").replace("_1", "")
                if len(short_name) > 18:
                    short_name = short_name[:16] + ".."

                # Mark near-random attacks differently
                ls = "--" if auc0 < NEAR_RANDOM_THRESHOLD else "-"
                alpha = 0.4 if auc0 < NEAR_RANDOM_THRESHOLD else 1.0
                marker = "x" if auc0 < NEAR_RANDOM_THRESHOLD else "o"
                color = COLORS_CYCLE[ci % len(COLORS_CYCLE)]

                label = f"{short_name} ({auc0:.2f})"
                if auc0 < NEAR_RANDOM_THRESHOLD:
                    label += " †"
                ax.plot(levels, vals, marker=marker, markersize=4,
                        linewidth=1.5, linestyle=ls, alpha=alpha,
                        color=color, label=label)

            ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, linewidth=0.8)

        elif mode == "all_gear":
            # All 4 baselines for gear attack only
            BL_COLORS = {
                "timing": "#1f77b4", "sequence": "#ff7f0e",
                "payload": "#2ca02c", "hybrid": "#d62728",
            }
            for bl in BASELINES:
                atk_data = per_atk_curves[ds_key]["1"].get(bl, {})
                gear_data = atk_data.get("gear", {})
                if not gear_data:
                    continue
                levels = gear_data["levels"]
                vals = gear_data["mean_auc"]
                bl_name = BASELINE_DISPLAY[bl]
                ax.plot(levels, vals, marker="o", markersize=4,
                        linewidth=1.5, color=BL_COLORS[bl], label=bl_name)

            ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, linewidth=0.8)

        ax.set_xlabel("K1 Degradation Level")
        if panel_idx == 0:
            ax.set_ylabel("ROC-AUC")
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks(LEVELS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("K1 (Timing Jitter): Per-Attack Dose-Response — "
                 "Informative on Legitimate-ID Attacks",
                 fontsize=11, y=1.02)
    fig.tight_layout()

    out = output_dir / "paper_k1_per_attack_dose_response.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─── 9. Unknown-ID impact analysis ───
def analyze_unknown_id_impact():
    """Load and display unknown-ID diagnostic results if available.

    Results are generated by src/step3/unknown_id_diagnostic.py.
    This function loads the saved JSON and prints a summary table
    with per-baseline mechanism explanations.
    """
    diag_path = BASE / "outputs" / "paper_figures" / "unknown_id_diagnostic.json"
    if not diag_path.exists():
        print("\n" + "=" * 80)
        print("UNKNOWN-ID IMPACT ANALYSIS")
        print("=" * 80)
        print(f"  [SKIP] Diagnostic not found: {diag_path}")
        print(f"  Run: python src/step3/unknown_id_diagnostic.py")
        return

    with open(diag_path) as f:
        diag = json.load(f)

    print("\n" + "=" * 80)
    print("UNKNOWN-ID IMPACT ANALYSIS")
    print("=" * 80)

    per_ds = diag.get("per_dataset", {})
    mechanisms = diag.get("mechanisms", {})

    # Summary table
    print(f"\n  {'Dataset':<14s} {'Attack':<35s} {'Atk frames':>10s} "
          f"{'Unk-ID atk':>10s} {'%':>6s}")
    print(f"  {'─'*14} {'─'*35} {'─'*10} {'─'*10} {'─'*6}")

    for ds_key in ["car_hacking", "mirgu", "road"]:
        ds_data = per_ds.get(ds_key, {})
        for atk_name, atk_info in ds_data.get("attacks", {}).items():
            print(f"  {ds_key:<14s} {atk_name:<35s} "
                  f"{atk_info['attack_frames']:>10,d} "
                  f"{atk_info['unknown_id_frames_attack']:>10,d} "
                  f"{atk_info['pct_unknown_attack']:>5.1f}%")

    # Mechanism table
    print(f"\n  UNKNOWN-ID SCORING MECHANISMS:")
    print(f"  {'Baseline':<14s} {'Score for unknown IDs':<35s} {'Effect'}")
    print(f"  {'─'*14} {'─'*35} {'─'*45}")
    for bl_name, info in mechanisms.items():
        print(f"  {bl_name:<14s} {info['score']:<35s} {info['effect']}")

    # Flag high-impact cases
    has_high_impact = False
    for ds_key in ["car_hacking", "mirgu", "road"]:
        ds_data = per_ds.get(ds_key, {})
        for atk_name, atk_info in ds_data.get("attacks", {}).items():
            if atk_info.get("pct_unknown_attack", 0) > 10.0:
                if not has_high_impact:
                    print(f"\n  HIGH-IMPACT CASES (>10% unknown-ID attack frames):")
                    has_high_impact = True
                pct = atk_info["pct_unknown_attack"]
                print(f"    {ds_key}/{atk_name}: {pct:.1f}% unknown-ID attack frames")
                print(f"      → PayloadIDS/SequenceIDS AUC may be inflated by unknown-ID penalty")

    if not has_high_impact:
        print(f"\n  No high-impact cases found (all attacks < 10% unknown-ID frames).")


# ─── main ───
def main():
    print("Loading Step 3 results...")
    all_data = load_results()

    if not all_data:
        print("ERROR: No results found.")
        sys.exit(1)

    print(f"Loaded: {list(all_data.keys())}")

    curves = extract_curves(all_data, metric="roc_auc")
    pr_curves = extract_curves(all_data, metric="pr_auc")

    # 0. PR-AUC vs ROC-AUC baseline comparison
    print_pr_auc_summary(curves, pr_curves)

    # 1. Curve shape analysis (with near-random flags)
    analyze_curve_shapes(curves)

    # 2. Baseline validity assessment (reviewer concern A)
    nr_map = analyze_baseline_validity(curves, all_data)

    # 3. Knob 1 dual-axis coupling documentation (reviewer concern B)
    analyze_knob1_coupling(curves)

    # 3b. K2 serial-bus coupling analysis (reviewer concern D)
    analyze_k2_coupling(curves)

    # 3c. Diagonal ratio metric (quantitative specificity)
    compute_diagonal_ratio(curves, nr_map)

    # 3d. Diagonal ratio — per-seed confidence intervals (Gap 6)
    per_seed_curves = extract_per_seed_curves(all_data)
    dr_ci = compute_diagonal_ratio_with_ci(per_seed_curves, nr_map)
    # Persist CI fields into diagonal_ratio_summary.json. The write lives
    # here at the reporting layer, not inside the compute helper, so unit
    # tests can call compute_diagonal_ratio_with_ci without dirtying the
    # worktree.
    save_dr_ci_summary(dr_ci)

    # 3e. Diagonal ratio — per-attack-type breakdown (Gap 5)
    per_atk_curves = extract_per_attack_curves(all_data)
    pa_dr = compute_per_attack_diagonal_ratio(per_atk_curves, nr_map)

    # 4. K4 worst-case upper-bound framing (reviewer concern C)
    analyze_k4_upper_bound(curves)

    # 5. K5 null-effect as negative finding (reviewer concern F)
    analyze_k5_null_finding(curves, all_data)

    # 6. ROAD HybridIDS paradox (reviewer concern E)
    analyze_road_hybrid_paradox(curves, all_data)

    # 7. Knob 1 × TimingIDS investigation (legacy)
    investigate_knob1_timing(curves, all_data)

    # 8. Unknown-ID impact analysis
    analyze_unknown_id_impact()

    # 9. LaTeX table (with near-random annotations)
    generate_latex_table(curves)

    # 10. Publication figures
    output_dir = BASE / "outputs" / "paper_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating figures to {output_dir}...")

    plot_degradation_grid(curves, output_dir)
    plot_cross_dataset_heatmap(curves, output_dir)
    plot_per_attack_knob1_timing(curves, output_dir)
    plot_key_findings_figure(curves, output_dir)

    # 10b. Per-attack DR supplementary table + K1 dose-response
    # (pa_dr, dr_ci, per_atk_curves computed in steps 3d/3e above)
    plot_per_attack_dr_table(pa_dr, dr_ci, output_dir)
    plot_k1_legitimate_id_dose_response(per_atk_curves, output_dir)

    print("\nDone!")


# ---------------------------------------------------------------------------
# Curve shape classifier sensitivity check
# ---------------------------------------------------------------------------
def shape_sensitivity_check():
    """Compare classify_shape() results on coarse (5-level) vs fine (9-level) grids.

    Uses fine_sweep_summary.json data to test whether adding 4 intermediate
    levels between 0.0 and 0.25 changes the shape classification.

    Prints a table: cell | coarse shape | fine shape | stable?
    """
    fine_path = BASE / "outputs" / "paper_figures" / "fine_sweep_summary.json"
    if not fine_path.exists():
        print("  [SKIP] fine_sweep_summary.json not found")
        return {}

    with open(fine_path) as f:
        fine_data = json.load(f)

    # Also load coarse-grid curves
    all_data = load_all_results(v4=True)
    if not all_data:
        print("  [SKIP] No v4 results for coarse-grid comparison")
        return {}

    from step3.constants import BASELINE_NAMES_V4
    curves = extract_curves(all_data, baselines=BASELINE_NAMES_V4, metric="roc_auc")

    print("\n" + "=" * 80)
    print("SHAPE SENSITIVITY CHECK: COARSE (5-level) vs FINE (9-level)")
    print("=" * 80)

    results = {}
    for cell in fine_data.get("cells", []):
        label = cell["label"]
        knob_id = str(cell["knob_id"])
        ds_key = cell["dataset"]
        bl = cell["focus_baseline"]

        # Fine grid: all levels
        fine_levels = [pt["level"] for pt in cell["dose_response"]]
        fine_aucs = [pt["mean_auc"] for pt in cell["dose_response"]]
        fine_shape = classify_shape(fine_levels, fine_aucs)

        # Coarse grid: from main curves
        coarse_data = curves.get(ds_key, {}).get(knob_id, {}).get(bl, {})
        coarse_levels = coarse_data.get("levels", [])
        coarse_aucs = coarse_data.get("mean_auc", [])
        coarse_shape = classify_shape(coarse_levels, coarse_aucs) if len(coarse_aucs) >= 2 else "N/A"

        stable = coarse_shape == fine_shape
        results[label] = {
            "coarse_shape": coarse_shape,
            "fine_shape": fine_shape,
            "stable": stable,
        }

        status = "STABLE" if stable else "CHANGED"
        print(f"  {label:<40s}  coarse={coarse_shape:<20s}  fine={fine_shape:<20s}  [{status}]")

    n_stable = sum(1 for r in results.values() if r["stable"])
    n_total = len(results)
    print(f"\n  Summary: {n_stable}/{n_total} classifications stable across resolutions")

    return results


if __name__ == "__main__":
    # Wrap stdout/stderr in UTF-8 text wrappers ONLY when this module is run
    # directly as a script. The file prints non-ASCII glyphs (greek letters,
    # subscripts, box-drawing, em dashes, plus/minus, etc.) that crash with
    # UnicodeEncodeError on Windows consoles using GBK or other non-UTF-8
    # code pages. Wrapping at import time would close pytest's capture file
    # objects and poison any other importer's stdout, so this must stay
    # strictly gated on __main__.
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer,
        encoding="utf-8",
        errors="replace",
        line_buffering=True,
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer,
        encoding="utf-8",
        errors="replace",
        line_buffering=True,
    )

    if len(sys.argv) > 1 and sys.argv[1] == "--shape-sensitivity":
        shape_sensitivity_check()
    else:
        main()
