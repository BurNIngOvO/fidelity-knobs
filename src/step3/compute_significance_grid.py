"""
Step 3 — Full-Grid Paired Significance Tests (TVT revision, reviewer item R1-3)
==============================================================================

Zero re-runs: every test below consumes per-seed AUCs that are already on disk.

Sources
-------
  outputs/{dataset}/step3_v4/step3_checkpoint.jsonl          single-knob main grid
  outputs/{dataset}/step3_v4/knob_interaction_results.json    two-knob per-seed terms
  outputs/car_hacking/step3_v4/lstm_ablation_results.json     archived LSTM (superseded
                                                              design; kept for the record)
  outputs/reviewer/04_deep_probes/{dataset}/deep_probe_*_results.json  corrected deep probes
  outputs/paper_figures/diagonal_ratio_summary_v4.json        near-random map

Pre-specified analysis (fixed 2026-09-02, before the corrected deep-probe runs)
-------------------------------------------------------------------------------
Pairing unit = random seed. For every (dataset, knob, level l > 0, probe) cell the
per-seed aggregate AUC (mean over the dataset's representative attacks) at level
l is paired with the same seed's level-0 AUC from the same knob block:
delta_s = AUC_s(l) − AUC_s(0).

  Primary test    : two-sided paired t-test on delta_s.
  Robustness check: two-sided Wilcoxon signed-rank test (reported, not used to
                    decide; with n = 5 its smallest attainable p is 0.0625).
  Multiplicity    : Benjamini–Hochberg within dataset, families L1 (l = 1.0 only,
                    the manuscript's ΔAUC) and ALL (four non-zero levels).
  Equivalence     : TOST with a pre-specified margin δ = 0.005 AUC (the
                    manuscript's "≈ 0" rule), α = 0.05 (⇔ 90 % CI inside ±δ).
  Deterministic   : cells whose paired differences are identical on every seed
                    have no seed variance; they are NOT tests. They are labelled
                    `deterministic` (descriptive effect), given no p-value and
                    excluded from every BH family.
  Near-random     : probes with AUC0 < 0.55 on a dataset are excluded from the
                    main families (as in the DR computation).
  ROAD            : n = 5 seeds → low power. A separate *exploratory* block tests
                    all ten probes (near-random included) two-sided with BH, to
                    replace the manuscript's selective one-sided test on
                    positive cells (§IV-E).

Each cell carries a `conclusion`:
  significant | equivalent | significant-within-δ | inconclusive | deterministic.

Outputs
-------
significance_grid_v4.{json,tex} in the run folder (``--out-dir``, default: a new
outputs/runs/compute_significance_grid_<timestamp>/). All sources above are
archived, read-only reference inputs; the archived campaign copy under
outputs/reviewer/02_significance/ is frozen (audit 2026-09-24, Phase 1.3).

Usage
-----
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/compute_significance_grid.py [--out-dir DIR]
"""

import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.constants import (  # noqa: E402
    OUTPUTS_ROOT, REVIEWER_ROOT, BASELINE_NAMES_V4, BASELINE_DISPLAY, DATASET_NAMES,
    KNOB_NAMES, NEAR_RANDOM_THRESHOLD,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

DATASETS = ["car_hacking", "mirgu", "road"]
ALPHA = 0.05
EQUIV_DELTA = 0.005
NONZERO_LEVELS = [0.25, 0.5, 0.75, 1.0]
DEEP_DIR = REVIEWER_ROOT / "04_deep_probes"          # archived campaign: read-only reference input
DEEP_PROBES = ["lstm", "transformer", "transformer_nf"]

# Same a-priori target mapping as stats.py / compute_v4_dr.py
KNOB_TARGETS = {
    1: {"timing", "timing_ks", "timing_gmm"},
    2: {"sequence"},
    3: {"timing", "timing_ks", "timing_gmm"},
    4: {"payload"},
    5: set(),
}

# Cells whose ΔAUC the submitted manuscript quotes verbatim (Sections IV/V).
HEADLINE_CELLS = [
    ("car_hacking", 1, "timing_gmm"),
    ("car_hacking", 1, "hybrid_timing"),
    ("car_hacking", 1, "hybrid"),
    ("car_hacking", 2, "sequence"),
    ("car_hacking", 2, "timing_gmm"),
    ("car_hacking", 4, "hybrid_payload"),
    ("car_hacking", 4, "payload"),
    ("car_hacking", 4, "payload_pct"),
    ("mirgu", 1, "hybrid_timing"),
    ("mirgu", 3, "timing_ks"),
    ("mirgu", 4, "payload"),
    ("mirgu", 5, "hybrid"),
    ("road", 5, "hybrid"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_checkpoint_rows(path):
    """Read and deduplicate, rejecting contradictory rounded or unrounded results."""
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (rec["knob_id"], float(rec["level"]), rec["seed"], rec.get("attack_hash"))
            if key in rows and any(rows[key].get(f) != rec.get(f)
                                   for f in ("attacks", "attacks_unrounded")):
                raise ValueError(f"Divergent duplicate checkpoint key {key} in {path}")
            rows[key] = rec
    return list(rows.values())


def build_seed_auc(rows):
    """{knob: {level: {seed: {attack: {baseline: roc_auc}}}}}"""
    out = defaultdict(lambda: defaultdict(dict))
    seen = {}
    for rec in rows:
        key = (rec["knob_id"], float(rec["level"]), rec["seed"])
        if key in seen and any(seen[key].get(f) != rec.get(f)
                               for f in ("attacks", "attacks_unrounded")):
            raise ValueError(f"Conflicting results for significance cell {key}; "
                             "different attack subsets cannot overwrite one another")
        seen[key] = rec
        per_attack = {}
        for atk, d in rec["attacks"].items():
            if atk.startswith("_"):
                continue
            per_attack[atk] = {bl: d[bl].get("roc_auc") for bl in BASELINE_NAMES_V4
                               if bl in d and isinstance(d[bl], dict)}
        out[rec["knob_id"]][float(rec["level"])][rec["seed"]] = per_attack
    return out


def load_near_random_map():
    p = OUTPUTS_ROOT / "paper_figures" / "diagonal_ratio_summary_v4.json"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            m = json.load(fh).get("near_random_map")
        if m:
            return {k: bool(v) for k, v in m.items()}, str(p)
    return None, None


def nr_map_from_level0(seed_auc, ds):
    m = {}
    first_knob = sorted(seed_auc.keys())[0]
    lv0 = seed_auc[first_knob].get(0.0, {})
    for bl in BASELINE_NAMES_V4:
        vals = [pa[atk][bl] for pa in lv0.values() for atk in pa if pa[atk].get(bl) is not None]
        m[f"{ds}|{bl}"] = (np.mean(vals) < NEAR_RANDOM_THRESHOLD) if vals else True
    return m


# ---------------------------------------------------------------------------
# Constant-contrast policies (audit 2026-09-24, Phase 2.4: B-07 / RF-01 / RF-02, CP-09).
# Each site keeps the policy it was archived with; the names make the choice visible and
# work/tools/classify_contrasts.py compares them on the stored seed vectors. Switching a
# campaign's policy is a Phase-4 decision, not a default change.
#   sd_zero     : sample sd of the differences is not > 0          (main grid, TSTR runner)
#   all_equal   : every difference equals the first                (tstr_review correction)
#   range_1e-12 : peak-to-peak range below 1e-12                   (follow-up controls)
#   atol_1e-9   : all differences within 1e-9 of the first         (proposed; not adopted)
# ---------------------------------------------------------------------------
CONTRAST_POLICIES = {
    "sd_zero": lambda d: not (float(np.std(d, ddof=1)) > 0) if len(d) > 1 else True,
    "all_equal": lambda d: bool(np.all(np.asarray(d) == np.asarray(d)[0])),
    "range_1e-12": lambda d: float(np.ptp(d)) < 1e-12,
    "atol_1e-9": lambda d: bool(np.allclose(np.asarray(d), np.asarray(d)[0], rtol=0, atol=1e-9)),
}


def is_constant_contrast(d, policy="sd_zero"):
    """True when the contrast vector *d* counts as constant under the named policy."""
    if policy not in CONTRAST_POLICIES:
        raise ValueError(f"unknown contrast policy {policy!r}; one of {sorted(CONTRAST_POLICIES)}")
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return True
    return bool(CONTRAST_POLICIES[policy](d))


def paired_tests(x_level, x_zero, policy="sd_zero"):
    """Paired t (primary), Wilcoxon (robustness), TOST equivalence, conclusion.

    ``policy`` names the constant-contrast rule (default "sd_zero" = the archived grid rule).
    """
    x_level = np.asarray(x_level, dtype=float)
    x_zero = np.asarray(x_zero, dtype=float)
    if x_level.ndim != 1 or x_zero.ndim != 1 or x_level.shape != x_zero.shape:
        raise ValueError("paired_tests requires equal-length one-dimensional paired inputs")
    if not x_level.size:
        raise ValueError("paired_tests requires at least one paired observation")
    if not np.all(np.isfinite(x_level)) or not np.all(np.isfinite(x_zero)):
        raise ValueError("paired_tests requires finite observations; NaN/inf are invalid, "
                         "not deterministic contrasts")
    d = x_level - x_zero
    if not np.all(np.isfinite(d)):
        raise ValueError("paired_tests difference overflowed; finite contrasts are required")
    n = len(d)
    out = {"n_seeds": int(n), "mean_delta": float(np.mean(d)),
           "sd_delta": float(np.std(d, ddof=1)) if n > 1 else float("nan"),
           "median_delta": float(np.median(d)), "equiv_delta": EQUIV_DELTA}
    out["contrast_policy"] = policy
    if n < 2 or is_constant_contrast(d, policy):
        # identical difference on every seed: no seed variance → not a test
        out.update({"test_status": "deterministic", "t_stat": None, "p_t": None,
                    "ci95_lo": out["mean_delta"], "ci95_hi": out["mean_delta"],
                    "cohens_dz": None, "w_stat": None, "p_w": None, "tost_p": None,
                    "within_delta_descriptive": bool(abs(out["mean_delta"]) < EQUIV_DELTA),
                    "conclusion": "deterministic",
                    "note": "zero variance across seeds (deterministic knob level × deterministic "
                            "probe); reported descriptively, excluded from BH families"})
        return out
    t_stat, p_t = sp_stats.ttest_rel(x_level, x_zero)
    se = out["sd_delta"] / np.sqrt(n)
    t95 = sp_stats.t.ppf(0.975, df=n - 1)
    t90 = sp_stats.t.ppf(0.95, df=n - 1)
    out.update({"test_status": "tested", "t_stat": float(t_stat), "p_t": float(p_t),
                "ci95_lo": float(out["mean_delta"] - t95 * se),
                "ci95_hi": float(out["mean_delta"] + t95 * se),
                "ci90_lo": float(out["mean_delta"] - t90 * se),
                "ci90_hi": float(out["mean_delta"] + t90 * se),
                "cohens_dz": float(out["mean_delta"] / out["sd_delta"])})
    # TOST: H0 |μ| ≥ δ; reject when both one-sided tests reject
    p_lower = 1.0 - sp_stats.t.cdf((out["mean_delta"] + EQUIV_DELTA) / se, df=n - 1)   # μ > −δ
    p_upper = sp_stats.t.cdf((out["mean_delta"] - EQUIV_DELTA) / se, df=n - 1)         # μ < +δ
    out["tost_p"] = float(max(p_lower, p_upper))
    out["equivalent_tost"] = bool(out["tost_p"] < ALPHA)
    # Wilcoxon (robustness only)
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        out.update({"w_stat": 0.0, "p_w": 1.0})
    else:
        try:
            w_stat, p_w = sp_stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
            out.update({"w_stat": float(w_stat), "p_w": float(p_w)})
        except ValueError as exc:
            out.update({"w_stat": None, "p_w": None, "w_note": str(exc)})
    out["wilcoxon_min_p_two_sided"] = float(2.0 / (2 ** n))
    return out


def set_conclusion(cell, sig_key):
    """Final label once BH is known: uses BH-adjusted significance of the primary test."""
    if cell.get("test_status") != "tested":
        cell["conclusion"] = "deterministic"
        return
    sig = bool(cell.get(sig_key, False))
    eq = bool(cell.get("equivalent_tost", False))
    if sig and eq:
        cell["conclusion"] = "significant-within-δ"
    elif sig:
        cell["conclusion"] = "significant"
    elif eq:
        cell["conclusion"] = "equivalent"
    else:
        cell["conclusion"] = "inconclusive"


def bh_adjust(cells, p_key, adj_key, rej_key):
    """BH over finite p-values only (deterministic cells carry p=None and are skipped)."""
    valid = [c for c in cells if c.get(p_key) is not None and np.isfinite(c[p_key])]
    if not valid:
        return
    p = np.array([c[p_key] for c in valid])
    adj = sp_stats.false_discovery_control(p, method="bh")
    for c, a in zip(valid, adj):
        c[adj_key] = float(a)
        c[rej_key] = bool(a < ALPHA)


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "det."
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


# ---------------------------------------------------------------------------
# Single-knob grid
# ---------------------------------------------------------------------------
def collect_cells(seed_auc, ds, nr_map, include_near_random=False):
    cells, per_attack_cells = [], []
    for knob in sorted(seed_auc):
        lv0 = seed_auc[knob].get(0.0, {})
        for level in NONZERO_LEVELS:
            lv = seed_auc[knob].get(level, {})
            seeds = sorted(set(lv0) & set(lv))
            if not seeds:
                continue
            for bl in BASELINE_NAMES_V4:
                if nr_map.get(bl, False) and not include_near_random:
                    continue
                a0, a1 = [], []
                per_atk = defaultdict(lambda: ([], []))
                for s in seeds:
                    atks = sorted(set(lv0[s]) & set(lv[s]))
                    v0 = [lv0[s][a].get(bl) for a in atks]
                    v1 = [lv[s][a].get(bl) for a in atks]
                    if any(v is None for v in v0 + v1):
                        continue
                    a0.append(float(np.mean(v0)))
                    a1.append(float(np.mean(v1)))
                    for a, x0, x1 in zip(atks, v0, v1):
                        per_atk[a][0].append(x0)
                        per_atk[a][1].append(x1)
                if len(a0) < 3:
                    continue
                cell = {"dataset": ds, "knob": int(knob), "knob_name": KNOB_NAMES[knob],
                        "level": level, "baseline": bl, "near_random": bool(nr_map.get(bl, False)),
                        "on_target": bl in KNOB_TARGETS[knob],
                        "auc0_mean": float(np.mean(a0)), "auc_level_mean": float(np.mean(a1))}
                cell.update(paired_tests(a1, a0))
                cells.append(cell)
                for a, (x0, x1) in per_atk.items():
                    if len(x0) < 3:
                        continue
                    pc = {"dataset": ds, "knob": int(knob), "level": level, "baseline": bl,
                          "attack": a, "auc0_mean": float(np.mean(x0)),
                          "auc_level_mean": float(np.mean(x1))}
                    pc.update(paired_tests(x1, x0))
                    per_attack_cells.append(pc)
    return cells, per_attack_cells


def run_single_knob_grid(ds, nr_map_global):
    ck = OUTPUTS_ROOT / ds / "step3_v4" / "step3_checkpoint.jsonl"
    rows = load_checkpoint_rows(ck)
    seed_auc = build_seed_auc(rows)
    if nr_map_global is not None:
        nr_map = {bl: nr_map_global.get(f"{ds}|{bl}", False) for bl in BASELINE_NAMES_V4}
        nr_source = "diagonal_ratio_summary_v4.json"
    else:
        fb = nr_map_from_level0(seed_auc, ds)
        nr_map = {bl: fb[f"{ds}|{bl}"] for bl in BASELINE_NAMES_V4}
        nr_source = "recomputed from level-0 AUC0"

    cells, per_attack_cells = collect_cells(seed_auc, ds, nr_map)
    fam_l1 = [c for c in cells if c["level"] == 1.0]
    bh_adjust(fam_l1, "p_t", "p_t_bh_L1", "sig_t_bh_L1")
    bh_adjust(fam_l1, "p_w", "p_w_bh_L1", "sig_w_bh_L1")
    bh_adjust(cells, "p_t", "p_t_bh_ALL", "sig_t_bh_ALL")
    bh_adjust(cells, "p_w", "p_w_bh_ALL", "sig_w_bh_ALL")
    for c in cells:
        set_conclusion(c, "sig_t_bh_L1" if c["level"] == 1.0 else "sig_t_bh_ALL")
    pa_l1 = [c for c in per_attack_cells if c["level"] == 1.0]
    bh_adjust(pa_l1, "p_t", "p_t_bh_L1", "sig_t_bh_L1")
    for c in pa_l1:
        set_conclusion(c, "sig_t_bh_L1")

    summary = {}
    for knob in sorted(seed_auc):
        kc = [c for c in fam_l1 if c["knob"] == knob]
        if not kc:
            continue
        tested = [c for c in kc if c["test_status"] == "tested"]
        det = [c for c in kc if c["test_status"] == "deterministic"]
        summary[f"K{knob}"] = {
            "n_cells": len(kc), "n_tested": len(tested), "n_deterministic": len(det),
            "n_sig_t_bh": sum(c.get("sig_t_bh_L1", False) for c in tested),
            "n_sig_w_bh": sum(c.get("sig_w_bh_L1", False) for c in tested),
            "n_equivalent_tost": sum(c.get("equivalent_tost", False) for c in tested),
            "n_inconclusive": sum(c["conclusion"] == "inconclusive" for c in tested),
            "deterministic_cells": [{"baseline": c["baseline"], "mean_delta": c["mean_delta"],
                                     "within_delta": c["within_delta_descriptive"]} for c in det],
            "n_seeds": kc[0]["n_seeds"],
            "target_cells": [{"baseline": c["baseline"], "mean_delta": c["mean_delta"],
                              "ci95": [c["ci95_lo"], c["ci95_hi"]], "test_status": c["test_status"],
                              "p_t": c["p_t"], "p_t_bh_L1": c.get("p_t_bh_L1"), "p_w": c["p_w"],
                              "tost_p": c.get("tost_p"), "conclusion": c["conclusion"]}
                             for c in kc if c["on_target"]],
        }
    return {"checkpoint": str(ck), "n_checkpoint_rows": len(rows), "near_random_source": nr_source,
            "near_random_excluded": sorted(bl for bl, v in nr_map.items() if v),
            "cells": cells, "per_attack_cells": per_attack_cells, "summary_L1": summary,
            "_seed_auc_nr_map": nr_map}


def run_road_exploratory(nr_map_global):
    """All ten probes on ROAD (near-random included), two-sided + BH, flagged exploratory."""
    ds = "road"
    ck = OUTPUTS_ROOT / ds / "step3_v4" / "step3_checkpoint.jsonl"
    seed_auc = build_seed_auc(load_checkpoint_rows(ck))
    nr_map = ({bl: nr_map_global.get(f"{ds}|{bl}", False) for bl in BASELINE_NAMES_V4}
              if nr_map_global else {bl: nr_map_from_level0(seed_auc, ds)[f"{ds}|{bl}"] for bl in BASELINE_NAMES_V4})
    cells, per_attack = collect_cells(seed_auc, ds, nr_map, include_near_random=True)
    fam = [c for c in cells if c["level"] == 1.0]
    bh_adjust(fam, "p_t", "p_t_bh", "sig_t_bh")
    for c in fam:
        set_conclusion(c, "sig_t_bh")
    tested = [c for c in fam if c["test_status"] == "tested"]
    pos = [c for c in tested if c["mean_delta"] > 0]
    # per-attack granularity (probe × attack), the unit of the manuscript's "10 of 13 / 11 of 11"
    pa_fam = [c for c in per_attack if c["level"] == 1.0]
    bh_adjust(pa_fam, "p_t", "p_t_bh", "sig_t_bh")
    for c in pa_fam:
        set_conclusion(c, "sig_t_bh")
    pa_per_knob = {}
    for knob in sorted({c["knob"] for c in pa_fam}):
        kc = [c for c in pa_fam if c["knob"] == knob]
        kpos = [c for c in kc if c["mean_delta"] > 0]
        pa_per_knob[f"K{knob}"] = {
            "n_cells": len(kc),
            "n_positive": len(kpos),
            "n_positive_tested": sum(c["test_status"] == "tested" for c in kpos),
            "n_positive_deterministic": sum(c["test_status"] == "deterministic" for c in kpos),
            "n_positive_sig_bh_two_sided": sum(c.get("sig_t_bh", False) for c in kpos),
            "n_positive_sig_bh_near_random_probe": sum(c.get("sig_t_bh", False) for c in kpos
                                                       if nr_map.get(c["baseline"], False)),
            "n_negative_sig_bh_two_sided": sum(c.get("sig_t_bh", False) for c in kc if c["mean_delta"] < 0),
        }
    out = {
        "note": ("EXPLORATORY: n = 5 seeds (low power). Replaces the manuscript's one-sided test on "
                 "pre-selected ΔAUC > 0 cells (§IV-E), which conditions on the observed sign. "
                 "Two-sided paired t over all ten probes at ℓ = 1.0, BH within this family."),
        "n_cells": len(fam), "n_tested": len(tested),
        "n_deterministic": len(fam) - len(tested),
        "n_positive_delta": len(pos),
        "n_positive_sig_bh": sum(c.get("sig_t_bh", False) for c in pos),
        "n_positive_sig_bh_near_random": sum(c.get("sig_t_bh", False) for c in pos if c["near_random"]),
        "n_negative_sig_bh": sum(c.get("sig_t_bh", False) for c in tested if c["mean_delta"] < 0),
        "per_knob": {},
        "per_attack_family": {"note": "probe × attack cells at ℓ = 1.0, two-sided paired t, BH over the "
                                      "whole ROAD per-attack family; deterministic cells excluded from BH",
                              "n_cells": len(pa_fam),
                              "n_tested": sum(c["test_status"] == "tested" for c in pa_fam),
                              "per_knob": pa_per_knob},
        "cells": fam,
        "per_attack_cells": pa_fam,
    }
    for knob in sorted({c["knob"] for c in fam}):
        kc = [c for c in fam if c["knob"] == knob]
        out["per_knob"][f"K{knob}"] = {
            "n_positive": sum(c["mean_delta"] > 0 for c in kc),
            "n_positive_sig_bh": sum(c.get("sig_t_bh", False) for c in kc if c["mean_delta"] > 0),
            "n_deterministic": sum(c["test_status"] == "deterministic" for c in kc),
        }
    return out


# ---------------------------------------------------------------------------
# Two-knob interaction terms
# ---------------------------------------------------------------------------
INTERACTION_N10_DIR = REVIEWER_ROOT / "10_interaction_n10"    # D1 re-run (10 seeds), standard labels


def run_interaction_tests(ds, path=None):
    p = path or (OUTPUTS_ROOT / ds / "step3_v4" / "knob_interaction_results.json")
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    cells = []
    for key, combo in data.items():
        if not key.startswith("combo_"):
            continue
        pair = key.replace("combo_", "").split("_")
        for level, per_bl in combo["analysis"]["per_level"].items():
            for bl, entry in per_bl.items():
                ps = entry.get("per_seed")
                if not ps:
                    continue
                it = np.array([d["interaction_term"] for d in ps], dtype=float)
                cell = {"dataset": ds, "pair": f"K{pair[0]}xK{pair[1]}", "level": float(level),
                        "baseline": bl, "stored_verdict": entry.get("verdict"),
                        "interaction_mean": float(np.mean(it)),
                        "mean_dAUC_a": entry.get("mean_dAUC_a"), "mean_dAUC_b": entry.get("mean_dAUC_b"),
                        "mean_predicted_additive": entry.get("mean_predicted_additive"),
                        "mean_dAUC_combined": entry.get("mean_dAUC_combined"),
                        "sign_convention": "IT = D_combined − (D_a + D_b) with D = AUC0 − AUC "
                                           "(damage positive); OPPOSITE sign to the manuscript's ΔAUC"}
                cell.update(paired_tests(it, np.zeros_like(it)))
                lo, hi = cell["ci95_lo"], cell["ci95_hi"]
                cell["verdict_standard"] = ("super-additive" if lo > 0 else
                                            "sub-additive" if hi < 0 else "additive")
                cells.append(cell)
    bh_adjust(cells, "p_t", "p_t_bh", "sig_t_bh")
    bh_adjust(cells, "p_w", "p_w_bh", "sig_w_bh")
    for c in cells:
        set_conclusion(c, "sig_t_bh")
    n_flip = sum(1 for c in cells if c["stored_verdict"] != "additive"
                 and c["stored_verdict"] != c["verdict_standard"])
    return {"source": str(p), "cells": cells, "n_cells": len(cells),
            "n_nonadditive_standard": sum(c["verdict_standard"] != "additive" for c in cells),
            "n_nonadditive_bh_robust": sum(c["verdict_standard"] != "additive" and c.get("sig_t_bh", False)
                                           for c in cells),
            "n_stored_labels_inverted": n_flip}


# ---------------------------------------------------------------------------
# Deep probes (archived LSTM + corrected runs under outputs/reviewer/04_deep_probes)
# ---------------------------------------------------------------------------
def run_deep_probe_tests(path, probe, ds):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    by = defaultdict(dict)
    per_atk = defaultdict(lambda: defaultdict(dict))
    for rec in data["records"]:
        aucs = {a: v.get("roc_auc") for a, v in rec["attack_results"].items()}
        if any(v is None for v in aucs.values()):
            continue
        by[(rec["knob"], float(rec["level"]))][rec["seed"]] = float(np.mean(list(aucs.values())))
        for a, v in aucs.items():
            per_atk[(rec["knob"], float(rec["level"]))][a][rec["seed"]] = v
    cells, pa_cells = [], []
    for (knob, level), d in sorted(by.items()):
        if level == 0.0:
            continue
        d0 = by.get((knob, 0.0), {})
        seeds = sorted(set(d) & set(d0))
        if len(seeds) < 3:
            continue
        cell = {"dataset": ds, "probe": probe, "knob": knob, "level": level,
                "auc0_mean": float(np.mean([d0[s] for s in seeds])),
                "auc_level_mean": float(np.mean([d[s] for s in seeds]))}
        cell.update(paired_tests([d[s] for s in seeds], [d0[s] for s in seeds]))
        cells.append(cell)
        for a in per_atk[(knob, level)]:
            x1 = per_atk[(knob, level)][a]
            x0 = per_atk[(knob, 0.0)].get(a, {})
            ss = sorted(set(x1) & set(x0))
            if len(ss) < 3:
                continue
            pc = {"knob": knob, "level": level, "attack": a}
            pc.update(paired_tests([x1[s] for s in ss], [x0[s] for s in ss]))
            pa_cells.append(pc)
    bh_adjust(cells, "p_t", "p_t_bh", "sig_t_bh")
    bh_adjust(cells, "p_w", "p_w_bh", "sig_w_bh")
    for c in cells:
        set_conclusion(c, "sig_t_bh")
    bh_adjust(pa_cells, "p_t", "p_t_bh", "sig_t_bh")
    meta = data.get("metadata", {})
    return {"source": str(path), "sampling": meta.get("sampling", "frames (archived runner)"),
            "auc0_mean": data.get("auc0_mean"), "cells": cells, "per_attack_cells": pa_cells}


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------
def write_latex(results, dest):
    L = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Paired significance of full-degradation effects ($\ell = 1.0$ vs.\ $\ell = 0$; per-seed aggregate AUC, seeds as pairing unit). Per knob--dataset block: interpretable (non-near-random) probes, of which those with seed variance are tested (two-sided paired $t$-test, Benjamini--Hochberg within dataset at $\alpha = 0.05$; Wilcoxon signed-rank as robustness check); ``det.'' counts deterministic cells (identical result on every seed), reported descriptively and excluded from the BH family. ``equiv.'' counts cells equivalent to zero under TOST with $\delta = 0.005$. The last column gives the a-priori target probe's $\Delta$AUC with $p_t$ / $p_W$. ROAD ($n = 5$) is low-power and exploratory.}",
         r"\label{tab:significance-grid}", r"\small",
         r"\begin{tabular}{@{}llcccl@{}}", r"\toprule",
         r"Dataset & Knob & Probes (tested / det.) & Sig.\ ($t$ / $W$) & Equiv. & Target probe: $\Delta$AUC [$p_t$ / $p_W$] \\",
         r"\midrule"]
    for ds in DATASETS:
        block = results["single_knob"].get(ds)
        if not block:
            continue
        first = True
        for kname, s in block["summary_L1"].items():
            tgt = "---"
            if s["target_cells"]:
                tgt = "; ".join(f"{BASELINE_DISPLAY.get(t['baseline'], t['baseline'])}: ${t['mean_delta']:+.3f}$ "
                                f"[{fmt_p(t['p_t'])} / {fmt_p(t['p_w'])}]" for t in s["target_cells"])
            elif kname == "K5":
                tgt = "negative control (no target)"
            L.append(f"{DATASET_NAMES[ds] if first else ''} & {kname} & {s['n_cells']} ({s['n_tested']} / "
                     f"{s['n_deterministic']}) & {s['n_sig_t_bh']} / {s['n_sig_w_bh']} & "
                     f"{s['n_equivalent_tost']} & {tgt} \\\\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(out_dir=None):
    """Run the full significance grid; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("compute_significance_grid", out_dir)
    nr_map_global, nr_src = load_near_random_map()
    results = {
        "_metadata": {
            "script": "src/step3/compute_significance_grid.py",
            "prespecified": "2026-09-02: paired t primary; Wilcoxon robustness; BH within dataset; "
                            "TOST δ=0.005; deterministic cells descriptive and outside BH; ROAD exploratory",
            "alpha": ALPHA, "equiv_delta": EQUIV_DELTA,
            "pairing_unit": "random seed; per-seed aggregate AUC = mean over representative attacks",
            "families": {"L1": "level 1.0 vs 0 only (manuscript ΔAUC, Eq. 1)",
                         "ALL": "levels 0.25/0.5/0.75/1.0 vs 0"},
            "near_random_threshold": NEAR_RANDOM_THRESHOLD, "near_random_map_source": nr_src,
            "wilcoxon_min_p": {"n=10": 2 / 2 ** 10, "n=5": 2 / 2 ** 5},
        },
        "single_knob": {}, "road_exploratory": None, "interaction": {},
        "deep_probes": {}, "headline_cells": [], "headline_summary": {},
    }

    print("=" * 78)
    print("FULL-GRID PAIRED SIGNIFICANCE TESTS (single-knob, L1 family)")
    print("=" * 78)
    for ds in DATASETS:
        block = run_single_knob_grid(ds, nr_map_global)
        block.pop("_seed_auc_nr_map", None)
        results["single_knob"][ds] = block
        print(f"\n{DATASET_NAMES[ds]}  (rows={block['n_checkpoint_rows']}; near-random excluded: "
              f"{', '.join(block['near_random_excluded']) or 'none'})")
        for kname, s in block["summary_L1"].items():
            tgt = "; ".join(f"{t['baseline']} d={t['mean_delta']:+.3f} {t['conclusion']}"
                            for t in s["target_cells"]) or "--"
            print(f"  {kname}: {s['n_cells']:2d} probes ({s['n_tested']} tested / {s['n_deterministic']} det.) "
                  f"| sig BH t/W = {s['n_sig_t_bh']}/{s['n_sig_w_bh']} | equiv {s['n_equivalent_tost']} "
                  f"| inconclusive {s['n_inconclusive']} | n={s['n_seeds']} | target: {tgt}")

    # Headline cells with an honest count
    print("\n" + "=" * 78)
    print("HEADLINE CELLS QUOTED IN THE MANUSCRIPT (level 1.0 vs 0)")
    print("=" * 78)
    counts = defaultdict(int)
    for ds, knob, bl in HEADLINE_CELLS:
        block = results["single_knob"].get(ds)
        cell = next((c for c in block["cells"] if c["knob"] == knob and c["level"] == 1.0
                     and c["baseline"] == bl), None) if block else None
        if cell is None:
            results["headline_cells"].append({"dataset": ds, "knob": knob, "baseline": bl, "status": "not found"})
            counts["not found"] += 1
            print(f"  {ds:12s} K{knob} {bl:16s}: NOT FOUND")
            continue
        results["headline_cells"].append(cell)
        counts[cell["conclusion"]] += 1
        if cell["test_status"] == "tested":
            print(f"  {ds:12s} K{knob} {bl:16s}: dAUC={cell['mean_delta']:+.4f} CI95=[{cell['ci95_lo']:+.4f},"
                  f"{cell['ci95_hi']:+.4f}] p_t={cell['p_t']:.2e} BH={cell.get('p_t_bh_L1', float('nan')):.2e} "
                  f"TOST p={cell['tost_p']:.3f} -> {cell['conclusion']} (n={cell['n_seeds']})")
        else:
            print(f"  {ds:12s} K{knob} {bl:16s}: dAUC={cell['mean_delta']:+.4f} identical on all "
                  f"{cell['n_seeds']} seeds -> deterministic (descriptive; no test)")
    results["headline_summary"] = dict(counts)
    print(f"  SUMMARY: {dict(counts)}")

    # ROAD exploratory
    road = run_road_exploratory(nr_map_global)
    results["road_exploratory"] = road
    print("\n" + "=" * 78)
    print("ROAD EXPLORATORY (all 10 probes, two-sided + BH, n=5; replaces selective one-sided test)")
    print("=" * 78)
    print(f"  cells={road['n_cells']} tested={road['n_tested']} deterministic={road['n_deterministic']} | "
          f"positive ΔAUC: {road['n_positive_delta']}, of which BH-significant {road['n_positive_sig_bh']} "
          f"({road['n_positive_sig_bh_near_random']} on near-random probes) | negative BH-sig {road['n_negative_sig_bh']}")
    for k, v in road["per_knob"].items():
        print(f"    {k}: positive {v['n_positive']} (BH-sig {v['n_positive_sig_bh']}), deterministic {v['n_deterministic']}")
    paf = road["per_attack_family"]
    print(f"  per-attack family: {paf['n_cells']} cells, {paf['n_tested']} tested")
    for k, v in paf["per_knob"].items():
        print(f"    {k}: positive {v['n_positive']} (tested {v['n_positive_tested']}, deterministic "
              f"{v['n_positive_deterministic']}); positive BH-sig two-sided {v['n_positive_sig_bh_two_sided']} "
              f"({v['n_positive_sig_bh_near_random_probe']} on near-random probes); negative BH-sig "
              f"{v['n_negative_sig_bh_two_sided']}")

    # Interaction
    print("\n" + "=" * 78)
    print("TWO-KNOB INTERACTION TERMS (per-seed IT vs 0; damage-positive convention)")
    print("=" * 78)
    results["interaction_n10"] = {}
    for ds in DATASETS:
        for label, path in (("archived 5 seeds", None),
                            ("D1 re-run 10 seeds", INTERACTION_N10_DIR / ds / "knob_interaction_results.json")):
            it = run_interaction_tests(ds, path)
            if it is None:
                continue
            (results["interaction"] if path is None else results["interaction_n10"])[ds] = it
            print(f"\n{DATASET_NAMES[ds]} [{label}]: {it['n_cells']} cells; non-additive (CI rule) = "
                  f"{it['n_nonadditive_standard']}, of which BH-robust = {it['n_nonadditive_bh_robust']}; "
                  f"stored labels inverted = {it['n_stored_labels_inverted']}")
            for c in it["cells"]:
                if c["verdict_standard"] != "additive":
                    print(f"  {c['pair']} l={c['level']:.1f} {c['baseline']:16s} IT={c['interaction_mean']:+.4f} "
                          f"CI=[{c['ci95_lo']:+.4f},{c['ci95_hi']:+.4f}] p_t={fmt_p(c['p_t'])} BH={c.get('p_t_bh')} "
                          f"-> {c['verdict_standard']} ({c['conclusion']}) n={c['n_seeds']}")

    # Deep probes
    print("\n" + "=" * 78)
    print("DEEP PROBES (paired t vs level 0; BH within probe×dataset)")
    print("=" * 78)
    sources = [("lstm_archived", "car_hacking", OUTPUTS_ROOT / "car_hacking" / "step3_v4" / "lstm_ablation_results.json")]
    for ds in DATASETS:
        for probe in DEEP_PROBES:
            sources.append((probe, ds, DEEP_DIR / ds / f"deep_probe_{probe}_results.json"))
    for probe, ds, path in sources:
        dp = run_deep_probe_tests(path, probe, ds)
        if dp is None:
            continue
        key = f"{probe}|{ds}"
        results["deep_probes"][key] = dp
        n = dp["cells"][0]["n_seeds"] if dp["cells"] else 0
        print(f"\n{key} [{path.name}; sampling={dp['sampling']}; {n} seeds; AUC0={dp['auc0_mean']}]"
              + ("  ** SUPERSEDED DESIGN **" if probe == "lstm_archived" else ""))
        for c in dp["cells"]:
            if c["level"] == 1.0:
                print(f"  K{c['knob']} l=1.0: dAUC={c['mean_delta']:+.4f} CI=[{c['ci95_lo']:+.4f},{c['ci95_hi']:+.4f}] "
                      f"p_t={fmt_p(c['p_t'])} BH={c.get('p_t_bh')} TOST={c.get('tost_p')} -> {c['conclusion']}")

    json_path = out_path(out_dir, "significance_grid_v4.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2,
                  default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o))
    tex_path = out_path(out_dir, "significance_grid_v4.tex")
    write_latex(results, tex_path)
    print(f"\nSaved: {json_path}\nSaved: {tex_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Full-grid paired significance tests (reads archived per-seed AUCs, writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/compute_significance_grid_<ts>/)")
    main(out_dir=ap.parse_args().out_dir)
