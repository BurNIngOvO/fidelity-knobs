"""
Knob side-effect (confound) table — every knob × every fidelity metric
======================================================================

Reviewer ED-1 / R2-5 ask to "rule out confounding changes in data
characteristics". The submitted selectivity table shows only the five primary
metrics; this script exposes the full profile stored in
outputs/paper_figures/knob_validation_metrics.json (10 metrics, 3 seeds,
levels 0–1, per dataset) so off-target effects are reported rather than
claimed away:

  timing      iat_kl (primary), iat_std_ratio
  scheduling  bigram_entropy_delta (primary), local_freq_mae
  burst       burst_ratio_delta (primary), bimodal_gap_delta
  payload     payload_entropy_delta (primary), byte_range_ratio
  cross       cross_byte_corr_delta (primary), temporal_autocorr_delta

For each knob at level 1.0 (and 0.5) it writes the pooled (3-dataset) and
per-dataset means ± sd, the ratio |off-target primary| / |target primary|
(flagged when ≥ 0.25), and a plain-language side-effect list per knob.

Outputs: knob_side_effects_v4.{json,tex,md} in the run folder (``--out-dir``,
default: a new outputs/runs/gen_knob_side_effects_<timestamp>/). The archived
campaign copy under outputs/reviewer/08_confounds/ is frozen (audit 2026-09-24,
Phase 1.3); outputs/paper_figures/knob_validation_metrics.json is a read-only
reference input.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/gen_knob_side_effects.py [--out-dir DIR]
"""

import io
import json
import sys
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

from step3.constants import OUTPUTS_ROOT, REVIEWER_ROOT, DATASET_NAMES, KNOB_DISPLAY  # noqa: E402
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

SRC = OUTPUTS_ROOT / "paper_figures" / "knob_validation_metrics.json"   # archived: read-only reference input
METRICS = [
    ("timing", "iat_kl", "IAT KL divergence"),
    ("timing", "iat_std_ratio", "IAT std ratio (1 = unchanged)"),
    ("scheduling", "bigram_entropy_delta", "ID-bigram entropy Δ"),
    ("scheduling", "local_freq_mae", "local ID-frequency MAE"),
    ("burst", "burst_ratio_delta", "burst-ratio Δ"),
    ("burst", "bimodal_gap_delta", "bimodal-gap Δ"),
    ("payload", "payload_entropy_delta", "payload entropy Δ"),
    ("payload", "byte_range_ratio", "byte-range ratio (1 = unchanged)"),
    ("cross_signal", "cross_byte_corr_delta", "cross-byte correlation Δ"),
    ("cross_signal", "temporal_autocorr_delta", "within-ID temporal autocorrelation Δ"),
]
RATIO_METRICS = {"iat_std_ratio", "byte_range_ratio"}       # identity value is 1, not 0
FLAG_RATIO = 0.25


def dev(metric, mean):
    """Deviation from the identity value."""
    return mean - 1.0 if metric in RATIO_METRICS else mean


def main(out_dir=None):
    """Build the side-effect profile; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("gen_knob_side_effects", out_dir)
    with open(SRC, encoding="utf-8") as fh:
        data = json.load(fh)
    primaries = data["primary_metrics"]
    targets = {int(k): v for k, v in data["knob_targets"].items()}
    results = data["results"]
    out = {"_metadata": {"source": str(SRC), "seeds": data["seeds_used"], "levels": data["levels"],
                         "primary_metrics": primaries, "knob_targets": targets, "flag_ratio": FLAG_RATIO,
                         "identity_value_note": "iat_std_ratio and byte_range_ratio equal 1 when unchanged; "
                                                "all other metrics equal 0"},
           "levels": {}}
    for level in ["0.5", "1.0"]:
        lv = {"per_dataset": {}, "pooled": {}, "side_effects": {}}
        for ds, knobs in results.items():
            lv["per_dataset"][ds] = {}
            for knob, per_level in knobs.items():
                cell = per_level.get(level, {})
                lv["per_dataset"][ds][f"K{knob}"] = {m: cell.get(m) for _, m, _ in METRICS if m in cell}
        for knob in sorted({int(k) for ds in results for k in results[ds]}):
            pooled = {}
            for _, m, _ in METRICS:
                vals = [results[ds][str(knob)][level][m]["mean"] for ds in results
                        if str(knob) in results[ds] and m in results[ds][str(knob)].get(level, {})]
                if vals:
                    pooled[m] = {"mean": float(np.mean(vals)), "sd_across_datasets": float(np.std(vals)),
                                 "n_datasets": len(vals), "deviation": float(dev(m, np.mean(vals)))}
            tgt_dim = targets[knob]
            tgt_metric = primaries[tgt_dim]
            tgt_dev = abs(pooled[tgt_metric]["deviation"]) if tgt_metric in pooled else float("nan")
            lv["pooled"][f"K{knob}"] = {"target_dimension": tgt_dim, "target_metric": tgt_metric,
                                        "target_deviation": tgt_dev, "metrics": pooled}
        # Two flag rules, either one suffices:
        #  (a) off-target change ≥ 25 % of the knob's OWN target-metric change;
        #  (b) off-target change ≥ 25 % of the change produced on that same metric by the
        #      knob(s) that target the metric's dimension (cross-knob comparability, since
        #      the metrics are on different scales).
        owner_dev = {}
        for dim, m, _ in METRICS:
            owners = [f"K{k}" for k, d in targets.items() if d == dim and f"K{k}" in lv["pooled"]]
            devs = [abs(lv["pooled"][o]["metrics"][m]["deviation"]) for o in owners
                    if m in lv["pooled"][o]["metrics"]]
            owner_dev[m] = (max(devs) if devs else None, owners)
        for kname, entry in lv["pooled"].items():
            effects = []
            for dim, m, label in METRICS:
                p = entry["metrics"].get(m)
                if p is None:
                    continue
                d = p["deviation"]
                is_target = dim == entry["target_dimension"]
                r_own = abs(d) / entry["target_deviation"] if entry["target_deviation"] else None
                odev, owners = owner_dev[m]
                r_owner = abs(d) / odev if odev else None
                p["is_target_dimension"] = is_target
                p["ratio_to_own_target_metric"] = r_own
                p["ratio_to_metric_owner_knob"] = r_owner
                p["metric_owner_knobs"] = owners
                p["flag_off_target"] = bool(not is_target and (
                    (r_own is not None and r_own >= FLAG_RATIO) or
                    (r_owner is not None and r_owner >= FLAG_RATIO)))
                if p["flag_off_target"]:
                    effects.append(f"{label}: {d:+.3f} ({r_own:.0%} of own target metric; "
                                   f"{r_owner:.0%} of {'/'.join(owners)}'s change on this metric)")
            lv["side_effects"][kname] = effects or ["none ≥ 25 % under either rule"]
        out["levels"][level] = lv

    json_path = out_path(out_dir, "knob_side_effects_v4.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    # Markdown + LaTeX for level 1.0 (seed count from the source JSON, not a literal: audit 2026-09-24 D-16)
    lv = out["levels"]["1.0"]
    knobs = list(lv["pooled"])
    n_seeds = len(data["seeds_used"])
    flag_pct = f"{100 * FLAG_RATIO:g}"
    md = [f"# Knob side-effect profile at ℓ = 1.0 (pooled over datasets where applicable; {n_seeds} seeds)", "",
          "| metric | " + " | ".join(knobs) + " |", "|---|" + "---|" * len(knobs)]
    L = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Full side-effect profile of the five knobs at $\ell = 1.0$: every fidelity metric of the validation suite (rows) under every knob (columns), pooled over the datasets where the knob applies (" + f"{n_seeds} seeds each" + r"). Shaded cells are the knob's a-priori target dimension; $^{\ast}$ marks off-target changes of at least " + flag_pct + r"\,\% of the knob's own target-metric change or of the change that the metric's owner knob produces on it. Ratio metrics equal 1 when unchanged; all others equal 0.}",
         r"\label{tab:knob-side-effects}", r"\small",
         r"\begin{tabular}{@{}ll" + "r" * len(knobs) + "@{}}", r"\toprule",
         "Dimension & Metric & " + " & ".join(KNOB_DISPLAY.get(k[1:], k).split(":")[0] for k in knobs) + r" \\", r"\midrule"]
    for dim, m, label in METRICS:
        row_md, row_tex = [], []
        for k in knobs:
            p = lv["pooled"][k]["metrics"].get(m)
            if p is None:
                row_md.append("n/a"); row_tex.append("--"); continue
            txt = f"{p['mean']:+.3f}" if m not in RATIO_METRICS else f"{p['mean']:.3f}"
            flag = "*" if p["flag_off_target"] else ""
            row_md.append(txt + flag)
            cell = f"${txt}$" + (r"$^{\ast}$" if p["flag_off_target"] else "")
            if p["is_target_dimension"]:
                cell = r"\cellcolor{blue!10}" + cell
            row_tex.append(cell)
        md.append(f"| {dim} · {label} | " + " | ".join(row_md) + " |")
        dim_tex = dim.replace("_", r"\_")                       # 'cross_signal' is not valid LaTeX text
        label_tex = label.replace("Δ", r"$\Delta$")             # unicode delta -> math delta in the .tex
        L.append(f"{dim_tex} & {label_tex} & " + " & ".join(row_tex) + r" \\")
    md += ["", f"`*` = off-target change ≥ {flag_pct} % of the knob's own target-metric change OR ≥ {flag_pct} % of the change the "
           "metric's owner knob(s) produce on it.", "", "## Side effects per knob (ℓ = 1.0)", ""]
    for k, eff in lv["side_effects"].items():
        md.append(f"- **{k}** (target {lv['pooled'][k]['target_dimension']}): " + "; ".join(eff))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    with open(out_path(out_dir, "knob_side_effects_v4.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    with open(out_path(out_dir, "knob_side_effects_v4.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(md))
    print(f"\nSaved: {json_path} (+ .md, .tex)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Knob side-effect profile (reads the archived metrics, writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/gen_knob_side_effects_<ts>/)")
    main(out_dir=ap.parse_args().out_dir)
