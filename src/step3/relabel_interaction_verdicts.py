"""
Relabel archived knob-interaction verdicts to the standard sign convention
==========================================================================

Zero re-runs. The three archived files
    outputs/{car_hacking,mirgu,road}/step3_v4/knob_interaction_results.json
were written by run_knob_interaction.py while its verdict labels were inverted
relative to the standard convention (degradation positive, IT = observed -
predicted): CI entirely > 0 was labelled "sub-additive" and CI entirely < 0
"synergistic". All stored numbers (per-seed dAUC, IT, CI bounds) are correct;
only the string labels and the summary counts are affected.

This script re-derives every verdict from the stored CI bounds, writes an
audited copy ``knob_interaction_results_relabelled_{ds}.json`` into the run
folder (``--out-dir``, default: a new outputs/runs/relabel_interaction_verdicts_<timestamp>/;
originals untouched), and regenerates the interaction figures there from the
relabelled analysis with a ``_relabelled`` filename suffix. The archived
campaign copy under outputs/reviewer/03_interaction_relabel/ is frozen
(audit 2026-09-24, Phase 1.3).

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/relabel_interaction_verdicts.py [--out-dir DIR]
"""

import copy
import io
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

if __name__ == "__main__":  # console UTF-8 only when run as a script (audit 2026-09-24: D-09/MG-16)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

NEGLIGIBLE_IT = 0.005     # same practical-equivalence threshold the manuscript uses for dAUC ~ 0

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.constants import OUTPUTS_ROOT, REVIEWER_ROOT, DATASET_NAMES, BASELINE_DISPLAY  # noqa: E402
from step3.run_knob_interaction import (                                    # noqa: E402
    classify_interaction, summarise_verdicts, generate_interaction_figure,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

OLD_TO_NEW = {"synergistic": "sub-additive", "sub-additive": "super-additive",
              "additive": "additive"}


def relabel(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    new = copy.deepcopy(data)
    changes, boundary = [], []
    for key, combo in new.items():
        if not key.startswith("combo_"):
            continue
        per_level = combo["analysis"]["per_level"]
        for level, per_bl in per_level.items():
            for bl, entry in per_bl.items():
                if "interaction_ci_lo" not in entry:
                    continue
                old = entry["verdict"]
                # Recompute the CI from the stored per-seed terms: the archived
                # ci_lo/ci_hi are rounded to 4 dp, which can turn a bound of
                # +0.00003 into +0.0000 and flip the CI rule at the boundary.
                its = np.array([d["interaction_term"] for d in entry.get("per_seed", [])], dtype=float)
                if len(its) >= 2:
                    n = len(its)
                    se = its.std(ddof=1) / np.sqrt(n)
                    tc = t_dist.ppf(0.975, df=n - 1)
                    lo, hi = float(its.mean() - tc * se), float(its.mean() + tc * se)
                else:
                    lo, hi = entry["interaction_ci_lo"], entry["interaction_ci_hi"]
                std = classify_interaction(lo, hi)
                entry["verdict"] = std
                entry["verdict_archived_label"] = old
                entry["interaction_ci_recomputed"] = [round(lo, 6), round(hi, 6)]
                entry["it_negligible"] = bool(abs(entry["interaction_mean"]) < NEGLIGIBLE_IT)
                if std != OLD_TO_NEW[old]:
                    entry["relabel_boundary_case"] = (
                        f"archived label '{old}' implies '{OLD_TO_NEW[old]}' under the standard "
                        f"convention, but the CI recomputed from the 4-dp per-seed terms is "
                        f"[{lo:+.6f}, {hi:+.6f}] -> '{std}'")
                    boundary.append((key, level, bl, old, std, lo, hi))
                if old != std:
                    changes.append((key, level, bl, old, std, entry["interaction_mean"], lo, hi))
        old_summary = combo["analysis"]["summary"]
        combo["analysis"]["summary"] = summarise_verdicts(per_level)
        combo["analysis"]["summary"]["archived_summary"] = old_summary
    new["_metadata"]["relabelled_from"] = str(path.name)
    new["_metadata"]["relabel_note"] = (
        "Verdict strings re-derived from stored 95% CI bounds with the standard "
        "convention (degradation positive; CI > 0 super-additive, CI < 0 sub-additive). "
        "Numbers unchanged. Archived label kept in 'verdict_archived_label'. "
        f"'it_negligible' flags |IT| < {NEGLIGIBLE_IT}.")
    new["_metadata"]["relabel_boundary_cases"] = [
        {"combo": k, "level": lv, "baseline": bl, "archived": old, "standard": std,
         "ci_recomputed": [lo, hi]} for k, lv, bl, old, std, lo, hi in boundary]
    return new, changes


def main(out_dir=None):
    """Relabel the archived interaction verdicts; files go to *out_dir* (default: a new outputs/runs/ folder)."""
    out_dir = default_out_dir("relabel_interaction_verdicts", out_dir)
    for ds in ["car_hacking", "mirgu", "road"]:
        path = OUTPUTS_ROOT / ds / "step3_v4" / "knob_interaction_results.json"   # archived: read-only
        if not path.exists():
            continue
        new, changes = relabel(path)
        out = out_path(out_dir, f"knob_interaction_results_relabelled_{ds}.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(new, fh, indent=2)
        print(f"\n{DATASET_NAMES[ds]}: {len(changes)} label(s) corrected -> {out.name}")
        for key, level, bl, old, std, it, lo, hi in changes:
            print(f"  {key.replace('combo_', 'K').replace('_', 'xK')} l={level} "
                  f"{BASELINE_DISPLAY.get(bl, bl):20s} IT={it:+.4f} CI=[{lo:+.4f},{hi:+.4f}] "
                  f"'{old}' -> '{std}'")
        for key, combo in new.items():
            if key.startswith("combo_"):
                s = combo["analysis"]["summary"]
                print(f"  {key}: additive {s['n_additive']}/{s['n_total_tested']}, "
                      f"super-additive {s['n_super_additive']}, sub-additive {s['n_sub_additive']} "
                      f"-> {s['overall_verdict']}")
        all_results = {key.replace("combo_", "").replace("_", "+"): {"analysis": combo["analysis"],
                                                                     "nr_map": combo["nr_map"]}
                       for key, combo in new.items() if key.startswith("combo_")}
        generate_interaction_figure(all_results, out_dir, ds_key=ds, ds_display=DATASET_NAMES[ds],
                                    name_suffix="_relabelled")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Relabel archived knob-interaction verdicts (writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/relabel_interaction_verdicts_<ts>/)")
    main(out_dir=ap.parse_args().out_dir)
