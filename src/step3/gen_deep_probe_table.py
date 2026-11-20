"""
Deep-probe comparison table — corrected (window-level sampling) runs
====================================================================

Reads outputs/reviewer/04_deep_probes/{dataset}/deep_probe_{model}_results.json
for every dataset/model present (plus, for the record only, the archived
frame-subsampled LSTM run, flagged SUPERSEDED) and writes

    outputs/reviewer/04_deep_probes/deep_probe_summary_v4.json
    outputs/reviewer/04_deep_probes/deep_probe_table_v4.tex

p-values are taken from outputs/reviewer/02_significance/significance_grid_v4.json
(key "<model>|<dataset>") when present.

Usage:
    cd "E:/Code/dataset/Car-Hacking Dataset"
    "E:\\Conda\\envs\\Data_eva\\python.exe" src/step3/gen_deep_probe_table.py
"""

import io
import json
import sys
from collections import defaultdict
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

from step3.constants import OUTPUTS_ROOT, REVIEWER_ROOT, KNOB_DISPLAY, DATASET_NAMES  # noqa: E402
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

DEEP_DIR = REVIEWER_ROOT / "04_deep_probes"          # archived campaign: read-only reference input
SIG = REVIEWER_ROOT / "02_significance" / "significance_grid_v4.json"
MODELS = [("lstm", "LSTM-AE"), ("transformer", "Transformer-AE"), ("transformer_nf", "Transformer next-frame")]
DATASETS = ["car_hacking", "mirgu", "road"]
LEVELS = [0.25, 0.5, 0.75, 1.0]


def summarise(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    by = defaultdict(dict)
    for r in data["records"]:
        aucs = {a: v.get("roc_auc") for a, v in r["attack_results"].items()}
        if any(v is None for v in aucs.values()):
            continue
        by[(r["knob"], float(r["level"]))][r["seed"]] = aucs
    out = {}
    for knob in sorted({k for k, _ in by}):
        d0 = by.get((knob, 0.0), {})
        if not d0:
            continue
        row = {"auc0_mean": float(np.mean([np.mean(list(v.values())) for v in d0.values()])),
               "auc0_per_attack": {a: float(np.mean([d0[s][a] for s in d0])) for a in next(iter(d0.values()))},
               "n_seeds": len(d0), "levels": {}}
        for level in LEVELS:
            dl = by.get((knob, level), {})
            seeds = sorted(set(dl) & set(d0))
            if not seeds:
                continue
            deltas = [np.mean(list(dl[s].values())) - np.mean(list(d0[s].values())) for s in seeds]
            per_attack = {a: float(np.mean([dl[s][a] - d0[s][a] for s in seeds if a in dl[s] and a in d0[s]]))
                          for a in dl[seeds[0]]}
            row["levels"][str(level)] = {"mean_delta": float(np.mean(deltas)),
                                         "sd_delta": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                                         "n_seeds": len(seeds), "per_attack_delta": per_attack}
        out[f"K{knob}"] = row
    meta = data.get("metadata", {})
    return {"metadata": {k: meta.get(k) for k in ("model", "dataset", "sampling", "seeds", "n_params",
                                                  "n_experiments", "n_trainings", "model_config", "lstm_config")},
            "auc0_mean": data.get("auc0_mean"), "knobs": out}


def load_conclusions():
    if not SIG.exists():
        return {}
    with open(SIG, encoding="utf-8") as fh:
        sg = json.load(fh)
    out = {}
    for key, blk in (sg.get("deep_probes") or {}).items():
        for c in blk["cells"]:
            out[(key, c["knob"], float(c["level"]))] = c
    return out


def fmt_p(p):
    if p is None:
        return "det."
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def main(out_dir=None, deep_dir=None):
    """Summarise the deep-probe campaign; outputs go to *out_dir* (default: a new outputs/runs/ folder).

    ``deep_dir`` is the campaign folder to read (default: the archived one). Writing into the
    archived folder is refused by core.paths (frozen inventory).
    """
    global DEEP_DIR
    if deep_dir is not None:
        DEEP_DIR = Path(deep_dir)
    out_dir = default_out_dir("gen_deep_probe_table", out_dir)
    summaries = {}
    archived = OUTPUTS_ROOT / "car_hacking" / "step3_v4" / "lstm_ablation_results.json"
    if archived.exists():
        s = summarise(archived)
        s["label"] = "LSTM-AE, archived frame-subsampled run (SUPERSEDED)"
        s["superseded"] = True
        summaries["lstm_archived|car_hacking"] = s
    for ds in DATASETS:
        for model, label in MODELS:
            p = DEEP_DIR / ds / f"deep_probe_{model}_results.json"
            if p.exists():
                s = summarise(p)
                s["label"] = f"{label} ({DATASET_NAMES[ds]})"
                s["superseded"] = False
                summaries[f"{model}|{ds}"] = s
                print(f"{s['label']}: knobs {list(s['knobs'])} sampling={s['metadata']['sampling']}")
    if not summaries:
        print("no deep-probe result files found")
        return
    concl = load_conclusions()
    summary_path = out_path(out_dir, "deep_probe_summary_v4.json")
    table_path = out_path(out_dir, "deep_probe_table_v4.tex")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summaries, fh, indent=2)

    L = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Deep-learning probes under the fidelity knobs (corrected window-level sampling: windows built on the full contiguous benign stream, 12{,}500 windows drawn per training run). $\Delta$AUC is the mean over seeds of the per-seed aggregate AUC minus the same seed's undegraded AUC; the last column is the two-sided paired $t$-test at $\ell = 1.0$ with Benjamini--Hochberg adjustment within probe and dataset, and the TOST conclusion at $\delta = 0.005$. All probes share the 11-feature frame encoding, 32-frame window, optimiser, training budget and scoring rule and differ only in the sequence model and objective (LSTM encoder--decoder reconstruction; bottlenecked Transformer encoder--decoder reconstruction; causal next-frame Transformer prediction). Probes at floor (AUC$_0 < 0.55$) on a dataset are not ablated there.}",
         r"\label{tab:deep-probes}", r"\small",
         r"\begin{tabular}{@{}llrrrrrlll@{}}", r"\toprule",
         r"Probe (dataset) & Knob & AUC$_0$ & $\Delta$AUC$_{0.25}$ & $\Delta$AUC$_{0.5}$ & $\Delta$AUC$_{0.75}$ & $\Delta$AUC$_{1.0}$ & Largest attack effect ($\ell{=}1$) & $p$ (BH) & Conclusion \\",
         r"\midrule"]
    for key, s in summaries.items():
        if s.get("superseded"):
            continue
        first = True
        for kname, row in s["knobs"].items():
            cells = []
            for level in LEVELS:
                lv = row["levels"].get(str(level))
                cells.append(f"${lv['mean_delta']:+.3f}$" if lv else "--")
            l1 = row["levels"].get("1.0")
            atk = "--"
            if l1 and l1["per_attack_delta"]:
                a, d = max(l1["per_attack_delta"].items(), key=lambda kv: abs(kv[1]))
                atk = f"{a.replace('_', ' ')} (${d:+.3f}$)"
            c = concl.get((key, int(kname[1:]), 1.0))
            ptxt = f"{fmt_p(c.get('p_t'))} ({fmt_p(c.get('p_t_bh'))})" if c else "--"
            ctxt = c["conclusion"] if c else "--"
            label = f"{s['label']} ($n{{=}}{row['n_seeds']}$)" if first else ""
            L.append(f"{label} & {KNOB_DISPLAY.get(kname[1:], kname)} & {row['auc0_mean']:.3f} & "
                     + " & ".join(cells) + f" & {atk} & {ptxt} & {ctxt} \\\\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table*}"]
    with open(table_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"Saved: {summary_path}\nSaved: {table_path}")
    for key, s in summaries.items():
        for kname, row in s["knobs"].items():
            l1 = row["levels"].get("1.0", {})
            print(f"  {s['label'][:44]:44s} {kname}: AUC0={row['auc0_mean']:.4f} "
                  f"dAUC(1.0)={l1.get('mean_delta', float('nan')):+.4f} (n={row['n_seeds']})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Deep-probe comparison table (reads the archived campaign, writes to a run folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: new outputs/runs/gen_deep_probe_table_<ts>/)")
    ap.add_argument("--deep-dir", default=None, help="campaign folder to read (default: archived outputs/reviewer/04_deep_probes)")
    a = ap.parse_args()
    main(out_dir=a.out_dir, deep_dir=a.deep_dir)
