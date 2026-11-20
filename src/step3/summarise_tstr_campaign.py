"""
Summarise the TSTR case-study campaign across tags (main + sensitivities)
=========================================================================

Reads every <root>/<tag>/results.json (default root: the archived outputs/reviewer/09_tstr
campaign, read only; skipping underscored folders) and writes to the run folder
(--out-dir, default outputs/runs/summarise_tstr_campaign_<ts>/; audit 2026-09-24, Phase 1.3):

    <run>/summary.json
    <run>/summary.md
    <run>/tstr_factorial_table.tex   (main run, macro AUC)

Sections
--------
1. Main factorial table (primary split, block 4096, 10 seeds): per confirmatory probe the cell means,
   E_T / E_P / E_TP / C with CI95, BH / Holm-adjusted p and the pre-specified conclusion, for the
   macro, known-ID, unseen-ID and seen-ID-only metrics.
2. Hypothesis check H1–H6 against the frozen predictions (protocol §5).
3. Block-size stability (256 / 1024 / 4096): direction and rank of the temporal simple effect
   T|P0 = Y(T1P0) − Y(T0P0) per probe — descriptive.  (T0 cells come from the main run.)
4. Fold stability (folds 1–3 vs primary 4): direction / rank of E_T and E_P per probe — descriptive,
   never pooled into a test.
5. Generator audits per tag (seam-window fractions, novel-transition fractions, multiset checks).
6. TimingGMM mechanism table (per-ID median IAT real vs T0; score medians benign vs attack).
"""

import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step3.constants import REVIEWER_ROOT, BASELINE_DISPLAY  # noqa: E402
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

ROOT = REVIEWER_ROOT / "09_tstr"                # archived campaign: read-only input (--root)
MAIN_TAG = "main_fold4_block4096"
METRICS = ["macro", "macro_known_id", "macro_unknown_id", "macro_seen_id_only", "pooled"]
PROBE_ORDER = ["timing_gmm", "sequence", "payload", "payload_pct", "hybrid_payload", "hybrid",
               "hybrid_timing", "hybrid_frequency", "timing", "timing_ks"]
PREDICTIONS = {   # frozen protocol §5: expected sign of E_T / E_P ('+' positive, '0' equivalent, 'small')
    "timing_gmm": {"E_T": "+", "E_P": "0"}, "sequence": {"E_T": "+", "E_P": "0"},
    "payload": {"E_T": "0", "E_P": "+"}, "payload_pct": {"E_T": "0", "E_P": "+"},
    "hybrid_payload": {"E_T": "0", "E_P": "+"}, "hybrid": {"E_T": "small", "E_P": "+small"},
    "hybrid_timing": {"E_T": "0", "E_P": "0"}, "hybrid_frequency": {"E_T": "0", "E_P": "0"},
}


def load_all(root=ROOT):
    runs = {}
    for p in sorted(root.glob("*/results.json")):
        tag = p.parent.name
        if tag.startswith("_"):
            continue
        with open(p, encoding="utf-8") as fh:
            runs[tag] = json.load(fh)
    return runs


def fmt(x, nd=3):
    return "--" if x is None else f"{x:+.{nd}f}"


def ci(c):
    return "--" if not c or not c.get("ci95") else f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"


def check_prediction(pred, contrast):
    """Compare the frozen prediction with the observed conclusion (descriptive verdict string)."""
    if contrast is None:
        return "n/a"
    concl = contrast.get("conclusion", contrast.get("status", ""))
    mean = contrast.get("mean")
    if pred == "+":
        return "as predicted" if (concl.startswith("significant") and mean is not None and mean > 0) else f"NOT ({concl}, {fmt(mean)})"
    if pred == "0":
        return "as predicted" if concl in ("equivalent", "significant-within-δ", "deterministic") else f"NOT ({concl}, {fmt(mean)})"
    return f"{concl}, {fmt(mean)}"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--main-tag", default=MAIN_TAG)
    parser.add_argument("--main-results", type=Path,
                        help="optional independently corrected analysis for the main tag")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: new outputs/runs/summarise_tstr_campaign_<ts>/)")
    parser.add_argument("--allow-uncorrected", action="store_true",
                        help="write tables even if the main run carries no _statistical_correction "
                             "(legacy std==0 guard; audit C-09)")
    args = parser.parse_args(argv)
    root, main_tag = args.root, args.main_tag
    out_dir = default_out_dir("summarise_tstr_campaign", args.out_dir)
    runs = load_all(root)
    main_source = args.main_results if args.main_results is not None else (root / main_tag / "results.json")
    if args.main_results is not None:
        runs[main_tag] = json.loads(args.main_results.read_text(encoding="utf-8"))
    if main_tag in runs and not runs[main_tag].get("_statistical_correction") and not args.allow_uncorrected:
        raise SystemExit(f"main run {main_tag} carries no _statistical_correction (legacy std==0 guard, RF-01); "
                         f"pass --main-results <analysis_corrected.json> or --allow-uncorrected (audit C-09)")
    if main_tag not in runs:
        print(f"main run {main_tag} not found; tags present: {list(runs)}")
    from core.paths import sha256_file
    summary = {"main_source": {"path": str(main_source),
                               "sha256": sha256_file(main_source) if Path(main_source).exists() else None,
                               "statistical_correction": bool(runs.get(main_tag, {}).get("_statistical_correction")),
                               "allow_uncorrected": bool(args.allow_uncorrected)},
               "tags": {t: {"seeds": r["_metadata"]["seeds"], "block_size": r["_metadata"]["block_size"],
                            "fold": r["_metadata"]["fold"], "n_records": len(r["records"]),
                            "protocol_sha256": r["_metadata"].get("protocol_sha256"),
                            "runner_sha256": r["_metadata"].get("runner_sha256")} for t, r in runs.items()}}
    md = ["# TSTR case study — campaign summary", ""]
    md.append("Tags: " + ", ".join(f"`{t}` (seeds {len(v['seeds'])}, block {v['block_size']}, fold {v['fold']})"
                                    for t, v in summary["tags"].items()))
    md.append("")

    # 1. main factorial tables
    main = runs.get(main_tag)
    if main and main["_metadata"].get("matched_stream"):
        md += ["Matched-stream follow-up: timestamps, IDs and seams are identical at fixed seed and T.",
               "The local protocol freeze follows the legacy audit; this is a controlled reconstruction",
               "using moving-block permutation, with conditional seed inference under a fixed split.",
               f"Local freeze SHA-256: `{main['_metadata']['local_freeze_sha256']}`.", ""]
    if main and main.get("_statistical_correction"):
        md += ["Statistics use an exact-constant guard correction; all original multiplicity families",
               "are recomputed and all point estimates are unchanged. Frozen raw results remain intact.", ""]
    if main:
        summary["main"] = {}
        for metric in METRICS:
            an = main["analysis"].get(metric, {})
            summary["main"][metric] = an
            md += [f"## Main run — {metric}", "",
                   "| probe | status | Y00 | Y10 | Y01 | Y11 | TRTR | E_T | E_P | E_TP | C |",
                   "|---|---|---:|---:|---:|---:|---:|---|---|---|---|"]
            for bl in PROBE_ORDER:
                e = an.get(bl)
                if not e:
                    continue
                cm = e["cell_means"]
                def cell(k):
                    c = e.get(k)
                    if not c:
                        return "--"
                    return f"{fmt(c['mean'])} {ci(c)} {c.get('conclusion', c.get('status', ''))}"
                md.append(f"| {BASELINE_DISPLAY.get(bl, bl)} | {e['eligibility'][:5]} | {cm.get('T0P0', float('nan')):.3f} | "
                          f"{cm.get('T1P0', float('nan')):.3f} | {cm.get('T0P1', float('nan')):.3f} | {cm.get('T1P1', float('nan')):.3f} | "
                          f"{cm.get('real_trtr', float('nan')):.3f} | {cell('E_T')} | {cell('E_P')} | {cell('E_TP')} | {cell('C_coherence')} |")
            md.append("")
        # 2. hypothesis check on macro and seen-ID-only
        summary["hypothesis_check"] = {}
        md += ["## Hypothesis check (frozen predictions vs observed conclusions)", "",
               "| probe | metric | E_T predicted / observed | E_P predicted / observed |", "|---|---|---|---|"]
        for metric in ("macro", "macro_known_id", "macro_seen_id_only"):
            an = main["analysis"].get(metric, {})
            for bl, pred in PREDICTIONS.items():
                e = an.get(bl)
                if not e:
                    continue
                vt, vp = check_prediction(pred["E_T"], e.get("E_T")), check_prediction(pred["E_P"], e.get("E_P"))
                summary["hypothesis_check"][f"{bl}|{metric}"] = {"E_T": vt, "E_P": vp}
                md.append(f"| {BASELINE_DISPLAY.get(bl, bl)} | {metric} | {pred['E_T']} / {vt} | {pred['E_P']} / {vp} |")
        md.append("")

    # 3. block-size stability (temporal simple effect T|P0 using T0P0 from the main run)
    def cell_means(run, variant, metric="macro"):
        vals = defaultdict(list)
        for r in run["records"]:
            if r["variant"] == variant:
                for bl, res in r["probes"].items():
                    if res.get(metric) is not None:
                        vals[bl].append(res[metric])
        return {bl: float(np.mean(v)) for bl, v in vals.items()}

    if main:
        t0 = cell_means(main, "T0P0")
        rows = {}
        for tag in [t for t in runs if t.startswith("blocksize")] + [main_tag]:
            t1 = cell_means(runs[tag], "T1P0")
            rows[tag] = {bl: (t1[bl] - t0[bl]) for bl in t1 if bl in t0}
        summary["block_size_stability"] = rows
        md += ["## Block-size stability — temporal simple effect T|P0 = Y(T1P0) − Y(T0P0), macro AUC (descriptive)", "",
               "| probe | " + " | ".join(f"block {runs[t]['_metadata']['block_size']}" for t in rows) + " |",
               "|---|" + "---:|" * len(rows)]
        for bl in PROBE_ORDER:
            if all(bl in rows[t] for t in rows):
                md.append(f"| {BASELINE_DISPLAY.get(bl, bl)} | " + " | ".join(fmt(rows[t][bl]) for t in rows) + " |")
        md.append("")
        # seam audits per tag
        md += ["### Generator audits per tag (T1P0, seed 42)", "",
               "| tag | blocks | seam windows 32/50/100 | novel transitions all / cross-seam | gap multiset exact | id | payload |",
               "|---|---:|---|---|---|---|---|"]
        for tag, run in runs.items():
            rec = next((r for r in run["records"] if r["variant"] == "T1P0" and r["seed"] == 42), None)
            if not rec or not rec.get("audit"):
                continue
            a = rec["audit"]
            w = a.get("windows_crossing_seam_fraction", {})
            md.append(f"| {tag} | {a['n_blocks']} | {w.get('deep', 0):.3f} / {w.get('hybrid', 0):.3f} / {w.get('timing_ks', 0):.3f} | "
                      f"{a['novel_transition_fraction_all']:.4f} / {a.get('novel_transition_fraction_cross_seam', 0):.3f} | "
                      f"{a['gap_multiset_exact']} (mismatch {a['gap_multiset_n_mismatch']}) | {a['id_multiset_exact']} | {a['payload_multiset_exact']} |")
        md.append("")

    # 4. fold stability
    fold_tags = sorted(t for t in runs if t.startswith("fold"))
    if fold_tags and main:
        summary["fold_stability"] = {}
        md += ["## Fold stability — E_T and E_P per probe (macro AUC; descriptive; not pooled)", "",
               "| probe | " + " | ".join(["primary (fold 4)"] + fold_tags) + " |", "|---|" + "---|" * (1 + len(fold_tags))]
        for bl in PROBE_ORDER:
            cells = []
            for tag in [main_tag] + fold_tags:
                e = runs[tag]["analysis"].get("macro", {}).get(bl)
                cells.append("--" if not e else f"E_T {fmt(e['E_T']['mean'])} / E_P {fmt(e['E_P']['mean'])}")
                summary["fold_stability"].setdefault(bl, {})[tag] = None if not e else {"E_T": e["E_T"]["mean"], "E_P": e["E_P"]["mean"]}
            if any(c != "--" for c in cells):
                md.append(f"| {BASELINE_DISPLAY.get(bl, bl)} | " + " | ".join(cells) + " |")
        md.append("")

    # 6. mechanism table
    if main:
        rec0 = next((r for r in main["records"] if r["variant"] == "T0P0" and r["seed"] == 42), None)
        rec1 = next((r for r in main["records"] if r["variant"] == "T1P0" and r["seed"] == 42), None)
        if rec0 and rec1:
            top = list(rec0["audit"]["per_id_median_iat_top20"].items())[:5]
            mech = {"per_id_median_iat_top5": {k: v for k, v in top},
                    "timing_gmm_score_medians_T0P0": rec0["probes"]["timing_gmm"]["score_medians"],
                    "timing_gmm_score_medians_T1P0": rec1["probes"]["timing_gmm"]["score_medians"]}
            summary["mechanism_timing_gmm"] = mech
            md += ["## TimingGMM mechanism (seed 42)", "",
                   "| CAN ID | real median IAT (s) | T0 synthetic median IAT (s) |", "|---:|---:|---:|"]
            for k, v in top:
                md.append(f"| {int(k):#x} | {v['real_median_iat']:.5f} | {v['synthetic_median_iat']:.5f} |")
            md += ["", "| attack | T0P0 benign / attack median score | T1P0 benign / attack median score |", "|---|---|---|"]
            for atk in mech["timing_gmm_score_medians_T0P0"]:
                a0, a1 = mech["timing_gmm_score_medians_T0P0"][atk], mech["timing_gmm_score_medians_T1P0"][atk]
                md.append(f"| {atk} | {a0['benign']:+.2f} / {a0['attack']:+.2f} | {a1['benign']:+.2f} / {a1['attack']:+.2f} |")
            md.append("")

    # LaTeX main table (macro)
    if main:
        an = main["analysis"]["macro"]
        L = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Illustrative TSTR case study with a non-novel permutation generator (Car-Hacking, primary chronological split, block size 4096, 10 seeds). Cells are macro AUC over the four attacks when the ten probes are trained on synthetic benign traffic with temporal fidelity T and payload fidelity P switched off/on, and on the real training split (TRTR reference). $E_T$, $E_P$ and $E_{TP}$ are the factorial main effects and interaction per seed (mean and 95\% CI); $C$ is the coherence contrast T1P1$_\text{coherent}$ $-$ T1P1. Conclusions follow the pre-registered rules (paired $t$ with Benjamini--Hochberg; TOST at $\delta = 0.005$ with Holm; deterministic contrasts descriptive; probes near-random on the main grid descriptive only).}",
             r"\label{tab:tstr-factorial}", r"\small", r"\begin{tabular}{@{}lrrrrrllll@{}}", r"\toprule",
             r"Probe & T0P0 & T1P0 & T0P1 & T1P1 & TRTR & $E_T$ & $E_P$ & $E_{TP}$ & $C$ \\", r"\midrule"]
        def tex_cell(c):
            if not c:
                return "--"
            tag = {"significant": r"$^{\ast}$", "significant-within-δ": r"$^{\ast\delta}$", "equivalent": r"$^{\delta}$",
                   "deterministic": r"$^{=}$"}.get(c.get("conclusion", ""), "")
            return f"${c['mean']:+.3f}${tag}"
        for bl in PROBE_ORDER:
            e = an.get(bl)
            if not e:
                continue
            cm = e["cell_means"]
            L.append(f"{BASELINE_DISPLAY.get(bl, bl)} & {cm.get('T0P0', 0):.3f} & {cm.get('T1P0', 0):.3f} & {cm.get('T0P1', 0):.3f} & "
                     f"{cm.get('T1P1', 0):.3f} & {cm.get('real_trtr', 0):.3f} & {tex_cell(e.get('E_T'))} & {tex_cell(e.get('E_P'))} & "
                     f"{tex_cell(e.get('E_TP'))} & {tex_cell(e.get('C_coherence'))} \\\\")
        L += [r"\bottomrule", r"\multicolumn{10}{@{}l@{}}{\footnotesize $^{\ast}$ significant (BH); $^{\delta}$ equivalent within $\pm 0.005$ (Holm); $^{\ast\delta}$ both; $^{=}$ identical on every seed (descriptive).}",
              r"\end{tabular}", r"\end{table*}"]
        if main["_metadata"].get("matched_stream"):
            L[2] = L[2].replace("pre-registered rules", "locally frozen follow-up rules").replace(
                "permutation generator (Car-Hacking", "moving-block permutation generator (Car-Hacking")
            L[2] = L[2][:-1] + (" At fixed seed and T, P and coherence contrasts share exactly the same "
                                "timestamps, CAN IDs and block seams.}")
        with open(out_path(out_dir, "tstr_factorial_table.tex"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")

    with open(out_path(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(out_path(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md[:80]))
    print(f"\nSaved: {out_dir / 'summary.json'}, {out_dir / 'summary.md'}, {out_dir / 'tstr_factorial_table.tex'}")


if __name__ == "__main__":
    main()
