"""
TSTR case study — controlled reconstruction with a non-novel PERMUTATION generator
=================================================================================

Pre-registered protocol: outputs/reviewer/09_tstr/protocol.md (read it first). This is NOT a
generator contribution. It asks whether restoring one fidelity group in synthetic benign training
data recovers the utility of the detectors that consume that group, in the direction the Fidelity
Knobs grid predicts (a mechanistic-consistency / controlled-reconstruction case study).

Design (2 x 2 factorial + one coherence cell + real reference)
-----------------------------------------------------------------
Every synthetic training set is an exact PERMUTATION of the real training multiset at the chosen
granularity, so the corresponding marginal and the total duration are preserved exactly:

  temporal T=0 : the N-1 real inter-frame gaps and the N real CAN IDs are each permuted
                 independently (serial and scheduling structure destroyed)
  temporal T=1 : moving-block PERMUTATION — the real stream is cut into blocks of `block_size`
                 frames (random offset per seed); every block is used exactly once in random order;
                 the N-B within-block gaps stay attached to their frames and the B-1 original
                 block-boundary gaps are re-assigned to the B-1 new seams, so the N-1 gap multiset
                 is exactly the real one (up to one median fill gap per extra training segment)
  payload  P=0 : whole 8-byte payload vectors permuted globally across frames (ID-conditioning
                 destroyed; within-frame byte structure and the payload multiset exact)
  payload  P=1 : whole payload vectors permuted WITHIN each CAN ID (per-ID joint payload
                 distribution exact; within-ID serial order destroyed)
  T1P1_coherent: T=1 with every frame keeping its own real payload — a coherence-bundle contrast
                 against T1P1 (within-ID serial payload order + payload<->timing alignment +
                 cross-ID coherence inside blocks), NOT a pure K5 test
  real_trtr    : the real training split (reference ceiling, not a factorial cell)

Leakage guards: chronological split of the raw stream first; PURGE (>= the maximum receptive
field / look-back among the included probes, currently 100 frames) dropped on BOTH sides of every
split boundary -- the first PURGE frames of the holdout block and the PURGE training frames adjacent
to each boundary (see make_split; audit 2026-09-24, RF-03: the earlier wording said "holdout side"
only) -- so no training window and no holdout window straddles a boundary; generator and all
preprocessing fitted on the training split only; benign
holdout and every attack file scored SEPARATELY (no window crosses an artificial junction).

Probe eligibility is FROZEN before the run from the archived main grid
(outputs/reviewer/09_tstr/frozen_probe_status.json); the runner refuses to start without it and
never derives eligibility from its own results.

Outputs: <run>/<tag>/{records.jsonl, results.json} where <run> is --out-root (default: a new
outputs/runs/run_tstr_case_study_<ts>/ folder; audit 2026-09-24, Phase 1.3). The archived
outputs/reviewer/09_tstr campaign (frozen_probe_status.json, protocol.md) is read only.
--resume-from DIR reuses DIR/records.jsonl (or DIR/<tag>/records.jsonl); default is a fresh run.

Usage:
    python src/step3/run_tstr_case_study.py --smoke --seeds 42 123
    python src/step3/run_tstr_case_study.py --seeds 42 123 456 789 1024 2048 3333 4096 5555 7777
    python src/step3/run_tstr_case_study.py --block-size 256 --seeds 42 123 456 --variants real_trtr T1P0 T1P1 T1P1_coherent
    python src/step3/run_tstr_case_study.py --fold 1 --seeds 42 123
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time as time_module
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats
from step3.compute_significance_grid import is_constant_contrast  # named contrast policies (audit 2026-09-24)
from sklearn.metrics import roc_auc_score

if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step2.utils import load_benign_arrays, load_file_arrays        # noqa: E402
from step3.main import train_all_baselines, score_model             # noqa: E402
from step3.utils import get_representative_attacks, clean_json      # noqa: E402
from step3.constants import BASELINE_NAMES_V4, BASELINE_DISPLAY, REVIEWER_ROOT  # noqa: E402
from step3.revision_followup.tstr_matched import (  # noqa: E402
    random_streams, MatchedStreamAudit, temporal_fingerprint, array_hash,
    prepare_freeze, matching_cached_probes, hybrid_window_features,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)

OUT_ROOT = REVIEWER_ROOT / "09_tstr"            # archived campaign: read-only reference inputs below
FROZEN_STATUS = OUT_ROOT / "frozen_probe_status.json"
PROTOCOL = OUT_ROOT / "protocol.md"
PURGE = 100                     # >= max receptive field among probes (TimingKS 100 IATs, Hybrid 50, deep 32)
N_FOLDS = 5
PRIMARY_FOLD = N_FOLDS - 1      # the manuscript's last-20 % split
BLOCK_SIZE_MAIN = 4096
VARIANTS = {                    # name: (temporal, payload_faithful, coherent)
    "T0P0": (False, False, False),
    "T1P0": (True, False, False),
    "T0P1": (False, True, False),
    "T1P1": (True, True, False),
    "T1P1_coherent": (True, True, True),
}
ATTACK_CATEGORY = {"DoS": "unknown_id", "Fuzzy": "unknown_id", "RPM": "known_id", "gear": "known_id"}
WINDOW_LENGTHS = {"deep": 32, "hybrid": 50, "timing_ks": 100}
ALPHA = 0.05
EQUIV_DELTAS = [0.0025, 0.005, 0.010]
MIN_SEEDS_INFERENCE = 3
ON_TARGET = {"E_T": ["timing_gmm", "sequence"],
             "E_P": ["payload", "payload_pct", "hybrid_payload"]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Permutation generator
# ---------------------------------------------------------------------------
class PermutationCANGenerator:
    """Fidelity-switchable exact-permutation resampler fitted on the training segments only."""

    def __init__(self, block_size=BLOCK_SIZE_MAIN):
        self.block_size = int(block_size)

    def fit(self, segments):
        """segments: list of (ts, ids, pay) contiguous real training segments (chronological)."""
        self.segments = []
        for ts, ids, pay in segments:
            gaps = np.diff(ts.astype(np.float64))
            self.segments.append({"ids": ids, "pay": pay, "gaps": gaps, "median_gap": float(np.median(gaps)),
                                  "n": int(len(ts))})
        self.n_segments = len(self.segments)
        self.all_ids = np.concatenate([s["ids"] for s in self.segments])
        self.all_pay = np.concatenate([s["pay"] for s in self.segments])
        self.t0 = float(segments[0][0][0])
        self.n_frames = int(len(self.all_ids))
        self.id_index = {int(c): np.flatnonzero(self.all_ids == c) for c in np.unique(self.all_ids)}
        self.seg_base = np.cumsum([0] + [s["n"] for s in self.segments])[:-1]
        return self

    def _blocks(self, rng):
        """Cut every segment into blocks (random offset per seed); every frame used exactly once."""
        blocks = []
        for si, seg in enumerate(self.segments):
            n, b = seg["n"], min(self.block_size, seg["n"])
            offset = int(rng.integers(0, b)) if n > b else 0
            edges = sorted(set([0] + list(range(offset, n, b)) + [n]))
            for lo, hi in zip(edges[:-1], edges[1:]):
                blocks.append((si, lo, hi))
        return blocks

    def sample(self, seed, temporal, payload_faithful, coherent, *, matched_stream=False):
        rng, payload_rng = random_streams(seed, temporal, payload_faithful, coherent,
                                          self.block_size, matched=matched_stream)
        n_fill = self.n_segments - 1                     # junctions between training segments
        if temporal:
            blocks = self._blocks(rng)
            # original boundary gaps (between consecutive blocks inside a segment): B - n_segments
            boundary = [self.segments[si]["gaps"][hi - 1] for si, lo, hi in blocks if hi < self.segments[si]["n"]]
            fill = [self.segments[si]["median_gap"] for si in range(self.n_segments)][:n_fill]
            seam_pool = np.array(boundary + fill, dtype=np.float64)
            assert len(seam_pool) == len(blocks) - 1
            seam_pool = seam_pool[rng.permutation(len(seam_pool))]
            order = rng.permutation(len(blocks))
            frame_parts, gap_parts, lengths = [], [], []
            for j, bi in enumerate(order):
                si, lo, hi = blocks[bi]
                frame_parts.append(self.seg_base[si] + np.arange(lo, hi))
                gap_parts.append(self.segments[si]["gaps"][lo:hi - 1])          # within-block gaps
                if j < len(order) - 1:
                    gap_parts.append(seam_pool[j:j + 1])                       # re-assigned boundary gap
                lengths.append(hi - lo)
            frame_idx = np.concatenate(frame_parts)
            gaps = np.concatenate(gap_parts)
            ids = self.all_ids[frame_idx]
            seams = np.cumsum(lengths)[:-1]
        else:
            frame_idx = None
            ids = self.all_ids[rng.permutation(self.n_frames)]
            real_gaps = np.concatenate([s["gaps"] for s in self.segments])
            fill = np.array([s["median_gap"] for s in self.segments][:n_fill], dtype=np.float64)
            pool = np.concatenate([real_gaps, fill])
            gaps = pool[rng.permutation(len(pool))]
            seams = np.array([], dtype=int)
        assert len(gaps) == self.n_frames - 1
        ts = np.empty(self.n_frames, dtype=np.float64)
        ts[0] = self.t0
        ts[1:] = self.t0 + np.cumsum(gaps)

        if coherent:
            if not temporal:
                raise ValueError("coherent payloads require the temporal branch")
            pay = self.all_pay[frame_idx]
        elif payload_faithful:
            pay = np.empty_like(self.all_pay)
            for cid, src_rows in self.id_index.items():
                dst = np.flatnonzero(ids == cid)
                assert len(dst) == len(src_rows), "ID multiset must be preserved"
                pay[dst] = self.all_pay[src_rows[payload_rng.permutation(len(src_rows))]]
        else:
            pay = self.all_pay[payload_rng.permutation(self.n_frames)]
        return ts, ids, pay, seams

    def audit(self, ts, ids, pay, seams, real_ts, real_ids, real_pay):
        out = {"n_frames": int(len(ids)), "n_blocks": int(len(seams) + 1), "block_size": int(self.block_size),
               "n_training_segments": self.n_segments,
               "source_frame_coverage": 1.0, "max_block_multiplicity": 1,
               "monotonic": bool(np.all(np.diff(ts) >= 0)),
               "duration_ratio_vs_real": float((ts[-1] - ts[0]) / (real_ts[-1] - real_ts[0]))}
        out["id_multiset_exact"] = bool(np.array_equal(np.sort(ids), np.sort(real_ids)))
        # gap multiset: exact for a single training segment; with k segments, k-1 median fill gaps
        sg, rg = np.sort(np.diff(ts)), np.sort(np.diff(real_ts))
        vs, cs = np.unique(np.round(sg, 9), return_counts=True)
        vr, cr = np.unique(np.round(rg, 9), return_counts=True)
        allv = np.union1d(vs, vr)
        cnt_s = np.zeros(len(allv), dtype=np.int64); cnt_s[np.searchsorted(allv, vs)] = cs
        cnt_r = np.zeros(len(allv), dtype=np.int64); cnt_r[np.searchsorted(allv, vr)] = cr
        n_mismatch = int(np.abs(cnt_s - cnt_r).sum() // 2)
        out["gap_multiset_exact"] = bool(n_mismatch == 0)
        out["gap_multiset_n_mismatch"] = n_mismatch
        out["gap_multiset_exact_up_to_segment_fill"] = bool(n_mismatch <= self.n_segments - 1)
        out["payload_multiset_exact"] = bool(np.array_equal(
            np.sort(pay.view([("", pay.dtype)] * 8), axis=0).view(pay.dtype).reshape(-1, 8),
            np.sort(real_pay.view([("", real_pay.dtype)] * 8), axis=0).view(real_pay.dtype).reshape(-1, 8)))
        real_pairs = set(zip(real_ids[:-1].tolist(), real_ids[1:].tolist()))
        pairs = np.stack([ids[:-1], ids[1:]], axis=1)
        novel = np.array([(int(a), int(b)) not in real_pairs for a, b in pairs])
        out["novel_transition_fraction_all"] = float(novel.mean())
        if len(seams):
            seam_mask = np.zeros(len(pairs), dtype=bool)
            seam_mask[seams - 1] = True
            out["novel_transition_fraction_cross_seam"] = float(novel[seam_mask].mean())
            out["novel_transition_fraction_within_block"] = float(novel[~seam_mask].mean())
            out["seam_gap_median"] = float(np.median(np.diff(ts)[seams - 1]))
            out["real_gap_median"] = float(np.median(np.diff(real_ts)))
            out["windows_crossing_seam_fraction"] = {
                k: float(min(1.0, (w - 1) * len(seams) / max(len(ids) - w + 1, 1))) for k, w in WINDOW_LENGTHS.items()}
        uid, cnt = np.unique(real_ids, return_counts=True)
        top = uid[np.argsort(cnt)[::-1][:20]]
        t_err, p_err, per_id = [], [], {}
        for cid in top:
            r, s = real_ids == cid, ids == cid
            rmed, smed = float(np.median(np.diff(real_ts[r]))), float(np.median(np.diff(ts[s])))
            t_err.append(abs(smed - rmed) / max(rmed, 1e-12))
            p_err.append(float(np.mean(np.abs(real_pay[r].mean(0) - pay[s].mean(0))) / 255.0))
            per_id[int(cid)] = {"real_median_iat": rmed, "synthetic_median_iat": smed}
        out["per_id_median_iat_rel_error_mean"] = float(np.mean(t_err))
        out["per_id_byte_mean_abs_error_0_1"] = float(np.mean(p_err))
        out["per_id_median_iat_top20"] = per_id
        return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def make_split(b_ts, b_ids, b_pay, fold):
    """Contiguous 20 % holdout block `fold` (0..4; 4 = the manuscript's last-20 % split).

    PURGE frames are removed on both sides of every boundary: the holdout block starts PURGE
    frames after its boundary, the preceding training segment ends PURGE frames before it, and
    the following training segment (if any) starts PURGE frames after the holdout's end.
    """
    n = len(b_ts)
    edges = np.linspace(0, n, N_FOLDS + 1).astype(int)
    lo, hi = int(edges[fold]), int(edges[fold + 1])
    h_hi = n if fold == N_FOLDS - 1 else hi
    holdout = (b_ts[lo + PURGE:h_hi], b_ids[lo + PURGE:h_hi], b_pay[lo + PURGE:h_hi])
    segments = []
    if lo > 0:
        e = max(lo - PURGE, 0)
        segments.append((b_ts[:e], b_ids[:e], b_pay[:e]))
    if hi < n:
        segments.append((b_ts[hi + PURGE:], b_ids[hi + PURGE:], b_pay[hi + PURGE:]))
    return segments, holdout


def concat_segments(segments):
    """Real training stream for TRTR: segments joined with a median-gap junction (timestamps rebased)."""
    ts_parts, ids, pay = [], [], []
    t = None
    for s_ts, s_ids, s_pay in segments:
        if t is None:
            ts_parts.append(s_ts.astype(np.float64))
        else:
            ts_parts.append(t + float(np.median(np.diff(s_ts))) + (s_ts - s_ts[0]))
        t = ts_parts[-1][-1]
        ids.append(s_ids)
        pay.append(s_pay)
    return np.concatenate(ts_parts), np.concatenate(ids), np.concatenate(pay)


def load_config(ds):
    if ds == "car_hacking":
        from configs.car_hacking import CarHackingConfig
        return CarHackingConfig()
    raise ValueError("the pre-registered case study is Car-Hacking only")


# ---------------------------------------------------------------------------
# Evaluation (segment-wise scoring, stratified metrics)
# ---------------------------------------------------------------------------
def _clean(s):
    finite = np.isfinite(s)
    top = float(np.max(s[finite])) * 2 if finite.any() else 0.0
    return np.nan_to_num(s, nan=0.0, posinf=top, neginf=0.0)


def evaluate(models, holdout, attacks, train_id_set, window_features=None):
    h_ts, h_ids, h_pay = holdout
    h_lab = np.zeros(len(h_ts), dtype=np.int8)
    per_probe = {}
    def score_segment(bl, model, key, ts, ids, pay):
        if window_features is not None and bl.startswith("hybrid"):
            return _clean(model.score(ts, ids, pay, window_features=window_features[key]))
        return _clean(score_model(bl, model, ts, ids, pay))
    for bl, model in models.items():
        s_h = score_segment(bl, model, "_holdout", h_ts, h_ids, h_pay)
        res = {"per_attack": {}, "score_medians": {}}
        pooled_s, pooled_l = [s_h], [h_lab]
        for atk, (a_ts, a_ids, a_pay, a_lab) in attacks.items():
            s_a = score_segment(bl, model, atk, a_ts, a_ids, a_pay)
            s, lab = np.concatenate([s_h, s_a]), np.concatenate([h_lab, a_lab])
            entry = {"auc": float(roc_auc_score(lab, s))}
            seen = np.isin(np.concatenate([h_ids, a_ids]), train_id_set)
            n_seen_atk = int((lab[seen] == 1).sum())
            entry["n_attack_frames_seen_id"] = n_seen_atk
            entry["auc_seen_id_only"] = (float(roc_auc_score(lab[seen], s[seen]))
                                         if n_seen_atk >= 100 and (lab[seen] == 0).sum() >= 100 else None)
            res["per_attack"][atk] = entry
            res["score_medians"][atk] = {"benign": float(np.median(s_h)), "attack": float(np.median(s_a[a_lab == 1]))}
            pooled_s.append(s_a); pooled_l.append(a_lab)
        aucs = {a: e["auc"] for a, e in res["per_attack"].items()}
        res["macro"] = float(np.mean(list(aucs.values())))
        for cat in ("known_id", "unknown_id"):
            v = [aucs[a] for a in aucs if ATTACK_CATEGORY.get(a) == cat]
            res[f"macro_{cat}"] = float(np.mean(v)) if v else None
        res["pooled"] = float(roc_auc_score(np.concatenate(pooled_l), np.concatenate(pooled_s)))
        seen_vals = [e["auc_seen_id_only"] for e in res["per_attack"].values() if e["auc_seen_id_only"] is not None]
        res["macro_seen_id_only"] = float(np.mean(seen_vals)) if seen_vals else None
        per_probe[bl] = res
    return per_probe


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def one_sample(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    out = {"n": int(n), "mean": float(v.mean()) if n else None}
    if n < MIN_SEEDS_INFERENCE:
        out.update({"sd": float(v.std(ddof=1)) if n > 1 else None, "ci95": None, "p_t": None,
                    "status": f"descriptive (n<{MIN_SEEDS_INFERENCE})", "tost": None})
        return out
    # Archived rule "sd_zero" (RF-01: exactly-equal nonzero floats can give sd ~1e-17 and slip
    # through; tstr_review.correct_statistics applies "all_equal"). Named, not changed (Phase 4).
    if is_constant_contrast(v, "sd_zero"):
        out.update({"sd": 0.0, "ci95": [out["mean"], out["mean"]], "p_t": None, "status": "deterministic",
                    "tost": None})
        return out
    sd = v.std(ddof=1); se = sd / np.sqrt(n)
    t95 = sp_stats.t.ppf(0.975, n - 1)
    out.update({"sd": float(sd), "ci95": [float(v.mean() - t95 * se), float(v.mean() + t95 * se)],
                "p_t": float(sp_stats.ttest_1samp(v, 0.0).pvalue), "status": "tested", "tost": {}})
    for d in EQUIV_DELTAS:
        p_lo = 1 - sp_stats.t.cdf((v.mean() + d) / se, n - 1)
        p_hi = sp_stats.t.cdf((v.mean() - d) / se, n - 1)
        out["tost"][str(d)] = float(max(p_lo, p_hi))
    return out


def bh(cells, key_in, key_out):
    valid = [c for c in cells if c.get(key_in) is not None]
    if valid:
        adj = sp_stats.false_discovery_control(np.array([c[key_in] for c in valid]), method="bh")
        for c, a in zip(valid, adj):
            c[key_out] = float(a)


def holm(pvals):
    p = np.asarray(pvals, dtype=float); m = len(p)
    order = np.argsort(p); adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def holm_equivalence(cells):
    """Holm over the equivalence family for each δ (stored as tost_holm[δ])."""
    valid = [c for c in cells if c.get("tost")]
    for d in EQUIV_DELTAS:
        key = str(d)
        adj = holm([c["tost"][key] for c in valid]) if valid else []
        for c, a in zip(valid, adj):
            c.setdefault("tost_holm", {})[key] = float(a)


def conclude(c, sig_key="p_t_bh"):
    if c["status"] != "tested":
        c["conclusion"] = c["status"]
        return
    sig = c.get(sig_key) is not None and c[sig_key] < ALPHA
    eq = c.get("tost_holm", {}).get("0.005") is not None and c["tost_holm"]["0.005"] < ALPHA
    c["conclusion"] = ("significant-within-δ" if sig and eq else "significant" if sig
                       else "equivalent" if eq else "inconclusive")


def analyse(records, metric, eligibility):
    y = defaultdict(dict)
    for r in records:
        for bl, res in r["probes"].items():
            if res.get(metric) is not None:
                y[(bl, r["variant"])][r["seed"]] = res[metric]
    out = {}
    for bl in sorted({bl for bl, _ in y}):
        cells = ["T0P0", "T1P0", "T0P1", "T1P1"]
        if any((bl, v) not in y for v in cells):
            continue
        seeds = sorted(set.intersection(*[set(y[(bl, v)]) for v in cells]))
        if len(seeds) < 2:
            continue
        Y = {v: np.array([y[(bl, v)][s] for s in seeds]) for v in cells}
        contrasts = {
            "E_T": ((Y["T1P0"] - Y["T0P0"]) + (Y["T1P1"] - Y["T0P1"])) / 2,
            "E_P": ((Y["T0P1"] - Y["T0P0"]) + (Y["T1P1"] - Y["T1P0"])) / 2,
            "E_TP": Y["T1P1"] - Y["T1P0"] - Y["T0P1"] + Y["T0P0"],
            "T_given_P0": Y["T1P0"] - Y["T0P0"], "T_given_P1": Y["T1P1"] - Y["T0P1"],
            "P_given_T0": Y["T0P1"] - Y["T0P0"], "P_given_T1": Y["T1P1"] - Y["T1P0"],
        }
        if (bl, "T1P1_coherent") in y:
            cs = [s for s in seeds if s in y[(bl, "T1P1_coherent")]]
            contrasts["C_coherence"] = np.array([y[(bl, "T1P1_coherent")][s] - y[(bl, "T1P1")][s] for s in cs])
        if (bl, "real_trtr") in y:
            rs = [s for s in seeds if s in y[(bl, "real_trtr")]]
            contrasts["G_ceiling_gap"] = np.array([y[(bl, "T1P1")][s] - y[(bl, "real_trtr")][s] for s in rs])
        entry = {"seeds": seeds, "eligibility": eligibility.get(bl, {}).get("status", "unknown"),
                 "cell_means": {v: float(Y[v].mean()) for v in Y}}
        for v in ("T1P1_coherent", "real_trtr"):
            if (bl, v) in y:
                entry["cell_means"][v] = float(np.mean([y[(bl, v)][s] for s in seeds if s in y[(bl, v)]]))
        for name, vals in contrasts.items():
            st = one_sample(vals)
            st["on_target"] = bl in ON_TARGET.get(name, [])
            entry[name] = st
        out[bl] = entry
    # multiplicity (confirmatory probes only): BH on significance within the main-effect family
    # and within the interaction family; Holm on the equivalence family {E_T, E_P, C} x probes
    conf = [bl for bl in out if out[bl]["eligibility"] == "confirmatory"]
    fam_main = [out[bl][k] for bl in conf for k in ("E_T", "E_P")]
    bh(fam_main, "p_t", "p_t_bh")
    bh([out[bl]["E_TP"] for bl in conf], "p_t", "p_t_bh")
    fam_c = [out[bl]["C_coherence"] for bl in conf if "C_coherence" in out[bl]]
    bh(fam_c, "p_t", "p_t_bh")
    # equivalence family (Holm): main effects, interactions (H3) and coherence contrasts (H5)
    holm_equivalence(fam_main + [out[bl]["E_TP"] for bl in conf] + fam_c)
    for bl in out:
        for k in ("E_T", "E_P", "E_TP", "C_coherence"):
            if k in out[bl]:
                if out[bl]["eligibility"] != "confirmatory":
                    out[bl][k]["conclusion"] = f"descriptive ({out[bl]['eligibility']} probe)"
                else:
                    conclude(out[bl][k])
    return out


def observed_trtr_auc0(records):
    vals = defaultdict(list)
    for r in records:
        if r["variant"] == "real_trtr":
            for bl, res in r["probes"].items():
                vals[bl].append(res["macro"])
    return {bl: one_sample(v) for bl, v in vals.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="car_hacking")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--fold", type=int, default=PRIMARY_FOLD, help="holdout block 0..4 (4 = manuscript split)")
    ap.add_argument("--block-size", type=int, default=BLOCK_SIZE_MAIN)
    ap.add_argument("--variants", nargs="+", default=["real_trtr", *VARIANTS])
    ap.add_argument("--benign-max-frames", type=int, default=1_000_000)
    ap.add_argument("--attack-frame-cap", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--matched-stream", action="store_true",
                    help="share exact temporal streams when only payload/coherence changes")
    ap.add_argument("--cache-matched-scores", action="store_true",
                    help="reuse six temporal-only probe results within this matched run")
    ap.add_argument("--out-root", type=Path, default=None,
                    help="run folder (default: new outputs/runs/run_tstr_case_study_<ts>/); outputs go to <out-root>/<tag>/")
    ap.add_argument("--resume-from", type=Path, default=None,
                    help="folder whose records.jsonl (or <tag>/records.jsonl) is reused (default: fresh run)")
    ap.add_argument("--protocol", type=Path, default=PROTOCOL)
    ap.add_argument("--freeze-manifest", type=Path)
    ap.add_argument("--freeze-only", action="store_true",
                    help="write a local protocol/code/data freeze and exit before loading/training")
    args = ap.parse_args(argv)
    if not 0 <= args.fold < N_FOLDS:
        ap.error("fold must be 0..4")
    if args.block_size < 1 or len(set(args.seeds)) != len(args.seeds):
        ap.error("positive block size and unique seeds are required")
    if len(set(args.variants)) != len(args.variants) or any(
            name not in {"real_trtr", *VARIANTS} for name in args.variants):
        ap.error("variants must be unique valid cell names")
    if args.matched_stream:
        if (args.out_root is None or args.out_root.resolve().is_relative_to(OUT_ROOT.resolve())
                or args.protocol.resolve() == PROTOCOL.resolve()):
            ap.error("matched mode requires a separate --out-root and local --protocol")
        if args.freeze_manifest is None:
            ap.error("matched mode requires --freeze-manifest (create with --freeze-only first)")
    elif args.cache_matched_scores or args.freeze_only or args.freeze_manifest:
        ap.error("local freeze and matched score cache require --matched-stream")
    if not FROZEN_STATUS.exists():
        raise SystemExit(f"refusing to run: frozen probe eligibility missing ({FROZEN_STATUS})")
    eligibility = json.load(open(FROZEN_STATUS, encoding="utf-8"))
    if args.smoke:
        args.benign_max_frames, args.attack_frame_cap, args.seeds = 100_000, 200_000, args.seeds[:2]
        args.tag = args.tag or "smoke"
    if args.tag:
        tag = args.tag
    elif args.fold != PRIMARY_FOLD:
        tag = f"fold{args.fold}_block{args.block_size}"
    elif args.block_size != BLOCK_SIZE_MAIN:
        tag = f"blocksize{args.block_size}"
    else:
        tag = f"main_fold{args.fold}_block{args.block_size}"
    config = load_config(args.dataset)
    freeze_sha = prepare_freeze(args, config, FROZEN_STATUS) if args.matched_stream else None
    if args.freeze_only:
        print(f"Local follow-up freeze saved: {args.freeze_manifest} ({freeze_sha})")
        return 0
    out_dir = default_out_dir("run_tstr_case_study", args.out_root) / tag
    ck_path, res_path = out_path(out_dir, "records.jsonl"), out_path(out_dir, "results.json")
    resume_ck = None
    if args.resume_from is not None:                        # resume only when asked
        for cand in (args.resume_from / ck_path.name, args.resume_from / tag / ck_path.name):
            if cand.exists():
                resume_ck = cand
                break
    print("=" * 76)
    print(f"TSTR case study (permutation generator) — {config.display_name} | fold {args.fold} | block {args.block_size}")
    print(f"  seeds {args.seeds} | variants {args.variants} | out {out_dir}")
    print("=" * 76)
    b_ts, b_ids, _, b_pay, _ = load_benign_arrays(config, max_frames=args.benign_max_frames)
    segments, holdout = make_split(b_ts, b_ids, b_pay, args.fold)
    train_real = concat_segments(segments)
    train_id_set = np.unique(train_real[1])
    print(f"  train segments {[len(s[0]) for s in segments]} (total {len(train_real[0]):,}) | holdout {len(holdout[0]):,} "
          f"(purge {PURGE} frames on both sides of each boundary: holdout start and adjacent training ends)")
    attacks = {}
    for fe in get_representative_attacks(config, config.get_attack_files()):
        a_ts, a_ids, _, a_pay, a_lab = load_file_arrays(config, fe, max_frames=args.attack_frame_cap)
        k = a_lab >= 0
        if int((a_lab[k] == 1).sum()) == 0:
            continue
        attacks[fe.attack_type] = (a_ts[k], a_ids[k], a_pay[k], a_lab[k])
        print(f"  attack {fe.attack_type}: {len(a_ts[k]):,} frames, {(a_lab[k] == 1).sum():,} attack, "
              f"unseen-ID attack frames {(~np.isin(a_ids[k][a_lab[k] == 1], train_id_set)).mean():.1%}")
    gen = PermutationCANGenerator(block_size=args.block_size).fit(segments)
    feature_start = time_module.time()
    test_features = None
    if args.cache_matched_scores:
        print("  Precomputing unchanged holdout/attack hybrid features once")
        test_features = {"_holdout": hybrid_window_features(*holdout)}
        test_features.update({name: hybrid_window_features(*arrays[:3])
                              for name, arrays in attacks.items()})
    feature_seconds = time_module.time() - feature_start

    done = {}
    stream_audit = MatchedStreamAudit()
    if resume_ck is not None:
        for line in open(resume_ck, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if args.matched_stream:
                    if r.get("local_freeze_sha256") != freeze_sha:
                        raise ValueError("checkpoint belongs to a different local freeze")
                    if r["variant"] != "real_trtr":
                        stream_audit.register(r["seed"], VARIANTS[r["variant"]][0],
                                              r["temporal_fingerprint"])
                    if (r["seed"], r["variant"]) in done:
                        raise ValueError("duplicate logical cell in matched checkpoint")
                done[(r["seed"], r["variant"])] = r
    t_all = time_module.time()
    for seed in args.seeds:
        for name in args.variants:
            if (seed, name) in done:
                continue
            t0 = time_module.time()
            fingerprint = None
            if name == "real_trtr":
                ts, ids, pay, audit = *train_real, None
            else:
                temporal, faithful, coherent = VARIANTS[name]
                ts, ids, pay, seams = gen.sample(seed, temporal, faithful, coherent,
                                                matched_stream=args.matched_stream)
                if args.matched_stream:
                    fingerprint = stream_audit.register(seed, temporal,
                                                        temporal_fingerprint(ts, ids, seams))
                audit = gen.audit(ts, ids, pay, seams, *train_real)
            np.random.seed(seed)
            cached, cache_sources = ({}, {})
            if args.cache_matched_scores and fingerprint is not None:
                cached, cache_sources = matching_cached_probes(done, seed, fingerprint)
            if args.cache_matched_scores:
                remaining = [bl for bl in BASELINE_NAMES_V4 if bl not in cached]
                features = hybrid_window_features(ts, ids, pay)
                models = train_all_baselines(ts, ids, pay, seed, v4=True,
                                              baseline_names=remaining, hybrid_features=features)
            else:
                models = train_all_baselines(ts, ids, pay, seed, v4=True)
            probes = {**cached, **evaluate(models, holdout, attacks, train_id_set,
                                           window_features=test_features)}
            rec = {"seed": seed, "variant": name, "fold": args.fold, "block_size": args.block_size,
                   "n_train_frames": int(len(ts)), "audit": audit, "probes": probes,
                   "elapsed_s": round(time_module.time() - t0, 1)}
            if args.matched_stream:
                rec.update({"local_freeze_sha256": freeze_sha,
                            "temporal_fingerprint": fingerprint,
                            "training_arrays_sha256": {"timestamps": array_hash(ts),
                                "ids": array_hash(ids), "payloads": array_hash(pay)},
                            "source": "current matched-stream run",
                            "cached_probe_sources": cache_sources})
            done[(seed, name)] = rec
            with open(ck_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(clean_json(rec)) + "\n")
            print(f"  seed {seed} {name:14s} ({rec['elapsed_s']:6.1f}s) " +
                  " ".join(f"{bl[:8]}={probes[bl]['macro']:.3f}" for bl in ("timing_gmm", "sequence", "payload", "payload_pct", "hybrid", "hybrid_payload")))
    print(f"  run time {(time_module.time() - t_all) / 60:.1f} min")

    records = list(done.values())
    analysis = {m: analyse(records, m, eligibility)
                for m in ("macro", "pooled", "macro_known_id", "macro_unknown_id", "macro_seen_id_only")}
    result = {
        "_metadata": {
            "protocol": str(args.protocol), "protocol_sha256": sha256(args.protocol) if args.protocol.exists() else None,
            "runner_sha256": sha256(Path(__file__)),
            "frozen_probe_status": str(FROZEN_STATUS), "frozen_probe_status_sha256": sha256(FROZEN_STATUS),
            "dataset": args.dataset, "fold": args.fold, "primary_fold": PRIMARY_FOLD,
            "purge_frames": PURGE,
            "purge_definition": "≥ maximum receptive field / look-back among included probes (currently 100); "
                                "dropped on both sides of every split boundary (first PURGE holdout frames and the "
                                "PURGE training frames adjacent to each boundary)",
            "block_size": args.block_size, "block_size_main": BLOCK_SIZE_MAIN,
            "seeds": args.seeds, "variants": args.variants, "n_real_train": int(len(train_real[0])),
            "n_training_segments": len(segments), "n_holdout": int(len(holdout[0])),
            "attacks": list(attacks), "attack_category": ATTACK_CATEGORY, "attack_frame_cap": args.attack_frame_cap,
            "scoring": "segment-wise (holdout and each attack file scored separately; no cross-junction windows)",
            "known_unknown_definition": "relative to the ID set of the REAL training split; 'unknown-ID' AUC = "
                                        "attacks carried by previously unseen IDs against the common benign holdout; "
                                        "seen-ID-only = frames whose ID occurs in the real training split",
            "equiv_deltas": EQUIV_DELTAS, "alpha": ALPHA, "min_seeds_inference": MIN_SEEDS_INFERENCE,
            "multiplicity": "BH within main-effect family and within interaction family (confirmatory probes); "
                            "Holm over the equivalence family {E_T, E_P, E_TP, C} x confirmatory probes",
            "seed_inference_scope": "stochastic variability (permutations, IsolationForest) under a FIXED chronological "
                                    "split — conditional inference; alternative folds are descriptive robustness only",
            "smoke": bool(args.smoke),
            "matched_stream": args.matched_stream,
            "local_freeze_sha256": freeze_sha,
            "cache_matched_scores": args.cache_matched_scores,
            "test_feature_preparation_s": feature_seconds,
        },
        "frozen_probe_eligibility": eligibility,
        "observed_trtr_auc0": observed_trtr_auc0(records),
        "analysis": analysis,
        "records": records,
    }
    with open(res_path, "w", encoding="utf-8") as fh:
        json.dump(clean_json(result), fh, indent=2)
    print("\n  factorial contrasts on macro AUC (mean [CI95], conclusion):")
    for bl, e in analysis["macro"].items():
        print(f"    {BASELINE_DISPLAY.get(bl, bl)[:20]:20s} [{e['eligibility'][:4]}] " + " | ".join(
            f"{k}={e[k]['mean']:+.3f} {e[k]['ci95'] if e[k]['ci95'] else ''} {e[k].get('conclusion', e[k]['status'])}"
            for k in ("E_T", "E_P", "E_TP") if k in e))
    print(f"\n  saved {res_path}")


if __name__ == "__main__":
    main()
