"""Minimal empirical-generator TSTR demo for the Fidelity Knobs revision.

This is deliberately *not* a new generative-model contribution.  It is a
small validation case study that asks whether improving two fidelity groups in
synthetic benign training data produces the detector-specific TSTR gains
predicted by the paper:

    temporal fidelity off  = iid CAN IDs + iid global inter-frame gaps
    temporal fidelity on   = moving-block bootstrap of timestamps and CAN IDs
    payload fidelity off   = global per-byte resampling, ignoring CAN ID
    payload fidelity on    = per-ID whole-payload-vector resampling

The resulting 2 x 2 variants are evaluated with train-on-synthetic,
test-on-real (TSTR).  A train-on-real, test-on-real (TRTR) row is retained as
the upper-bound reference.  Only benign training data is generated; all test
traffic, including attacks, remains real.

The bootstrap generator can replay training blocks and payload vectors.  It is
therefore useful as a transparent mechanism check, but it is not evidence of
novelty, privacy, or deployment-grade CAN generation.

Smoke example (one seed, one attack, five classical probes):

    python src/step3/run_tstr_empirical_demo.py --smoke

Reportable extension (still a validation case study, not a generator paper):

    python src/step3/run_tstr_empirical_demo.py \
        --dataset car_hacking --seeds 42 123 456 789 1024

Output (audit 2026-09-24, Phase 1.3): tstr_empirical_demo_results.json (or
tstr_empirical_demo_smoke.json) in the run folder, --out-dir, default
outputs/runs/run_tstr_empirical_demo_<ts>/<dataset>/; --output names an explicit file instead.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time as time_module
from dataclasses import dataclass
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

from step2.main import (  # noqa: E402
    HybridIDS,
    PayloadIDS,
    PayloadPercentileIDS,
    SequenceIDS,
    TimingGMMIDS,
    TRAIN_BENIGN_FRACTION,
    WINDOW_SIZE,
    evaluate_scores,
    rebase_attack_timestamps,
)
from step2.utils import load_benign_arrays, load_file_arrays  # noqa: E402
from step3.main import score_model  # noqa: E402
from step3.utils import (  # noqa: E402
    clean_json,
    get_representative_attacks,
)
from core.paths import default_out_dir, out_path  # noqa: E402  (audit 2026-09-24, Phase 1.3)


@dataclass(frozen=True)
class Variant:
    """One cell in the temporal x payload fidelity demo."""

    temporal_faithful: bool
    payload_faithful: bool


VARIANTS = {
    "low_fidelity": Variant(False, False),
    "temporal_faithful": Variant(True, False),
    "payload_faithful": Variant(False, True),
    "combined": Variant(True, True),
}

DEFAULT_PROBES = ["timing_gmm", "sequence", "payload", "payload_pct", "hybrid"]
ALL_DEMO_PROBES = tuple(DEFAULT_PROBES)


class EmpiricalCANGenerator:
    """Transparent empirical resampler with independently switchable fidelity.

    The temporal-on branch samples contiguous timestamp/ID blocks.  It retains
    within-block order and gaps, while randomly joining blocks with a benign
    empirical gap.  The payload-on branch samples a complete observed payload
    vector conditional on CAN ID.  The corresponding off branches retain only
    coarse global marginals.
    """

    def __init__(self, block_size: int = 256):
        if block_size < 2:
            raise ValueError("block_size must be at least 2")
        self.block_size = int(block_size)
        self._fitted = False

    def fit(
        self, timestamps: np.ndarray, can_ids: np.ndarray, payloads: np.ndarray
    ) -> "EmpiricalCANGenerator":
        timestamps = np.asarray(timestamps, dtype=np.float64)
        can_ids = np.asarray(can_ids)
        payloads = np.asarray(payloads, dtype=np.uint8)
        if len(timestamps) < 2:
            raise ValueError("at least two benign frames are required")
        if len(timestamps) != len(can_ids) or payloads.shape != (len(can_ids), 8):
            raise ValueError("expected aligned timestamps, CAN IDs, and (N, 8) payloads")
        if not np.all(np.isfinite(timestamps)):
            raise ValueError("timestamps must be finite")
        if np.any(np.diff(timestamps) < 0):
            raise ValueError("training timestamps must be non-decreasing")

        self.timestamps = timestamps
        self.can_ids = can_ids
        self.payloads = payloads
        self.id_dtype = can_ids.dtype
        self.unique_ids, counts = np.unique(can_ids, return_counts=True)
        self.id_probabilities = counts / counts.sum()
        self.payload_by_id = {
            int(cid): payloads[can_ids == cid] for cid in self.unique_ids
        }
        gaps = np.diff(timestamps)
        self.gaps = gaps[np.isfinite(gaps) & (gaps >= 0)]
        if len(self.gaps) == 0:
            raise ValueError("no valid non-negative inter-frame gaps")
        self.join_gap = float(np.median(self.gaps))
        self.effective_block_size = min(self.block_size, len(timestamps))
        self._fitted = True
        return self

    def _sample_iid_temporal(
        self, n_frames: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = rng.choice(
            self.unique_ids, size=n_frames, replace=True, p=self.id_probabilities
        ).astype(self.id_dtype, copy=False)
        sampled_gaps = rng.choice(self.gaps, size=max(0, n_frames - 1), replace=True)
        timestamps = np.empty(n_frames, dtype=np.float64)
        timestamps[0] = self.timestamps[0]
        if n_frames > 1:
            timestamps[1:] = timestamps[0] + np.cumsum(sampled_gaps)
        return timestamps, ids

    def _sample_block_temporal(
        self, n_frames: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = np.empty(n_frames, dtype=self.id_dtype)
        timestamps = np.empty(n_frames, dtype=np.float64)
        block = self.effective_block_size
        max_start = len(self.timestamps) - block
        pos = 0
        while pos < n_frames:
            start = int(rng.integers(0, max_start + 1)) if max_start else 0
            take = min(block, n_frames - pos)
            src_ts = self.timestamps[start : start + take]
            ids[pos : pos + take] = self.can_ids[start : start + take]
            block_origin = self.timestamps[0] if pos == 0 else timestamps[pos - 1] + self.join_gap
            timestamps[pos : pos + take] = block_origin + (src_ts - src_ts[0])
            pos += take
        return timestamps, ids

    def _sample_payloads(
        self, ids: np.ndarray, faithful: bool, rng: np.random.Generator
    ) -> np.ndarray:
        n_frames = len(ids)
        if not faithful:
            # Deliberately ignore CAN ID: this mirrors a low-fidelity generator
            # that matches only global byte marginals.
            out = np.empty((n_frames, 8), dtype=np.uint8)
            for byte in range(8):
                out[:, byte] = rng.choice(self.payloads[:, byte], size=n_frames, replace=True)
            return out

        out = np.empty((n_frames, 8), dtype=np.uint8)
        for cid in np.unique(ids):
            positions = np.flatnonzero(ids == cid)
            pool = self.payload_by_id[int(cid)]
            rows = rng.integers(0, len(pool), size=len(positions))
            out[positions] = pool[rows]
        return out

    def sample(
        self, n_frames: int, seed: int, variant: Variant
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("fit must be called before sample")
        if n_frames < 2:
            raise ValueError("n_frames must be at least 2")
        rng = np.random.default_rng(seed)
        if variant.temporal_faithful:
            timestamps, ids = self._sample_block_temporal(n_frames, rng)
        else:
            timestamps, ids = self._sample_iid_temporal(n_frames, rng)
        payloads = self._sample_payloads(ids, variant.payload_faithful, rng)
        return timestamps, ids, payloads


def _top_ids(can_ids: np.ndarray, limit: int = 20) -> np.ndarray:
    ids, counts = np.unique(can_ids, return_counts=True)
    return ids[np.argsort(counts)[::-1][:limit]]


def generation_audit(
    real_ts: np.ndarray,
    real_ids: np.ndarray,
    real_pay: np.ndarray,
    synth_ts: np.ndarray,
    synth_ids: np.ndarray,
    synth_pay: np.ndarray,
) -> dict:
    """Small, interpretable audit proving that the variants actually differ."""
    real_pairs = set(zip(real_ids[:-1].tolist(), real_ids[1:].tolist()))
    synth_pairs = list(zip(synth_ids[:-1].tolist(), synth_ids[1:].tolist()))
    unseen_transition_fraction = (
        float(np.mean([pair not in real_pairs for pair in synth_pairs]))
        if synth_pairs
        else 0.0
    )

    timing_errors = []
    payload_errors = []
    for cid in _top_ids(real_ids):
        rmask = real_ids == cid
        smask = synth_ids == cid
        rts = real_ts[rmask]
        sts = synth_ts[smask]
        if len(rts) >= 3 and len(sts) >= 3:
            rmed = float(np.median(np.diff(rts)))
            smed = float(np.median(np.diff(sts)))
            timing_errors.append(abs(smed - rmed) / max(abs(rmed), 1e-12))
        if int(rmask.sum()) >= 2 and int(smask.sum()) >= 2:
            rmean = real_pay[rmask].mean(axis=0)
            smean = synth_pay[smask].mean(axis=0)
            payload_errors.append(float(np.mean(np.abs(smean - rmean)) / 255.0))

    return {
        "n_frames": int(len(synth_ids)),
        "monotonic_timestamps": bool(np.all(np.diff(synth_ts) >= 0)),
        "unseen_id_transition_fraction": unseen_transition_fraction,
        "mean_relative_error_per_id_median_iat": (
            float(np.mean(timing_errors)) if timing_errors else None
        ),
        "mean_absolute_per_id_byte_mean_error_0_1": (
            float(np.mean(payload_errors)) if payload_errors else None
        ),
    }


def load_config(dataset: str):
    if dataset == "car_hacking":
        from configs.car_hacking import CarHackingConfig

        return CarHackingConfig()
    if dataset == "mirgu":
        from configs.mirgu import MirguConfig

        return MirguConfig()
    raise ValueError(f"unsupported demo dataset: {dataset}")


def train_selected_probes(
    probe_names: list[str],
    train_ts: np.ndarray,
    train_ids: np.ndarray,
    train_pay: np.ndarray,
    seed: int,
) -> dict:
    """Train only the requested existing classical probes."""
    models = {}
    for name in probe_names:
        if name == "timing_gmm":
            model = TimingGMMIDS()
            model.fit(train_ts, train_ids)
        elif name == "sequence":
            model = SequenceIDS()
            model.fit(train_ids)
        elif name == "payload":
            model = PayloadIDS()
            model.fit(train_ids, train_pay)
        elif name == "payload_pct":
            model = PayloadPercentileIDS()
            model.fit(train_ids, train_pay)
        elif name == "hybrid":
            model = HybridIDS(window_size=WINDOW_SIZE, random_state=seed)
            model.fit(train_ts, train_ids, train_pay)
        else:
            raise ValueError(f"unsupported demo probe: {name}")
        models[name] = model
    return models


def load_real_tests(config, train_ts, holdout_ts, holdout_ids, holdout_pay, cap, attacks):
    holdout_labels = np.zeros(len(holdout_ts), dtype=np.int8)
    cache = {}
    selected = get_representative_attacks(
        config, config.get_attack_files(), override=attacks
    )
    for file_entry in selected:
        atk_ts, atk_ids, _, atk_pay, atk_labels = load_file_arrays(
            config, file_entry, max_frames=cap
        )
        known = atk_labels >= 0
        if int(np.sum(atk_labels[known] == 1)) == 0:
            print(
                f"  WARNING: {file_entry.attack_type} has no attack labels within "
                f"the selected frame cap; skipping"
            )
            continue
        rebased = rebase_attack_timestamps(holdout_ts, atk_ts[known], train_ts)
        cache[file_entry.attack_type] = (
            np.concatenate([holdout_ts, rebased]),
            np.concatenate([holdout_ids, atk_ids[known]]),
            np.concatenate([holdout_pay, atk_pay[known]]),
            np.concatenate([holdout_labels, atk_labels[known]]),
        )
        n_attack = int(np.sum(atk_labels[known] == 1))
        print(
            f"  real test {file_entry.attack_type}: {len(cache[file_entry.attack_type][0]):,} "
            f"frames ({n_attack:,} attack)"
        )
    if not cache:
        raise RuntimeError("no usable real attack test was loaded")
    return cache


def evaluate_models(models: dict, test_cache: dict) -> tuple[dict, dict]:
    per_attack = {}
    for attack, (test_ts, test_ids, test_pay, labels) in test_cache.items():
        per_attack[attack] = {}
        for probe, model in models.items():
            scores = score_model(probe, model, test_ts, test_ids, test_pay)
            metrics = evaluate_scores(labels, scores, timestamps=test_ts, attack_name=attack)
            per_attack[attack][probe] = metrics.get("roc_auc")
    aggregate = {
        probe: float(np.mean([per_attack[a][probe] for a in per_attack]))
        for probe in models
    }
    return per_attack, aggregate


def summarise(records: list[dict], probe_names: list[str]) -> dict:
    summary = {}
    for variant in ["real_trtr", *VARIANTS]:
        summary[variant] = {}
        for probe in probe_names:
            values = [
                record["aggregate_auc"][probe]
                for record in records
                if record["variant"] == variant
            ]
            if not values:
                continue
            mean_auc = float(np.mean(values))
            sd_auc = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            summary[variant][probe] = {"mean_auc": mean_auc, "sd_auc": sd_auc}

    for variant in VARIANTS:
        for probe in probe_names:
            if probe not in summary[variant]:
                continue
            value = summary[variant][probe]["mean_auc"]
            summary[variant][probe]["delta_vs_real_trtr"] = (
                value - summary["real_trtr"][probe]["mean_auc"]
            )
            summary[variant][probe]["delta_vs_low_fidelity"] = (
                value - summary["low_fidelity"][probe]["mean_auc"]
            )
    return summary


def print_summary(summary: dict, probes: list[str]) -> None:
    order = ["real_trtr", *VARIANTS]
    print("\nAUC summary (mean across selected real attacks and seeds)")
    print("probe".ljust(16) + "".join(name[:18].rjust(20) for name in order))
    for probe in probes:
        cells = []
        for variant in order:
            value = summary.get(variant, {}).get(probe, {}).get("mean_auc")
            cells.append(("--" if value is None else f"{value:.4f}").rjust(20))
        print(probe.ljust(16) + "".join(cells))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal empirical-generator TSTR demo")
    parser.add_argument("--dataset", choices=["car_hacking", "mirgu"], default="car_hacking")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--probes", nargs="+", choices=ALL_DEMO_PROBES, default=DEFAULT_PROBES)
    parser.add_argument("--attacks", nargs="+", default=None)
    parser.add_argument("--benign-max-frames", type=int, default=1_000_000)
    parser.add_argument("--n-synthetic", type=int, default=None)
    parser.add_argument("--attack-frame-cap", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=None,
                        help="explicit output file (default: <out-dir>/tstr_empirical_demo_{results,smoke}.json)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output folder (default: new outputs/runs/run_tstr_empirical_demo_<ts>/<dataset>/)")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke:
        args.benign_max_frames = min(args.benign_max_frames, 100_000)
        args.n_synthetic = min(args.n_synthetic or 60_000, 60_000)
        args.attack_frame_cap = min(args.attack_frame_cap or 200_000, 200_000)
        if args.attacks is None:
            args.attacks = ["gear"] if args.dataset == "car_hacking" else None

    config = load_config(args.dataset)
    print("=" * 76)
    print("Minimal empirical generator: TSTR mechanism-check demo")
    print(f"dataset={args.dataset} seeds={args.seeds} probes={args.probes}")
    print("test data are real; only the benign detector-training stream is synthetic")
    print("=" * 76)

    benign_ts, benign_ids, _, benign_pay, _ = load_benign_arrays(
        config, max_frames=args.benign_max_frames
    )
    n_train = int(len(benign_ts) * TRAIN_BENIGN_FRACTION)
    train_ts, train_ids, train_pay = (
        benign_ts[:n_train],
        benign_ids[:n_train],
        benign_pay[:n_train],
    )
    holdout_ts, holdout_ids, holdout_pay = (
        benign_ts[n_train:],
        benign_ids[n_train:],
        benign_pay[n_train:],
    )
    n_synthetic = args.n_synthetic or n_train
    print(
        f"  benign real train={n_train:,}, holdout={len(holdout_ts):,}, "
        f"synthetic train={n_synthetic:,}"
    )
    tests = load_real_tests(
        config,
        train_ts,
        holdout_ts,
        holdout_ids,
        holdout_pay,
        args.attack_frame_cap,
        args.attacks,
    )
    generator = EmpiricalCANGenerator(block_size=args.block_size).fit(
        train_ts, train_ids, train_pay
    )

    records = []
    started = time_module.time()
    for seed in args.seeds:
        training_sets = {"real_trtr": (train_ts, train_ids, train_pay)}
        audits = {"real_trtr": None}
        # Pair cells that share a temporal branch on the same timestamp/ID
        # stream, so their difference isolates payload fidelity rather than RNG.
        for name, variant in VARIANTS.items():
            synth = generator.sample(n_synthetic, seed, variant)
            training_sets[name] = synth
            audits[name] = generation_audit(
                train_ts, train_ids, train_pay, synth[0], synth[1], synth[2]
            )

        for name, (fit_ts, fit_ids, fit_pay) in training_sets.items():
            t0 = time_module.time()
            print(f"  seed={seed} training {name} ...")
            models = train_selected_probes(args.probes, fit_ts, fit_ids, fit_pay, seed)
            per_attack, aggregate = evaluate_models(models, tests)
            records.append(
                {
                    "seed": seed,
                    "variant": name,
                    "generation_audit": audits[name],
                    "attack_auc": per_attack,
                    "aggregate_auc": aggregate,
                    "elapsed_s": round(time_module.time() - t0, 2),
                }
            )
            print(
                "    " + ", ".join(f"{probe}={auc:.4f}" for probe, auc in aggregate.items())
            )

    summary = summarise(records, args.probes)
    print_summary(summary, args.probes)
    if args.output is not None:
        output = out_path(args.output.parent, args.output.name)
    else:
        stem = "tstr_empirical_demo_smoke.json" if args.smoke else "tstr_empirical_demo_results.json"
        output = out_path(default_out_dir("run_tstr_empirical_demo", args.out_dir, dataset=args.dataset), stem)
    result = {
        "status": "illustrative_demo_only",
        "dataset": args.dataset,
        "protocol": {
            "train": "real benign (TRTR) or synthetic benign (TSTR)",
            "test": "real benign holdout plus real labeled attack trace",
            "split": TRAIN_BENIGN_FRACTION,
            "variants": {
                name: {
                    "temporal_faithful": spec.temporal_faithful,
                    "payload_faithful": spec.payload_faithful,
                }
                for name, spec in VARIANTS.items()
            },
            "temporal_on": "moving-block bootstrap of real timestamps and CAN IDs",
            "temporal_off": "iid empirical CAN IDs and iid global inter-frame gaps",
            "payload_on": "whole observed payload vector sampled conditional on CAN ID",
            "payload_off": "each byte sampled from its global marginal, ignoring CAN ID",
            "limitation": (
                "empirical bootstrap may replay training blocks/vectors; this is a mechanism "
                "check, not a novel, private, or deployment-grade generator"
            ),
        },
        "parameters": {
            "seeds": args.seeds,
            "probes": args.probes,
            "attacks": list(tests),
            "benign_max_frames": args.benign_max_frames,
            "n_real_train": n_train,
            "n_real_holdout": len(holdout_ts),
            "n_synthetic": n_synthetic,
            "attack_frame_cap": args.attack_frame_cap,
            "block_size": args.block_size,
        },
        "records": records,
        "summary": summary,
        "elapsed_s": round(time_module.time() - started, 2),
    }
    output.write_text(json.dumps(clean_json(result), indent=2), encoding="utf-8")
    print(f"\nSaved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
