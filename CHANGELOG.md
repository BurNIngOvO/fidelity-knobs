# Changelog

## 2026-11-20 — Lean publication checkout

The default checkout contains the experiment source, tests, live configurations,
and reference inputs used directly by the documented commands. Historical
outputs and retired audit utilities are available at the earlier archived
commit documented in [PROVENANCE.md](PROVENANCE.md).

## 2026-11-20 — GitHub publication snapshot

- Use Node 24 versions of the GitHub Actions in both validation jobs.
- Exclude the browser QA script that depended on the preparation workstation.

The research implementation, test sources, and frozen results match the 31 October package byte for byte.

## 2026-10-31 — final GitHub publication package

This package contains the audited implementation and selected scalar references. Historical results retain their producer identities; preparation did not retrain the full experimental matrix.

- Route fresh pipelines and figures through explicitly generated inputs without silent archived-result fallback.
- Use portable dataset/output roots and propagate them to child processes and auxiliary runners.
- Upgrade primary manifests to schema 3, binding source, effective RNG profiles, input/label identities, and environment; prevent stale destination/per-seed checkpoint reuse.
- Correct the SequenceIDS unseen floor when all seen-transition scores are nonpositive, preserving ordinary positive-score behavior.
- Reject malformed/non-finite statistical inputs and diagnose incomplete DR curves.
- Reject contradictory checkpoint duplicates, including full-precision values.
- Reject non-finite model scores by default; retain explicit legacy mapping for named archive replay.
- Validate finite/nondecreasing timestamp seconds, aligned arrays, and benign labels without silently sorting or relabelling.
- State Python >=3.11 for the pinned numerical environment.
- Fail explicitly for unfitted/too-short LSTM scoring, retaining supported long-sequence behavior.
- Separate primary interval labels from supervised ROAD exact-match/window labels.
- Separate main/deep/R8 PyTorch 2.10.0 and R7 PyTorch 2.7.1 environments.

Historical schema-2 records remain available for read-only assembly and comparison; they are not resumed as schema-3 results or retroactively assigned a new producer.
