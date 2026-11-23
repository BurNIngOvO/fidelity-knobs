# Code and result provenance

This checkout uses the `2026-10-31-C01-C10-fixed-schema3` implementation and
portable publication adapters. The paper-to-code map records the paper methods,
protocol settings and identities. Newly fitted models have new producer and
input identities in their schema-3 manifests.

The default checkout retains the inputs for matched-control parity, TSTR
eligibility, and selected figure, endpoint and eligibility calculations.
Their original bytes are listed in `provenance/reference_results_manifest.json`.

The complete [archived checkout](https://github.com/BurNIngOvO/fidelity-knobs/tree/5278df8e6feab91f81d3c0c07af210fa0a54c25b) preserves
the full historical scalar results, checkpoints, protocol snapshots and audit
sources. See [Reproduction](docs/REPRODUCE.md#1-checkout-verification-and-historical-replay)
for its exact commit and archive SHA-256. The preserved historical outputs retain
their producer identities and four-decimal main-grid AUC precision.

Raw recordings are obtained separately from the upstream sources listed in
[DATA.md](docs/DATA.md). Fitted models and complete frame-level score arrays are
outside this artifact. Historical runtime values describe their recorded
workloads and machines.

Run `python -B scripts/verify_release.py` to check the current release and the
retained references against their manifests.
