# Code and result provenance

This release is based on the verified `2026-10-31-C01-C10-fixed-schema3`
main-framework code. Portable publication adapters and transport changes are
recorded in the release manifest; they do not relabel old experimental outputs
as fresh results of this release.

## Two separate uses

1. **Read the included scalar references.** The archived main-grid AUCs use four
   decimal places. `scripts/reproduce_reference.py` recomputes analyses from
   those values and records its commands in a new run. This requires no raw CAN
   datasets, model checkpoints or raw-score arrays.
2. **Run a new experiment.** `src/reproduce.py` reads raw datasets supplied by
   the user and creates new models/results under a new run directory. Manifest
   schema 3 binds producer code, parsed inputs, labels, RNG profile contents and
   environment. It refuses incompatible or legacy schema-2 checkpoint reuse.

Main-grid initial/later seeds historically used different operator RNG
conventions. The reconstruction profile explicitly records recovered rules and
evidence status; it is not evidence that every missing historical model or
score vector has been recovered. New experiments may choose an explicit
current RNG profile and must retain their new provenance.

## What is included

- Own core and supplementary implementation, protocol configurations, and tests.
- Small historical scalar grids/checkpoints and selected analysis inputs. Their
  exact bytes are listed in `provenance/reference_results_manifest.json`.
- Portable supervised ROAD adapters, a frozen historical knob dependency for
  that separate protocol, and a pinned upstream model fetch specification.
- A component-to-code map covering the paper's methods and runtime analyses.

Original absolute paths inside historical scalar metadata are provenance
locators, not required installation locations. Runtime commands use explicit or
repository-relative paths. The public code map distinguishes frozen producers,
current corrected code and portable adaptations.

## What is not inferred or redistributed

Raw CAN recordings, complete fitted-model states and complete score/error arrays
are external. The original code backup, full experimental evidence and paper
sources are retained by the authors at their original locations. They are not
silently overwritten or folded into this code release.

Published runtime measurements remain attached to their recorded historical
workloads and producers. Running a portable cost entry point creates a new
measurement; it does not promise identical wall-clock time or memory.

The complete source/reference byte inventory is
`provenance/release_manifest.json`. Run `python scripts/verify_release.py` before
using the snapshot. This check establishes file identity; it is not a claim that
the entire real-data training pipeline was rerun during release preparation.
