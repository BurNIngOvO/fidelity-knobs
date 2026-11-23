# Paper-specific research drivers

`src/` is the verified fixed implementation. Files under `original/` include
historical research sources and extracted scientific workers, with identities in
`provenance/paper_source_snapshots.json`. They are evidence of the actual
algorithm/protocol composition; they do not claim the historical producer was
the same as the released fixed implementation. Do not execute historical
controllers or scripts with author-local paths directly.

- `eligibility/reproduce_thresholds.py`: portable scalar-AUC eligibility and
  target/off-target/DR arithmetic, explicit `--inputs` and `--out`.
- `endpoint_groups/reproduce.py`: unchanged endpoint arithmetic run on
  explicitly supplied CSVs in a new directory.
- `scalability/run.py`: plans the 27-trial workload by default; `--execute`
  performs new measurements using the fixed released probes. Raw data are
  required; old seconds and RSS are not promised to repeat.
- `supervised_cost/leaf.py`: standalone fit/score measurement leaf, explicit
  data/output/model/seed, no project-state or manuscript controller.
- `score_construction/original/`: the actual seed-42 seam adapters, score masks,
  ties and default-pair decomposition scientific ASTs. Private replay/task and
  manuscript orchestration is excluded. `analyze_arrays.py` audits explicitly
  supplied NPZ arrays without loading a model.
- `paper_figures/package2.py` and `package3.py`: recovered actual current
  combined-layout plotting ASTs, with small scalar CSV/JSON references. The
  original producers' three PDFs equal the current manuscript files; the new
  renderer records its own identity and does not promise byte equality.
The independent historical statistical audits and protocol snapshots are in
the [archived checkout](../docs/REPRODUCE.md#1-checkout-verification-and-historical-replay).

Use `scripts/reproduce_paper_analysis.py --help` for non-training arithmetic.
See `docs/PAPER_CODE_MAP.md` for the current manuscript mapping and limits.
