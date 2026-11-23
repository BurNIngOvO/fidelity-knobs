# Reproduction entry points

Run from the repository root after [installation](INSTALL.md) and [data configuration](DATA.md). Use a new output directory for each execution. These are executable entry points; preparing the release did not run the full raw-data matrix.

## 1. Checkout verification and historical replay

```bash
python -B scripts/verify_release.py
```

The default checkout keeps the code, live configuration, and the reference
inputs used by the controls and selected figure and table commands below. The
complete set of historical scalar grids, generated results and audit scripts
is preserved in [the archived checkout](https://github.com/BurNIngOvO/fidelity-knobs/tree/5278df8e6feab91f81d3c0c07af210fa0a54c25b).
To use it alongside the current checkout, run the following from the current
repository root:

```bash
git worktree add --detach ../fidelity-knobs-historical 5278df8e6feab91f81d3c0c07af210fa0a54c25b
cd ../fidelity-knobs-historical
python -B scripts/verify_release.py
python -B scripts/reproduce_reference.py --plan
```

In that archived checkout, omit `--plan` to recompute the seven historical
scalar analyses. They use stored AUCs without fitting detectors. That snapshot
is also preserved as `Fidelity_Knobs_GitHub_release_2026-11-20.zip` with SHA-256 `453b9a40027d98c3b972bb5f702824f87348de0aefe1a5e31c3bfab8acc34506`.

## 2. Fresh primary pipeline

Inspect exact commands before execution:

```bash
python -B src/reproduce.py all --plan --run-dir outputs/runs/primary_fresh
```

With all three raw corpora configured, execute by omitting `--plan`:

```bash
python -B src/reproduce.py all --run-dir outputs/runs/primary_fresh
```

The orchestrator runs discovery/examination, separate Step2 references, primary ten-probe Step3 grids, interaction exports, and primary DR/figure generation. Analyses read results from this fresh run without silent archive substitution. The output directory must not already exist. One-dataset plans skip analyses requiring all three datasets:

```bash
python -B src/reproduce.py car_hacking --plan --run-dir outputs/runs/ch_fresh
bash reproduce.sh all --plan
```

The default `reconstruction` RNG profile selects registered historical rules per cell, retaining verified/inferred distinctions. `--rng-profile current` selects a uniformly current convention, defining a different producer protocol that need not match the archive. `--parallel-seeds` enables concurrent fits when resources permit.

A focused primary run exposes its complete grid explicitly:

```bash
python -B src/run.py --dataset car_hacking --step 3 --v4 --mode fresh --knobs 1 2 4 5 --levels 0.0 0.25 0.5 0.75 1.0 --seeds 42 123 456 789 1024 2048 3333 4096 5555 7777 --rng-profile reconstruction --run-dir outputs/runs/ch_primary
```

Main grids use ten seeds for Car-Hacking/CAN-MIRGU and five for ROAD. K3 is applied only to CAN-MIRGU/ROAD. Follow-ups use their own configured seed lists.

## 3. Resume, compare, and assemble

New primary runs write schema-3 manifests binding producer source, effective RNG content, raw/parsed input identity, labels, preprocessing, probes, and environment. Resume requires these identities to match; both source and destination checkpoints are checked before reuse.

```bash
python -B src/run.py --dataset car_hacking --step 3 --v4 --mode resume --resume-from outputs/runs/ch_primary --run-dir outputs/runs/ch_primary --rng-profile reconstruction
```

For the original schema-2 checkpoint assembly and fresh comparisons against the full shipped historical grids, use the archived checkout in Section 1. For assembling or comparing a new run, specify its own output directory:

```bash
python -B src/run.py --dataset car_hacking --step 3 --v4 --mode assemble --resume-from outputs/runs/ch_primary --run-dir outputs/runs/ch_assembly
python -B src/run.py --dataset car_hacking --step 3 --v4 --mode fresh --compare-to outputs/runs/ch_primary --rng-profile reconstruction --run-dir outputs/runs/ch_fresh_comparison
```

Assembly reads checkpoint records without fitting. Fresh comparison needs raw data and performs new fits; its replay report records differences. Numerical agreement does not replace producer/model identity. Auxiliary campaigns have separate freeze/checkpoint contracts; the primary schema-3 contract does not cover every auxiliary file.

## 4. Matched duration, joint, and precision controls

[control_config.json](../src/step3/revision_followup/control_config.json) defines datasets, probes, levels, and seeds. These commands fit their own paired original and changed conditions:

```bash
python -B src/step3/revision_followup/controls.py --stage duration --output outputs/runs/matched_controls/02_duration
python -B src/step3/revision_followup/controls.py --stage interaction --output outputs/runs/matched_controls/03_interaction
```

Matched controls use the retained frozen baseline checkpoints for their required parity checks. Precision controls read a completed duration campaign. Supply the root containing `02_duration/` to keep references within the intended run:

```bash
python -B src/step3/revision_followup/precision_controls.py --root outputs/runs/matched_controls --output outputs/runs/relative_precision
```

Duration restoration rescales intervals and does not independently identify a causal duration effect. Follow-up references, archived main-grid references, and RNG profiles remain separate.

## 5. Training-record omissions

Set `PYTHONPATH=src` in the current shell as shown in [INSTALL.md](INSTALL.md):

```bash
python -B -m step3.availability.run --config src/step3/availability/config.json --output outputs/runs/omission_fresh --workers 1
```

The config defines matched random/per-ID contiguous omissions, levels, probes, and seeds. Both modes protect each ID's first/last occurrence and retain equal counts and spans; features are recomputed after deletion. Test membership/labels remain unchanged. Larger worker counts run independent trials concurrently.

## 6. Normal-only deep probes

Install `requirements-deep.txt` in the main environment. Model keys are `lstm` (LSTM-AE), `transformer` (Transformer-AE), and `transformer_nf` (causal next-frame Transformer). Run original-data pilots for each model/dataset pair using three seeds:

```bash
python -B src/step3/run_deep_probe_ablation.py --model lstm --dataset car_hacking --pilot --seeds 42 123 456 --sampling windows --rng-profile reconstruction --out-dir outputs/runs/deep_pilot/lstm/car_hacking
```

Repeat other model/dataset keys in separate directories. `viable_campaign` uses the 0.55 mean-AUC screen; the legacy `floor_effect` field uses a separate 0.60 diagnostic, not the campaign admission rule. Archived full normal-only grids cover eligible Car-Hacking pairs; CAN-MIRGU/ROAD remain below-threshold pilot results.

For an eligible pair, request the full grid explicitly; the runner's small defaults are not the complete manuscript protocol:

```bash
python -B src/step3/run_deep_probe_ablation.py --model lstm --dataset car_hacking --knobs 1 2 4 5 --levels 0.0 0.25 0.5 0.75 1.0 --seeds 42 123 456 789 1024 2048 3333 4096 5555 7777 --sampling windows --rng-profile reconstruction --out-dir outputs/runs/deep_grid/lstm/car_hacking
```

Repeat eligible model keys in separate directories. `--sampling frames` is historical compatibility behavior, not contiguous-window sampling. Published deep scores use training-error normalization and clipping to [0,1]; raw-error scoring is a separate `return_raw=True` diagnostic. These examples do not certify bitwise GPU equality.

## 7. Supervised ROAD R7/R8

Follow the full [ROAD guide](../external/road_transformer/README.md). The shared pure-data step creates a new prepared directory:

```bash
python -B external/road_transformer/scripts/road_data.py prepare --road-root data/road --output-dir outputs/runs/road_prepared
```

R7 uses Python 3.11.16/PyTorch 2.7.1. Its upstream model tree is fetched at a fixed identity rather than redistributed here; the external guide gives fetch, preparation, training, and summary commands.

R8 uses this repository's StatGraph-inspired implementation in the main PyTorch 2.10.0 environment. Its NumPy reader shares prepared membership but does not require the R7 model vendor tree:

```bash
python -B -m step3.statgraph.run --config src/step3/statgraph/config.json --data outputs/runs/road_prepared/road_development.npz --output outputs/runs/statgraph_fresh
```

R7 perturbs originally benign training runs with K1–K5; R8 omits matched training records in fixed windows. Validation/test membership and exact-match labels stay fixed. These supervised window-level results are descriptive comparisons with the normal-only frame-level grid.

## 8. Endpoint/eligibility arithmetic and runtime measurements

The paper-analysis wrapper can plan targeted calculations from the included scalar CSVs:

```bash
python -B scripts/reproduce_paper_analysis.py eligibility --output outputs/runs/eligibility_review
python -B scripts/reproduce_paper_analysis.py endpoint-groups --output outputs/runs/endpoint_review
```

These commands default to a plan; add `--execute` for arithmetic without model fitting. Explicit `--inputs` selects a different scalar population. For a DR calculation on new results, use its `dr` mode with explicit `--results DATASET=PATH` mappings. Historical model-score identities retain the boundaries in [PAPER_CODE_MAP.md](PAPER_CODE_MAP.md).

The actual combined-layout exporters for the two K1 figures and the DR comparison figure were recovered separately from the generic plotting modules. These commands render their included scalar references directly, without model fitting:

```bash
python -B experiments/paper_figures/package2.py --output outputs/runs/paper_pkg2_new
python -B experiments/paper_figures/package3.py --output outputs/runs/paper_pkg3_new
```

Each output directory must be new. `package2.py` writes `pkg2_k1_footprint.pdf` and `pkg2_k1_duration_controls.pdf`; `package3.py` writes `pkg3_dr_definition.pdf`, alongside PNGs and input receipts. Override `--diagnostics`/`--controls` or `--input` to choose another scalar population. The original producer PDFs match the current manuscript files; extracted plotting statements are unchanged. Rendering on another environment can change fonts, pixels, and PDF bytes, so those identities are not promised by these export commands.

The final three-panel training-record completeness exporter was also recovered. It reads the bundled original mean-AUC/sample-SD CSV directly, without fitting or recomputing scores:

```bash
python -B experiments/paper_figures/training_record_completeness.py --summary reference_results/paper_figures/combined_mean_auc.csv --out-dir outputs/runs/training_completeness_new
```

It writes `training_record_completeness.pdf`, PNG and a receipt containing every plotted mean, sample SD and seed count. The output directory must be new. The original producer PDF is byte-identical to ZIP5; a new render retains its plotting statements/style but does not promise identical PDF bytes or pixels on another environment.

Runtime drivers likewise default to planning:

```bash
python -B experiments/scalability/run.py --output outputs/runs/scalability_new
python -B experiments/supervised_cost/leaf.py --model gcn --seed 1 --phase fit --prepared-input outputs/runs/road_prepared/road_development.npz --output outputs/runs/road_cost_new
```

Adding `--execute` performs actual measurements and, for a fit phase, trains a model. Use the main deep/R8 environment for `gcn` and the separate R7 environment for `transformer`. Scoring measurements require that leaf's preceding fit receipt/checkpoint. These are new measurements with explicit source and hardware identities; old elapsed-time/RSS observations are not promised to repeat. See the experiment directories and paper map for the complete workload and provenance boundaries.

## Completion and evidence

A fresh `pipeline_manifest.json` lists completed stages and generated output hashes. Failed scoring must not produce a completed primary checkpoint cell. Input contract violations, contradictory duplicates, incomplete curves, and incompatible resume identities fail or receive explicit exclusion diagnostics.

Preserve producer manifests/freezes, configurations, input identities, models, scores, and derived tables for new scientific runs. A package hash check, a scalar match, and a newly trained model establish different evidence.
