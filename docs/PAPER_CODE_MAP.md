# Current paper → code and protocol map

This map was checked against the archived manuscript snapshot ZIP5 (ZIP SHA-256 `bd0f2ffdf7270c0274a3334cc4ac4d19fc2ae39a53ecb4b190bec600bc8ccf00`). Section references and figure comparisons below refer to that snapshot. [Published article on IEEE Xplore](https://ieeexplore.ieee.org/document/11821075).

**Two identities remain separate:** `src/` is the verified fixed release. Frozen scalar references and preserved scientific ASTs document historical producers. Their presence does not assert every historical fitted state or frame score came from the fixed code.

R1–R9 follow the historical campaign vocabulary. R10 labels the separate supervised-cost leaf in this release map; the old inventory did not contain a campaign named R10.

| Group | Current paper component | Implementation and settings | Seeds / unit |
|---|---|---|---|
| R1 | Primary five-knob / ten-probe grid | [src/run.py](../src/run.py)<br>[src/step3/main.py](../src/step3/main.py)<br>[src/step3/knobs.py](../src/step3/knobs.py)<br>[src/step2/main.py](../src/step2/main.py)<br>[src/step3/rng.py](../src/step3/rng.py)<br>[src/step3/manifest.py](../src/step3/manifest.py)<br>[configs/rng_reconstruction_2026-09.json](../configs/rng_reconstruction_2026-09.json)<br>[src/step3/constants.py](../src/step3/constants.py) | {'car_hacking': [42, 123, 456, 789, 1024, 2048, 3333, 4096, 5555, 7777], 'mirgu': [42, 123, 456, 789, 1024, 2048, 3333, 4096, 5555, 7777], 'road': [42, 123, 456, 789, 1024]}<br>Primary grid: frame ROC-AUC; CH supplied T/R frame labels; MIRGU/ROAD inclusive metadata-active intervals. Benign holdout negative. Equal attack-file AUC mean within seed, then seed statistics. |
| R2 | Fine-level tolerance sweep | [src/step3/run_fine_level_sweep.py](../src/step3/run_fine_level_sweep.py)<br>[src/step3/compute_fidelity_envelopes.py](../src/step3/compute_fidelity_envelopes.py)<br>[src/step3/revision_followup/reanalysis.py](../src/step3/revision_followup/reanalysis.py) | [42, 123, 456, 789, 1024]<br>Primary grid: frame ROC-AUC; CH supplied T/R frame labels; MIRGU/ROAD inclusive metadata-active intervals. Benign holdout negative. Equal attack-file AUC mean within seed, then seed statistics. |
| R3 | Matched duration / precision controls | [src/step3/revision_followup/controls.py](../src/step3/revision_followup/controls.py)<br>[src/step3/revision_followup/precision_controls.py](../src/step3/revision_followup/precision_controls.py)<br>[src/step3/revision_followup/verify_controls.py](../src/step3/revision_followup/verify_controls.py)<br>[src/step3/revision_followup/plot_controls.py](../src/step3/revision_followup/plot_controls.py)<br>[src/step3/revision_followup/plot_precision.py](../src/step3/revision_followup/plot_precision.py)<br>[src/step3/revision_followup/control_config.json](../src/step3/revision_followup/control_config.json) | {'car_hacking': [42, 123, 456, 789, 1024, 2048, 3333, 4096, 5555, 7777], 'mirgu': [42, 123, 456, 789, 1024, 2048, 3333, 4096, 5555, 7777], 'road': [42, 123, 456, 789, 1024]}<br>Primary grid: frame ROC-AUC; CH supplied T/R frame labels; MIRGU/ROAD inclusive metadata-active intervals. Benign holdout negative. Equal attack-file AUC mean within seed, then seed statistics. |
| R4 | Matched interactions and separate legacy joint grid | [src/step3/revision_followup/controls.py](../src/step3/revision_followup/controls.py)<br>[src/step3/revision_followup/control_tables.py](../src/step3/revision_followup/control_tables.py)<br>[src/step3/run_knob_interaction.py](../src/step3/run_knob_interaction.py)<br>[src/step3/compute_significance_grid.py](../src/step3/compute_significance_grid.py)<br>[src/step3/revision_followup/control_config.json](../src/step3/revision_followup/control_config.json) | [42, 123, 456, 789, 1024, 2048, 3333, 4096, 5555, 7777]<br>Primary grid: frame ROC-AUC; CH supplied T/R frame labels; MIRGU/ROAD inclusive metadata-active intervals. Benign holdout negative. Equal attack-file AUC mean within seed, then seed statistics. |
| R5 | Primary training-record omission | [src/step3/availability/transform.py](../src/step3/availability/transform.py)<br>[src/step3/availability/run.py](../src/step3/availability/run.py)<br>[src/step3/availability/report.py](../src/step3/availability/report.py)<br>[src/step3/availability/config.json](../src/step3/availability/config.json) | [42, 123, 456, 789, 1024, 2048, 3333, 4096, 5555, 7777]<br>Primary grid: frame ROC-AUC; CH supplied T/R frame labels; MIRGU/ROAD inclusive metadata-active intervals. Benign holdout negative. Equal attack-file AUC mean within seed, then seed statistics. |
| R6 | Normal-only learned sequence probes | [src/step2/lstm_ids.py](../src/step2/lstm_ids.py)<br>[src/step2/transformer_ids.py](../src/step2/transformer_ids.py)<br>[src/step3/run_deep_probe_ablation.py](../src/step3/run_deep_probe_ablation.py)<br>[src/step3/run_deep_probe_campaign.py](../src/step3/run_deep_probe_campaign.py)<br>[requirements-deep.txt](../requirements-deep.txt) | {'pilot': [42, 123, 456], 'eligible_grid': [42, 123, 456, 789, 1024, 2048, 3333, 4096, 5555, 7777]}<br>Primary grid: frame ROC-AUC; CH supplied T/R frame labels; MIRGU/ROAD inclusive metadata-active intervals. Benign holdout negative. Equal attack-file AUC mean within seed, then seed statistics. |
| R7 | Supervised ROAD CAN-AE-Transformer adaptation | [external/road_transformer/scripts/road_data.py](../external/road_transformer/scripts/road_data.py)<br>[external/road_transformer/scripts/run_pilot.py](../external/road_transformer/scripts/run_pilot.py)<br>[external/road_transformer/scripts/run_road_knobs.py](../external/road_transformer/scripts/run_road_knobs.py)<br>[external/road_transformer/scripts/baseline.py](../external/road_transformer/scripts/baseline.py)<br>[external/road_transformer/configs/road_pilot_v1.json](../external/road_transformer/configs/road_pilot_v1.json)<br>[external/road_transformer/configs/road_knobs_2026-09-07.json](../external/road_transformer/configs/road_knobs_2026-09-07.json) | [1, 2, 3]<br>Suffix1/2/3 capture-separated train/validation/test, label-blind W15/S15; frame labels match metadata time+ID+payload, any injected frame makes window positive; score=1-P(normal). |
| R8 | StatGraph-inspired supervised omission | [src/step3/statgraph/data.py](../src/step3/statgraph/data.py)<br>[src/step3/statgraph/model.py](../src/step3/statgraph/model.py)<br>[src/step3/statgraph/run.py](../src/step3/statgraph/run.py)<br>[src/step3/statgraph/report.py](../src/step3/statgraph/report.py)<br>[src/step3/statgraph/config.json](../src/step3/statgraph/config.json) | [1, 2, 3]<br>Same ROAD capture split; six node classes, per-window max retained-node anomaly score. Report pooled-window and capture-macro AUC separately. |
| R9 | Input-size workload and archived aggregate runtime | [experiments/scalability/run.py](../experiments/scalability/run.py)<br>[experiments/scalability/benchmark.py](../experiments/scalability/benchmark.py)<br>[experiments/scalability/original/benchmark.py](https://github.com/BurNIngOvO/fidelity-knobs/blob/5278df8e6feab91f81d3c0c07af210fa0a54c25b/experiments/scalability/original/benchmark.py)<br>[experiments/scalability/original/report.py](https://github.com/BurNIngOvO/fidelity-knobs/blob/5278df8e6feab91f81d3c0c07af210fa0a54c25b/experiments/scalability/original/report.py)<br>[src/step3/measure_runtime.py](../src/step3/measure_runtime.py) | [42]<br>Cost only: fit and score the same benign prefixes of 50000/200000/791096 frames; no detection metric. Sample process RSS every10ms plus boundaries. |
| R10 | Supervised ROAD fit/score measurement leaf | [experiments/supervised_cost/leaf.py](../experiments/supervised_cost/leaf.py)<br>[experiments/supervised_cost/original/cost_runner.py](../experiments/supervised_cost/original/cost_runner.py)<br>[external/road_transformer/configs/road_pilot_v1.json](../external/road_transformer/configs/road_pilot_v1.json)<br>[src/step3/statgraph/config.json](../src/step3/statgraph/config.json) | [1, 2, 3]<br>Supervised W15 cases: fixed 10000/5000/8882 train/val/test windows; phase timing includes production preprocessing and inference/training, excludes input disk reads/import/device init. |

## R1 · Primary five-knob / ten-probe grid

**RNG:** Explicit reconstruction profile for archived conventions; K1 initial/later seeds differ historically. Current or legacy are separate named protocols, never silently interchangeable.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.
**Outputs:** new run/step3_checkpoint.jsonl; new run/step3_results.json; run_manifest.json

**Boundary:** Released fixed source is a new code identity. Bundled frozen AUCs are reference inputs; no all-cell historical model/score bitwise parity claim.

## R2 · Fine-level tolerance sweep

**RNG:** Original fine sweep uses named legacy level-key convention; full-grid anchors are distinct inputs.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.; Fine-sweep scalar records and main-grid anchors for analysis
**Outputs:** fine_sweep_checkpoint.jsonl; fine_sweep_results.json; tolerance analysis

**Boundary:** Fine levels .05/.10/.15/.20 use five seeds, not the main ten; changed grids and seeds do not isolate resolution alone.

## R3 · Matched duration / precision controls

**RNG:** Matched fresh references and reset knob streams; relative versus absolute-origin timestamp construction retained as separate conditions.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.
**Outputs:** duration checkpoints; precision checkpoints; all_control_contrasts.csv; pkg2 figures

**Boundary:** Reference is the same follow-up original condition, not main-grid AUC0. Restoration rescales intervals and does not identify an isolated duration mechanism.

## R4 · Matched interactions and separate legacy joint grid

**RNG:** Per knob/seed/level stream reset in matched two-order controls. The separate ten-probe joint campaign keeps its own producer/profile.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.
**Outputs:** interaction checkpoint; all_interaction_contrasts.csv; pkg5 interaction summary

**Boundary:** CH K1+K4 and MIRGU K1+K3 at .5/1, fresh paired references; do not substitute old unmatched joint-grid cells.

## R5 · Primary training-record omission

**RNG:** Per-ID matched random/contiguous masks; each seed pairs with the same-follow-up original, including ten ROAD seeds.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.
**Outputs:** per-dataset omission checkpoint/results; training_record_completeness figure; combined contrasts

**Boundary:** Random and contiguous deletion preserve equal per-ID counts/endpoints, not full interval distribution or local window composition. No DR target.

## R6 · Normal-only learned sequence probes

**RNG:** Named knob RNG; each fit learns feature/error normalisation. Corrected contiguous-window sampling, W32/train stride16/score stride4.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.; Pinned main deep environment
**Outputs:** pilot results; eligible deep-probe grid; raw/normalised/clipped scoring diagnostics

**Boundary:** Pilot eligibility >=.55; grids cover eligible CH cases. Clipped scores and raw-error diagnostics are separate; legacy frame-sampling pilot is not the current protocol.

## R7 · Supervised ROAD CAN-AE-Transformer adaptation

**RNG:** Independent supervised seeds and historically frozen knobs; upstream fixed commit fetched/hash checked separately.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.; Separate Python3.11.16 / torch2.7.1+cu128 / NumPy1.26.4 environment; Fixed upstream source fetched under its own terms
**Outputs:** prepared ROAD NPZ+identity sidecar; per-seed supervised knob results

**Boundary:** Six observed labels with seven output nodes; 12 epochs and validation selection. Adaptation rather than exact author metric reproduction; see external README.

## R8 · StatGraph-inspired supervised omission

**RNG:** Independent model/omission seeds, preserved original window memberships; graph rebuilt after benign-record deletion.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.; R7 prepared capture/metadata input sidecar; Main deep environment
**Outputs:** graph omission checkpoints/results; pooled and capture-macro summaries

**Boundary:** Independent concise PyTorch adaptation, not copied upstream graph model; no torch-geometric required. Three descriptive seeds, separate from normal-only main grid.

## R9 · Input-size workload and archived aggregate runtime

**RNG:** Three fresh processes per probe/size, shuffled order Random(20261003), one computational thread.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.; Optional original availability FREEZE identity file
**Outputs:** 27 trial records; 18 phase summaries; source/input/environment hashes

**Boundary:** Portable driver uses released fixed source and is a new producer. Historical 33 two-repeat runtime aggregates lack raw-repeat/source hashes; no retroactive source identity or old-second equality claim.

## R10 · Supervised ROAD fit/score measurement leaf

**RNG:** One explicit model/seed/phase per call; historical selected training AST unchanged. One warmup then three technical score passes per fitted state.

**Inputs:** Raw corpora downloaded from their original sources; explicit --data-root / FIDELITY_DATA_DIR, with per-dataset FIDELITY_*_DATA_ROOT overrides; not redistributed.; Prepared ROAD NPZ+sidecar; Model-specific R7 or R8 pinned GPU environment
**Outputs:** fit/score environment+cost receipts; sampled RSS/CUDA peaks; model/score identities in supplied new output root

**Boundary:** R10 is this release map grouping, not an invented ID in the older R1-R9 campaign inventory. Only scientific ASTs copied; private queue/state/manuscript controller excluded. New portable measurement producer.

## Analysis and diagnostic closures

| Group | Purpose | Actual code |
|---|---|---|
| A1 | DR / endpoint groups / eligibility sensitivity | [src/step3/compute_v4_dr.py](../src/step3/compute_v4_dr.py)<br>[experiments/eligibility/reproduce_thresholds.py](../experiments/eligibility/reproduce_thresholds.py)<br>[experiments/endpoint_groups/reproduce.py](../experiments/endpoint_groups/reproduce.py) |
| | Per-seed attack macro, absolute response within seed, fixed observed baseline screen; original/group-normalised/max/endpoint kept distinct. | |
| A2 | Source-specific statistics and full-score arithmetic | [experiments/source_selected_statistics/original/fresh_main_stats.py](https://github.com/BurNIngOvO/fidelity-knobs/blob/5278df8e6feab91f81d3c0c07af210fa0a54c25b/experiments/source_selected_statistics/original/fresh_main_stats.py)<br>[experiments/source_selected_statistics/original/fresh_deep_stats.py](https://github.com/BurNIngOvO/fidelity-knobs/blob/5278df8e6feab91f81d3c0c07af210fa0a54c25b/experiments/source_selected_statistics/original/fresh_deep_stats.py)<br>[experiments/source_selected_statistics/original/recompute_followups.py](https://github.com/BurNIngOvO/fidelity-knobs/blob/5278df8e6feab91f81d3c0c07af210fa0a54c25b/experiments/source_selected_statistics/original/recompute_followups.py)<br>[experiments/source_selected_statistics/original/independent_recompute.py](https://github.com/BurNIngOvO/fidelity-knobs/blob/5278df8e6feab91f81d3c0c07af210fa0a54c25b/experiments/source_selected_statistics/original/independent_recompute.py)<br>[experiments/source_selected_statistics/original/verify_followup_full_scores.py](https://github.com/BurNIngOvO/fidelity-knobs/blob/5278df8e6feab91f81d3c0c07af210fa0a54c25b/experiments/source_selected_statistics/original/verify_followup_full_scores.py) |
| | Historical independent audit producer sources; original completeness families and input schemas remain explicit. Full external score arrays are not included. | |
| A3 | Seam/default/clipping diagnostics | [experiments/score_construction/original/seam_adapters.py](../experiments/score_construction/original/seam_adapters.py)<br>[experiments/score_construction/original/score_metrics.py](../experiments/score_construction/original/score_metrics.py)<br>[experiments/score_construction/original/default_decomposition.py](../experiments/score_construction/original/default_decomposition.py)<br>[experiments/score_construction/analyze_arrays.py](../experiments/score_construction/analyze_arrays.py) |
| | Same fitted state/task and common-support masks. Selected seed42 reconstruction does not establish all-seed/historical state identity. | |
| A4 | Predictive validation and tolerance intervals | [src/step3/compute_predictive_validation.py](../src/step3/compute_predictive_validation.py)<br>[src/step3/compute_fidelity_envelopes.py](../src/step3/compute_fidelity_envelopes.py)<br>[src/step3/revision_followup/reanalysis.py](../src/step3/revision_followup/reanalysis.py) |
| | Held-out probe identity, separate zero/median baseline; initial acceptable interval, later reentry explicit; no recovered unrounded precision. | |

## Figures and tables directly included by ZIP5

| Kind | Manuscript file | Producer / implementation |
|---|---|---|
| figure | `fig2_feature_masking_k1.pdf` | [src/step3/paper_figures_2026_09.py](../src/step3/paper_figures_2026_09.py)<br>named producer |
| figure | `pkg2_k1_footprint.pdf` | [experiments/paper_figures/package2.py](../experiments/paper_figures/package2.py)<br>[src/step3/revision_followup/plot_controls.py](../src/step3/revision_followup/plot_controls.py)<br>[src/step3/revision_followup/plot_precision.py](../src/step3/revision_followup/plot_precision.py)<br>actual original-producer PDF equals ZIP5; extracted plotting AST unchanged; new renderer does not promise PDF bytes |
| figure | `pkg2_k1_duration_controls.pdf` | [experiments/paper_figures/package2.py](../experiments/paper_figures/package2.py)<br>[src/step3/revision_followup/plot_controls.py](../src/step3/revision_followup/plot_controls.py)<br>[src/step3/revision_followup/plot_precision.py](../src/step3/revision_followup/plot_precision.py)<br>actual original-producer PDF equals ZIP5; extracted plotting AST unchanged; new renderer does not promise PDF bytes |
| figure | `fig5_k2_frequency_cross_dataset.pdf` | [src/step3/paper_figures_2026_09.py](../src/step3/paper_figures_2026_09.py)<br>named producer |
| figure | `fig3_payload_spectrum_k4.pdf` | [src/step3/paper_figures_2026_09.py](../src/step3/paper_figures_2026_09.py)<br>named producer |
| figure | `fig4_category_confound_k4.pdf` | [src/step3/paper_figures_2026_09.py](../src/step3/paper_figures_2026_09.py)<br>named producer |
| figure | `training_record_completeness.pdf` | [experiments/paper_figures/training_record_completeness.py](../experiments/paper_figures/training_record_completeness.py)<br>[src/step3/availability/report.py](../src/step3/availability/report.py)<br>actual original-producer PDF equals ZIP5; recovered three-panel plot/rc; unused trial-CSV read removed; no new PDF byte/pixel equality claim |
| figure | `fig6_road_paradox.pdf` | [src/step3/paper_figures_2026_09.py](../src/step3/paper_figures_2026_09.py)<br>named producer |
| figure | `pkg3_dr_definition.pdf` | [experiments/paper_figures/package3.py](../experiments/paper_figures/package3.py)<br>[src/step3/revision_followup/plot_reanalysis.py](../src/step3/revision_followup/plot_reanalysis.py)<br>actual original-producer PDF equals ZIP5; extracted plotting AST unchanged; new renderer does not promise PDF bytes |
| table | `tables/knob_validation_table` | [src/step3/compute_knob_validation.py](../src/step3/compute_knob_validation.py) |
| table | `tables/ids_probes_table` | [src/step2/main.py](../src/step2/main.py) |
| table | `tables/v4_baseline_auc0_table` | [src/step3/gen_v4_summary_table.py](../src/step3/gen_v4_summary_table.py)<br>[src/step3/data_utils.py](../src/step3/data_utils.py) |
| table | `tables/v4_cross_dataset_summary` | [src/step3/gen_v4_summary_table.py](../src/step3/gen_v4_summary_table.py) |
| table | `tables/pkg5_interaction_summary` | [src/step3/revision_followup/control_tables.py](../src/step3/revision_followup/control_tables.py) |

The IDS description table is authored documentation tied to probe implementations; it is not an unprovided numerical experiment. Supplementary PDF/source-version identity remains distinct from the older full supplementary evidence tree.

## Running arithmetic and new workloads

For eligibility and endpoint arithmetic use `scripts/reproduce_paper_analysis.py`. Full historical replay, including `scripts/reproduce_reference.py`, runs from the [archived checkout](REPRODUCE.md#1-checkout-verification-and-historical-replay). These arithmetic commands use stored results.
For new data use the explicit-root main pipeline. The scalability and supervised-cost leaf plan by default and execute only with `--execute`; they write new measurement identities. Old seconds/RSS and frame scores are not promised to repeat.

The source-specific independent statistical audit files preserve their original input schemas and producer arithmetic. Supply their full evidence directory and inspect their original CLI before using them; they are separate from the fixed default statistical entry points.

## Environment and asset boundary

requirements.txt + requirements-deep.txt, Python3.13.5, torch2.10+cu128 as historical recorded environment. R7 has its own environment: external/road_transformer/README.md; separate Python3.11.16, torch2.7.1+cu128, NumPy1.26.4. See the external README and upstream fetch/hash checks.
This checkout includes the implementation and the reference inputs used directly by the documented workflows. No new commitment to raw corpora, all fitted states, standalone labels or complete score arrays. Frozen references are not fresh fixed-code results.

Machine-readable paths, source hashes, units, RNG and boundaries: [`provenance/paper_code_map.json`](../provenance/paper_code_map.json). Historical source/AST identities: [`provenance/paper_source_snapshots.json`](../provenance/paper_source_snapshots.json).
