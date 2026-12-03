# Fidelity Knobs

Code for the paper **Fidelity Knobs: A Data-Centric Framework for Attributing Intrusion Detection Performance to CAN Bus Training Data**, published in *IEEE Transactions on Vehicular Technology* (2026). [Read the paper on IEEE Xplore](https://ieeexplore.ieee.org/document/11821075).

Junhui Li, Nikolaos Ersotelos, Michail-Antisthenis Tsompanas, and Gregory Epiphaniou.

The framework transforms benign CAN training records, refits intrusion-detection probes, and measures their responses on fixed test traffic. The primary experiments cover Car-Hacking, CAN-MIRGU, and ROAD. This checkout includes the implementation, synthetic tests, protocol configurations, and the reference inputs used by the documented workflows. Raw traffic, fitted models, and complete frame-level score arrays are obtained or generated separately.

## Start here

Create and activate a Python environment first; Python **3.11 or later** is required by the pinned dependencies, and the main research environment was Python **3.13.5**. Platform-specific instructions are in [INSTALL.md](docs/INSTALL.md).

```bash
python -m pip install -r requirements.txt
python -B scripts/verify_release.py
python -B -m pytest tests/ -p no:cacheprovider
python -B src/reproduce.py all --plan
```

The last command prints the fresh-run plan without training or writing outputs. Tests use synthetic examples; tests requiring optional PyTorch, historical artifacts, or an installed dataset report skips when those inputs are absent. A test pass is not a full raw-data reproduction.

The core and optional deep CPU checks passed on commit `d0ef7e4`. [GitHub Actions run](https://github.com/BurNIngOvO/fidelity-knobs/actions/runs/45241859414).

| Goal | Entry point | Inputs |
|---|---|---|
| Check package contents and file identities | `python -B scripts/verify_release.py` | This release |
| Recalculate the full set of historical scalar analyses | [Archived checkout](docs/REPRODUCE.md#1-checkout-verification-and-historical-replay) | Frozen historical inputs |
| Run a new primary experiment | `python -B src/reproduce.py all --plan` | Separately obtained raw datasets |
| Run duration, precision, interaction, omission, or deep protocols | [REPRODUCE.md](docs/REPRODUCE.md) | Corresponding data and environment |
| Run supervised ROAD R7/R8 | [ROAD guide](external/road_transformer/README.md) | Prepared ROAD windows; separate model environments |

The full archived research snapshot contains the historical output grids, audit scripts, and generated summaries. See [Reproduce](docs/REPRODUCE.md#1-checkout-verification-and-historical-replay) to run those checks.

## What the knobs do

Levels run from identity at zero to the highest tested intervention at one. Implementations are in [knobs.py](src/step3/knobs.py).

| Operator | Implemented change | Properties retained |
|---|---|---|
| K1: timing jitter | Select global adjacent-message intervals with probability `level`; add Gaussian noise scaled by `level × 30 ×` the following frame ID's original same-ID IAT standard deviation; clamp negative intervals to zero and rebuild timestamps | Frame order, IDs, DLCs, payloads |
| K2: scheduling permutation | In successive windows starting at the next unprocessed frame and including the following 50 ms, select `round(level × window_frames)` timestamp slots and permute ID/DLC/payload contents together | Timestamp sequence; complete frame-content multiset within each operator window |
| K3: burst ablation | Interpolate bus gaps below 50 µs toward the following ID's median qualifying same-ID interval; use the pooled median or 1 ms when a reference is absent | Frame order and contents |
| K4: payload replacement | Select frames with probability `level` and replace all eight stored positions with uniform random bytes | Timestamps, IDs, order, DLCs |
| K5: per-ID byte resampling | Select frames with probability `level`; independently resample each byte from original same-ID, same-position values with replacement | Timestamps, IDs, order, DLCs; byte marginals in expectation |

K1/K3 change duration as well as intervals. K2 can change same-ID intervals and overlapping detector-window composition. K4/K5 include padded positions for short payloads. K5 changes temporal and inter-byte dependencies together; it does not isolate cross-ID coherence. K3 is not applied to the evaluated Car-Hacking trace. A per-byte K4 variant and smooth byte-drift implementation are retained as supplementary operators.

For K1's per-ID scale, intervals above ten times a positive median are excluded only when more than five remain; the standard-deviation floor and missing-ID fallback are 1e-9 seconds. K3's references use original same-ID intervals of at least 50 µs; its selected bus gaps include zeros.

## Probes and evaluation units

The ten primary probes are:

- Timing: `TimingIDS`, `TimingKSIDS`, `TimingGMMIDS`.
- Sequence: `SequenceIDS`.
- Payload: `PayloadIDS`, `PayloadPercentileIDS`.
- Hybrid: `HybridIDS`, `HybridTimingIDS`, `HybridFrequencyIDS`, `HybridPayloadIDS`.

[PROBES.md](src/step2/PROBES.md) describes score construction and defaults. Normal-only LSTM-AE, Transformer-AE, and next-frame Transformer models are supplementary. The supervised ROAD CAN-AE-Transformer and StatGraph-inspired cases use separate fixed-window protocols.

In the primary grid, the benign prefix is split chronologically 80/20; each attack file uses the same holdout. Car-Hacking uses supplied R/T frame labels. CAN-MIRGU and ROAD label every frame in metadata attack-active intervals positive, including endpoints. These interval labels differ from the metadata/ID/full-payload-matched injected-frame labels in supervised ROAD. The primary metric is frame-level ROC-AUC, averaged equally across attack files within each seed; supervised ROAD uses window-level AUC. See [DATA.md](docs/DATA.md) and the [paper-to-code map](docs/PAPER_CODE_MAP.md).

The recovered combined K1/DR figure exporters use included scalar references and write new figure directories without training. Their commands and the separate runtime measurement leaves are documented in [REPRODUCE.md](docs/REPRODUCE.md#8-endpointeligibility-arithmetic-and-runtime-measurements).

## Version and provenance

The 2026-10-31 corrections strengthen input validation, unknown-transition ordering, statistical completeness, and run identity. New primary runs use **schema-3 manifests** binding code, effective RNG rules, inputs, labels, and environment. Historical schema-2 checkpoints remain historical evidence: they can be compared or assembled read-only but cannot be resumed as new schema-3 results. A new fit is a new producer run, even if its displayed AUC agrees with an archive.

Both legacy and current RNG key conventions remain available. Historical profile entries marked inferred remain distinct from verified entries. Non-finite scores now fail evaluation by default; explicit `nonfinite_policy="legacy"` is retained for named historical replay. See [CHANGELOG.md](CHANGELOG.md), [PROVENANCE.md](PROVENANCE.md), and [REPRODUCE.md](docs/REPRODUCE.md).

## Citation and licensing

Please cite the journal article when using this code. Its DOI is [10.1109/TVT.2026.3757256](https://doi.org/10.1109/TVT.2026.3757256). GitHub’s **Cite this repository** button uses the article metadata in [CITATION.cff](CITATION.cff).

Repository licensing is in [LICENSE](LICENSE). Dataset access terms and third-party implementation terms remain with their providers; the ROAD guide identifies its separately fetched, pinned upstream dependency.
