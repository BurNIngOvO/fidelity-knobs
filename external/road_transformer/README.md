# ROAD supervised Transformer adaptation (R7), shared data adapter for R8

This directory contains our ROAD data and execution adapters. The fixed author implementation is referenced separately; it is not redistributed in this repository. This is a supervised ROAD adaptation with a fixed development protocol, not a reproduction of the author's published metrics or a new result from this release.

The main five-knob framework in `src/` is the repaired current implementation. `historical_knobs/knobs.py` is the separate R7 producer with SHA-256 `7e2dff07b73381c319f66afb0466d06650604ffcf625f58e0d8d33481941cfaa`. R7's configuration checks that exact historical source; it never replaces the current framework or relabels a historical run as the repaired producer. `source_provenance.json` records original adapter identities. Portable wrappers have new identities and require a new preparation/run.

## Environments

Use separate environments:

| Role | Recorded Python | Recorded torch | Dependencies |
|---|---|---|---|
| R7 author-network adaptation | 3.11.16 | 2.7.1+cu128 | this directory's `requirements.txt` |
| Main framework, deep probes and R8 StatGraph | 3.13.5 | 2.10.0+cu128 | repository requirements and `requirements-deep.txt` |
| Pure ROAD preparation/verification | supported Python with NumPy | no torch required | NumPy only |

The R7 training entry checks Python 3.11, torch 2.7.1, NumPy 1.26.4 and scikit-learn 1.6.1 before executing. Its original CUDA requirement remains; training does not silently switch to CPU. R8 shares only the data reader and uses its own main/deep environment; it does not import the R7 network or require torch 2.7.1.

For example, create a separate Python 3.11 environment, activate it, and from the repository root:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r external/road_transformer/requirements.txt
```

`environment.json` records the original versions; the release process did not retrain a model. Keep root/deep torch 2.10 out of the R7 environment.

## Obtain the author dependency

See [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). Upstream provided no LICENSE file, so third-party code is fetched separately for local use and is not shipped or relicensed here.

The fetcher downloads only the six small files named in `upstream_manifest.json` from commit `e1177e7656da14aa00ba58ff8848ec48a97bb5a8` and checks each SHA-256 before writing anything. It never imports or executes downloaded code:

```bash
python -B scripts/fetch_road_transformer.py
python -B scripts/fetch_road_transformer.py --check-only
```

For offline use, an existing checkout of that exact commit can be supplied:

```bash
python -B scripts/fetch_road_transformer.py --local-source /path/to/CAN-AE-Transformer-IDS
```

The default destination is the ignored `external/road_transformer/vendor/CAN-AE-Transformer-IDS/`. Existing destinations are preserved. `--destination NEW_DIRECTORY` selects another new directory; set `FIDELITY_ROAD_TRANSFORMER_VENDOR_ROOT` to that directory for R7 training. The runner validates all fixed files again before importing them.

## Prepare and verify ROAD data (no training)

Obtain the raw ROAD fabrication release separately, following [DATA.md](../../docs/DATA.md). Expected files are `attacks/capture_metadata.json` and the 15 logs formed from the five families in `scripts/road_data.py:FAMILIES` with suffixes `_1`, `_2`, `_3`.

From the repository root, in either the main environment or the isolated R7 environment:

```bash
python -B external/road_transformer/scripts/road_data.py prepare --road-root data/road --output-dir outputs/runs/road_prepared
python -B external/road_transformer/scripts/road_data.py verify --data outputs/runs/road_prepared/road_development.npz
```

The output directory must be new. `prepare` writes an NPZ and a JSON sidecar; `verify` rebuilds only data arrays and checks raw/metadata hashes and exact selected-window arrays. Neither command trains, loads a model, imports torch or executes author code. A different corpus location is selected with `--road-root PATH` or `FIDELITY_ROAD_DATA_ROOT`; no author-specific drive is assumed.

New sidecars use schema 2 and relative/raw-root/package references. Moving the repository and raw-data tree preserves those references; `FIDELITY_ROAD_DATA_ROOT` can explicitly rebind the raw directory, with every original byte hash still checked. Windows outputs and data on different volumes require that explicit binding because one relative path cannot span drive letters. Old schema-1 sidecars retain their old producer hashes and are not silently rewritten as new evidence. Regenerate portable inputs into a new directory when preparing a public reproduction.

Scientific membership is preserved: W15/S15 complete non-overlapping windows start at original row 0; suffix 1/2/3 selects train/validation/test; caps are 2,000/1,000/2,000 per capture, selected by label-blind evenly spaced window ordinal. The five replicated attack families plus normal give six supported classes; the original seven-output head retains unsupported coolant class 1. Frame flags use inclusive integer-microsecond recording-relative injection times AND ID AND the full payload mask. The raw release value 0xFFF is retained as recorded. The prepared tensors retain the original float32 time conversion.

## R7 preparation, explicit training, and verification

The provided `configs/road_pilot_v1.json` preserves the original W15/S15/7-output, three-seed, 12-epoch protocol, selection and metric definitions. `configs/road_knobs_2026-09-07.json` points to the prepared inputs above and to the separate historical knob source. If you prepared another location, copy the campaign JSON to a new configuration and set `base_data` to that NPZ and `output` to a dedicated new run directory. Relative configuration values resolve from this external adapter directory; absolute user-selected paths also work.

```bash
# Prepare transformations and freeze source/config/input identities; no model execution.
python -B external/road_transformer/scripts/run_road_knobs.py prepare --config external/road_transformer/configs/road_knobs_2026-09-07.json

# Explicit, potentially long CUDA training in the isolated R7 environment.
python -B external/road_transformer/scripts/run_road_knobs.py train --config external/road_transformer/configs/road_knobs_2026-09-07.json

# Rebuild the campaign summary from its own completed result files.
python -B external/road_transformer/scripts/run_road_knobs.py summarize --config external/road_transformer/configs/road_knobs_2026-09-07.json
```

The preparation writes `preparation.json`, protected feature/input receipts and per-condition protocols under the new campaign. The train command verifies that freeze and the upstream files before calling the preserved training loop. Existing incomplete runs are preserved and cause an error. Exact-input-equivalent knob conditions retain the original explicitly reported baseline reuse rule. Continuous scores, checkpoints and logs are generated locally and are not part of this code release.

For only the original adapted supervised baseline, the separate entry is:

```bash
python -B external/road_transformer/scripts/run_pilot.py --protocol external/road_transformer/configs/road_pilot_v1.json --data outputs/runs/road_prepared/road_development.npz --output outputs/runs/road_pilot_NEW
```

## R8 StatGraph and data-only smoke tests

In the main/deep environment, use the same newly prepared NPZ:

```bash
# Linux/macOS: export PYTHONPATH=src ; PowerShell: $env:PYTHONPATH='src'
python -B -m step3.statgraph.run --data outputs/runs/road_prepared/road_development.npz --output outputs/runs/statgraph_NEW
python -B -m step3.statgraph.report --input outputs/runs/statgraph_NEW

# Synthetic fixture checks; no detector training, model loading or author-code execution.
python -B -m pytest tests/test_statgraph_data.py external/road_transformer/tests/test_portable_adapter.py -q
```

R8's loader uses the package's adapter ID and source SHA, verifies NPZ/metadata/capture identities, and recovers exact microsecond node labels while keeping W15/S15 membership. R8 graph/model/scoring algorithms are unchanged by this path adaptation. See [its protocol](../../src/step3/statgraph/README.md).
