# Third-party code and data

The root MIT license covers this project's own code. It does not grant rights
to third-party datasets, downloaded dependencies, or upstream model sources.

## CAN-AE-Transformer-IDS

The supervised ROAD adaptation uses the upstream author model from
[d41sys/CAN-AE-Transformer-IDS](https://github.com/d41sys/CAN-AE-Transformer-IDS),
pinned to commit `e1177e7656da14aa00ba58ff8848ec48a97bb5a8`.
The checked upstream tree did not supply a LICENSE file. Its source is not
bundled or relicensed here. `scripts/fetch_road_transformer.py` retrieves a
separate checkout and checks the recorded commit/file hashes. See the external
adaptation README for the exact environment and upstream paper citation.

## StatGraph-inspired adaptation

`src/step3/statgraph/` is this project's independent implementation of the graph
approach, with explicitly documented ROAD/window/label adaptations. No upstream
StatGraph source is copied. Method reference:
[Wang et al., StatGraph](https://arxiv.org/abs/2311.07056) and its
[author repository](https://github.com/wangkai-tech23/StatGraph).

## Raw datasets

Raw Car-Hacking, CAN-MIRGU and ROAD data are not redistributed. Obtain them from
the original providers and follow their citation/access terms; see
[data preparation](docs/DATA.md). Selected bundled scalar experimental outputs
are identified by hash in `provenance/reference_results_manifest.json`; they are
not the raw corpora, fitted models, or complete score arrays.
