# Release validation

Release identity: `2026-11-20-github-public`, based on the C01–C10 corrected source. This snapshot updates GitHub Actions and the publication metadata and excludes the workstation-specific browser QA script. The scientific source, test files and reference results retain their byte identities.

The table below records validation of the 31 October package.
These checks validate the released implementation and bundled scalar layer.
No formal raw-data experiment matrix was trained during packaging.

| Check | Recorded outcome |
|---|---|
| Full tests in an independent package copy, Python 3.13.5 / torch 2.10.0 | 392 passed, 2 skipped, no failures |
| Full core tests with torch import/discovery disabled | 350 passed, 9 skipped, no failures |
| R7/R8 adapter and reader checks | 17 passed in the main environment and 17 in the recorded separate R7 environment |
| Fresh primary command plan | 16 stages; no execution or archive substitution |
| Bundled reference workflow | All 7 analysis stages completed without detector training |
| Eligibility and endpoint arithmetic | Both executed successfully on included scalar CSVs |
| Current manuscript figures | Five main figures and four recovered combined figures exported successfully |
| Source/reference integrity | Per-file SHA-256 manifest, immutable references and pinned upstream fetch checks |
| Git checkout transport | Byte identities preserved after staging/checking out with Windows automatic newline conversion enabled |

The two full-test skips concern an absent raw CAN-MIRGU installation and an
author-internal historical inventory. Core-only checks additionally skip optional
deep/StatGraph cases. The adapter checks use synthetic captures and never train
the upstream network. GitHub Actions workflows are provided; they have not yet
run on GitHub for this local release.

The reference calculations preserve the existing scientific values in DR,
significance, prediction and envelope outputs. Corrected output schemas add
completeness/contrast diagnostics and use the relocated source paths. This is
scalar agreement, not proof of identical historical scores or fitted states.
New figure renders can differ in fonts, pixels and PDF bytes across environments.

Recheck locally:

```bash
python -B scripts/verify_release.py
python -B -m pytest tests/ -p no:cacheprovider
python -B src/reproduce.py all --plan
python -B scripts/reproduce_reference.py
```

The final command writes a new run under `outputs/runs/`. Raw-data, deep and
supervised experiments have separate prerequisites in [REPRODUCE.md](REPRODUCE.md).
Source identities and publication coverage are in [PAPER_CODE_MAP.md](PAPER_CODE_MAP.md)
and [PROVENANCE.md](../PROVENANCE.md).
