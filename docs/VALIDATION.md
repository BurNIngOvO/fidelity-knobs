# Release validation

Release identity: `2026-11-20-github-lean`, based on the C01–C10 corrected
source. The checkout includes the inputs needed by its documented reference
commands. The full historical evidence is in the
[archived checkout](REPRODUCE.md#1-checkout-verification-and-historical-replay).

## Local verification on 23 November 2026

| Checkout and environment | Tests passed | Tests skipped | Failures |
|---|---:|---:|---:|
| Lean working tree, Windows, Python 3.13.5, torch 2.10.0 | 366 | 27 | 0 |
| Independent lean copy, WSL Ubuntu 22.04, Python 3.13.18, core dependencies | 324 | 34 | 0 |
| Independent archive copy of `5278df8` with the fixes, WSL Ubuntu 22.04, Python 3.13.18, core dependencies | 350 | 9 | 0 |

All 25 tests skipped in the lean checkout because of missing historical inputs
passed in the independent archive copy. The other skips concern the absent
CAN-MIRGU data installation, the author-internal historical inventory, and
the optional deep dependencies in the core environment. The release verifier
checked 233 files and 11 retained references in the lean checkout, and 345
files and 97 frozen references in the archive copy. The fresh command plan
passed in both checkouts.

## First hosted GitHub Actions run

[Run 44679734864](https://github.com/BurNIngOvO/fidelity-knobs/actions/runs/44679734864)
ran on 20 November 2026 on Ubuntu 26.04 with Python 3.13.18 at commit
`5278df8e6feab91f81d3c0c07af210fa0a54c25b`, the original full snapshot.

| Check | Recorded outcome |
|---|---|
| Core | 345 passed, 9 skipped, 5 failed |
| Optional deep CPU selection | 69 passed |
| Core dependency installation, release integrity and fresh command plan | Passed |

The availability test used the wrong case for `FREEZE.json`. The four other
failures came from exact float comparisons in the historical prediction and
per-attack significance checks. The held-out MAE matched exactly. Five other
MAEs differed by at most three adjacent binary64 values. Six per-attack
probabilities differed by one such value, with identical significance and
equivalence decisions. The tolerance-envelope check passed.
The follow-up fixes are recorded in the local verification above. Hosted
verification of the updated lean checkout is pending.

## Earlier validation of the full package

The earlier full-suite result combines the independent Windows package test
run and a successful separate rerun of its Git Bash entry-point test.

| Check | Recorded outcome |
|---|---|
| Full tests in an independent Windows package copy, Python 3.13.5 / torch 2.10.0 | 392 passed, 2 skipped, no failures |
| Full core tests with torch import/discovery disabled | 350 passed, 9 skipped, no failures |
| R7/R8 adapter and reader checks | 17 passed in the main environment and 17 in the recorded separate R7 environment |
| Fresh primary command plan | 16 stages, with no execution or archive substitution |
| Bundled reference workflow | All 7 analysis stages completed without detector training |
| Eligibility and endpoint arithmetic | Both executed successfully on included scalar CSVs |
| Current manuscript figures | Five main figures and four recovered combined figures exported successfully |
| Source/reference integrity | Per-file SHA-256 manifest, immutable references and pinned upstream fetch checks |
| Git checkout transport | Byte identities preserved after staging/checking out with Windows automatic newline conversion enabled |

These checks cover implementation behavior and scalar agreement. Historical
fitted states and frame-level scores have separate provenance. No formal
raw-data experiment matrix was trained during packaging or this verification.
Figure renders can differ in fonts, pixels and PDF bytes across environments.

## Recheck locally

```bash
python -B scripts/verify_release.py
python -B -m pytest tests/ -p no:cacheprovider
python -B src/reproduce.py all --plan
```

The final command displays the fresh plan. Raw-data, deep and supervised
experiments have separate prerequisites in [REPRODUCE.md](REPRODUCE.md).
Source identities and publication coverage are in
[PAPER_CODE_MAP.md](PAPER_CODE_MAP.md) and [PROVENANCE.md](../PROVENANCE.md).
