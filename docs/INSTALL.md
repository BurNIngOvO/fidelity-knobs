# Installation

Run commands from the repository root. No dataset download is needed to inspect the plan or run synthetic tests.

## Main implementation

Use Python 3.11 or later. The recorded main environment used Python 3.13.5; `requirements.txt` retains its pinned numerical/test packages. Another interpreter/hardware configuration defines a separate recorded environment.

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Linux or macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Without activation, invoke `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on POSIX directly. The pipeline starts subprocesses with the same interpreter used for its parent.

```bash
python -B scripts/verify_release.py
python -B -m pytest tests/ -p no:cacheprovider
python -B src/reproduce.py all --plan
```

The release verifier uses the standard library. Tests run synthetic cases and optional artifact regressions. PyTorch-dependent tests skip without PyTorch; installed-dataset or artifact checks skip when their stated inputs are absent. CI does not download raw CAN corpora or run the full research experiments.

## Normal-only deep probes and R8

The normal-only deep and StatGraph-inspired R8 environment used PyTorch 2.10.0 with CUDA 12.8. After the main requirements, install the appropriate wheel. CPU wheels support synthetic tests and small checks:

```bash
python -m pip install -r requirements-deep.txt --index-url https://download.pytorch.org/whl/cpu
```

For the recorded CUDA wheel family:

```bash
python -m pip install -r requirements-deep.txt --index-url https://download.pytorch.org/whl/cu128
```

GPU experiments require compatible hardware/driver. A different hardware/software environment does not certify bitwise equality with archived GPU results. The deep probes' explicit deterministic option is part of the protocol.

## Separate supervised ROAD R7 environment

The CAN-AE-Transformer adaptation used **Python 3.11.16 and PyTorch 2.7.1** with its own dependency receipt. Create a separate environment using [external/road_transformer/README.md](../external/road_transformer/README.md). Do not combine the R7 PyTorch 2.7.1 pins and main/R8 PyTorch 2.10.0 pins.

The pure data preparation step is shared by R7/R8. R8 uses a NumPy data reader and does not require the R7 third-party model implementation.

## Paths and module execution

The main CLI accepts `--data-root` and `--output-root`; auxiliary scripts use the same environment-based locations, as described in [DATA.md](DATA.md).

For package-style omission and StatGraph runners, add `src` to the current shell's module path:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
```

```bash
export PYTHONPATH="$PWD/src"
```

Use `python -m step3.availability.run` and `python -m step3.statgraph.run`; direct file execution does not provide their package-relative import context.
