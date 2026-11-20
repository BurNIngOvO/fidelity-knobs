# Step 1: Dataset Examination for Evaluation Needs

## How to Run

```bash
cd "E:/Code/dataset/Car-Hacking Dataset"
"E:\Conda\envs\Data_eva\python.exe" src/step1/main.py
```

## Expected Runtime

- ~2.5 minutes (streams all files, no full DataFrame loading)

## Memory Requirements

- ~500 MB peak (per-ID timestamp and payload accumulators for the largest file)

## Outputs

- `outputs/step1/step1_results.json` — Complete structured results
- `outputs/step1/iat_distribution_*.png` — IAT histogram plots
- `outputs/step1/id_frequency_*.png` — ID frequency bar charts
- `outputs/step1/byte_constancy_*.png` — Byte constancy heatmaps
- `outputs/step1/transition_matrix_*.png` — ID transition probability matrices
- `outputs/STEP_1_report.md` — Written report with findings
- `outputs/checksums.json` — Updated SHA-256 checksums

## Dependencies

- numpy, matplotlib, seaborn (for plots)
- Standard library: json, collections, math, pathlib

## What It Computes

### Task 1.1/1.2: Readiness Checks (all 5 files)
- Timestamp validity, monotonicity, session gaps
- ID-DLC consistency
- Payload length sanity
- Label coverage and class distribution

### Task 1.3: Fidelity Metrics
- **Timing**: Global and per-ID IAT distributions, burst detection, periodicity
- **Payload**: Per-ID byte entropy, constant-byte ratio, constancy map, counter detection, bigrams
- **Structural**: ID frequency distribution, frequency stability (JSD), transition matrix

### Task 1.4: Evaluation Splits (attack CSVs only)
- Attack interval detection with temporal boundaries
- Train/test splits with buffer zones
- Attack ratio computation

## Car-Hacking Specific Assumptions

- Attack CSVs: comma-separated, no header, last field is label (R=benign, T=attack)
- Normal TXT: candump-like space-delimited format
- Timestamp unit: Unix epoch seconds (high confidence)
- Payload encoding: hex bytes

To generalise for ROAD/MIRGU, the parsers in `utils.py` need to be adapted for their respective formats.
