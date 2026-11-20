# Step 0: Repo Discovery

## How to Run

```bash
cd "E:/Code/dataset/Car-Hacking Dataset"
python src/step0/main.py
```

## Expected Runtime

- ~2–3 minutes (streams all files without full memory loading)

## Memory Requirements

- < 100 MB (streaming line-by-line, no full dataset loading)

## Outputs

- `outputs/dataset_registry.json` — Structured metadata for all dataset files
- `outputs/step0/first_last_rows.txt` — First and last 5 rows per file
- `outputs/checksums.json` — SHA-256 hashes of output files
- `outputs/STEP_0_report.md` — Written report

## Dependencies

- Python 3.8+ (standard library only; no external packages required)
