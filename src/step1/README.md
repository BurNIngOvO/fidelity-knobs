# Step 1 dataset examination

Step 1 checks timestamp order, session gaps, frame lengths, and label coverage. It also measures interarrival times, bursts, payload patterns, and identifier frequencies and transitions. The dataset configuration determines which files receive each analysis. Attack-file results include the evaluation splits.

After [installing the dependencies](../../docs/INSTALL.md) and [configuring the dataset](../../docs/DATA.md), run this command from the repository root.

```bash
python -B src/run.py --dataset car_hacking --step 1
```

The runner also accepts `mirgu` and `road`. Add `--data-root PATH` to select an existing corpus directory. Add `--output-root PATH` to select where results are written. By default the output directory is `outputs/<dataset>/`.

| File under the output directory | Contents |
|---|---|
| `step1/step1_results.json` | Readiness checks, timing, payload and structural statistics, and split summaries |
| `step1/*.png` | Interarrival-time, identifier-frequency, byte-constancy, and transition plots for the applicable analyses |
| `checksums.json` | Updated SHA-256 hashes for Step 1 outputs |

The standalone `src/step1/main.py` and `src/step1/step1_addendum.py` are historical Car-Hacking scripts and expect raw files in the repository root.
