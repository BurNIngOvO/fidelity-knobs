# Step 0 dataset discovery

Step 0 reads the configured files and records their formats, frame counts, and time spans. After [installing the dependencies](../../docs/INSTALL.md) and [configuring the dataset](../../docs/DATA.md), run this command from the repository root.

```bash
python -B src/run.py --dataset car_hacking --step 0
```

The runner also accepts `mirgu` and `road`. Add `--data-root PATH` to select an existing corpus directory. Add `--output-root PATH` to select where results are written. By default the output directory is `outputs/<dataset>/`.

| File under the output directory | Contents |
|---|---|
| `dataset_registry.json` | Summary and metadata for each available input file |
| `step0/first_last_rows.txt` | First and last five rows from each file |
| `checksums.json` | SHA-256 hashes of the registry and row samples |

The standalone `src/step0/main.py` is the historical Car-Hacking script and expects its raw files in the repository root.
