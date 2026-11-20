# Datasets, labels, and input contracts

Raw recordings are not redistributed here. Obtain each corpus from its provider and follow its access and usage terms.

| Dataset | Original source | Repository key |
|---|---|---|
| Car-Hacking | [HCRL dataset page](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset) | `car_hacking` |
| CAN-MIRGU | [Author repository](https://github.com/sampathrajapaksha/CAN-MIRGU), [UCI record](https://archive.ics.uci.edu/dataset/1035/can-mirgu) | `mirgu` |
| ROAD | [ORNL authors' dataset record](https://zenodo.org/records/10462796) | `road` |

CAN-MIRGU's dataset DOI is `10.24432/C5H911`; it is not the Fidelity Knobs paper's DOI.

## Layouts

Defaults are `data/car_hacking`, `data/mirgu`, and `data/road`:

```text
data/
  car_hacking/
    normal_run_data/normal_run_data.txt
    DoS_dataset.csv
    Fuzzy_dataset.csv
    gear_dataset.csv
    RPM_dataset.csv
  mirgu/
    Benign/Day_1/Benign_day1_file1.log
    Benign/Day_2/...
    Attack/Attacks_metadata.json
    Attack/Real_attacks/*.log
    Attack/Masquerade_attacks/*.log
    Attack/Suspension_attacks/*.log
  road/
    ambient/ambient_dyno_drive_basic_long.log
    ambient/capture_metadata.json
    attacks/capture_metadata.json
    attacks/*.log
```

CAN-MIRGU distributions use both `Attack/` and `Attacks/`; this release accepts either root name. Preserve capture and metadata filenames. Known author metadata-key aliases are resolved by the configuration; unmatched labels are not assumed benign.

The main-grid benign sources are `normal_run_data.txt`, `Benign_day1_file1.log`, and `ambient_dyno_drive_basic_long.log`. It reads at most the first 1,000,000 physical input lines, parses valid frames, and splits the prefix chronologically 80/20. A line cap does not assert that exactly 1,000,000 frames were used.

The representative attack set contains all four Car-Hacking files and:

- CAN-MIRGU: `DoS_attack`, `Gear_shifter_attack_1`, `EMS_replay_attack`, `ID_160_suspension_attack`, `Break_and_fog_light_attack`.
- ROAD: `fuzzing_attack_1`, `reverse_light_off_attack_1`, `max_speedometer_attack_1`, `correlated_signal_attack_1`, `reverse_light_on_attack_1`.

Supervised ROAD additionally requires capture suffixes 1/2/3 for the five fabrication families. See the [ROAD preparation guide](../external/road_transformer/README.md).

## Existing installations

A single-dataset CLI accepts its exact corpus root:

```bash
python -B src/run.py --dataset car_hacking --step 0 --data-root data/car_hacking --output-root outputs/runs/discovery/car_hacking
```

The multi-dataset orchestrator instead accepts repeated `DATASET=PATH` pairs:

```bash
python -B src/reproduce.py all --plan --data-root car_hacking=data/car_hacking --data-root mirgu=data/mirgu --data-root road=data/road
```

Auxiliary scripts and child processes also respect these variables:

| Variable | Meaning |
|---|---|
| `FIDELITY_CAR_HACKING_DATA_ROOT` | Exact Car-Hacking directory |
| `FIDELITY_MIRGU_DATA_ROOT` | Exact CAN-MIRGU directory |
| `FIDELITY_ROAD_DATA_ROOT` | Exact ROAD directory |
| `FIDELITY_DATA_DIR` | Parent of `car_hacking`, `mirgu`, and `road` when no dataset-specific override exists |
| `FIDELITY_<DATASET>_OUTPUT_ROOT` | Corresponding dataset output root for auxiliary path resolution |

CLI paths take precedence over corresponding environment values; dataset-specific environment roots take precedence over `FIDELITY_DATA_DIR`. No path depends on the authors' drive letters.

## Units, ordering, and labels

The parser contract is timestamp **seconds**, CAN identifiers, DLC, eight stored payload positions, and a row-aligned label. Timestamps must be finite and nondecreasing; repeats are allowed. The loader rejects invalid timing or alignment rather than silently sorting, changing units, or relabelling rows. It does not infer milliseconds/microseconds from time-gap magnitude. Short payloads are zero-padded; K4/K5 and payload probes use those stored positions.

Car-Hacking R/T labels map to 0/1. Primary CAN-MIRGU/ROAD frames in metadata attack-active intervals are positive, including endpoints. ROAD relative offsets are added to the first recording timestamp; CAN-MIRGU metadata times are absolute. These are interval-label rules even though AUC is per frame: not every positive frame is asserted to be injected. Unknown labels map to -1 and are excluded from primary attack evaluation; the primary benign input must contain only label 0.

Supervised ROAD R7/R8 instead require metadata intervals **and matching CAN ID and full payload patterns**. Non-overlapping 15-frame windows have fixed membership; any injected frame makes a window positive. Primary interval labels and supervised exact-match labels must not be interchanged.

A primary test stream appends the attack recording to the holdout using a constant shift based on median undegraded training bus IAT. Every compared knob condition uses that same test stream. This is offline evaluation; the recording boundary and probe default-score policies are part of score construction.
