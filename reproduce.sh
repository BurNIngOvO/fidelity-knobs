#!/usr/bin/env bash
# Fresh pipeline, Python >=3.11 (pinned NumPy); tested on Python 3.13.5.
#   ./reproduce.sh all --plan                   # inspect commands; run nothing
#   PYTHON=/path/to/python ./reproduce.sh all   # requires separately obtained raw data
#   ./reproduce.sh car_hacking --data-root car_hacking=/path/to/corpus
# Dataset defaults: project data/<dataset>, or FIDELITY_<DATASET>_DATA_ROOT.
# Every generated input and postprocessing output belongs to a new outputs/runs folder.
# The historical archive and the original 10.19 preparation bundle are not overwritten.
set -euo pipefail
pipeline_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
exec "${PYTHON}" -B "${pipeline_root}/src/reproduce.py" "$@"
