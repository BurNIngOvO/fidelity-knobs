"""Portable dataset locations shared by CLI and auxiliary experiment scripts."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def dataset_env_key(dataset, kind):
    return f"FIDELITY_{dataset.upper()}_{kind.upper()}_ROOT"


def data_root_for(dataset, explicit=None):
    """CLI value, dataset environment override, then project data/<dataset>."""
    value = explicit if explicit is not None else os.environ.get(dataset_env_key(dataset, "data"))
    if value is None:
        data_dir = Path(os.environ.get("FIDELITY_DATA_DIR", PROJECT_ROOT / "data"))
        value = data_dir / dataset
    return Path(value).expanduser().resolve()


def output_root_for(dataset, explicit=None):
    """CLI value, dataset environment override, then project outputs/<dataset>."""
    value = explicit if explicit is not None else os.environ.get(dataset_env_key(dataset, "output"))
    if value is None:
        value = PROJECT_ROOT / "outputs" / dataset
    return Path(value).expanduser().resolve()
