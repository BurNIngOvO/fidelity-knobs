"""
Car-Hacking dataset configuration.

Dataset: Hacking and Countermeasure Research Lab (HCRL), Korea University
Format: Attack CSVs (comma-separated, inline labels R/T) + normal TXT (candump-like)
"""

from pathlib import Path
import sys, os
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_config import DatasetConfig, FileEntry
from configs.paths import data_root_for, output_root_for


class CarHackingConfig(DatasetConfig):

    def __init__(self, data_root=None, output_root=None):
        self._data_root = data_root_for("car_hacking", data_root)
        self._output_root = output_root_for("car_hacking", output_root)

    @property
    def name(self) -> str:
        return "car_hacking"

    @property
    def display_name(self) -> str:
        return "Car-Hacking Dataset (HCRL)"

    @property
    def data_root(self) -> Path:
        return self._data_root

    @property
    def output_root(self) -> Path:
        return self._output_root

    def get_files(self) -> list:
        files = []

        # Attack CSVs (inline labels: R=benign, T=attack)
        for attack_type, fname in [
            ("DoS", "DoS_dataset.csv"),
            ("Fuzzy", "Fuzzy_dataset.csv"),
            ("gear", "gear_dataset.csv"),
            ("RPM", "RPM_dataset.csv"),
        ]:
            files.append(FileEntry(
                path=self._data_root / fname,
                role="attack",
                attack_type=attack_type,
                label_source="inline",
                description=f"{attack_type} attack dataset with inline R/T labels",
            ))

        # Normal benign data
        files.append(FileEntry(
            path=self._data_root / "normal_run_data" / "normal_run_data.txt",
            role="benign",
            attack_type="",
            label_source="implicit_benign",
            description="Clean benign CAN traffic (candump-like format)",
        ))

        return files

    def parse_line(self, line, file_entry):
        """Parse Car-Hacking dataset lines."""
        line = line.strip()
        if not line:
            return None

        if file_entry.label_source == "inline":
            return self._parse_attack_csv(line)
        elif file_entry.label_source == "implicit_benign":
            return self._parse_normal_txt(line)
        return None

    def _parse_attack_csv(self, line):
        """
        Format: timestamp,can_id_hex,dlc,d0_hex,...,d[dlc-1]_hex,label
        Label: R=benign, T=attack
        """
        try:
            parts = line.split(',')
            ts = float(parts[0])
            can_id = int(parts[1], 16)
            dlc = int(parts[2])
            data = [int(parts[3 + i], 16) for i in range(dlc)]
            label = parts[3 + dlc]
            return ts, can_id, dlc, data, label
        except (ValueError, IndexError):
            return None

    def _parse_normal_txt(self, line):
        """
        Format: Timestamp: <ts>        ID: <hex>    000    DLC: <int>    d0 d1 ...
        All benign (label='R').
        """
        try:
            parts = line.split()
            if len(parts) < 7:
                return None
            ts = float(parts[1])
            can_id = int(parts[3], 16)
            dlc = int(parts[6])
            data = [int(parts[7 + i], 16) for i in range(dlc)]
            return ts, can_id, dlc, data, 'R'
        except (ValueError, IndexError):
            return None
