"""
ROAD dataset configuration.

Dataset: ROAD (Real ORNL Automotive Dynamometer)
Format: candump log files — (timestamp) interface ID#DATA
Labels: External (capture_metadata.json provides injection_interval as relative offsets)

Key differences from MIRGU:
  - injection_interval values are RELATIVE to recording start, not absolute timestamps
  - We convert to absolute timestamps at file-enumeration time
  - Some attacks have null injection_interval (accelerator attacks) — labeled 'U'
  - Masquerade variants have "modified": true (bus-off + replay)
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_config import DatasetConfig, FileEntry
from configs.paths import data_root_for, output_root_for


class RoadConfig(DatasetConfig):

    def __init__(self, data_root=None, output_root=None):
        self._data_root = data_root_for("road", data_root)
        self._output_root = output_root_for("road", output_root)
        self._attack_metadata = None
        self._ambient_metadata = None
        self._first_ts_cache = {}

    @property
    def name(self) -> str:
        return "road"

    @property
    def display_name(self) -> str:
        return "ROAD (Real ORNL Automotive Dynamometer)"

    @property
    def data_root(self) -> Path:
        return self._data_root

    @property
    def output_root(self) -> Path:
        return self._output_root

    def _load_attack_metadata(self):
        """Load attack capture_metadata.json."""
        if self._attack_metadata is None:
            meta_path = self._data_root / "attacks" / "capture_metadata.json"
            if meta_path.exists():
                with open(meta_path, 'r') as f:
                    self._attack_metadata = json.load(f)
            else:
                self._attack_metadata = {}
        return self._attack_metadata

    def _load_ambient_metadata(self):
        """Load ambient capture_metadata.json."""
        if self._ambient_metadata is None:
            meta_path = self._data_root / "ambient" / "capture_metadata.json"
            if meta_path.exists():
                with open(meta_path, 'r') as f:
                    self._ambient_metadata = json.load(f)
            else:
                self._ambient_metadata = {}
        return self._ambient_metadata

    def _get_first_timestamp(self, filepath):
        """
        Read the first parseable line of a log file and return its timestamp.
        Cached per filepath.
        """
        key = str(filepath)
        if key in self._first_ts_cache:
            return self._first_ts_cache[key]

        first_ts = None
        try:
            with open(filepath, 'r', errors='replace') as f:
                for line in f:
                    line = line.strip()
                    if line and line.startswith('('):
                        try:
                            ts_end = line.index(')')
                            first_ts = float(line[1:ts_end])
                            break
                        except (ValueError, IndexError):
                            continue
        except FileNotFoundError:
            pass

        self._first_ts_cache[key] = first_ts
        return first_ts

    def _get_attack_intervals(self, meta_key, filepath):
        """
        Extract attack intervals from metadata.
        ROAD uses RELATIVE offsets from recording start.
        We convert to absolute timestamps using the first timestamp in the file.

        Returns list of (onset_ts_absolute, offset_ts_absolute) tuples.
        """
        meta = self._load_attack_metadata()
        if meta_key not in meta:
            return []

        entry = meta[meta_key]
        iv_rel = entry.get("injection_interval")
        if iv_rel is None or not isinstance(iv_rel, list) or len(iv_rel) != 2:
            return []

        # Get the first timestamp of the file for absolute conversion
        first_ts = self._get_first_timestamp(filepath)
        if first_ts is None:
            return []

        onset_abs = first_ts + float(iv_rel[0])
        offset_abs = first_ts + float(iv_rel[1])
        return [(onset_abs, offset_abs)]

    def get_files(self) -> list:
        files = []

        # Ambient (benign) files
        ambient_dir = self._data_root / "ambient"
        if ambient_dir.exists():
            for log_file in sorted(ambient_dir.glob("*.log")):
                files.append(FileEntry(
                    path=log_file,
                    role="benign",
                    attack_type="",
                    label_source="implicit_benign",
                    description=f"Ambient traffic: {log_file.stem}",
                ))

        # Attack files
        attack_dir = self._data_root / "attacks"
        if attack_dir.exists():
            meta = self._load_attack_metadata()
            for log_file in sorted(attack_dir.glob("*.log")):
                meta_key = log_file.stem
                intervals = self._get_attack_intervals(meta_key, log_file)

                # Classify attack type from filename
                attack_type = log_file.stem

                # Determine label source
                if intervals:
                    label_source = "metadata"
                else:
                    # Check if metadata exists but interval is null
                    if meta_key in meta and meta[meta_key].get("injection_interval") is None:
                        label_source = "metadata"  # metadata exists but no interval
                    else:
                        label_source = "metadata"

                # Check if masquerade
                is_masquerade = meta.get(meta_key, {}).get("modified", False)

                files.append(FileEntry(
                    path=log_file,
                    role="attack",
                    attack_type=attack_type,
                    label_source=label_source,
                    description=f"Attack: {log_file.stem}" +
                                (" (masquerade)" if is_masquerade else ""),
                    attack_intervals=intervals,
                ))

        return files

    def parse_line(self, line, file_entry):
        """
        Parse ROAD candump log line.
        Format: (timestamp) interface ID#DATA [flags]
        Example: (1110000000.000000) can0 0F4#960C010204B10240

        Returns: (ts, can_id, dlc, data_bytes, label)
        """
        line = line.strip()
        if not line or not line.startswith('('):
            return None

        try:
            ts_end = line.index(')')
            ts = float(line[1:ts_end])

            rest = line[ts_end+1:].strip().split()
            if len(rest) < 2:
                return None

            id_data = rest[1].split('#')
            can_id = int(id_data[0], 16)

            data_hex = id_data[1] if len(id_data) > 1 else ''
            data = []
            for i in range(0, len(data_hex), 2):
                data.append(int(data_hex[i:i+2], 16))
            dlc = len(data)

            # Determine label
            if file_entry.label_source == "implicit_benign":
                label = 'R'
            elif file_entry.label_source == "metadata" and file_entry.attack_intervals:
                label = self.label_from_metadata(ts, file_entry)
            else:
                label = 'U'

            return ts, can_id, dlc, data, label

        except (ValueError, IndexError):
            return None
