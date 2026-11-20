"""
CAN-MIRGU dataset configuration.

Dataset: CAN-MIRGU (Multi-signal Intrusion dataset Generated from a Real vehicle Usage)
Format: candump log files — (timestamp) interface ID#DATA flags
Labels: External (Attacks_metadata.json provides injection_interval timestamps)
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.dataset_config import DatasetConfig, FileEntry
from configs.paths import data_root_for, output_root_for


class MirguConfig(DatasetConfig):

    def __init__(self, data_root=None, output_root=None):
        self._data_root = data_root_for("mirgu", data_root)
        self._output_root = output_root_for("mirgu", output_root)
        self._metadata = None

    @property
    def name(self) -> str:
        return "mirgu"

    @property
    def display_name(self) -> str:
        return "CAN-MIRGU"

    @property
    def data_root(self) -> Path:
        return self._data_root

    @property
    def output_root(self) -> Path:
        return self._output_root

    @property
    def attack_root(self) -> Path:
        """Accept the singular local layout and plural upstream download layout."""
        singular=self._data_root / "Attack"
        plural=self._data_root / "Attacks"
        return singular if singular.exists() or not plural.exists() else plural

    def _load_metadata(self):
        """Load attack metadata JSON."""
        if self._metadata is None:
            meta_path = self.attack_root / "Attacks_metadata.json"
            if meta_path.exists():
                with open(meta_path, 'r') as f:
                    # MIRGU metadata has trailing commas — use a lenient parser
                    content = f.read()
                    # Fix trailing commas before } or ]
                    import re
                    content = re.sub(r',\s*}', '}', content)
                    content = re.sub(r',\s*]', ']', content)
                    self._metadata = json.loads(content)
            else:
                self._metadata = {}
        return self._metadata

    def _get_attack_intervals(self, meta_key):
        """
        Extract attack intervals from metadata.
        Handles both single-interval and multi-interval attack entries.
        Returns list of (onset_ts, offset_ts) tuples.
        """
        meta = self._load_metadata()
        if meta_key not in meta:
            return []

        entry = meta[meta_key]
        intervals = []

        # Single interval
        for prefix in ["injection_interval", "masquerade_interval", "suspension_interval"]:
            if prefix in entry:
                iv = entry[prefix]
                if isinstance(iv, list) and len(iv) == 2:
                    intervals.append((float(iv[0]), float(iv[1])))

        # Multi-interval (numbered: injection_interval_1, injection_interval_2, ...)
        for i in range(1, 10):
            for prefix in ["injection_interval", "masquerade_interval", "suspension_interval"]:
                key = f"{prefix}_{i}"
                if key in entry:
                    iv = entry[key]
                    if isinstance(iv, list) and len(iv) == 2:
                        intervals.append((float(iv[0]), float(iv[1])))

        return intervals

    # Audit 2026-09-24 (CORE-04): three attack logs are named differently from their entries in
    # Attack/Attacks_metadata.json; without these aliases they were silently unlabeled ("U").
    # None of the three is in the representative subset, so the main grid is unaffected; Step 1/2
    # all-attack runs now see their labels.
    META_KEY_ALIASES = {
        "Steering_angle_replay": "Steering_angle_replay_attack",
        "Fuzzing_valid_IDs_DoS": "Fuzzing_valid_IDs_and_DoS_attack",
        "Reverse_speedometer_fuzzing_attack": "Reverse_speedometer_and_fuzzing_attack",
    }

    def _filename_to_meta_key(self, filename):
        """
        Map a .log filename to the metadata JSON key.
        e.g. 'DoS_attack.log' -> 'DoS_attack'; aliased names via META_KEY_ALIASES.
        """
        stem = filename.replace('.log', '')
        return self.META_KEY_ALIASES.get(stem, stem)

    def metadata_coverage(self):
        """Attack logs with / without label intervals in the metadata (declared subsets allowed)."""
        matched, unmatched = [], []
        for fe in self.get_attack_files():
            (matched if fe.attack_intervals else unmatched).append(fe.path.name)
        return {"matched": matched, "unmatched": unmatched, "n_metadata_keys": len(self._load_metadata())}

    def require_full_coverage(self, expected_logs=36):
        """Opt-in check for a complete installation: every attack log must carry intervals."""
        cov = self.metadata_coverage()
        n = len(cov["matched"]) + len(cov["unmatched"])
        if cov["unmatched"] or n != expected_logs:
            raise ValueError(f"CAN-MIRGU metadata coverage: {len(cov['matched'])}/{n} logs labelled "
                             f"(expected {expected_logs}); unmatched: {cov['unmatched']}")
        return cov

    def get_files(self) -> list:
        files = []

        # Benign files (6 days)
        for day in range(1, 7):
            day_dir = self._data_root / "Benign" / f"Day_{day}"
            if not day_dir.exists():
                continue
            for log_file in sorted(day_dir.glob("*.log")):
                files.append(FileEntry(
                    path=log_file,
                    role="benign",
                    attack_type="",
                    label_source="implicit_benign",
                    description=f"Benign traffic Day {day}",
                ))

        # Attack files — 3 categories
        for category in ["Real_attacks", "Masquerade_attacks", "Suspension_attacks"]:
            atk_dir = self.attack_root / category
            if not atk_dir.exists():
                continue
            for log_file in sorted(atk_dir.glob("*.log")):
                meta_key = self._filename_to_meta_key(log_file.name)
                intervals = self._get_attack_intervals(meta_key)

                # Determine attack type from filename
                attack_type = log_file.stem  # full name as type

                # Determine label source
                if intervals:
                    label_source = "metadata"
                else:
                    label_source = "metadata"  # still metadata, just no intervals found

                files.append(FileEntry(
                    path=log_file,
                    role="attack",
                    attack_type=attack_type,
                    label_source=label_source,
                    description=f"{category}: {log_file.stem}",
                    attack_intervals=intervals,
                ))

        return files

    def parse_line(self, line, file_entry):
        """
        Parse MIRGU candump log line.
        Format: (timestamp) interface ID#DATA flags
        Example: (1683278378.790724) can0 340#0400000400001911 0

        Returns: (ts, can_id, dlc, data_bytes, label)
        Label is 'U' (unlabeled) for attack files — caller uses metadata intervals.
        """
        line = line.strip()
        if not line:
            return None

        try:
            # Extract timestamp from parentheses
            ts_end = line.index(')')
            ts = float(line[1:ts_end])

            # Split remaining parts
            rest = line[ts_end+1:].strip().split()
            if len(rest) < 2:
                return None

            # interface = rest[0]  # 'can0', not needed
            id_data = rest[1].split('#')
            can_id = int(id_data[0], 16)

            # Data is a hex string (e.g., '0400000400001911')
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
                label = 'U'  # unlabeled

            return ts, can_id, dlc, data, label

        except (ValueError, IndexError):
            return None
