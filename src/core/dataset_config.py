"""
Dataset configuration base class and registry.

Each dataset provides a config that tells the core code:
  - Where the files are and what format they use
  - How to parse a line into (timestamp, can_id, dlc, data_bytes, label)
  - How labels work (inline vs external metadata)
  - File grouping (benign vs attack, with attack metadata)

The core metric code never imports dataset-specific logic directly.
"""

import os
import json
from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Callable


@dataclass
class FileEntry:
    """One data file in a dataset."""
    path: Path
    role: str                # "benign" or "attack"
    attack_type: str = ""    # e.g., "DoS", "Fuzzy", "gear_spoofing"
    label_source: str = ""   # "inline", "metadata", "implicit_benign"
    description: str = ""

    # For metadata-labeled files: list of (onset_ts, offset_ts) attack intervals
    attack_intervals: list = field(default_factory=list)


class DatasetConfig(ABC):
    """Abstract base for dataset configs."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier: 'car_hacking', 'mirgu', 'road'."""
        ...

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable name."""
        ...

    @property
    @abstractmethod
    def data_root(self) -> Path:
        """Root directory of the dataset."""
        ...

    @property
    @abstractmethod
    def output_root(self) -> Path:
        """Output directory for this dataset's results."""
        ...

    @abstractmethod
    def get_files(self) -> list:
        """Return list of FileEntry objects for all dataset files."""
        ...

    @abstractmethod
    def parse_line(self, line: str, file_entry: FileEntry) -> Optional[tuple]:
        """
        Parse one line of data.
        Returns: (timestamp_s, can_id_int, dlc_int, data_bytes_list, label_str)
        Or None if line is unparseable / should be skipped.

        label_str: 'R' for benign, 'T' for attack, 'U' for unknown/unlabeled.
        For files with external labels, this returns 'U' and the caller uses
        attack_intervals to assign labels.
        """
        ...

    def label_from_metadata(self, timestamp: float, file_entry: FileEntry) -> str:
        """
        For metadata-labeled files, determine label from timestamp.
        Returns 'T' if timestamp falls within any attack interval, else 'R'.
        """
        for onset, offset in file_entry.attack_intervals:
            if onset <= timestamp <= offset:
                return 'T'
        return 'R'

    def get_benign_files(self) -> list:
        """Return only benign file entries."""
        return [f for f in self.get_files() if f.role == "benign"]

    def get_attack_files(self) -> list:
        """Return only attack file entries."""
        return [f for f in self.get_files() if f.role == "attack"]

    def get_attack_types(self) -> list:
        """Return unique attack type names."""
        return sorted(set(f.attack_type for f in self.get_attack_files()))
