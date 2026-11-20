"""Synthetic two-ID CAN dataset config for end-to-end runner tests (audit 2026-09-24)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from core.dataset_config import DatasetConfig, FileEntry  # noqa: E402


class SynthConfig(DatasetConfig):
    """Tiny two-ID CAN recording in a CSV layout; name 'car_hacking' so knob applicability applies."""

    def __init__(self, root: Path):
        self._root = root
        self._out = root / "outputs_synth"
        rng = np.random.default_rng(7)
        self._write(root / "benign.csv", n=1200, attack=False, rng=rng)
        self._write(root / "attack_A.csv", n=400, attack=True, rng=rng)
        self._write(root / "attack_B.csv", n=400, attack=True, rng=rng, seed_shift=1)

    @staticmethod
    def _write(path, n, attack, rng, seed_shift=0):
        lines = []
        t = 1.0 + seed_shift
        for i in range(n):
            cid = 0x100 if i % 2 == 0 else 0x200
            lo, hi = (10, 51) if cid == 0x100 else (100, 151)
            data = rng.integers(lo, hi, size=8)
            label = "R"
            if attack and i >= int(n * 0.75):
                data = np.full(8, 255)
                label = "T"
            lines.append(f"{t:.6f},{cid:03x},8," + ",".join(f"{b:02x}" for b in data) + f",{label}")
            t += 0.010 if cid == 0x100 else 0.020
            t += float(rng.normal(0, 2e-5))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @property
    def name(self):
        return "car_hacking"

    @property
    def display_name(self):
        return "Synthetic (test)"

    @property
    def data_root(self):
        return self._root

    @property
    def output_root(self):
        return self._out

    def get_files(self):
        return [FileEntry(path=self._root / "benign.csv", role="benign", label_source="implicit_benign"),
                FileEntry(path=self._root / "attack_A.csv", role="attack", attack_type="DoS", label_source="inline"),
                FileEntry(path=self._root / "attack_B.csv", role="attack", attack_type="RPM", label_source="inline")]

    def parse_line(self, line, file_entry):
        parts = line.strip().split(",")
        if len(parts) < 12:
            return None
        ts = float(parts[0])
        cid = int(parts[1], 16)
        dlc = int(parts[2])
        data = [int(x, 16) for x in parts[3:3 + dlc]]
        return ts, cid, dlc, data, parts[3 + dlc]
