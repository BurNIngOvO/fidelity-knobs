"""Phase 2.6 — parser cap policy (A-07), inline-label reporting (A-13), compact SequenceIDS
(A-08, score-identical to the previous dense implementation), MIRGU metadata aliases (CORE-04)."""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.dataset_config import FileEntry  # noqa: E402
from core.parsers import stream_frames  # noqa: E402
from configs.car_hacking import CarHackingConfig  # noqa: E402
from step2.main import SequenceIDS  # noqa: E402
from step2.utils import load_file_arrays  # noqa: E402


def _csv_row(ts, cid, data, label):
    return f"{ts:.6f},{cid:04x},{len(data)}," + ",".join(f"{b:02x}" for b in data) + f",{label}"


def test_car_hacking_parser_handles_variable_dlc(tmp_path):
    cfg = CarHackingConfig(data_root=tmp_path, output_root=tmp_path)
    p = tmp_path / "attack.csv"
    p.write_text("\n".join([
        _csv_row(1.0, 0x100, [1, 2, 3, 4, 5, 6, 7, 8], "R"),
        _csv_row(1.1, 0x200, [9, 8], "T"),                 # DLC 2: label at column 3+2
        _csv_row(1.2, 0x300, [1, 2, 3, 4, 5], "R"),        # DLC 5
        "",
        "garbage line",
    ]) + "\n", encoding="utf-8")
    fe = FileEntry(path=p, role="attack", attack_type="x", label_source="inline")
    ts, ids, dlcs, pay, labels = load_file_arrays(cfg, fe)
    assert list(labels) == [0, 1, 0] and list(dlcs) == [8, 2, 5]
    assert list(pay[1]) == [9, 8, 0, 0, 0, 0, 0, 0]          # zero padding


def test_padded_eight_column_export_is_reported(tmp_path):
    cfg = CarHackingConfig(data_root=tmp_path, output_root=tmp_path)
    p = tmp_path / "padded.csv"
    # DLC 2 but eight data columns before the label: the label column moves -> unknown
    p.write_text("1.000000,0200,2,09,08,00,00,00,00,00,00,T\n", encoding="utf-8")
    fe = FileEntry(path=p, role="attack", attack_type="x", label_source="inline")
    with pytest.warns(UserWarning, match="unrecognised label"):
        _, _, _, _, labels = load_file_arrays(cfg, fe)
    assert list(labels) == [-1]


def test_cap_policy_lines_vs_frames(tmp_path):
    cfg = CarHackingConfig(data_root=tmp_path, output_root=tmp_path)
    p = tmp_path / "gappy.csv"
    rows = [_csv_row(1.0 + i / 100, 0x100, [i % 256] * 8, "R") for i in range(6)]
    p.write_text("\n".join([rows[0], "", rows[1], "bad", rows[2], rows[3], rows[4], rows[5]]) + "\n", encoding="utf-8")
    fe = FileEntry(path=p, role="attack", attack_type="x", label_source="inline")
    assert len(list(stream_frames(p, cfg, fe, max_frames=4))) == 2                       # archived: 4 lines
    assert len(list(stream_frames(p, cfg, fe, max_frames=4, cap_policy="frames"))) == 4
    assert len(list(stream_frames(p, cfg, fe, max_frames=0))) == 6                       # 0 = no cap
    assert len(list(stream_frames(p, cfg, fe))) == 6
    with pytest.raises(ValueError):
        list(stream_frames(p, cfg, fe, max_frames=4, cap_policy="rows"))


class _DenseSequenceIDS:
    """The previous implementation (prev*100000+next encoding, (max_id+1)^2 table), verbatim."""

    def __init__(self, smoothing=1e-6):
        self.transition_probs = {}
        self.smoothing = smoothing
        self.floor_score = 0.0

    def fit(self, can_ids):
        prev_ids = can_ids[:-1].astype(np.intp)
        next_ids = can_ids[1:].astype(np.intp)
        transition_counts = {}
        pairs = prev_ids.astype(np.int64) * 100000 + next_ids.astype(np.int64)
        unique_pairs, counts = np.unique(pairs, return_counts=True)
        for pair_key, count in zip(unique_pairs, counts):
            prev_id = int(pair_key // 100000)
            next_id = int(pair_key % 100000)
            transition_counts.setdefault(prev_id, {})[next_id] = int(count)
        self.transition_probs = {}
        all_log_scores = []
        for prev_id, counts_dict in transition_counts.items():
            total = sum(counts_dict.values())
            probs = {nid: c / total for nid, c in counts_dict.items()}
            self.transition_probs[prev_id] = probs
            for p in probs.values():
                if p > 0:
                    all_log_scores.append(-math.log(p + self.smoothing))
        self.floor_score = max(all_log_scores) * 1.5 if all_log_scores else 20.0
        all_ids = set()
        for prev_id, probs in self.transition_probs.items():
            all_ids.add(prev_id)
            all_ids.update(probs.keys())
        self._max_id = max(all_ids) + 1 if all_ids else 1
        self._score_matrix = np.full((self._max_id, self._max_id), self.floor_score, dtype=np.float64)
        for prev_id, probs in self.transition_probs.items():
            for next_id, p in probs.items():
                self._score_matrix[prev_id, next_id] = -math.log(p + self.smoothing)

    def score(self, can_ids):
        n = len(can_ids)
        scores = np.zeros(n)
        prev_ids = can_ids[:-1].astype(np.intp)
        next_ids = can_ids[1:].astype(np.intp)
        in_range = (prev_ids < self._max_id) & (next_ids < self._max_id)
        result = np.full(n - 1, self.floor_score, dtype=np.float64)
        result[in_range] = self._score_matrix[prev_ids[in_range], next_ids[in_range]]
        scores[1:] = result
        return scores


def test_compact_sequence_ids_matches_dense_implementation():
    rng = np.random.default_rng(3)
    train = rng.choice([0x100, 0x2A0, 0x350, 0x4E7, 0x7FF], size=5000, p=[0.4, 0.3, 0.15, 0.1, 0.05]).astype(np.int32)
    test = rng.choice([0x100, 0x2A0, 0x350, 0x4E7, 0x7FF, 0x123, 0x000, 0x7FE], size=3000).astype(np.int32)
    old, new = _DenseSequenceIDS(), SequenceIDS()
    old.fit(train)
    new.fit(train)
    assert new.transition_probs == old.transition_probs and new.floor_score == old.floor_score
    np.testing.assert_array_equal(new.score(test), old.score(test))
    assert new._score_matrix.shape == (5, 5)                  # compact, not (0x800)^2
    # extended identifiers: the old encoding asserted; the compact index just works
    ext = np.array([0x18DAF110, 0x18DAF111, 0x18DAF110, 0x0CF00400] * 50, dtype=np.int64)
    new2 = SequenceIDS()
    new2.fit(ext)
    s = new2.score(np.array([0x18DAF110, 0x18DAF111, 0x1FFFFFFF, 0x18DAF110], dtype=np.int64))
    assert s[1] < new2.floor_score and s[2] == new2.floor_score and s[3] == new2.floor_score
    assert SequenceIDS().score(np.array([1], dtype=np.int32)).tolist() == [0.0]


def test_mirgu_metadata_aliases_and_coverage():
    from configs.mirgu import MirguConfig
    cfg = MirguConfig()
    assert cfg._filename_to_meta_key("Steering_angle_replay.log") == "Steering_angle_replay_attack"
    assert cfg._filename_to_meta_key("Fuzzing_valid_IDs_DoS.log") == "Fuzzing_valid_IDs_and_DoS_attack"
    assert cfg._filename_to_meta_key("Reverse_speedometer_fuzzing_attack.log") == "Reverse_speedometer_and_fuzzing_attack"
    assert cfg._filename_to_meta_key("DoS_attack.log") == "DoS_attack"
    if not (cfg.data_root / "Attack" / "Attacks_metadata.json").exists():
        pytest.skip("CAN-MIRGU not installed here")
    cov = cfg.metadata_coverage()
    assert cov["unmatched"] == [] and len(cov["matched"]) == 36 and cov["n_metadata_keys"] == 36
    assert {"Steering_angle_replay.log", "Fuzzing_valid_IDs_DoS.log",
            "Reverse_speedometer_fuzzing_attack.log"} <= set(cov["matched"])
    cfg.require_full_coverage(36)
    with pytest.raises(ValueError, match="coverage"):
        cfg.require_full_coverage(37)
