"""Fixture-level checks of frozen ROAD recovery and selected-record omission."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.statgraph import data
from step3.revision_followup.common import file_hash

READER = Path(__file__).resolve().parents[1] / "external/road_transformer/scripts/road_data.py"


@pytest.fixture
def prepared(tmp_path):
    assert READER.is_file(), "The release must include its own data-only ROAD adapter"
    reader = data._external_reader(READER, file_hash(READER))
    arrays, captures, metadata = {}, [], {}
    for split, suffix in [("train", 1), ("val", 2), ("test", 3)]:
        buckets = {k: [] for k in ["timestamps", "header", "payload", "labels", "capture_index", "window_start"]}
        for attack_class, family in reader.FAMILIES:
            index = len(captures)
            name = f"{family}_{suffix}"
            path = tmp_path / (name + ".log")
            relative = np.r_[0, 32_000_000 + np.arange(1, 75)]
            ids = np.where(np.arange(75) % 2 == 0, 0x101, 0x102)
            payload = np.tile(np.array([0xAA, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77]), (75, 1))
            # Byte-distinct raw captures; relative times and selected geometry agree.
            absolute = (1_110_000_000 + index * 1000) * 1_000_000 + relative
            lines = [f"({int(t)//1_000_000}.{int(t)%1_000_000:06d}) can0 {int(cid):03X}#AA11223344556677\n"
                     for t, cid in zip(absolute, ids)]
            path.write_text("".join(lines), encoding="ascii")
            metadata[name] = {"injection_interval": ["32.000032", "32.000032"],
                              "modified": False, "injection_id": "101", "injection_data_str": "AAXXXXXXXXXXXXXX"}
            starts = [0, 30, 45, 60]  # one unselected W15 gap, then three adjacent windows
            node_labels = np.zeros(75, dtype=np.int64)
            node_labels[32] = attack_class
            for start in starts:
                rows = np.arange(start, start + 15)
                buckets["timestamps"].append((relative[rows] / 1_000_000).astype(np.float32))
                buckets["header"].append((ids[rows, None] >> np.array([12, 8, 4, 0])) & 15)
                buckets["payload"].append(payload[rows])
                buckets["labels"].append(int(node_labels[rows].max()))
                buckets["capture_index"].append(index)
                buckets["window_start"].append(start)
            captures.append({"path": str(path), "sha256": file_hash(path), "split": split,
                             "capture_index": index, "capture_name": name, "attack_class": attack_class,
                             "selected_window_start_rows": starts})
        arrays.update({split + "_" + k: np.asarray(v) for k, v in buckets.items()})
    meta_path = tmp_path / "capture_metadata.json"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    path = tmp_path / "road_development.npz"
    np.savez_compressed(path, **arrays)
    manifest = {"adapter_source": {"path": str(READER), "sha256": file_hash(READER)},
                "metadata_source": {"path": str(meta_path), "sha256": file_hash(meta_path)},
                "window_size": 15, "stride": 15, "represented_class_ids": [0, 2, 3, 4, 5, 6],
                "captures": captures, "artifacts": {"npz_sha256": file_hash(path)}}
    path.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
    return path, arrays, manifest


def test_recovery_uses_exact_microseconds_and_preserves_splits(prepared):
    path, original, _ = prepared
    splits, receipt = data.load_data(path)
    assert set(splits) == {"train", "val", "test"}
    assert receipt["source_hashes_and_membership_verified"]
    assert receipt["class_map"] == {"0": 0, "2": 1, "3": 2, "4": 3, "5": 4, "6": 5}
    for name, split in splits.items():
        assert split["ids"].shape == (20, 15)
        assert split["payload"].shape == (20, 15, 8)
        assert np.count_nonzero(split["node_labels"]) == 5
        assert np.array_equal(split["window_labels"], split["node_labels"].max(axis=1))
        assert np.array_equal(split["timestamps"], original[name + "_timestamps"])
        assert np.array_equal(split["capture_index"], original[name + "_capture_index"])
        assert np.array_equal(split["window_start"], original[name + "_window_start"])
        # Float32 loses the distinction, but the integer parser labels only row 32.
        assert split["timestamps"][1, 1] == split["timestamps"][1, 2]
        assert split["timestamps_us"][1, 1] != split["timestamps_us"][1, 2]
        assert split["node_labels"][1, 1] == 0 and split["node_labels"][1, 2] == 1
        assert all(not array.flags.writeable for array in split.values())
        assert data._hash_split(split) == receipt["split_hashes"][name]
    assert not (set(splits["train"]["capture_index"]) & set(splits["test"]["capture_index"]))


def test_rejects_changed_raw_source(prepared):
    path, _, manifest = prepared
    raw = Path(manifest["captures"][0]["path"])
    raw.write_bytes(raw.read_bytes().replace(b"AA11223344556677", b"AA11223344556678", 1))
    with pytest.raises(ValueError, match="Raw capture source hash changed"):
        data.load_data(path)


def test_rejects_changed_npz_bytes(prepared):
    path, _, _ = prepared
    with path.open("ab") as target:
        target.write(b"changed")
    with pytest.raises(ValueError, match="NPZ hash"):
        data.load_data(path)


def test_rejects_refrozen_membership_disagreement(prepared):
    path, arrays, manifest = prepared
    arrays["train_window_start"][0] = 15
    np.savez_compressed(path, **arrays)
    manifest["artifacts"]["npz_sha256"] = file_hash(path)
    path.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="membership changed"):
        data.load_data(path)


def test_masks_pair_counts_protect_attack_windows_and_do_not_mutate(prepared):
    splits, _ = data.load_data(prepared[0])
    before = {name: data._hash_split(split) for name, split in splits.items()}
    train = splits["train"]
    masks, receipt = data.make_masks(train, .25, 42)
    assert receipt["input_unchanged"]
    assert receipt["eligible_frames"] == 225
    assert receipt["protected_attack_windows"] == 5
    for mode, keep in masks.items():
        assert keep.shape == (20, 15) and keep.dtype == np.bool_
        assert keep[train["window_labels"] != 0].all()
        assert receipt["modes"][mode]["removed_frames"] == 50
        assert receipt["modes"][mode]["removed_fraction_eligible"] == pytest.approx(50/225)
    for capture in receipt["captures"]:
        selected = np.flatnonzero((train["capture_index"] == capture["capture_index"]) & (train["window_labels"] == 0))
        ids = train["ids"][selected].ravel()
        for cid in np.unique(ids):
            positions = np.flatnonzero(ids == cid)
            for mode in masks:
                kept = masks[mode][selected].ravel()[positions]
                assert kept[0] and kept[-1]
                assert int((~kept).sum()) == int(np.floor(.25*len(positions)))
    assert {name: data._hash_split(split) for name, split in splits.items()} == before
    repeat, _ = data.make_masks(train, .25, 42)
    assert all(np.array_equal(masks[mode], repeat[mode]) for mode in masks)


def test_mask_selection_uses_original_order_and_handles_empty_windows(prepared):
    train = data.load_data(prepared[0])[0]["train"]
    masks, _ = data.make_masks(train, .25, 42)
    order = np.random.default_rng(17).permutation(len(train["ids"]))
    reordered = {key: value[order] for key, value in train.items()}
    permuted, _ = data.make_masks(reordered, .25, 42)
    for mode in masks:
        assert np.array_equal(permuted[mode], masks[mode][order])
    empty, receipt = data.make_masks(train, 1., 42)
    for mode in empty:
        assert receipt["modes"][mode]["empty_windows"] == 5
        assert empty[mode][train["window_labels"] != 0].all()
    zero, receipt = data.make_masks(train, 0., 42)
    assert all(keep.all() for keep in zero.values())
    assert receipt["modes"]["random"]["removed_frames"] == 0


@pytest.mark.parametrize("fraction,seed", [(-.1, 42), (1.1, 42), (float("nan"), 42), (.1, -1), (.1, True)])
def test_mask_parameter_validation(fraction, seed):
    with pytest.raises(ValueError):
        data.make_masks({}, fraction, seed)
