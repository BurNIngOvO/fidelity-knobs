"""Synthetic campaigns exercise provenance and metric recomputation."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
pytest.importorskip("torch", reason="optional StatGraph/deep dependency")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step3.revision_followup.common import array_hash, file_hash
from step3.statgraph.report import load_complete, tables, write_report
from step3.statgraph.run import measure, window_scores


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def campaign(tmp_path):
    config = {"seeds": [1, 2, 3], "levels": [.05, .1, .25], "window_size": 15, "classes": 6,
              "epochs": 30, "hidden_dim": 32, "dropout": .5}
    labels = np.array([0, 1, 1, 0, 2, 2], dtype=np.int64)
    split = {"window_labels": labels, "node_labels": np.repeat(labels[:, None], 15, axis=1),
             "capture_index": np.repeat(np.array([4, 7], dtype=np.int64), 3),
             "window_start": np.array([0, 15, 30, 0, 15, 30], dtype=np.int64)}
    inputs = {"test": {k: array_hash(v) for k, v in split.items()}, "train": {}, "val": {}}
    manifest = {"array_hashes": inputs, "source_hashes_and_membership_verified": True,
                "split_hashes": {"train": "immutable-training-input"},
                "counts": {name: {"windows": 6, "nodes": 90, "positive_windows": 2, "positive_nodes": 30}
                           for name in ("train", "val", "test")}}
    source = tmp_path / "source.py"
    source.write_text("# Independently generated test source\n", encoding="utf-8")
    snapshot = tmp_path / "source_snapshot"
    snapshot.mkdir()
    shutil.copy2(source, snapshot / source.name)
    body = {"protocol": {"config": config, "data_provenance": manifest}, "inputs": inputs,
            "sources": {str(source): file_hash(source)}, "environment": {"test": True}}
    signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    save(tmp_path / "FREEZE.json", dict(body, signature=signature))
    save(tmp_path / "config.json", config)
    save(tmp_path / "input_hashes.json", inputs)
    save(tmp_path / "data_manifest.json", manifest)
    rows = []
    for mode, level in [("baseline", 0.)] + [(m, lev) for lev in config["levels"] for m in ("random", "contiguous")]:
        for seed in config["seeds"]:
            key = f"{mode}_{level:g}_seed_{seed}"
            folder = tmp_path / key
            folder.mkdir()
            masks = {m: np.ones((6, 15), bool) for m in ("random", "contiguous")}
            removed = int(60 * level)
            masks["random"].ravel()[:removed] = False
            if removed:
                masks["contiguous"].ravel()[60 - removed:60] = False
            keep = np.ones((6, 15), bool) if mode == "baseline" else masks[mode]
            np.savez_compressed(folder / "train_mask.npz", keep=keep)
            receipt = {"seed": seed, "fraction": level, "input_unchanged": True,
                       "matched_per_capture_id_counts_spans_anchors": True,
                       "input_sha256_before": "immutable-training-input", "input_sha256_after": "immutable-training-input",
                       "eligible_frames": 60, "modes": {m: {"mask_sha256": array_hash(mask),
                           "removed_frames": removed, "empty_windows": int((~mask.any(axis=1)).sum())}
                           for m, mask in masks.items()}}
            save(folder / "omission_receipt.json", receipt)
            risk = np.array([.4, .35, .8, .3, .6, .9], dtype=np.float32)
            risk[1] += .05 * seed + level * (1 if mode == "contiguous" else -1)
            probabilities = np.repeat(np.repeat((risk / 5)[:, None, None], 15, axis=1), 6, axis=2)
            probabilities[:, :, 0] = 1 - risk[:, None]
            np.savez_compressed(folder / "test_predictions.npz", **split, probabilities=probabilities,
                                window_scores=window_scores(probabilities))
            (folder / "best.pt").write_bytes(b"synthetic checkpoint; never deserialized")
            row = {"key": key, "seed": seed, "condition": mode, "level": level, "freeze": signature,
                   "selected_epoch": seed + 1, "elapsed_seconds": 1., "metrics": measure(split, probabilities),
                   "removed_nodes": int((~keep).sum()), "empty_training_graphs": int((~keep.any(axis=1)).sum()),
                   "mask_sha256": array_hash(keep), "mask_file_sha256": file_hash(folder / "train_mask.npz"),
                   "predictions_sha256": file_hash(folder / "test_predictions.npz"),
                   "checkpoint_sha256": file_hash(folder / "best.pt"), "initial_parameters_sha256": f"init-{seed}"}
            save(folder / "result.json", row)
            rows.append(row)
    save(tmp_path / "results.json", {"complete": True, "input_integrity_verified": True,
                                    "freeze": signature, "trials": rows})
    return tmp_path


def test_complete_campaign_generates_self_contained_report_and_all_seed_tables(campaign):
    integrity = write_report(campaign)
    assert integrity["trials_verified"] == integrity["prediction_hashes_and_metrics_verified"] == 21
    config, rows, receipts, _, _ = load_complete(campaign)
    trials, summary, paired, captures = tables(config, rows, receipts)
    assert (len(trials), len(summary), len(paired), len(captures)) == (21, 14, 18, 42)
    for item in paired:
        assert item["contiguous_minus_random"] == item["contiguous"] - item["random"]
    assert any(r["empty_training_graphs"] > 0 for r in trials)
    page = (campaign / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in page and '<script src=' not in page
    assert "三个种子" in page and "不报告显著性检验" in page
    for name in ("report.md", "auc.png", "auc.pdf", "trials.csv", "summary.csv", "paired.csv", "per_capture.csv", "integrity.json"):
        assert (campaign / name).stat().st_size > 30


@pytest.mark.parametrize("mutation,match", [
    ("incomplete", "incomplete"), ("missing_trial", "trial grid"), ("duplicate_trial", "trial grid"),
    ("freeze", "FREEZE signature"), ("source", "Source hash"), ("snapshot", "Snapshot hash"),
    ("prediction", "Artifact hash"), ("metrics", "Recomputed metrics"),
    ("result", "Saved trial"), ("initialization", "initial parameters"), ("manifest", "data provenance"),
])
def test_rejects_incomplete_stale_or_corrupted_results(campaign, mutation, match):
    path = campaign / "results.json"
    results = json.loads(path.read_text())
    if mutation == "incomplete":
        results["complete"] = False
    elif mutation == "missing_trial":
        results["trials"].pop()
    elif mutation == "duplicate_trial":
        results["trials"][-1] = results["trials"][0]
    elif mutation == "freeze":
        freeze_path = campaign / "FREEZE.json"
        frozen = json.loads(freeze_path.read_text())
        frozen["environment"]["changed"] = True
        save(freeze_path, frozen)
    elif mutation in ("source", "snapshot"):
        source = campaign / "source.py" if mutation == "source" else campaign / "source_snapshot/source.py"
        source.write_text("changed", encoding="utf-8")
    elif mutation == "prediction":
        (campaign / results["trials"][0]["key"] / "test_predictions.npz").write_bytes(b"corrupted")
    elif mutation in ("metrics", "initialization"):
        row = results["trials"][-1]
        if mutation == "metrics":
            row["metrics"]["window_auc"] += 1e-12
        else:
            row["initial_parameters_sha256"] = "different-parameters"
        save(campaign / row["key"] / "result.json", row)
    elif mutation == "result":
        row = dict(results["trials"][0], selected_epoch=99)
        save(campaign / row["key"] / "result.json", row)
    elif mutation == "manifest":
        manifest_path = campaign / "data_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["counts"]["train"]["nodes"] += 1
        save(manifest_path, manifest)
    save(path, results)
    with pytest.raises(ValueError, match=match):
        load_complete(campaign)
    assert not (campaign / "report.html").exists()
