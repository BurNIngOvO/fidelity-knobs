"""Fixed supervised ROAD pilot; omission precedes graph construction."""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from core.paths import RUNS_ROOT, guard_write
from step3.revision_followup.common import array_hash, file_hash, freeze, write_json
from .data import DEFAULT_NPZ, load_data, make_masks
from .model import StatGraphGCN, graph_features


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)


def pack_graphs(split, keep=None):
    """Keep original graph memberships; compact surviving nodes, then pad."""
    ids, payload = split["ids"], split["payload"]
    keep = np.ones(ids.shape, dtype=bool) if keep is None else keep
    if keep.shape != ids.shape or keep.dtype != np.bool_:
        raise ValueError("Keep mask must match the original frame geometry")
    n, width = ids.shape
    features = np.zeros((n, width, 12), dtype=np.float32)
    adjacency = np.zeros((n, width, width), dtype=np.float32)
    targets = np.full((n, width), -100, dtype=np.int64)
    for i in range(n):
        features[i], adjacency[i], valid = graph_features(
            ids[i], payload[i], keep[i], window_size=width)
        targets[i, valid] = split["node_labels"][i, keep[i]]
    return TensorDataset(torch.from_numpy(features), torch.from_numpy(adjacency),
                         torch.from_numpy(targets))


def masked_loss(logits, targets):
    count = (targets != -100).sum()
    if count == 0:
        return logits.sum() * 0
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), ignore_index=-100,
        reduction="sum") / count


@torch.inference_mode()
def evaluate(model, loader, device, predictions=False):
    model.eval()
    loss_sum, count, probabilities = 0.0, 0, []
    for x, adj, y in loader:
        x, adj, y = x.to(device), adj.to(device), y.to(device)
        logits = model(x, adj)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite evaluation logits")
        n = int((y != -100).sum())
        loss_sum += float(masked_loss(logits, y)) * n
        count += n
        if predictions:
            probabilities.append(logits.softmax(-1).cpu().numpy())
    if count == 0:
        raise ValueError("Evaluation has no valid nodes")
    return loss_sum / count, np.concatenate(probabilities) if predictions else None


def window_scores(probabilities):
    """Validation/test windows have all W15 nodes, with no omission."""
    return (1.0 - probabilities[..., 0]).max(axis=1)


def measure(split, probabilities):
    scores = window_scores(probabilities)
    y = split["window_labels"] != 0
    per_capture = {}
    for capture in np.unique(split["capture_index"]):
        selected = split["capture_index"] == capture
        truth = y[selected]
        if len(np.unique(truth)) != 2:
            raise ValueError("Each frozen test capture must contain both classes")
        per_capture[str(int(capture))] = {
            "auc": float(roc_auc_score(truth, scores[selected])),
            "average_precision": float(average_precision_score(truth, scores[selected])),
            "windows": int(selected.sum()), "positive_windows": int(truth.sum())}
    return {
        "window_auc": float(roc_auc_score(y, scores)),
        "window_average_precision": float(average_precision_score(y, scores)),
        "macro_capture_auc": float(np.mean([v["auc"] for v in per_capture.values()])),
        "node_auc": float(roc_auc_score((split["node_labels"] != 0).ravel(),
                                       (1.0 - probabilities[..., 0]).ravel())),
        "per_capture": per_capture,
    }


def fit_condition(train_data, val_loader, test_loader, test_split, config, seed, folder):
    seed_all(seed)
    model = StatGraphGCN(hidden_dim=config["hidden_dim"], dropout=config["dropout"],
                        num_classes=config["classes"]).to("cuda")
    initial_hash = array_hash(*[p.detach().cpu().numpy() for p in model.parameters()])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True,
                              generator=generator, num_workers=0)
    checkpoint = folder / "best.pt"
    best, best_epoch, history = float("inf"), None, []
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum, count, steps = 0.0, 0, 0
        for x, adj, y in train_loader:
            x, adj, y = x.to("cuda"), adj.to("cuda"), y.to("cuda")
            n = int((y != -100).sum())
            if n == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x, adj), y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss; no automatic parameter changes")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * n
            count += n
            steps += 1
        val_loss, _ = evaluate(model, val_loader, "cuda")
        row = {"epoch": epoch, "train_node_ce": loss_sum / count,
               "val_node_ce": val_loss, "training_nodes": count, "optimizer_steps": steps}
        history.append(row)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save({"state_dict": model.state_dict(), "seed": seed, "epoch": epoch}, checkpoint)
        write_json(folder / "history.json", history)
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps({"trial": folder.name, **row}), flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True)["state_dict"])
    test_loss, probabilities = evaluate(model, test_loader, "cuda", predictions=True)
    result = {"seed": seed, "selected_epoch": best_epoch, "best_val_node_ce": best,
              "test_node_ce": test_loss, "metrics": measure(test_split, probabilities),
              "elapsed_seconds": time.perf_counter() - started,
              "initial_parameters_sha256": initial_hash, "checkpoint_sha256": file_hash(checkpoint)}
    prediction_path = folder / "test_predictions.npz"
    np.savez_compressed(prediction_path, probabilities=probabilities,
                        window_scores=window_scores(probabilities),
                        window_labels=test_split["window_labels"],
                        node_labels=test_split["node_labels"],
                        capture_index=test_split["capture_index"], window_start=test_split["window_start"])
    result["predictions_sha256"] = file_hash(prediction_path)
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def split_hashes(splits):
    return {name: {key: array_hash(value) for key, value in sorted(split.items())}
            for name, split in splits.items()}


def run(config_path, npz_path, output):
    output = guard_write(output)
    if not output.is_relative_to(RUNS_ROOT.resolve()) or output == RUNS_ROOT.resolve():
        raise ValueError("Use a new directory under outputs/runs")
    if output.exists():
        raise ValueError("Output already exists; preserve it and use a new run directory")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no silent CPU fallback")
    splits, data_manifest = load_data(npz_path)
    if any(split["ids"].shape[1] != config["window_size"] for split in splits.values()):
        raise ValueError("Unexpected frozen window geometry")
    inputs = split_hashes(splits)
    sources = sorted(Path(__file__).parent.glob("*.py")) + [config_path,
                Path(__file__).parents[1] / "availability" / "transform.py",
                Path(__file__).parents[1] / "revision_followup" / "common.py",
                Path(__file__).parents[2] / "core" / "paths.py",
                Path(data_manifest["adapter_source"]["path"]),
                Path(data_manifest["metadata_source"]["path"]), npz_path.with_suffix(".json")]
    runtime = {"torch": torch.__version__, "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0), "python": sys.version,
               "interpreter": sys.executable, "torch_module": torch.__file__}
    signature = freeze(output, {"config": config, "runtime": runtime,
                                "data_provenance": data_manifest}, inputs, sources)
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    for path in sources:
        name = "availability_transform.py" if path.parent.name == "availability" else path.name
        shutil.copy2(path, snapshot / name)
    write_json(output / "data_manifest.json", data_manifest)
    write_json(output / "config.json", config)
    write_json(output / "input_hashes.json", inputs)
    validation = pack_graphs(splits["val"])
    test = pack_graphs(splits["test"])
    val_loader = DataLoader(validation, batch_size=config["batch_size"], num_workers=0)
    test_loader = DataLoader(test, batch_size=config["batch_size"], num_workers=0)
    conditions = [("baseline", 0.0)] + [(mode, level) for level in config["levels"]
                                                 for mode in ("random", "contiguous")]
    results = []
    initial_hashes = {}
    for mode, level in conditions:
        for seed in config["seeds"]:
            key = f"{mode}_{level:g}_seed_{seed}"
            folder = output / key
            folder.mkdir()
            masks, receipt = make_masks(splits["train"], level, seed)
            keep = np.ones(splits["train"]["ids"].shape, dtype=bool) if mode == "baseline" else masks[mode]
            np.savez_compressed(folder / "train_mask.npz", keep=keep)
            write_json(folder / "omission_receipt.json", receipt)
            train = pack_graphs(splits["train"], keep)
            result = fit_condition(train, val_loader, test_loader, splits["test"], config, seed, folder)
            result.update(key=key, condition=mode, level=level, freeze=signature,
                          removed_nodes=int((~keep).sum()),
                          empty_training_graphs=int((~keep.any(axis=1)).sum()),
                          mask_sha256=array_hash(keep),
                          mask_file_sha256=file_hash(folder / "train_mask.npz"))
            expected = initial_hashes.setdefault(seed, result["initial_parameters_sha256"])
            if expected != result["initial_parameters_sha256"]:
                raise RuntimeError("Same-seed conditions did not start from identical parameters")
            write_json(folder / "result.json", result)
            results.append(result)
            write_json(output / "results.json", {"complete": False, "freeze": signature,
                                                   "trials": results})
            print(json.dumps({"completed": key, "metrics": result["metrics"]}), flush=True)
    if split_hashes(splits) != inputs:
        raise RuntimeError("Original inputs were mutated during the campaign")
    frozen = json.loads((output / "FREEZE.json").read_text(encoding="utf-8"))
    if any(file_hash(path) != digest for path, digest in frozen["sources"].items()):
        raise RuntimeError("Source changed during the campaign")
    write_json(output / "results.json", {"complete": True, "freeze": signature,
        "input_integrity_verified": True, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "trials": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--data", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config.resolve(), args.data.resolve(), args.output.resolve())
