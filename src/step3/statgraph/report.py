"""Verify and report the complete three-seed StatGraph-inspired ROAD pilot."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.paths import guard_write
from step3.revision_followup.common import array_hash, file_hash, write_json
from .run import measure, window_scores

METRICS = ("window_auc", "macro_capture_auc")
LABELS = {"window_auc": "Pooled window AUC", "macro_capture_auc": "Macro capture AUC"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_complete(directory):
    """Recompute metrics from hashed predictions before creating any report."""
    directory = Path(directory).resolve()
    config, frozen = read(directory / "config.json"), read(directory / "FREEZE.json")
    results_digest = file_hash(directory / "results.json")
    results, manifest = read(directory / "results.json"), read(directory / "data_manifest.json")
    body = {key: frozen[key] for key in ("protocol", "inputs", "sources", "environment")}
    signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    require(signature == frozen["signature"] == results["freeze"], "FREEZE signature mismatch")
    require(body["protocol"]["config"] == config, "Frozen configuration mismatch")
    require(body["protocol"]["data_provenance"] == manifest, "Frozen data provenance mismatch")
    require(bool(body["sources"]), "No frozen sources")
    for source, digest in body["sources"].items():
        path = Path(source)
        require(path.is_file() and file_hash(path) == digest, f"Source hash mismatch: {source}")
        name = "availability_transform.py" if path.parent.name == "availability" else path.name
        snapshot = directory / "source_snapshot" / name
        require(snapshot.is_file() and file_hash(snapshot) == digest, f"Snapshot hash mismatch: {name}")
    require(results.get("complete") is True and results.get("input_integrity_verified") is True,
            "Campaign is incomplete or input verification failed")
    require(read(directory / "input_hashes.json") == body["inputs"] == manifest["array_hashes"],
            "Frozen input hashes disagree")
    require(manifest["source_hashes_and_membership_verified"] is True, "Data membership not verified")
    require(len(set(config["seeds"])) == len(config["seeds"]) == 3 and
            len(set(config["levels"])) == len(config["levels"]) == 3,
            "Expected three seeds and three omission levels")
    require(config["window_size"] == 15 and config["classes"] == 6, "Unexpected pilot geometry")
    conditions = [("baseline", 0.0)] + [(mode, level) for level in config["levels"]
                                       for mode in ("random", "contiguous")]
    expected = {(mode, level, seed) for mode, level in conditions for seed in config["seeds"]}
    rows = results["trials"]
    actual = [(r["condition"], r["level"], r["seed"]) for r in rows]
    require(len(actual) == len(expected) == 21 and set(actual) == expected, "Incomplete/duplicate trial grid")
    receipts, initial, files = {}, {}, {}
    for row in rows:
        mode, level, seed = row["condition"], row["level"], row["seed"]
        key = f"{mode}_{level:g}_seed_{seed}"
        require(row["key"] == key and row["freeze"] == signature, "Trial key/freeze mismatch")
        folder = directory / key
        require(read(folder / "result.json") == row, f"Saved trial differs: {key}")
        for filename, field in (("test_predictions.npz", "predictions_sha256"),
                                ("train_mask.npz", "mask_file_sha256"), ("best.pt", "checkpoint_sha256")):
            require(file_hash(folder / filename) == row[field], f"Artifact hash mismatch: {key}/{filename}")
        with np.load(folder / "test_predictions.npz", allow_pickle=False) as saved:
            split = {name: saved[name] for name in ("window_labels", "node_labels", "capture_index", "window_start")}
            probabilities, scores = saved["probabilities"], saved["window_scores"]
        for name, array in split.items():
            require(array_hash(array) == body["inputs"]["test"][name], f"Test membership mismatch: {key}/{name}")
        require(probabilities.shape == (*split["node_labels"].shape, config["classes"]) and
                split["node_labels"].shape == (len(split["window_labels"]), config["window_size"]),
                f"Prediction geometry mismatch: {key}")
        require(np.isfinite(probabilities).all() and np.all((probabilities >= 0) & (probabilities <= 1)) and
                np.allclose(probabilities.sum(-1), 1, rtol=1e-5, atol=1e-6), f"Invalid probabilities: {key}")
        require(np.array_equal(scores, window_scores(probabilities)), f"Saved window scores mismatch: {key}")
        require(measure(split, probabilities) == row["metrics"], f"Recomputed metrics mismatch: {key}")
        with np.load(folder / "train_mask.npz", allow_pickle=False) as saved:
            keep = saved["keep"]
        require(keep.dtype == np.bool_ and keep.shape == (manifest["counts"]["train"]["windows"], 15),
                f"Mask geometry mismatch: {key}")
        require(array_hash(keep) == row["mask_sha256"] and int((~keep).sum()) == row["removed_nodes"] and
                int((~keep.any(axis=1)).sum()) == row["empty_training_graphs"], f"Mask statistics mismatch: {key}")
        receipt = read(folder / "omission_receipt.json")
        require(receipt["seed"] == seed and receipt["fraction"] == level and receipt["input_unchanged"] and
                receipt["matched_per_capture_id_counts_spans_anchors"] and
                receipt["input_sha256_before"] == receipt["input_sha256_after"] == manifest["split_hashes"]["train"],
                f"Omission receipt mismatch: {key}")
        if mode == "baseline":
            require(keep.all(), "Baseline mask removed frames")
        else:
            mode_receipt = receipt["modes"][mode]
            require(mode_receipt["mask_sha256"] == row["mask_sha256"] and
                    mode_receipt["removed_frames"] == row["removed_nodes"] and
                    mode_receipt["empty_windows"] == row["empty_training_graphs"], f"Receipt counts mismatch: {key}")
        require(initial.setdefault(seed, row["initial_parameters_sha256"]) == row["initial_parameters_sha256"],
                "Same-seed initial parameters differ")
        receipts[mode, level, seed] = receipt
        files[key] = {"result_sha256": file_hash(folder / "result.json"),
                      "predictions_sha256": row["predictions_sha256"], "metrics_recomputed": True}
    for seed in config["seeds"]:
        for level in config["levels"]:
            require(receipts["random", level, seed] == receipts["contiguous", level, seed],
                    "Paired omission receipts differ")
            pair = [r for r in rows if r["seed"] == seed and r["level"] == level]
            require(len({r["removed_nodes"] for r in pair}) == 1, "Paired removal counts differ")
    require(file_hash(directory / "results.json") == results_digest, "Results changed during verification")
    integrity = {"complete": True, "freeze_signature": signature, "trials_verified": len(rows),
                 "sources_and_snapshots_verified": len(body["sources"]), "results_sha256": results_digest,
                 "results_hash_scope": "Recorded after consistency checks; not an external pre-existing attestation.",
                 "prediction_hashes_and_metrics_verified": len(rows), "mask_and_checkpoint_hashes_verified": len(rows),
                 "test_array_hashes_verified": ["window_labels", "node_labels", "capture_index", "window_start"],
                 "paired_receipts_verified": 9, "same_seed_initial_parameters_verified": True, "trial_files": files}
    return config, rows, receipts, manifest, integrity


def tables(config, rows, receipts):
    trials, captures, summary, paired = [], [], [], []
    lookup = {(r["condition"], r["level"], r["seed"]): r for r in rows}
    for row in rows:
        receipt = receipts[row["condition"], row["level"], row["seed"]]
        trials.append({k: row[k] for k in ("key", "condition", "level", "seed", "selected_epoch", "removed_nodes",
                                           "empty_training_graphs", "elapsed_seconds")} | {
            "eligible_nodes": receipt["eligible_frames"],
            "removed_fraction_eligible": row["removed_nodes"] / max(receipt["eligible_frames"], 1),
            **{k: v for k, v in row["metrics"].items() if k != "per_capture"}})
        for capture, result in row["metrics"]["per_capture"].items():
            captures.append({"key": row["key"], "condition": row["condition"], "level": row["level"],
                             "seed": row["seed"], "capture_index": capture, **result})
    for metric in METRICS:
        for mode, level in sorted({(r["condition"], r["level"]) for r in rows}):
            values = [lookup[mode, level, seed]["metrics"][metric] for seed in config["seeds"]]
            summary.append({"metric": metric, "condition": mode, "level": level, "n": len(values),
                            "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                            "minimum": min(values), "maximum": max(values)})
        for level in config["levels"]:
            for seed in config["seeds"]:
                base, random, contiguous = [lookup[mode, lev, seed]["metrics"][metric]
                                            for mode, lev in (("baseline", 0.), ("random", level), ("contiguous", level))]
                paired.append({"metric": metric, "level": level, "seed": seed, "baseline": base,
                               "random": random, "contiguous": contiguous, "contiguous_minus_random": contiguous - random,
                               "random_minus_baseline": random - base, "contiguous_minus_baseline": contiguous - base})
    return trials, summary, paired, captures


def export_csv(path, rows):
    with guard_write(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(directory, config, rows):
    lookup = {(r["condition"], r["level"], r["seed"]): r["metrics"] for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    levels = [0.] + config["levels"]
    for ax, metric in zip(axes, METRICS):
        base = [lookup["baseline", 0., seed][metric] for seed in config["seeds"]]
        ax.axhline(np.mean(base), color="#475569", linestyle=":", label="Baseline mean")
        for seed, marker in zip(config["seeds"], ("o", "s", "^")):
            ax.scatter(0, lookup["baseline", 0., seed][metric], color="#475569", marker=marker,
                       s=32, label=f"Seed {seed}", zorder=4)
        for mode, color in (("random", "#187e85"), ("contiguous", "#b74f32")):
            values = []
            for seed, marker in zip(config["seeds"], ("o", "s", "^")):
                ys = [lookup["baseline", 0., seed][metric]] + [lookup[mode, level, seed][metric] for level in config["levels"]]
                values.append(ys)
                ax.plot(np.array(levels) * 100, ys, color=color, alpha=.42, linewidth=.8, marker=marker, markersize=4)
            ax.plot(np.array(levels) * 100, np.mean(values, axis=0), color=color, linewidth=2.2, label=f"{mode.title()} mean")
        ax.set(title=LABELS[metric], xlabel="Requested omission among eligible records (%)", ylabel="AUC",
               xticks=np.array(levels) * 100)
        ax.grid(alpha=.18)
        ax.legend(fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(guard_write(directory / f"auc.{extension}"), dpi=180)
    plt.close(fig)


def table(headers, rows):
    md = "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n"
    md += "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)
    markup = "<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr></thead><tbody>"
    markup += "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return md, markup + "</tbody></table>"


def write_report(directory):
    directory = guard_write(directory)
    config, rows, receipts, manifest, integrity = load_complete(directory)
    trials, summary, paired, captures = tables(config, rows, receipts)
    for name, values in (("trials", trials), ("summary", summary), ("paired", paired), ("per_capture", captures)):
        export_csv(directory / f"{name}.csv", values)
    plot(directory, config, rows)
    md, web = ["# StatGraph-inspired ROAD 补充实验\n"], ["<h1>StatGraph-inspired ROAD 补充实验</h1>"]

    def paragraph(text):
        md.append(text + "\n")
        web.append("<p>" + html.escape(text) + "</p>")

    def add_table(title, headers, values):
        markdown, markup = table(headers, values)
        md.extend(["## " + title + "\n", markdown + "\n"])
        web.extend(["<h2>" + html.escape(title) + "</h2>", markup])

    paragraph(f"已完成并核验 {len(rows)} 次重新训练：3 个配对种子 ×（baseline + 3 个删除比例 × 2 种删除方式）。所有保存的预测均通过哈希校验，指标已由 run.measure 重新计算并与结果逐项核对。")
    paragraph("这是对已发表 StatGraph 图学习方法的独立 PyTorch 实现与 ROAD 适配。采用 W=15 的原始固定窗口，而非原方法的 W=400；六分类节点交叉熵训练，两层 32 维 GCN、dropout=0.5；输入 CAN ID、8 字节负载和三项窗口图统计，按固定常数缩放，不输入时间戳。")
    paragraph("删除仅作用于原本完全正常的训练窗口中已选中的记录；攻击窗口保持完整。每个 capture 内，random 与 contiguous 对每个 ID 删除数量相同并保留首末出现。contiguous 指已选正常记录中的连续同 ID 出现，不能解释为原始总线上连续时间段的中断。原始 capture 划分与窗口成员归属固定；每个图按其保留节点重新构图，节点数可变，空图不贡献节点损失。")
    paragraph("连续块造成各内部出现位置被删除的边际概率不均匀，因此这一配对比较同时涵盖位置选择与图上下文变化，不能将全部差异归于单一因素。")
    paragraph(f"固定训练 {config['epochs']} 个 epoch，以验证集节点交叉熵最小的 epoch 选择权重；验证集与测试集不删除记录。窗口异常分数为 max_node[1−P(normal)]。Pooled window AUC 汇总全部测试窗口；Macro capture AUC 对各测试 capture 的 AUC 等权平均。训练包含六类有标签节点，因此这是监督图模型补充实验。")
    paragraph("三个种子的结果用于探索性描述。下表均值、范围及配对差异仅反映本次固定数据划分下的训练/删除随机性；不报告显著性检验、置信区间或对总体性能的确认性结论。图中薄线和符号保留全部种子，粗线表示均值。")
    for metric in METRICS:
        selected = sorted([r for r in summary if r["metric"] == metric], key=lambda r: (r["level"], r["condition"]))
        add_table(LABELS[metric], ["条件", "删除目标", "三种子均值", "最小—最大", "种子 SD"],
                  [[r["condition"], f"{r['level']:.0%}", f"{r['mean']:.4f}",
                    f"{r['minimum']:.4f}—{r['maximum']:.4f}", f"{r['sd']:.4f}"] for r in selected])
        values = []
        for level in config["levels"]:
            chosen = [r for r in paired if r["metric"] == metric and r["level"] == level]
            deltas = [r["contiguous_minus_random"] for r in chosen]
            values.append([f"{level:.0%}"] + [f"{value:+.4f}" for value in deltas] +
                          [f"{np.mean(deltas):+.4f}", f"{np.mean([r['random_minus_baseline'] for r in chosen]):+.4f}",
                           f"{np.mean([r['contiguous_minus_baseline'] for r in chosen]):+.4f}"])
        add_table(LABELS[metric] + "：配对 AUC 差值", ["删除目标"] + [f"C−R，seed {s}" for s in config["seeds"]] +
                  ["平均 C−R", "平均 R−baseline", "平均 C−baseline"], values)
    md.append("![全部种子与均值](auc.png)\n")
    encoded = base64.b64encode((directory / "auc.png").read_bytes()).decode()
    web.append(f'<img alt="全部种子与均值" src="data:image/png;base64,{encoded}">')
    add_table("删除数量与空图", ["条件", "目标", "seed", "实际删除节点", "占可删除节点", "空训练图", "选中 epoch"],
              [[r["condition"], f"{r['level']:.0%}", r["seed"], r["removed_nodes"], f"{r['removed_fraction_eligible']:.2%}",
                r["empty_training_graphs"], r["selected_epoch"]] for r in trials])
    add_table("固定数据规模", ["划分", "窗口", "节点", "攻击窗口", "攻击节点"],
              [[name] + [manifest["counts"][name][key] for key in ("windows", "nodes", "positive_windows", "positive_nodes")]
               for name in ("train", "val", "test")])
    paragraph(f"完整性校验：FREEZE 签名、{integrity['sources_and_snapshots_verified']} 个源文件及快照、21 份预测/训练 mask/权重文件哈希、固定测试成员哈希、逐 trial 结果与总表一致性、相同种子初始参数、9 对删除收据，以及全部重新计算的指标。results.json 的本次 SHA256 为 {integrity['results_sha256']}；它记录本次核验对象，不代表外部预先认证。")
    paragraph("配套文件：trials.csv 保留全部试验；summary.csv 为条件均值与范围；paired.csv 为逐种子配对差异；per_capture.csv 为各 capture 指标；integrity.json 为校验记录；auc.png / auc.pdf 为图。")
    paragraph("方法来源：https://arxiv.org/abs/2311.07056；作者仓库：https://github.com/wangkai-tech23/StatGraph。当前结果对应上述适配协议，不是原论文结果的逐项复现。")
    (directory / "report.md").write_text("\n".join(md), encoding="utf-8")
    style = "body{font:16px/1.65 system-ui,sans-serif;color:#172b35;background:#f4f7f8;margin:0}main{max-width:1100px;margin:32px auto;padding:36px;background:white}h1,h2{color:#155d65}h2{margin-top:32px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px 10px;border-bottom:1px solid #dce5e8;text-align:left}th{background:#edf4f5}img{width:100%;height:auto}p{overflow-wrap:anywhere}"
    (directory / "report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>StatGraph ROAD pilot</title><style>' + style + "</style><main>" + "\n".join(web) + "</main></html>", encoding="utf-8")
    write_json(directory / "integrity.json", integrity)
    return integrity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_report(args.input), ensure_ascii=False))
