"""Validate and report a complete availability campaign; never alter its inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.paths import guard_write
from step3.constants import BASELINE_DISPLAY, DATASET_NAMES, PROJECT_ROOT
from step3.revision_followup.common import array_hash, file_hash, read_records, write_json
from .run import export_csv, expected_keys, summarize

PRIMARY = "contiguous_minus_random"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_freeze(freeze, name):
    """Recreate common.freeze's signed body and verify every live source."""
    body = {key: freeze[key] for key in ("protocol", "inputs", "sources", "environment")}
    signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    require(signature == freeze["signature"], f"{name}: FREEZE body signature differs")
    require(bool(body["sources"]), f"{name}: FREEZE contains no source hashes")
    for source, digest in body["sources"].items():
        require(Path(source).is_file(), f"{name}: frozen source missing: {source}")
        require(file_hash(source) == digest, f"{name}: frozen source hash differs: {source}")
    return len(body["sources"])


def load_complete(directory):
    config = read(directory / "config.json")
    summaries, diagnostics_rows, checks = {}, [], []
    for name in config["datasets"]:
        folder = directory / name
        freeze, summary = read(folder / "FREEZE.json"), read(folder / "results.json")
        sources_verified = verify_freeze(freeze, name)
        require(freeze["protocol"]["config"] == config, f"{name}: frozen configuration differs")
        require(summary["complete"] and summary["input_integrity_verified"], f"{name}: incomplete")
        require(summary["freeze"] == freeze["signature"], f"{name}: result freeze differs")
        rows = read_records(folder / "checkpoint.jsonl")
        require({r["key"] for r in rows} == expected_keys(config), f"{name}: incomplete trial grid")
        require(len(rows) == summary["trials"] == len(expected_keys(config)), f"{name}: trial count differs")
        require(summary["probe_evaluations"] == len(rows) * len(config["probes"]), f"{name}: probe count differs")
        require(len(summary["averages"]) == (1 + 2 * len(config["levels"])) * len(config["probes"]),
                f"{name}: mean table incomplete")
        require(len(summary["cells"]) == 3 * len(config["levels"]) * len(config["probes"]),
                f"{name}: contrast table incomplete")
        require(len(summary["per_attack_cells"]) == len(summary["cells"]) * len(config["expected_attacks"][name]),
                f"{name}: per-attack table incomplete")
        fresh = summarize(rows, config, name)
        for key in ("averages", "cells", "per_attack_cells"):
            require(summary[key] == fresh[key], f"{name}: recomputed {key} differs from saved results")
        summary.update(fresh)
        stored = {}
        for row in rows:
            require(row["freeze"] == freeze["signature"], f"{name}/{row['key']}: freeze mismatch")
            require(set(row["results"]) == set(config["probes"]), f"{name}: probe coverage differs")
            for result in row["results"].values():
                require(set(result["per_attack"]) == set(config["expected_attacks"][name]), f"{name}: attack coverage differs")
                values = list(result["per_attack"].values())
                require(all(np.isfinite(v) and 0 <= v <= 1 for v in values), f"{name}: invalid attack AUC")
                require(np.isclose(result["auc"], np.mean(values), atol=1e-14, rtol=0), f"{name}: wrong macro AUC")
            diagnostic = read(folder / "diagnostics" / f"{row['key']}.json")
            with np.load(folder / "masks" / f"{row['key']}.npz", allow_pickle=False) as archive:
                keep = archive["keep"]
            require(keep.dtype == np.bool_ and keep.ndim == 1, f"{name}: invalid stored mask")
            require(array_hash(keep) == row["mask_sha256"], f"{name}: mask hash differs")
            require(len(keep) == diagnostic["original"]["count"], f"{name}: mask input count differs")
            require(int(keep.sum()) == diagnostic["changed"]["count"] == row["retained_frames"],
                    f"{name}: retained count differs")
            require(diagnostic["global_span_preserved"] and diagnostic["per_id_counts_matched_to_mask"],
                    f"{name}: diagnostic invariants failed")
            require(diagnostic["original"]["span_seconds"] == diagnostic["changed"]["span_seconds"],
                    f"{name}: global span changed")
            for item in diagnostic["per_id"]:
                count = item["original"]["count"]
                expected = min(int(np.floor(row["level"] * count)), max(count - 2, 0))
                require(item["endpoints_preserved"] and item["removed_count"] == expected,
                        f"{name}: per-ID omission protocol differs")
                require(item["changed"]["count"] == count - expected and
                        item["changed"]["span_seconds"] == item["original"]["span_seconds"],
                        f"{name}: per-ID count/span invalid")
            stored[row["seed"], row["level"], row["condition"]] = diagnostic
            diagnostics_rows.append(flat_diagnostic(name, row, diagnostic))
        pairs = 0
        for seed in config["seeds"]:
            for level in config["levels"]:
                a, b = [stored[seed, level, mode] for mode in ("random", "contiguous")]
                aa, bb = [{r["can_id"]: r for r in d["per_id"]} for d in (a, b)]
                require(set(aa) == set(bb), f"{name}: unmatched ID support")
                for cid in aa:
                    x, y = aa[cid]["changed"], bb[cid]["changed"]
                    require(x["count"] == y["count"] and x["span_seconds"] == y["span_seconds"],
                            f"{name}: random/contiguous count/span mismatch")
                    require((x["mean_iat"] is None and y["mean_iat"] is None) or
                            np.isclose(x["mean_iat"], y["mean_iat"], rtol=1e-12, atol=1e-15),
                            f"{name}: unmatched per-ID mean IAT")
                pairs += 1
        summaries[name] = summary
        cache_flags = [v.get("cache_hit") for r in rows for v in r["results"].values()]
        cache_known = all(isinstance(flag, bool) for flag in cache_flags)
        checks.append({"dataset": name, "trials": len(rows), "probe_evaluations": summary["probe_evaluations"],
                       "matched_pairs": pairs, "freeze": freeze["signature"], "passed": True,
                       "freeze_body_signature_verified": True, "source_files_verified": sources_verified,
                       "raw_statistics_recomputed_exactly": True,
                       "fresh_probe_fits_recorded": sum(flag is False for flag in cache_flags) if cache_known else None,
                       "cache_hit_results_recorded": sum(cache_flags) if cache_known else None})
    integrity = {"complete": True, "datasets": checks, "trials": sum(x["trials"] for x in checks),
                 "probe_evaluations": sum(x["probe_evaluations"] for x in checks),
                 "matched_pairs": sum(x["matched_pairs"] for x in checks),
                 "verification": ["FREEZE SHA256 over protocol/inputs/sources/environment",
                                  "Every declared live source matches its frozen SHA256",
                                  "Raw checkpoint recomputation of all means and macro/per-attack statistical tables; exact equality",
                                  "Config-derived coverage, mask SHA256/counts, matched per-ID count/span/mean IAT"],
                 "evaluation_count_definition": "Logical probe evaluations, including any feature-identical cache reuse; not independent model fits."}
    for key in ("fresh_probe_fits_recorded", "cache_hit_results_recorded"):
        integrity[key] = sum(c[key] for c in checks) if all(c[key] is not None for c in checks) else None
    return config, summaries, diagnostics_rows, integrity


def flat_diagnostic(name, row, data):
    per_id = data["per_id"]
    ratios = [r["changed"]["unique_payload_count"] / r["original"]["unique_payload_count"] for r in per_id]
    flat = {"dataset": name, "seed": row["seed"], "level": row["level"], "condition": row["condition"],
            "retained_frames": data["changed"]["count"], "removed_percent": 100 * data["removed_fraction"],
            "global_span_preserved": data["global_span_preserved"], "matched_id_counts_spans_verified": True,
            "rate_hz": data["changed"]["rate_hz"], "zero_gap_fraction": data["changed"]["zero_gap_fraction"],
            "mean_per_id_unique_payload_retained_fraction": float(np.mean(ratios)),
            "global_unique_payload_retained_fraction": data["changed"]["unique_payload_count"] / data["original"]["unique_payload_count"]}
    for side in ("original", "changed"):
        flat[f"{side}_pooled_per_id_candidate_tail_fraction"] = data["summary"][side]["pooled_per_id_fraction_gaps_above_10x_median"]
        for probe in ("timing", "timing_ks", "timing_gmm"):
            records = [r["default_timing_fit"][side][probe] for r in per_id]
            flat[f"{side}_{probe}_clipped_iats"] = sum(r["removed_iat_count"] for r in records)
            flat[f"{side}_{probe}_eligible_ids"] = sum(r["eligible_before_clipping"] for r in records)
    return flat


def save_figure(fig, stem):
    for suffix in (".png", ".pdf"):
        fig.savefig(guard_write(stem.with_suffix(suffix)), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figures(directory, config, summaries):
    folder = guard_write(directory / "figures")
    folder.mkdir(exist_ok=True)
    probes, levels = config["probes"], config["levels"]
    primary = {name: {(c["probe"], c["level"]): c for c in s["cells"] if c["contrast"] == PRIMARY}
               for name, s in summaries.items()}
    limit = max(.005, max(abs(c["mean_delta"]) for values in primary.values() for c in values.values()))
    fig, axes = plt.subplots(1, len(summaries), figsize=(18, 6), layout="constrained", squeeze=False)
    for ax, (name, lookup) in zip(axes.flat, primary.items()):
        matrix = np.array([[lookup[p, level]["mean_delta"] for level in levels] for p in probes])
        im = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        labels = [BASELINE_DISPLAY[p] + (" †" if lookup[p, levels[0]]["near_random_baseline"] else "") for p in probes]
        ax.set(xticks=range(len(levels)), xticklabels=[f"{p:.0%}" for p in levels],
               yticks=range(len(probes)), yticklabels=labels, xlabel="Requested omission", title=DATASET_NAMES[name])
        ax.tick_params(labelsize=8)
        for i, probe in enumerate(probes):
            for j, level in enumerate(levels):
                cell = lookup[probe, level]
                mark = "*" if cell.get("significant_bh") else ("d" if cell["test_status"] != "tested" else "")
                ax.text(j, i, f"{cell['mean_delta']:+.4f}{mark}", ha="center", va="center", fontsize=8,
                        color="white" if abs(matrix[i, j]) > .6 * limit else "#111111")
    fig.colorbar(im, ax=list(axes.flat), label="Macro AUC: contiguous minus random", shrink=.85)
    fig.suptitle("* BH significant within dataset (all three contrasts); d descriptive constant difference; † baseline AUC < 0.55",
                 fontsize=10)
    save_figure(fig, folder / "contrast_heatmap")
    for name, summary in summaries.items():
        table = {(r["probe"], r["level"], r["condition"]): r for r in summary["averages"]}
        fig, axes = plt.subplots(int(np.ceil(len(probes) / 5)), 5, figsize=(15, 6), layout="constrained", squeeze=False)
        for ax, probe in zip(axes.flat, probes):
            base = table[probe, 0, "baseline"]["mean_auc"]
            ax.axhline(base, color="#666666", linestyle="--", label="Baseline")
            for mode, color, marker in (("random", "#0072B2", "o"), ("contiguous", "#D55E00", "s")):
                ax.plot([0] + [p * 100 for p in levels], [base] + [table[probe, p, mode]["mean_auc"] for p in levels],
                        color=color, marker=marker, markersize=4, label=mode.capitalize())
            ax.set(title=BASELINE_DISPLAY[probe] + (" †" if base < .55 else ""), ylim=(-.02, 1.02),
                   xlabel="Requested omission (%)", ylabel="Mean macro AUC")
            ax.grid(alpha=.2)
            ax.tick_params(labelsize=8)
        for ax in list(axes.flat)[len(probes):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right", ncols=3, fontsize=9)
        fig.suptitle(f"{DATASET_NAMES[name]} | mean over {len(config['seeds'])} paired seeds; † baseline AUC < 0.55", fontsize=12)
        save_figure(fig, folder / f"{name}_curves")


def fmt(value, digits=4):
    if value is None:
        return "—"
    return f"{value:.2e}" if abs(value) < 10 ** -digits else f"{value:.{digits}f}"


def markdown(config, summaries, integrity):
    levels = "、".join(f"{x:.0%}" for x in config["levels"])
    lines = ["# 训练记录完整性补充实验", "",
             f"完整性检查通过：{len(config['datasets'])} 个数据集，{integrity['trials']} 个种子×数据条件单元，"
             f"{integrity['probe_evaluations']} 个探针结果条目（含精确输入缓存复用），{integrity['matched_pairs']} 组配对删除条件。"
             "结果条目数不代表独立模型拟合次数。",
             "", f"每个数据集使用 {len(config['seeds'])} 个种子、{len(config['probes'])} 个现有探针，预设删除比例为 {levels}。"
             "各 ID 首末记录保留；随机删除与连续删除在每个 ID 上删除数量相同。连续性以该 ID 的出现顺序定义，各 ID 的删除位置独立。",
             "", "训练/测试划分及真实测试流量保持不变；删除后重新提取现有特征。"
             "AUC 是代表攻击文件的等权平均。删除比例为敏感性分析设定，不是实测缺失率。",
             "", "## 核验与统计", "",
             "已重新计算 FREEZE 中 protocol/inputs/sources/environment 的 SHA256 签名，并逐一核对所声明源文件的当前哈希。"
             "全部均值、宏平均及每攻击统计表均从原始 checkpoint 重新计算，与保存结果逐项精确一致。"
             "另核验冻结配置、完成标记、训练条件/探针/攻击覆盖、checkpoint 冻结签名、保存的 mask 哈希与数量、"
             "各 ID 删除数量及首末跨度，以及两种模式的配对计数、跨度和平均 IAT。运行器已核验原训练数组与测试数组未被修改。",
             "", "主要比较为 contiguous − random；正值表示连续删除条件的 AUC 更高。"
             "配对 t 检验与逐项 95% CI（非同时置信区间）使用种子间差异；BH 在每个数据集内覆盖全部探针×比例×三种对比。"
             "Wilcoxon BH 和 Holm TOST（±0.005）保留在 CSV。每攻击对比属于单独的探索性校正集合。",
             "", "区间仅反映这些固定记录下的种子变化，不代表车辆或数据集总体不确定性。"
             "种子差异恒定时只报告描述性效果，不使用零宽度区间作推断。† 标记原始 AUC < 0.55；此类结果需结合基线检测能力解释。",
             "", "![主对比热图](figures/contrast_heatmap.png)"]
    if integrity.get("fresh_probe_fits_recorded") is not None:
        lines[3:3] = ["", f"Checkpoint 记录新训练探针 {integrity['fresh_probe_fits_recorded']} 次，"
                      f"精确输入缓存复用 {integrity['cache_hit_results_recorded']} 次；这是探针级执行计数，不是统计独立样本数。"]
    level = max(config["levels"])
    for name, summary in summaries.items():
        averages = {(r["probe"], r["level"], r["condition"]): r for r in summary["averages"]}
        cells = [c for c in summary["cells"] if c["contrast"] == PRIMARY]
        tested = sum(c["test_status"] == "tested" for c in cells)
        sig = sum(bool(c.get("significant_bh")) for c in cells)
        lines += ["", f"## {DATASET_NAMES[name]}", "",
                  f"主要对比共 {len(cells)} 项；可进行种子差异检验 {tested} 项，BH 显著 {sig} 项。"
                  f"下表为 {level:.0%} 设定的全部探针均值。",
                  "", "| 探针 | 原始 | 随机删除 | 连续删除 | 连续−随机 |", "|---|---:|---:|---:|---:|"]
        for probe in config["probes"]:
            base = averages[probe, 0, "baseline"]
            a, b = [averages[probe, level, mode]["mean_auc"] for mode in ("random", "contiguous")]
            label = BASELINE_DISPLAY[probe] + (" †" if base["near_random_baseline"] else "")
            lines.append(f"| {label} | {base['mean_auc']:.4f} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
        lines += ["", "以下按绝对效应排序展示最大的五个主要对比；完整结果见 CSV。",
                  "", "| 探针 | 比例 | ΔAUC | 逐项95% CI | BH q | 状态 |", "|---|---:|---:|---|---:|---|"]
        for c in sorted(cells, key=lambda c: abs(c["mean_delta"]), reverse=True)[:5]:
            interval = "—" if c["ci95_lo"] is None else f"[{c['ci95_lo']:.4f}, {c['ci95_hi']:.4f}]"
            status = "描述性" if c["test_status"] != "tested" else ("BH显著" if c.get("significant_bh") else "未达BH显著")
            label = BASELINE_DISPLAY[c["probe"]] + (" †" if c["near_random_baseline"] else "")
            lines.append(f"| {label} | {c['level']:.0%} | {c['mean_delta']:+.4f} | {interval} | {fmt(c.get('p_t_bh'))} | {status} |")
        lines += ["", f"![{DATASET_NAMES[name]}曲线](figures/{name}_curves.png)"]
    lines += ["", "## 数据与诊断文件", "",
              "- [完整性核验](integrity.json)", "- [全部均值](combined_mean_auc.csv)",
              "- [全部宏平均对比](combined_contrasts.csv)", "- [每攻击对比](combined_per_attack.csv)",
              "- [删除与预处理诊断](diagnostics.csv)", "",
              "诊断区分 >10×中位 IAT 的候选长间隔与各时间探针实际默认裁剪数量；中位数包含零间隔，"
              "实际裁剪还受正中位数及最小样本数规则约束。唯一载荷保留比例按各 ID 等权汇总，另提供全局比例。",
              "", "数据来源：各数据集 results.json、checkpoint.jsonl、FREEZE.json、diagnostics/*.json 和 masks/*.npz。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "outputs/runs/availability_2026-10-02_parallel")
    directory = parser.parse_args().input.resolve()
    config, summaries, diagnostic, integrity = load_complete(directory)
    for filename, key in (("combined_mean_auc", "averages"), ("combined_contrasts", "cells"), ("combined_per_attack", "per_attack_cells")):
        export_csv(directory / f"{filename}.csv", [r for summary in summaries.values() for r in summary[key]])
    export_csv(directory / "diagnostics.csv", diagnostic)
    write_json(directory / "integrity.json", integrity)
    figures(directory, config, summaries)
    guard_write(directory / "report.md").write_text(markdown(config, summaries, integrity), encoding="utf-8")
    print(f"Report complete: {directory / 'report.md'} ({integrity['trials']} trials)")


if __name__ == "__main__":
    main()
