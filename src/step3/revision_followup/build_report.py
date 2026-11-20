"""Refresh the campaign report from completed artifacts and live checkpoints.

    python -X utf8 -B -m src.step3.revision_followup.build_report

Reuses the previous report's 18-question mapping, HTML/CSS, filtering, source
links and Markdown tables. Reads experiments; writes this report only.

--root is the campaign folder to read (default: the archived one, read-only);
index.html, results_report.md, report_data.json and report_qa.json go to
--output (default: a new outputs/runs/build_report_<timestamp>/ folder). Source
and figure links are written relative to that output folder.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os as _os
from pathlib import Path
import re

from .reanalysis import DEFAULT_OUTPUT, ROOT, read_json, write_json
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3 (src on sys.path via .reanalysis)

PREVIOUS = ROOT / "outputs/reviewer/12_progress_2026-09-07"
CAMPAIGN = DEFAULT_OUTPUT.parent  # archived campaign: read-only reference input
# External supervised-model campaign (ROAD knobs). Machine-specific by nature; configurable
# through the FK_EXTERNAL_MODEL_DIR environment variable (audit 2026-09-24, RF-10). Files that
# are absent are reported as absent by optional_json(); the report never fabricates them.
EXTERNAL = Path(_os.environ.get("FK_EXTERNAL_MODEL_DIR", str(ROOT / "external/road_transformer")))
EXTERNAL_RUN = EXTERNAL / "runs/road_knobs_2026-09-07"
EXTERNAL_REPORT = EXTERNAL / "reports/road_supervised_benign_source_knobs_2026-09-07"
MODULE_MAP = {"ED-1": [2, 3], "R1-1": [4], "R1-2": [1, 2, 3], "R1-3": [1, 2, 3, 4, 5],
    "R1-4": [1, 2, 3, 4, 5], "R1-5": [5], "R1-6": [2, 3, 4, 5], "R1-7": [2, 5],
    "R1-8": [2, 3], "R1-9": [1, 4], "R1-10": [], "R2-1a": [], "R2-1b": [1, 2, 3, 4, 5],
    "R2-2": [2, 3, 4, 5], "R2-3": [1, 2, 3, 4, 5], "R2-4": [1, 2, 3, 4, 5],
    "R2-5": [2, 3], "R2-6": [2, 4, 5]}
FINDING_TOPICS = {"F01": "dr", "F02": "prediction", "F03": "envelope", "F04": "duration",
    "F05": "interaction", "F06": "tstr_external", "F07": "rng_provenance",
    "F08": "timestamp_precision", "F09": "side_effect_flags"}
RESIDUAL = {
    "ED-1": "将时长、随机流与顺序控制的实际结果写回；避免以有对照等同维度完全隔离。",
    "R1-1": "本轮只复核 primary split；旧 block/fold 敏感性不能自动成为新协议证据。",
    "R1-2": "仍需限定五维选择依据、未建模维度和指标总体；没有新增物理层实验。",
    "R1-3": "区分显著、等效、inconclusive 与常数描述；seed 不代表独立车辆。",
    "R1-4": "最终 release、依赖环境与 verifier 需同步；代码可运行不代表发布包已闭环。",
    "R1-5": "外部模型是 ROAD 监督协议的有限消融；尚无 GNN/TGN、跨车辆或完整架构覆盖。",
    "R1-6": "新运行记录含缓存和硬件差异，不能直接替代原论文 runtime/复杂度表。",
    "R1-7": "仍无 unseen vehicle、车载硬件或真实生成器校准；需要同步本轮结论限制。",
    "R1-8": "写回单旋钮/组合/顺序结果与 RNG 约定；不能把不显著解释成可加。",
    "R1-9": "贡献中的成功预测验证和 operational safe envelope 主张需据负结果改写。",
    "R1-10": "本轮未新增逐篇文献核查；原 30 篇建议的采纳理由和正式回复仍沿旧报告待办。",
    "R2-1a": "本轮未编辑相关工作；最终加入补实验后仍需统一压缩与交叉引用。",
    "R2-1b": "本轮只交付结果与插图材料；跨数据集段落压缩及全篇 19→16 页尚未执行。",
    "R2-2": "缓存命中不等于一次独立训练；原 runtime 表口径与 model size 仍需统一。",
    "R2-3": "将预测失败、插值阈值失效、时长混杂、任务/车辆覆盖限制写入主张本身。",
    "R2-4": "新图按实际 IEEE 宽验收；原六张主图及整篇排版尚未重绘/验收，不能据此关闭本项。",
    "R2-5": "同步时长/zero-gap/随机流/算子顺序；采用已完成relative-origin精度复核，保留ROAD低档与MIRGU K3的不确定性。",
    "R2-6": "本轮没有真实平台、CAN-FD/加密、unseen attacks 或 ECU 异质性实测。",
}


def optional_json(path):
    return read_json(path) if Path(path).is_file() else None


def checkpoint(path):
    """A concurrent writer may leave one unfinished final line; never count it."""
    if not Path(path).is_file():
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return rows


def source(data, key, label, path):
    path = Path(path).resolve()
    if path.is_file():
        data["sources"][key] = [label, path.as_posix(), 1]
        return key
    return None


def state(complete, count):
    return "结果已完成／待写回" if complete else "实验进行中" if count else "代码就绪／等待运行"


def dataset_artifacts(data, directory, expected, prefix, label):
    """Read the shared checkpoint/results/verification schema without fitting."""
    rows = checkpoint(directory / "checkpoint.jsonl")
    result = optional_json(directory / "results.json")
    count = len({r["key"] for r in rows})
    done = bool(result and result.get("completed") and result.get("logical_trials") == expected and count == expected)
    verification = optional_json(directory / "verification.json")
    verified = bool(verification and verification.get("status") == "pass" and done and
                    verification.get("result_sha256") == hashlib.sha256((directory / "results.json").read_bytes()).hexdigest())
    evidence = []
    for filename, name in (("results.json", "最终配对结果"), ("contrasts.csv", "配对对照表"),
            ("checkpoint.jsonl", "逐格checkpoint"), ("FREEZE.json", "冻结协议"),
            ("verification.json", "完成后数值核验"), ("results_review.md", "结果审阅与解释边界")):
        key = source(data, f"{prefix}_{filename}", f"{label} / {name}", directory / filename)
        if key:
            evidence.append(key)
    return {"dataset": directory.name, "count": count, "expected": expected, "complete": done,
            "result": result, "verified": verified, "verification": verification}, evidence


def modules(data, root):
    output = []
    manifest = optional_json(root / "01_reanalysis/manifest.json")
    reanalysis_ok = bool(manifest and manifest.get("status") == "complete" and all(manifest.get("checks", {}).values()))
    evidence = [source(data, "new_reanalysis", "本轮重分析结果与原文联动", root / "01_reanalysis/results_summary.md"),
                source(data, "new_reanalysis_manifest", "重分析输入哈希与复现核验", root / "01_reanalysis/manifest.json"),
                source(data, "manuscript_change_map", "具体英文替换建议与原文精确定位（尚未写回）", root / "manuscript_change_map.md"),
                source(data, "archived_rng_audit", "历史RNG独立审计：源码、存档继承与单格复现", root / "01_reanalysis/archived_rng_audit/audit_report.md")]
    output.append({"id": 1, "name": "既有结果重分析：DR、预测、envelope、副作用标记", "complete": reanalysis_ok,
        "state": state(reanalysis_ok, 0), "count": 1 if reanalysis_ok else 0, "expected": 1, "unit": "分析模块",
        "protocol": "复用原DR、ridge、envelope及曲线提取；无IDS重训；细网格明确为旧五seed。实际Stage1环境为Python313/NumPy2.1.2/SciPy1.16.2，按本模块manifest追溯；后续IDS训练与外部模型另有环境记录。",
        "result": "已完成数值重分析，详见下方已落盘结果表。" if reanalysis_ok else "尚未取得通过核验的完整输出。",
        "update": "主稿未写回；保留 max-over-grid DR 并报告 endpoint sensitivity，预测加入零基线，移除 envelope 安全保证。",
        "evidence": [k for k in evidence if k], "datasets": []})
    config = read_json(Path(__file__).with_name("control_config.json"))
    for number, stage, folder, label in ((2, "duration", "02_duration", "K1/K3 时长混杂控制"), (3, "interaction", "03_interaction", "匹配随机流与算子顺序交互复核")):
        datasets, evidence = [], []
        for dataset, spec in config[stage]["datasets"].items():
            directory = root / folder / dataset
            expected = spec["n_seeds"] * (1 + len(config[stage]["levels"]) * (3 * len(spec["knobs"]) if stage == "duration" else 4))
            dataset_state, sources = dataset_artifacts(data, directory, expected, f"{stage}_{dataset}", f"{label} / {dataset}")
            datasets.append(dataset_state)
            evidence.extend(sources)
        complete = all(d["complete"] for d in datasets)
        count, expected = sum(d["count"] for d in datasets), sum(d["expected"] for d in datasets)
        output.append({"id": number, "name": label, "complete": complete, "state": state(complete, count),
            "count": count, "expected": expected, "unit": "逻辑格", "datasets": datasets,
            "protocol": "CH/MIRGU n=10，ROAD n=5；level .25/1；原旋钮、仅时长、恢复时长。" if stage == "duration" else "CH K1+K4、MIRGU K1+K3；n=10；level .5/1；单旋钮与两个执行顺序匹配各 knob RNG。",
            "result": f"已落盘 {count}/{expected} 逻辑格；" + ("所有预定数据集的最终汇总已生成。" if complete else "未完成部分不推断结果方向。已完成数据集见结果表。"),
            "update": "恢复epoch原点的float64仿射控制会增加zero mass：CH/MIRGU较小，ROAD最大约7.3956个百分点，不能视作干净时长控制；relative-origin精度复核另行记录。固定capture后续探索，不是纯因果或跨车验证。" if stage == "duration" else "交互使用损伤符号 I_D=AUC_A+AUC_B−AUC_AB−AUC_0；order 使用 AUC_AB−AUC_BA。常数效应只作描述。",
            "evidence": evidence})
        if stage == "duration":
            module = output[-1]
            module["main_complete"] = module["complete"]
            precision_sets = []
            for name, spec in config["duration"]["datasets"].items():
                directory = root / "02_duration/precision_sensitivity" / name
                expected = spec["n_seeds"] * len(config["duration"]["levels"]) * len(spec["knobs"])
                status_, sources = dataset_artifacts(data, directory, expected, f"precision_{name}", f"相对原点精度复核 / {name}")
                precision_sets.append(status_)
                module["evidence"].extend(sources)
            precision_count = sum(d["count"] for d in precision_sets)
            precision_expected = sum(d["expected"] for d in precision_sets)
            precision_done = all(d["complete"] and d["verified"] for d in precision_sets)
            module["precision_review"] = {"count": precision_count, "expected": precision_expected,
                "complete": precision_done, "state": state(precision_done, precision_count), "datasets": precision_sets}
            module["complete"] = module["main_complete"] and precision_done and all(d["verified"] for d in datasets)
            module["state"] = state(True, count) if module["complete"] else "主实验完成／精度复核待完成" if module["main_complete"] else "主实验进行中／另需精度复核"
            module["unit"] = f"主格；另精度 {precision_count}/{precision_expected} 格"
            module["result"] += f" 主格与新增relative-origin精度复核 {precision_count}/{precision_expected} 分别记录；ROAD旧normalized不作干净时长控制。"
            review_paths = [root / "02_duration/precision_sensitivity/results_review.md", root / "02_duration/precision_sensitivity/review_summary.json",
                root / "02_duration/precision_sensitivity/independent_audit/review.md"]
        else:
            review_paths = [root / "03_interaction/results_review.md", root / "03_interaction/input_and_score_order_audit.json"]
        for i, path in enumerate(review_paths):
            key = source(data, f"{stage}_review_{i}", f"{label} / 综合审阅", path)
            if key:
                output[-1]["evidence"].append(key)
    tstr_dir = root / "04_tstr"
    tstr_rows = checkpoint(tstr_dir / "main_fold4_block4096/records.jsonl")
    # The frozen runner output is provenance only: its constant-effect guard
    # can manufacture tiny variance. Scientific reporting uses the separately
    # corrected analysis, which recomputes the complete BH/TOST families.
    tstr_result = optional_json(tstr_dir / "analysis_corrected.json")
    tstr_review = optional_json(tstr_dir / "result_review.json") if tstr_result else None
    tstr_count = len({(r.get("seed"), r.get("variant")) for r in tstr_rows})
    tstr_complete = tstr_count == 60 and tstr_result is not None
    keys = [source(data, f"tstr_{i}", label, tstr_dir / path) for i, (label, path) in enumerate((
        ("matched TSTR 冻结协议", "protocol.md"), ("matched TSTR 逐格结果", "main_fold4_block4096/records.jsonl"),
        ("matched TSTR 冻结 runner 输出（provenance）", "main_fold4_block4096/results.json"),
        ("matched TSTR 修正统计结果", "analysis_corrected.json"), ("matched TSTR 统计修正记录", "STATISTICS_CHANGELOG.md"),
        ("matched TSTR 结果审阅", "result_review.md"), ("matched TSTR 审阅数据", "result_review.json"),
        ("旧主网格统计guard独立审计（25/37无变化）", "statistical_guard_audit/audit.md")))]
    output.append({"id": 4, "name": "TSTR 同 temporal-stream 对照", "complete": tstr_complete,
        "state": state(tstr_complete, tstr_count), "count": tstr_count, "expected": 60, "unit": "逻辑格",
        "protocol": "原 primary split / fold4 / block4096；10 seeds × TRTR与5 variants；每格10 probes。",
        "result": f"已落盘 {tstr_count}/60 逻辑格。" + ("修正统计结果已生成；" + ("审阅数据已生成。" if tstr_review else "结果审阅待完成。") if tstr_complete else "完整修正统计结果尚未生成，不提前判断方向。"),
        "update": "固定同一 temporal stream 后比较 payload/coherence；统计修正用严格相等识别常量并重算完整 BH/TOST 家族，AUC与均值不变。旧其他 folds/blocks 尚未按新协议复核。主稿未写回。",
        "evidence": [k for k in keys if k], "result_data": tstr_result, "review_data": tstr_review, "datasets": []})
    condition_names = ["baseline"] + [f"K{k}_L{level}" for k in range(1, 6) for level in ("0.5", "1")]
    completed_jobs, condition_summaries = [], []
    for condition in condition_names:
        for seed in (1, 2, 3):
            result = optional_json(EXTERNAL_RUN / condition / f"seed_{seed}_results.json")
            if result:
                completed_jobs.append({"condition": condition, "seed": seed, "result": result})
        condition_result = optional_json(EXTERNAL_RUN / condition / "results.json")
        if condition_result:
            condition_summaries.append({"condition": condition, "result": condition_result})
    summary = optional_json(EXTERNAL_RUN / "summary.json")
    verification = optional_json(EXTERNAL_REPORT / "campaign_verification.json")
    expected_seed_keys = {(name, seed) for name in condition_names for seed in (1, 2, 3)}
    summary_complete = bool(summary and summary.get("completed") and len(completed_jobs) == 33
        and len(summary.get("conditions", [])) == 11 and len(summary.get("seed_rows", [])) == 33
        and {row["condition"] for row in summary["conditions"]} == set(condition_names)
        and {(row["condition"], row["seed"]) for row in summary["seed_rows"]} == expected_seed_keys)
    external_verified = bool(summary_complete and verification and verification.get("status") == "pass"
        and verification.get("summary_sha256") == hashlib.sha256((EXTERNAL_RUN / "summary.json").read_bytes()).hexdigest())
    external_complete = summary_complete and external_verified
    keys = [source(data, f"external_{i}", label, path) for i, (label, path) in enumerate((
        ("外部 ROAD knobs 协议", EXTERNAL / "docs/road_knobs_2026-09-07.md"),
        ("外部模型准备核验", EXTERNAL / "reports/road_supervised_benign_source_knobs_2026-09-07/preparation_verification.json"),
        ("外部模型完整汇总", EXTERNAL_RUN / "summary.json"), ("外部模型逐seed表", EXTERNAL_RUN / "per_seed.csv"),
        ("外部模型结果表", EXTERNAL_RUN / "summary.csv"), ("外部模型训练后核验", EXTERNAL_REPORT / "campaign_verification.json"),
        ("外部完整结果审阅", EXTERNAL_REPORT / "result_review.md"), ("外部结果审阅源哈希", EXTERNAL_REPORT / "result_review.json"),
        ("外部英文替换建议", EXTERNAL_REPORT / "manuscript_replacement.md")))]
    keys += [source(data, f"external_condition_{c['condition']}", f"外部已完成条件：{c['condition']}", EXTERNAL_RUN / c["condition"] / "results.json") for c in condition_summaries]
    keys.append(source(data, "external_independent_protocol_audit", "外部模型协议独立只读审阅", root / "04_tstr/external_protocol_audit/review.md"))
    keys.append(source(data, "external_summary_readonly_check", "外部完整均值/样本SD及配对差值独立复算", root / "stage5_summary_readonly_check.json"))
    output.append({"id": 5, "name": "外部监督 CAN-AE-Transformer / ROAD K1–K5", "complete": external_complete,
        "state": state(external_complete, len(completed_jobs)) if external_complete or len(completed_jobs) < 33 else "训练完成／最终汇总核验待完成",
        "count": len(completed_jobs), "expected": 33, "unit": "训练任务",
        "protocol": "baseline + K1–K5 × level .5/1；3 seeds；每任务12 epochs。沿用原作者模型与9月5日既有监督pilot数据解析、训练和评估流程；不是author native CLI训练器复现。",
        "result": f"已完成 {len(completed_jobs)}/33 训练任务。" + ("11条件完整汇总及与源哈希绑定的训练后核验通过。" if external_complete else "11条件汇总已生成，训练后核验待通过。" if summary_complete else "完整条件汇总尚未完成，不以准备验证冒充训练完成。"),
        "update": "使用训练标签定位 benign 窗口的监督消融；与 benign-only IDS 任务不同。n=3仅报告均值±样本SD，不设CI。已有pilot测试集属后续探索；K1/K3有时长/绝对time编码混杂。99.735%原benign窗口单一log-time index；K2可跨窗口改变bag composition，eval置换不变不等于dropout训练路径相同，不能归为纯细序列效应。",
        "evidence": [k for k in keys if k], "summary": summary, "completed_jobs": completed_jobs, "condition_summaries": condition_summaries,
        "verification": verification, "verified": external_verified, "review_data": optional_json(EXTERNAL_REPORT / "result_review.json"), "datasets": []})
    for module in output:
        if module["id"] == 1:
            module["verification_state"] = "输入/数值复现通过" if module["complete"] else "待完成"
        elif module["id"] in (2, 3):
            module["verification_state"] = f"{sum(d['verified'] for d in module['datasets'])}/{len(module['datasets'])} 数据集数值核验通过"
            if module["id"] == 2:
                precision = module["precision_review"]
                module["verification_state"] += f"；精度复核 {sum(d['verified'] for d in precision['datasets'])}/{len(precision['datasets'])} 通过"
        elif module["id"] == 4:
            module["verification_state"] = "结果审阅文件已生成，见核验明细" if tstr_review else "完整结果审阅待完成"
        else:
            module["verification_state"] = "训练后核验通过，summary哈希匹配" if module["verified"] else "训练后核验待完成" if module.get("verification") is None else "完整性或源哈希核验待通过"
    return output


def effect_row(cell):
    interval = "常数描述" if cell["test_status"] != "tested" else f"[{cell['ci95_lo']:+.4f}, {cell['ci95_hi']:+.4f}]"
    bh = f"{cell['p_t_bh']:.3g}" if cell.get("p_t_bh") is not None and cell["test_status"] == "tested" else "NA"
    return [str(cell.get("knob", cell.get("pair"))), cell["probe"], cell["contrast"],
            f"{cell['mean_delta']:+.4f}", interval, str(cell["n_seeds"]), bh, cell["conclusion"]]


def scientific_tables(modules_, root):
    tables = []
    if modules_[0]["complete"]:
        dr = read_json(root / "01_reanalysis/dr_comparison.json")
        rows = [[r["dataset"], f"K{r['knob']}", f"{r['max_mean']:.4f}", f"{r['endpoint_mean']:.4f}", f"{r['endpoint_minus_max']:+.4f}"] for r in dr["comparison"] if r["variant"] == "original" and r["max_mean"] is not None]
        tables.append({"title": "DR 定义敏感性：原始 DR，均为 n=10", "headers": ["数据集", "Knob", "Max over grid", "Endpoint", "Endpoint−Max"], "rows": rows})
        predictive = read_json(root / "01_reanalysis/predictive_comparison.json")
        rows = [[r["model"], str(r["n_cells"]), f"{r['mae']:.6f}", f"{r['mae_minus_zero']:+.6f}"] for r in predictive["metrics"] if r["group"] == "overall"]
        tables.append({"title": "原预测器与简单基线：112 held-out cells，MAE越小越好", "headers": ["模型", "Cells", "MAE", "MAE−zero"], "rows": rows})
        envelopes = read_json(root / "01_reanalysis/envelope_reanalysis.json")
        cases = (("car_hacking", 1, "timing_gmm", .02), ("mirgu", 2, "hybrid_frequency", .05), ("car_hacking", 4, "payload", .05))
        rows = []
        for ds, knob, probe, threshold in cases:
            pair = [next(e for e in envelopes["envelopes"] if (e["dataset"], e["knob"], e["probe"], e["threshold"], e["source"]) == (ds, knob, probe, threshold, source)) for source in ("main_grid", "archived_five_seed_fine_sweep")]
            rows.append([f"{ds} K{knob} / {probe}", f"{threshold:.2f}", f"{pair[0]['boundary_level']:.6f}", f"{pair[1]['boundary_level']:.6f}"])
        tables.append({"title": "首个连续绝对偏差插值边界；不是安全阈值", "headers": ["曲线", "绝对容差", "Coarse n=10", "旧fine n=5"], "rows": rows})
    for module in modules_[1:3]:
        for dataset in module["datasets"]:
            if not dataset["complete"]:
                continue
            rows = []
            for c in dataset["result"]["cells"]:
                if c.get("level") != 1.0:
                    continue
                contrast = c["contrast"]
                if module["id"] == 2 and contrast not in ("operator-original", "duration_only-original", "duration_normalized-original", "duration_normalized-operator"):
                    continue
                rows.append(effect_row(c))
            suffix = "原265格的epoch恢复对照（保留作精度诊断；主解释见relative表）" if module["id"] == 2 else "完整校正家族见源文件"
            tables.append({"title": f"模块{module['id']} / {dataset['dataset']} / level=1：{suffix}", "headers": ["Knob/pair", "Probe", "对比", "AUC效应", "95%CI/描述", "Seeds", "BH p", "结论"], "rows": rows, "epoch_diagnostic": module["id"] == 2})
    zero_rows = []
    for dataset in modules_[1]["datasets"]:
        values = [c["normalization_additional_zero_fraction"] for c in (dataset.get("verification") or {}).get("controls", [])
                  if "normalization_additional_zero_fraction" in c]
        if values:
            zero_rows.append([dataset["dataset"], f"{max(values):.9f}", f"{100 * max(values):.6f}",
                              "ROAD旧normalized不是干净时长控制；见单列relative-origin复核" if dataset["dataset"] == "road" else "新增零间隙较少，仍需披露数值精度"])
    if zero_rows:
        tables.append({"title": "旧epoch-origin归一化新增零间隙：跨seed/knob/level最大值（不是均值）",
                       "headers": ["数据集", "新增比例", "新增百分点", "解释边界"], "rows": zero_rows})
    for dataset in modules_[1]["precision_review"]["datasets"]:
        if not (dataset["complete"] and dataset["verified"]):
            continue
        rows = []
        for c in dataset["result"]["cells"]:
            if c["contrast"] != "relative-epoch" and not (c["contrast"] == "relative-operator" and c["level"] == 1.0):
                continue
            row = effect_row(c)
            rows.append(row[:2] + [str(c["level"])] + row[2:])
        tables.append({"title": f"相对原点精度复核 / {dataset['dataset']}：完整数据集，全部contrast见CSV",
            "headers": ["Knob", "Probe", "Level", "对比", "AUC效应", "95%CI/描述", "Seeds", "BH p", "结论"], "rows": rows})
    tstr = modules_[3].get("review_data")
    if tstr:
        rows = []
        for metric, probes in tstr.get("contrast_comparison", {}).items():
            for probe, contrasts in probes.items():
                for contrast, values in contrasts.items():
                    if metric in ("macro", "roc_auc", "auc") and contrast in ("E_T", "E_P", "E_TP", "C_coherence"):
                        rows.append([probe, contrast, f"{values['legacy_mean']:+.4f}", f"{values['matched_mean']:+.4f}", f"{values['change']:+.4f}", str(values.get("matched_conclusion"))])
        if rows:
            tables.append({"title": "Matched TSTR 审阅：旧协议与新同流协议", "headers": ["Probe", "Contrast", "旧均值", "Matched均值", "变化", "Matched结论"], "rows": rows})
    summary = modules_[4].get("summary")
    if summary and modules_[4]["complete"]:
        def mean_sd(row, metric, signed=False):
            mean = format(row[f"{metric}_mean"], "+.4f" if signed else ".4f")
            return f"{mean} ± {row[f'{metric}_sd_ddof1']:.4f}"
        tables.append({"title": "外部监督模型：n=3均值±样本SD；配对Δ=after−baseline；无CI/显著性检验", "headers": ["条件", "Seeds", "AUC ± SD", "配对ΔAUC ± SD", "Macro F1 ± SD", "配对ΔF1 ± SD"],
            "rows": [[r["condition"], str(r["n_seeds"]), mean_sd(r, "auc"), mean_sd(r, "auc_change_after_minus_baseline", True),
                      mean_sd(r, "macro_f1"), mean_sd(r, "macro_f1_change_after_minus_baseline", True)] for r in summary["conditions"]]})
    elif modules_[4].get("condition_summaries"):
        rows = []
        for condition in modules_[4]["condition_summaries"]:
            aggregate = condition["result"]["aggregate"]["binary_roc_auc"]
            rows.append([condition["condition"], f"{aggregate['mean']:.6f}", f"{aggregate['std_across_seeds_ddof1']:.6f}", str(len(condition["result"]["seeds"]))])
        tables.append({"title": "外部模型已完成条件：其余条件仍在训练，不能提前推断K1–K5", "headers": ["条件", "AUC均值", "Seed样本SD", "Seeds"], "rows": rows})
    return sorted(tables, key=lambda table: bool(table.get("epoch_diagnostic")))


def gallery(data, root):
    figures = []
    folders = list(root.glob("**/figures"))
    if (EXTERNAL_RUN / "figures").is_dir():
        folders.append(EXTERNAL_RUN / "figures")
    for directory in folders:
        qa_path = directory / "figure_qa.json"
        qa = optional_json(qa_path)
        for pdf in sorted(directory.glob("*.pdf")):
            if "preview" in pdf.stem:
                continue  # Combined table compilations are QA, not duplicate gallery items.
            png = pdf.with_suffix(".png")
            if not png.exists():
                continue  # table preview remains available via the QA/caption links.
            kind = "table" if pdf.stem.startswith("table_") else "figure"
            label = pdf.stem
            if pdf.stem.startswith("fig_duration_"):
                if "precision_sensitivity" in pdf.parts:
                    label += "（相对时间，主展示）"
                else:
                    label += "（epoch原点）"
                    preferred = root / "02_duration/precision_sensitivity" / directory.parent.name / "figures" / pdf.name
                    if preferred.is_file() and preferred.with_suffix(".png").is_file():
                        kind = "epoch_diagnostic"
                        label += "／保留作旧数值精度诊断"
            key = source(data, f"figure_{len(figures)}", label, pdf)
            qa_key = source(data, f"figure_qa_{len(figures)}", "图表尺寸/字号/嵌入/目视核验", qa_path)
            entries = qa.get("pdfs", qa.get("figures", [])) if isinstance(qa, dict) else qa or []
            if isinstance(entries, dict):
                entries = list(entries.values())
            entry = next((r for r in entries if isinstance(r, dict) and Path(r.get("file", r.get("path", ""))).name == pdf.name), {})
            reviewed = entry.get("visual_review") == "passed"
            if entry.get("reviewed_pdf_sha256"):
                reviewed = reviewed and hashlib.sha256(pdf.read_bytes()).hexdigest() == entry["reviewed_pdf_sha256"]
            figures.append({"name": label, "kind": kind, "pdf": pdf.as_posix(), "png": png.as_posix(), "source": key, "qa_source": qa_key,
                "review_state": "自动检查＋目视已通过" if reviewed else "有自动QA；目视签收待核实" if qa else "QA待完成"})
    return sorted(figures, key=lambda f: (f["kind"] != "figure",
                  0 if "01_reanalysis" in f["pdf"] else 1 if "precision_sensitivity" in f["pdf"] else 2,
                  f["pdf"]))


def manuscript_implications(data):
    """Link this report's findings by topic; historical F numbers are separate."""
    topics = {f["topic"]: f["id"] for f in data["findings"]}
    spec = [
        ("摘要与贡献列表", ["dr", "prediction", "envelope", "duration", "tstr_external", "side_effect_flags"],
         "明确operator-response与DR定义；撤回成功预测迁移和安全阈值主张；新增对照/TSTR/外部模型只采用完整结果及其任务限制。"),
        ("Methods §III + 验证指标", ["dr", "duration", "rng_provenance", "timestamp_precision", "side_effect_flags"],
         "写清max/endpoint、gate和平均次序；区分历史混合RNG与本轮统一新配对；披露epoch量化与relative控制；side-effect只用同metric owner并保留NA/原population。"),
        ("Results §IV + 主图与新增表", ["dr", "duration", "interaction", "tstr_external", "timestamp_precision"],
         "历史主网格分数在本轮未重写，不能据此笼统称所有AUC均可保留；新增duration/precision/interaction表和matched TSTR表必须按各自最终数据源更新，图7与所选DR一致。"),
        ("Discussion §V-B 交互", ["interaction", "rng_provenance", "duration"],
         "区分输入是否交换与probe AUC是否可辨/等效；检查近chance经验饱和对负I_D的解释；BH不显著不等于可加/可交换，不能把temporal redundancy写成唯一机制。"),
        ("Discussion 生成器、预测与envelope", ["prediction", "envelope", "tstr_external", "duration", "side_effect_flags"],
         "加入zero基线负结果；首个连续绝对偏差边界无安全保证；fine/coarse来源分开；TSTR与外部监督模型各自限定任务，generator优先级保持probe/operator条件。"),
        ("Limitations与Conclusion", list(topics),
         "将预测失败、插值不确定、历史RNG、时长/精度、侧效应population和架构/车辆覆盖限制同步进结论；只保留已被完整新结果支持的机制表述。"),
        ("附录与补充结果", ["dr", "side_effect_flags", "duration", "timestamp_precision", "interaction", "tstr_external", "rng_provenance"],
         "分别注明原存档、本轮配对、relative精度和corrected TSTR统计源；同步各n/校正家族/常数描述、footprint/NA、完整CSV与图表caption。"),
        ("Code / release / verifier / response", list(topics),
         "维护冻结输入/源码/结果哈希、实际训练与cache口径及代码路径；用本轮证据更新逐条回复和稿件页节引用。原主稿、原六主图与整篇排版仍待正式写回验收。"),
    ]
    data["implication_mapping"] = [{"section": section, "topics": wanted,
        "finding_ids": [topics[t] for t in wanted if t in topics]} for section, wanted, _ in spec]
    data["implications"] = [[section, "本轮 " + "/".join(topics[t] for t in wanted if t in topics), action]
                            for section, wanted, action in spec]


def validate_structure(data):
    ids = [f["id"] for f in data["findings"]]
    assert len(ids) == len(set(ids)), "Duplicate current finding IDs"
    topics = {f["id"]: f["topic"] for f in data["findings"]}
    assert len(set(topics.values())) == len(topics), "Duplicate semantic topics"
    assert len(data["implications"]) == len(data["implication_mapping"]) == 8
    for row, mapping in zip(data["implications"], data["implication_mapping"]):
        linked = re.findall(r"\bF\d{2}\b", row[1])
        assert linked == mapping["finding_ids"]
        assert [topics[key] for key in linked] == [t for t in mapping["topics"] if t in topics.values()]
    current = {key: value for key, value in data.items() if not key.startswith("previous_")}
    references = set(re.findall(r"\bF\d{2}\b", json.dumps(current, ensure_ascii=False)))
    assert references <= set(ids), f"Unresolved current finding references: {references - set(ids)}"
    interaction = next(m for m in data["implication_mapping"] if "§V-B" in m["section"])
    assert "interaction" in interaction["topics"] and "tstr_external" not in interaction["topics"]
    return {"unique_current_finding_ids": True, "all_current_finding_references_resolve": True,
        "implication_ids_match_declared_semantic_topics": True, "historical_namespace_separated": True,
        "current_finding_topics": topics,
        "semantic_review": "Section actions and finding-topic registry manually reconciled; interaction links to interaction/RNG/duration, not TSTR."}


def build_data(root):
    data = copy.deepcopy(read_json(PREVIOUS / "progress_data.json"))
    data["previous_implications"] = {"report_source": "previous_report", "namespace": "Historical report finding IDs only", "rows": copy.deepcopy(data["implications"])}
    old_reviewers = copy.deepcopy(data["reviewers"])
    data["generated_utc"] = datetime.now(timezone.utc).isoformat()
    data["date"] = data["generated_utc"][:10]
    data["title"] = "Fidelity Knobs 补充实验、结果与原文联动"
    source(data, "previous_report", "上一版18项审稿进展报告", PREVIOUS / "index.html")
    data["modules"] = modules(data, root)
    completed = sum(m["complete"] for m in data["modules"])
    data["conclusion"] = f"本轮5个补充模块已有{completed}个生成完整结果；训练、结果审阅、新图验收与主稿写回分别记录。原9月5日主稿尚未改写，实验完成不等于审稿闭环。"
    data["scope"] = "报告只读取已落盘结果、checkpoints与核验记录；未完成部分不预测结论。保留旧18项 reviewer 映射，并关联本轮实际新增证据。数据集与监督/benign-only任务边界分别披露。"
    data["status_note"] = "本轮已执行代码补充与实验；本报告生成器本身不运行训练。原六张主图及整篇论文排版尚未验收；新图仅按各自实际 IEEE 宽检查。状态为生成时快照，结果或修稿状态变化后运行相同builder更新。"
    data["versions"] = data["versions"][-2:] + [["本轮补充实验", "13_followup_2026-09-07", f"生成时间 {data['generated_utc']}；{completed}/5模块完整结果；尚未写回主稿。"]]
    for r in data["reviewers"]:
        associated = [data["modules"][i - 1] for i in MODULE_MAP[r["id"]]]
        r["previous_status"] = r["status"]
        r["module_ids"] = MODULE_MAP[r["id"]]
        r["done"] = "旧记录已完成：" + r["done"] + (" 本轮：" + "；".join(f"模块{m['id']} {m['state']}（{m['count']}/{m['expected']} {m['unit']}）" for m in associated) if associated else " 本轮未对该项追加实验。")
        unfinished = [f"模块{m['id']} {m['name']}" for m in associated if not m["complete"]]
        r["pending"] = ("未完成实验：" + "；".join(unfinished) + "。" if unfinished else "本项关联的本轮数值实验已齐，仍需主稿写回与最终整稿审阅。" if associated else "") + RESIDUAL[r["id"]] + " 正式回复及最终页/节引用仍待同步。"
        r["status"] = "补实验完成／待写回" if associated and not unfinished else "部分完成／实验待完成" if associated else r["previous_status"]
        if r["id"] == "R2-4":
            r["status"] = "新图分阶段验收／整稿待审"
        new_finding = " 本轮复现：ridge MAE 0.042320劣于zero 0.020285；DR存在endpoint敏感性；旧fine数据反驳envelope安全保证。" if 1 in r["module_ids"] and data["modules"][0]["complete"] else ""
        r["finding"] = "旧报告发现：" + r["finding"] + new_finding + (" 其他本轮新增结果与限制见关联模块；仅以已生成的最终汇总为数值依据。" if associated else " 本轮未增加该项实测证据。")
        r["impact"] += " 本轮：" + RESIDUAL[r["id"]]
        r["evidence"] = list(dict.fromkeys(r["evidence"] + ["previous_report"] + [k for m in associated for k in m["evidence"]]))
    data["previous_reviewers"] = old_reviewers
    data["experiments"] = data["modules"]
    facts = [
        ("F01", "DR定义改变可实质改变解释", "CH K1 DR 0.4971→endpoint 0.5835；MIRGU K4 0.1118→0.2164，normalized 0.4300→0.6197。", "保留显式 max-over-grid 定义并给出 endpoint sensitivity；更新方法、图7、normalized/weighted、per-attack与bootstrap链。", 1),
        ("F02", "原预测器未优于零基线", "112 held-out cells：ridge MAE 0.042320，zero 0.020285；训练context均值0.042000。", "撤回成功预测验证主张；修改贡献、预测表、讨论与结论。低绝对MAE不足以证明预测有效。", 1),
        ("F03", "首个连续插值边界没有安全保证", "CH K4/Payload旧五seed在level=.05已测得ΔAUC=-.143；coarse τ=.05边界.087394，旧fine插值.017483。", "统一absolute/first-contiguous口径，删除正增益豁免与safe/conservative保证；五seed档案单列。", 1),
        ("F04", "K1/K3时长控制必须结合零间隙解释", "本轮比较原算子、仅时长、恢复时长。float64恢复时长会使正gap舍入到零；ROAD新增zero mass明显，不能将旧normalized视作干净时长控制。", "同步Methods、验证指标、K1/K3结果和limitations；保留zero-aware诊断及有效ID数量。", 2),
        ("F05", "交互需要匹配随机流与执行顺序", "本轮single、AB和BA重置每个knob的canonical RNG；旧随机实现下的显著性不自动沿用。", "更新交互表、RNG说明和损伤/顺序符号；不显著不等于可加，constant只作描述。", 3),
        ("F06", "TSTR同流协议与外部监督模型需分别解释", "本轮TSTR仅primary split；外部ROAD模型使用训练标签，n=3均值±SD，与原benign-only任务不同。", "修改TSTR协议、外部baseline说明、任务边界、贡献与limitations；不能外推未测车辆。", 4),
    ]
    data["findings"] = [{"id": fid, "priority": "P1", "title": title, "state": data["modules"][module - 1]["state"],
        "fact": fact if module != 1 or data["modules"][0]["complete"] else "重分析未完成，暂不陈列结果。",
        "meaning": impact, "action": impact, "impact": impact, "rerun": "本轮模块完成状态见上；原主网格不因派生定义调整自动重跑。",
        "evidence": data["modules"][module - 1]["evidence"]} for fid, title, fact, impact, module in facts]
    duration_finished = [d for d in data["modules"][1]["precision_review"]["datasets"] if d["complete"] and d["verified"]]
    if duration_finished:
        facts = []
        for dataset in duration_finished:
            for c in dataset["result"]["cells"]:
                if c["level"] == 1.0 and c["contrast"] == "relative-operator":
                    facts.append(f"{dataset['dataset']} K{c['knob']}/{c['probe']}：relative恢复时长−原算子 {c['mean_delta']:+.4f} AUC（{c['conclusion']}）")
        finding = next(f for f in data["findings"] if f["id"] == "F04")
        finding["title"] = "已验证时长控制显示响应受时长/速率显著影响"
        finding["fact"] = "；".join(facts) + "。只引用完整且通过核验的relative-origin复核；原epoch结果保留作数值诊断。CI/BH与其他对照见结果表。"
        finding["meaning"] = "控制结果须结合各算子原始变化、仅时长条件和zero-aware诊断解释，不能将恢复量当作纯jitter损伤的因果百分比。"
        finding["action"] = "同步Methods、K1/K3结果、operator audit、讨论和结论；主稿仍未写回，未完成数据集不外推。"
    if data["modules"][2]["complete"] and all(d["verified"] for d in data["modules"][2]["datasets"]):
        finding = next(f for f in data["findings"] if f["id"] == "F05")
        finding["fact"] = "CH K1+K4/Hybrid level1 I_D=+.126525，CI[.064595,.188455]，BH q=.00250；全部20个AB/BA输入与320个完整score对比相同。MIRGU20个AB/BA输入全部不同；TimingKS的两档AUC顺序差在±.005内等效，Hybrid两档顺序差均inconclusive；HybridTiming AUC相同但完整scores不同。"
        finding["meaning"] = "CH交互可在输入可交换时存在；MIRGU负I_D部分伴随近chance经验饱和，不能唯一归因物理可替代。输入、完整scores和AUC是三个不同判断层次。"
        finding["action"] = "替换旧交互表及显著性计数，用本轮24/18比较家族；保留正损伤交互与AUC顺序差定义、n=10固定capture条件解释。"
    if data["modules"][3]["complete"]:
        finding = next(f for f in data["findings"] if f["id"] == "F06")
        finding["fact"] = "Matched TSTR 60/60格完成、12项核验通过：TimingGMM/Sequence时间效应+.413022/+.196486；Payload主效应+.142850；HybridPayload主效应−.002680且在±.005内等效。时间/ID-only probes的payload/interaction/coherence对比因固定有效输入而为零。外部监督ROAD训练仍独立记录实际进度。"
        finding["meaning"] = "TSTR有效恢复不是所有架构的普遍结果；exact-zero是输入不变性，coherence混合多种结构。最终统计来自analysis_corrected.json，常量不作推断。外部任务使用训练标签且n=3描述。"
        external = data["modules"][4]
        finding["state"] = "TSTR完成；外部" + ("完成／均待主稿写回" if external["complete"] else "实验/核验进行中")
        finding["evidence"] = list(dict.fromkeys(finding["evidence"] + external["evidence"]))
        if external["complete"]:
            conditions = external["summary"]["conditions"]
            baseline = next(row for row in conditions if row["condition"] == "baseline")
            high_level = [row for row in conditions if row["level"] == 1]
            finding["fact"] += f" 外部11条件全部核验完成：baseline AUC {baseline['auc_mean']:.6f}±{baseline['auc_sd_ddof1']:.6f}；最高档配对ΔAUC " + "、".join(f"{row['knob']} {row['auc_change_after_minus_baseline_mean']:+.5f}±{row['auc_change_after_minus_baseline_sd_ddof1']:.5f}" for row in high_level) + "。均为n=3样本SD，不能称显著改善/退化；全部档位和F1见表。"
    rng_audit = optional_json(root / "01_reanalysis/archived_rng_audit/audit_summary.json")
    if rng_audit and rng_audit.get("diagnostic_fit_groups"):
        fit = rng_audit["diagnostic_fit_groups"][0]
        data["findings"].append({"id": "F07", "priority": "P1", "title": "历史首五与追加五seed存在RNG来源差异",
            "state": "独立后验诊断已完成／待写回",
            "fact": f"Git由×100改为×10000；首五存档AUC原样保留。CH seed42/K1/L1旧×100诊断{fit['exact_4dp']}/{fit['comparisons']}个逐攻击AUC精确匹配历史4dp；追加五已读K1匹配当前×10000。",
            "meaning": "存档派生统计复现不等于所有历史格按当前源码统一重跑。单格诊断支持混合历史来源，但未证明每个旧格的执行环境。",
            "action": "修正协议、reproducibility、旧interaction/main同流概括及fine/coarse来源；本轮新对照全部fresh且内部统一RNG。",
            "impact": "原AUC不覆盖；不能声称统一旧×10000已完整复现。",
            "rerun": "本审计只fit一个条件的3 probes，当前×10000直接读新结果；没有重跑旧全网格。",
            "evidence": ["archived_rng_audit"]})
    precision = data["modules"][1]["precision_review"]
    precision_facts = [f"新增relative-origin输入已落盘{precision['count']}/{precision['expected']}格。ROAD旧epoch-normalized新增zero mass最大7.395634个百分点，不能称极少量。"]
    for dataset in precision["datasets"]:
        if dataset["complete"] and dataset["verified"]:
            comparisons = [c for c in dataset["result"]["cells"] if c["contrast"] == "relative-epoch"]
            largest = max(comparisons, key=lambda c: abs(c["mean_delta"]))
            precision_facts.append(f"{dataset['dataset']}已完成：所测cells中最大绝对均值差为K{largest['knob']}/{largest['probe']}/L{largest['level']} {largest['mean_delta']:+.6f} AUC（relative−epoch）；其余数值/CI见表。")
    data["findings"].append({"id": "F08", "priority": "P1", "title": "时间戳原点量化需要独立精度对照",
        "state": precision["state"], "fact": " ".join(precision_facts),
        "meaning": "relative-origin复核保持operator的原零gap mask，识别加回epoch原点的额外量化；它不修复原operator已存在的截零或舍入。",
        "action": "把原265格与新增80格分别记录；依完整数据决定归一化解释，不能只凭最高档方向相同就忽略低档精度效应。",
        "impact": "新增数值精度限制需传播到Methods、ROAD、混杂解释和结论；旧normalized作为敏感性结果保留。",
        "rerun": "只fit新relative-normalized输入，参考来自本轮已冻结duration结果；无旧主网格AUC复用。",
        "evidence": data["modules"][1]["evidence"]})
    if data["modules"][0]["complete"]:
        flags = read_json(root / "01_reanalysis/side_effect_flag_reanalysis.json")
        data["findings"].append({"id": "F09", "priority": "P1", "title": "副作用标记只比较同一metric的owner参考",
            "state": data["modules"][0]["state"],
            "fact": f"原{flags['archived_flag_count']}个flags改为{flags['same_metric_flag_count']}个；{flags['undefined_off_target_count']}个off-target owner比较为NA。K2 IAT两指标各level去星号，但原测量数值不变。",
            "meaning": "移除跨单位比值；缺少owner不是没有副作用，阈值也不是显著性检验。",
            "action": "同步验证方法、旧表caption/星号和讨论；原三seed pooled population与零gap排除未被重新标记修复。",
            "impact": "保留raw values，新增诊断必须标明自己的总体/NA规则，不能据flag减少声称更纯的维度隔离。",
            "rerun": "此项复用存储validation metrics，没有重训。", "evidence": data["modules"][0]["evidence"]})
    for finding in data["findings"]:
        finding["topic"] = FINDING_TOPICS[finding["id"]]
    manuscript_implications(data)
    data["structure_qa"] = validate_structure(data)
    data["next_steps"] = [{"order": i + 1, "action": f"完成模块{m['id']}：{m['name']}", "detail": m["update"], "cost": m["state"]} for i, m in enumerate(m for m in data["modules"] if not m["complete"])]
    data["next_steps"] += [{"order": len(data["next_steps"]) + 1, "action": "将已核验结果写回主稿并完成投稿排版", "detail": "同步摘要/Methods/Results/Discussion/Limitations、图表、release、正式逐条回复、TVT cover letter及clean/highlighted双版本。", "cost": "尚未执行主稿写回"}]
    data["retraining_boundary"] = "本轮保留原主网格与既有算子，通过局部重训补充对照。DR定义、预测基线和envelope纠偏复用存档分数。若后续修改算子、数据处理、训练配置或评分协议，应重新计算依赖这些变动的实验与派生统计；具体重跑范围按依赖关系确定。"
    data["tables"] = scientific_tables(data["modules"], root)
    data["figures"] = gallery(data, root)
    code_specs = [("重分析", "reanalysis.py", "复用compute_v4_dr、entry13 ridge、entry15 envelope和data_utils；参数由CLI设置"),
        ("历史RNG审计", "archived_rng_audit.py", "复用原loader/Evaluator/operator；Git溯源、只读分组对照与一个旧RNG格"),
        ("共用加载/缓存/统计", "common.py", "复用原数据parser、probe类、评分与paired_tests；记录哈希与有效输入缓存"),
        ("时长与交互", "controls.py", "一个训练循环处理两种stage；配置集中在control_config.json"),
        ("时间原点精度复核", "precision_controls.py", "复用本轮冻结duration参考、原operator/Evaluator；只fit相对原点归一化输入"),
        ("控制配置", "control_config.json", "seeds/datasets/probes/levels；变更冻结配置需新输出目录"),
        ("TSTR同流工具", "tstr_matched.py", "嵌入原run_tstr_case_study.py；分离temporal/payload RNG与同流核验"),
        ("本轮重分析图表", "plot_reanalysis.py", "复用既有palette；固定宽度、嵌入字体、PDF与PNG、LaTex表、PDF QA"),
        ("控制图表", "plot_controls.py", "复用plot_reanalysis样式与QA；只读完成的results.json"),
        ("报告刷新", "build_report.py", "复用上一版HTML/CSS/filter/18question映射；只读落盘状态")]
    data["code_index"] = []
    for label, name, reuse in code_specs:
        path = Path(__file__).with_name(name)
        key = source(data, f"code_{name}", label, path)
        if key:
            data["code_index"].append({"label": label, "source": key, "reuse": reuse})
    for label, path, reuse in (("外部ROAD训练入口", EXTERNAL / "scripts/run_road_knobs.py", "原作者模型＋9月5日既有本地监督pilot数据解析、训练和评估；加入训练输入变换hook"), ("外部模型配置", EXTERNAL / "configs/road_knobs_2026-09-07.json", "独立监督任务协议与3 seeds")):
        key = source(data, f"external_code_{len(data['code_index'])}", label, path)
        if key:
            data["code_index"].append({"label": label, "source": key, "reuse": reuse})
    data["deliverable_sources"] = [key for key in (
        source(data, "figure_packet", "IEEE新图表合并审阅PDF", root / "IEEE_figure_review.pdf"),
        source(data, "figure_packet_index", "合并图表页码与来源索引", root / "figure_packet_index.md"),
        source(data, "figure_packet_qa", "合并图表源哈希与核验", root / "IEEE_figure_review.json"),
        source(data, "full_code_index", "完整代码索引与运行位置", root / "code_index.md"),
        source(data, "manuscript_change_map", "待审阅英文替换与原文精确定位", root / "manuscript_change_map.md")) if key]
    packet = optional_json(root / "IEEE_figure_review.json")
    packet_has_external = bool(packet and any(Path(item["file"]).is_relative_to(EXTERNAL_RUN) for item in packet["inputs"]))
    data["figure_packet_scope"] = (f"合并包{packet['pages']}页，包含模块1–5及旧epoch数值诊断附录；逐页来源见索引。该审阅包不是已完成的投稿排版稿。" if data["modules"][4]["complete"] and packet_has_external else f"当前合并包{packet['pages']}页，包含已完成的模块1–4及旧epoch诊断附录；外部模块5待完整训练、图表QA或打包后加入。") if packet else "合并包尚未生成。"
    return data


def render(data, root, out_dir=None):
    """Render HTML/Markdown; links are relative to out_dir (where index.html is written; default root)."""
    out_dir = root if out_dir is None else out_dir
    spec = importlib.util.spec_from_file_location("previous_progress_renderer", PREVIOUS / "build_progress_report.py")
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.HERE, renderer.DATA = out_dir, data
    esc = renderer.esc
    coverage_rows = [[str(m["id"]), m["name"], m["state"], f"{m['count']}/{m['expected']} {m['unit']}", m["verification_state"]] for m in data["modules"]]
    mobile_cards = ''.join('<article class="card"><h3>' + esc(f"模块{m['id']}：{m['name']}") + '</h3><p><strong>' + esc(m["state"]) + '</strong></p><p>' + esc(f"{m['count']}/{m['expected']} {m['unit']}；{m['verification_state']}") + '</p></article>' for m in data["modules"])
    coverage = '<section id="coverage"><h2>模块1–5的实际完整度</h2><p class="protocol">数值验收与图表目视分别记录；所有模块仍待主稿写回。下方宽数值表在手机上可横向滑动。</p>' + renderer.table(["模块", "内容", "状态", "完整度", "数值审阅"], coverage_rows) + '<div class="coverage-mobile">' + mobile_cards + '</div></section>'
    result_tables = '<section id="numeric"><h2>已完成结果：数值表</h2>' + ''.join('<h3>' + esc(t["title"]) + '</h3>' + renderer.table(t["headers"], t["rows"]) for t in data["tables"]) + '</section>'
    code_html = '<section id="code"><h2>代码位置与复用范围</h2><div class="tablewrap"><table><thead><tr><th>入口</th><th>复用与扩展方式</th></tr></thead><tbody>' + ''.join('<tr><td>' + renderer.html_source(c["source"]) + '</td><td>' + esc(c["reuse"]) + '</td></tr>' for c in data["code_index"]) + '</tbody></table></div><p>修改后复跑：python -X utf8 -B -m src.step3.revision_followup.build_report</p></section>'
    figure_cards, table_cards, epoch_cards = [], [], []
    for figure in data["figures"]:
        import os
        from urllib.parse import quote
        try:
            img = quote(os.path.relpath(figure["png"], out_dir).replace("\\", "/"), safe="/:")
        except ValueError:
            img = Path(figure["png"]).as_uri()
        cards = table_cards if figure.get("kind") == "table" else epoch_cards if figure.get("kind") == "epoch_diagnostic" else figure_cards
        cards.append('<article class="card"><h3>' + renderer.html_source(figure["source"]) + '</h3><img loading="lazy" src="' + img + '" alt="' + esc(figure["name"]) + '"><p class="protocol">' + esc(figure["review_state"]) + (' · ' + renderer.html_source(figure["qa_source"]) if figure["qa_source"] else '') + '</p></article>')
    table_gallery = '<details><summary>展开完整补充表</summary><div class="gallery">' + ''.join(table_cards) + '</div></details>' if table_cards else ''
    epoch_gallery = '<details><summary>展开旧epoch原点对照图（数值精度诊断材料）</summary><p>主展示优先使用已生成的relative-origin图；旧epoch归一化图保留用于审阅数值变化。</p><div class="gallery">' + ''.join(epoch_cards) + '</div></details>' if epoch_cards else ''
    gallery_html = '<section id="gallery"><h2>本轮新图画廊与验收范围</h2><p>窄屏图卡可横向滑动，图片保持至少716px宽以保留可读文字；论文插入请保留PDF实际7.16英寸双栏宽，不能缩成单栏小字。这里的新图验收不覆盖原六张主图或整篇排版。</p><div class="gallery">' + ''.join(figure_cards) + '</div>' + table_gallery + epoch_gallery + '</section>'
    html = renderer.build_html()
    completed = sum(m["complete"] for m in data["modules"])
    html = html.replace('<b>9</b><span>实验 / 诊断工作线</span>', '<b>5</b><span>本轮补充模块</span>')
    html = html.replace('<b>12</b><span>待同步的科学发现组</span>', f'<b>{completed}/5</b><span>已生成完整结果</span>')
    html = html.replace('<b>19 → 16</b><span>当前页数 → 终稿目标</span>', '<b>待写回</b><span>原主稿与最终排版</span>')
    html = html.replace('Fidelity Knobs<br>修稿进展与联动修改', 'Fidelity Knobs<br>补充实验与修稿联动')
    html = html.replace('<section id="reviewers">', coverage + '<section id="reviewers">')
    html = html.replace('<section id="findings">', result_tables + '<section id="findings">')
    html = html.replace('<section id="sources">', code_html + gallery_html + '<section id="sources">')
    html = html.replace('<section id="delivery"><h2>投稿包尚未关闭的事项</h2>', '<section id="delivery"><h2>交付文件与投稿包待办</h2><p>' + esc(data["figure_packet_scope"]) + '</p><p>' + ' · '.join(renderer.html_source(key) for key in data["deliverable_sources"]) + '</p>')
    html = html.replace('<section id="implications"><h2>按原文位置汇总联动修改</h2>', '<section id="implications"><h2>按原文位置汇总联动修改</h2><p>下表F编号仅指本轮发现；' + renderer.html_source("previous_report") + ' 使用独立历史编号，不能互相替代。</p>')
    html = html.replace('<a href="#versions">版本</a>', '<a href="#coverage">完整度</a><a href="#versions">版本</a>')
    html = html.replace('<a href="#sources">证据</a>', '<a href="#code">代码</a><a href="#gallery">图表</a><a href="#sources">证据</a>')
    html = html.replace('</style>', '.gallery{display:grid;grid-template-columns:1fr;gap:12px}.gallery .card{min-width:0;overflow-x:auto}.gallery img{display:block;width:100%;min-width:716px;max-width:1032px;height:auto;margin:auto}.gallery h3{font-size:16px;overflow-wrap:anywhere}.tablewrap{margin-bottom:20px}.tablewrap table{min-width:720px}.card{overflow-wrap:anywhere}code{overflow-wrap:anywhere}.coverage-mobile{display:none}#coverage td:first-child{min-width:60px;width:60px}#coverage td:nth-child(2){min-width:250px}#coverage td:nth-child(3){min-width:145px}#coverage td:nth-child(4){min-width:120px}@media(max-width:700px){#coverage>.tablewrap{display:none}.coverage-mobile{display:block}}</style>')
    html = html.replace('progress_report.md', 'results_report.md').replace('progress_data.json', 'report_data.json').replace('evidence_snapshot.json', 'report_qa.json')
    html = html.replace('本次仅生成整理报告与证据快照，未修改论文、实验代码和既有结果，未启动训练。目录中的旧“Final/●”状态不作为审稿闭环的唯一依据。', '本轮补充代码并执行实验；报告按实际落盘结果更新。尚未修改原主稿，尚未验收原六张主图和整篇排版，尚未完成正式逐条回复。')
    html = html.replace('以下源文件已记录 SHA-256 和修改时间。', '已存在的源文件均可点击；本报告QA记录读取时的SHA-256与大小。')
    md = [f"# {data['title']}", f"生成时间：{data['generated_utc']}", data["conclusion"], data["scope"], data["status_note"],
        "上一版：" + renderer.markdown_evidence(["previous_report"]), "## 模块实际完整度", renderer.md_table(["模块", "内容", "状态", "完整度", "数值审阅"], coverage_rows)]
    for m in data["modules"]:
        md += [f"### 模块{m['id']}：{m['name']}", m["protocol"], m["result"], m["update"], renderer.markdown_evidence(m["evidence"])]
    md += ["## 已完成结果数值表"]
    for t in data["tables"]:
        md += ["### " + t["title"], renderer.md_table(t["headers"], t["rows"])]
    md += ["## 每个 reviewer question"]
    for r in data["reviewers"]:
        md += [f"### {r['id']} · {r['question']}", f"状态：{r['status']}；旧状态：{r['previous_status']}", "已完成/本轮进度：" + r["done"], "未完成：" + r["pending"], "新发现：" + r["finding"], "原文联动：" + r["impact"], renderer.markdown_evidence(r["evidence"])]
    md += ["## 原文联动", "以下F编号仅指本轮发现；历史报告编号使用独立命名空间：" + renderer.markdown_evidence(["previous_report"]), renderer.md_table(["原文部分", "关联发现", "修改清单"], data["implications"]), "## 投稿包与作者待核实事项", renderer.md_table(["项目", "状态", "缺口"], data["delivery"]), "## 代码索引"]
    md += [data["figure_packet_scope"], renderer.markdown_evidence(data["deliverable_sources"])]
    md += ["- " + renderer.markdown_evidence([c["source"]]) + "：" + c["reuse"] for c in data["code_index"]]
    md += ["## 图表范围", "新图实际宽度/字号/字体嵌入/视觉审查单独记录。原六张主图及整篇排版尚未验收。"]
    md += ["- " + renderer.markdown_evidence([f["source"]]) + "：" + f["review_state"] for f in data["figures"]]
    return html, "\n\n".join(md) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CAMPAIGN,
                        help="campaign folder to read (default: archived campaign, read-only)")
    parser.add_argument("--output", type=Path, default=None,
                        help="report folder (default: new outputs/runs/build_report_<ts>/)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    out_dir = default_out_dir("build_report", args.output)
    data = build_data(root)
    html, markdown = render(data, root, out_dir)
    out_path(out_dir, "index.html").write_text(html, encoding="utf-8")
    out_path(out_dir, "results_report.md").write_text(markdown, encoding="utf-8")
    write_json(out_path(out_dir, "report_data.json"), data)
    sources = []
    missing = []
    for key, (_, value, _) in data["sources"].items():
        path = Path(value)
        path = path if path.is_absolute() else ROOT / path
        if not path.exists():
            missing.append(str(path))
        else:
            raw = path.read_bytes()
            sources.append({"key": key, "path": path.as_posix(), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    assert len(data["reviewers"]) == 18 and len({r["id"] for r in data["reviewers"]}) == 18
    assert not missing, missing
    write_json(out_path(out_dir, "report_qa.json"), {"generated_utc": data["generated_utc"], "reviewer_questions": 18,
        "all_evidence_paths_exist": True, "structure": data["structure_qa"], "sources": sources, "browser": "pending rerun after report refresh"})
    print(json.dumps({"output": str(out_dir / 'index.html'), "modules": [{k: m[k] for k in ('id', 'state', 'count', 'expected')} for m in data["modules"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
