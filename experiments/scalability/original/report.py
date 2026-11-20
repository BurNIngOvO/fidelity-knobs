"""Render saved measurements without rerunning any benchmark."""
from pathlib import Path
import base64
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
data = json.loads((OUT / "results.json").read_text())
freeze = json.loads((OUT / "FREEZE.json").read_text())
summary = data["summary"]
names = {"timing_gmm": "Timing GMM", "sequence": "Sequence", "hybrid": "Full Hybrid"}
sizes = freeze["protocol"]["sizes"]
rows = {(r["probe"], r["frames"], r["phase"]): r for r in summary}
mib = 1024 ** 2

fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.0), constrained_layout=True)
for col, phase in enumerate(("fit", "score")):
    for probe, name in names.items():
        values = [rows[probe, n, phase] for n in sizes]
        axes[0, col].errorbar([n / 1000 for n in sizes], [v["seconds_mean"] for v in values],
                              yerr=[v["seconds_sd"] for v in values], marker="o", capsize=3, label=name)
        axes[1, col].errorbar([n / 1000 for n in sizes], [v["additional_peak_rss_bytes_mean"] / mib for v in values],
                              yerr=[v["additional_peak_rss_bytes_sd"] / mib for v in values], marker="o", capsize=3, label=name)
    axes[0, col].set(title="Fit" if phase == "fit" else "Score", ylabel="Wall time (s; log scale)", yscale="log")
    axes[1, col].set(ylabel="Additional sampled peak RSS (MiB)", ylim=(0, None))
for ax in axes.flat:
    ax.set_xlabel("Input frames (thousands)")
    ax.set_xticks([50, 200, 791.096], ["50", "200", "791"])
    ax.grid(alpha=0.25)
axes[0, 0].legend(fontsize=9)
fig.savefig(OUT / "scalability.png", dpi=190)
fig.savefig(OUT / "scalability.pdf")
plt.close(fig)

lines = [r"\begin{table*}[t]", r"\centering", r"\small",
         r"\caption{Input-size sensitivity on Car-Hacking benign training prefixes. Time is mean $\pm$ sample standard deviation over three fresh-process repeats at fixed seed 42. RSS is the mean sampled process peak in MiB (10-ms sampling); $\Delta$RSS subtracts each phase's own pre-call baseline. Both phases include feature extraction; imports and loading are excluded. CPU computation and joblib are limited to one worker/thread.}",
         r"\label{tab:scalability}", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"Probe & Frames & Fit (s) & Score (s) & Fit RSS & Score RSS & Fit $\Delta$RSS & Score $\Delta$RSS \\", r"\midrule"]
table_rows = []
for probe, name in names.items():
    for n in sizes:
        fit, score = rows[probe, n, "fit"], rows[probe, n, "score"]
        fit_text = f"{fit['seconds_mean']:.3f} $\\pm$ {fit['seconds_sd']:.3f}"
        score_text = f"{score['seconds_mean']:.3f} $\\pm$ {score['seconds_sd']:.3f}"
        memory = [fit["peak_rss_bytes_mean"], score["peak_rss_bytes_mean"],
                  fit["additional_peak_rss_bytes_mean"], score["additional_peak_rss_bytes_mean"]]
        lines.append(f"{name} & {n:,} & {fit_text} & {score_text} & " + " & ".join(f"{v/mib:.1f}" for v in memory) + r" \\")
        table_rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in [name, f"{n:,}",
            f"{fit['seconds_mean']:.3f} ± {fit['seconds_sd']:.3f}", f"{score['seconds_mean']:.3f} ± {score['seconds_sd']:.3f}",
            *[f"{v/mib:.1f}" for v in memory]]) + "</tr>")
lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
(OUT / "table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
protocol_tex = r"""\paragraph{Input-size sensitivity.}
We measured Timing GMM, Sequence, and full Hybrid on nested chronological
prefixes of 50,000, 200,000, and 791,096 frames from the same Car-Hacking benign
training split. Each probe--size combination was repeated in three fresh
processes at fixed seed 42, with CPU numerical libraries and joblib limited
to one computational thread/worker. Fit and score times include feature
extraction and exclude imports and disk loading. Scoring uses the same benign
prefix for computational measurement only; no detection metric is estimated.
Process resident memory was sampled every 10 ms and at call boundaries;
Table~\ref{tab:scalability} reports both the total sampled peak and the increase
above each phase's pre-call baseline. The score baseline includes the fitted
model and memory retained by the allocator. These workstation measurements
characterize the tested input sizes; they do not establish asymptotic scaling
or embedded real-time performance.
"""
(OUT / "protocol.tex").write_text(protocol_tex, encoding="utf-8")
image = base64.b64encode((OUT / "scalability.png").read_bytes()).decode()
html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>输入规模与运行成本</title>
<style>body{max-width:1120px;margin:36px auto;font:16px/1.7 system-ui;color:#172333;padding:0 20px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:7px;border-bottom:1px solid #cbd5e1;text-align:right}td:first-child,th:first-child{text-align:left}img{width:100%;height:auto}.note{background:#f1f5f9;padding:18px}</style>
<h1>输入规模与运行成本：27 次独立进程测量</h1>
<p>这是原有探针的补充计算成本实验，用于回应 Reviewer 1.12 的规模扩展问题；没有更改检测实验、模型结构或冻结结果。</p>
<p>使用 Car-Hacking 原始良性训练划分的 50,000、200,000、791,096 条连续前缀。三个探针各重复三次，固定模型种子 42，并限制数值计算和 joblib 为一个计算线程／工作进程。计时包含特征计算，不包含导入和数据加载。评分输入与拟合输入相同，仅度量计算成本，不计算 AUC。</p>
<p>硬件：CPU_NAME；Python 3.13.5，NumPy 2.3.1，SciPy 1.15.3，scikit-learn 1.6.1。</p>
<img src="data:image/png;base64,IMAGE" alt="三个输入规模下拟合、评分耗时及额外驻留内存曲线">
<table><thead><tr><th>Probe</th><th>Frames</th><th>Fit (s)</th><th>Score (s)</th><th>Fit RSS</th><th>Score RSS</th><th>Fit ΔRSS</th><th>Score ΔRSS</th></tr></thead><tbody>ROWS</tbody></table>
<p>时间：均值 ± 样本标准差。内存：MiB，三个进程的均值。原始逐次读数、基线、峰值、采样数量见 measurements.csv；哈希、源码与环境信息见 FREEZE.json 和 results.json。</p>
<p class="note">RSS 为进程驻留工作集；每 10 毫秒及调用首尾采样，可能漏掉短暂峰值。每个阶段分别减去自己的调用前基线；评分基线包含已拟合模型和分配器保留内存。额外峰值小不等于总内存小。重复是在同一工作站和相同输入上测量，不能外推到嵌入式硬件、多车辆或无限数据规模。</p>
<p>审计：所有 27 个子进程成功；输入哈希保持不变；每组重复的连续评分哈希完全一致；原始训练数据哈希与 2026-10-02 缺失实验冻结记录一致。全部可重现实验代码在本目录 benchmark.py；运行时的全部源码哈希已冻结。</p>
</html>""".replace("CPU_NAME", freeze["hardware"]["cpu"]).replace("IMAGE", image).replace("ROWS", "\n".join(table_rows))
(OUT / "report.html").write_text(html, encoding="utf-8")
print("Saved report.html, scalability.png/pdf, table.tex, protocol.tex")
