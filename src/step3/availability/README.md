# 消息可用性／记录完整性补充实验

这个插件在现有 Step-3 数据划分、特征提取、十个主探针和评分流程上，增加训练记录缺失实验。完整测试流固定。主比较为**相同删除数量下，随机缺失与每个 ID 内连续缺失的差异**。

## 可调用接口

```python
from step3.availability import omission_masks, apply_mask, diagnostics

# train = (timestamps, can_ids, dlc, payload)，必须已完成原来的训练／测试划分。
masks = omission_masks(train[1], fraction=0.10, seed=42)
random_train = apply_mask(train, masks["random"])
contiguous_train = apply_mask(train, masks["contiguous"])
details = diagnostics(train, random_train, masks["random"])
```

所有返回的训练数组均为副本；时间戳、ID、DLC 和载荷使用同一个行掩码。

## 固定设计

- 三个数据集：Car-Hacking、CAN-MIRGU、ROAD；代表性攻击分别为 4、5、5 类。
- 沿用每个数据集首个正常文件最多 1,000,000 帧、按时间顺序 80/20 划分；先用原始训练数据构建测试流，再删除训练记录。
- 缺失比例为 5%、10%、25%，加完整训练基线；这些是敏感性实验档位。
- 三个数据集均使用原有十个种子，ROAD 在本补充实验中也使用十个。共 210 个数据条件、2,100 次逻辑探针评价。
- 不改动探针算法或配置，保留原有长间隔过滤规则。删除后重新提取观察到的序列与窗口特征。
- 每个 ID 的首尾记录受保护。原有 n 条记录时，删除 `min(floor(p*n), max(n-2, 0))` 条。
- 随机方式在内部记录中无放回抽样；连续方式在该 ID 的内部出现序列中选择一个连续块。各 ID 独立放置块。
- 两种方式的每 ID 数量、跨度、平均间隔及全局数量、跨度相同。随机种子按 `(seed, 1096173897, CAN_ID, mode)` 分离；各档位使用嵌套删除集合。
- 稀疏 ID 不会消失；整数取整使实际删除率可能略低于名义值。

连续缺失描述的是每个 ID 的观测缺口，不能等同于整个总线同时停止记录，也不模拟 bus-off 协议机制。相同数量与跨度控制后，间隔分布、序列上下文及载荷覆盖仍可能不同；这是记录缺失排列的比较。

## 统计与解释

主对比为 `AUC_contiguous - AUC_random`，另外报告两种方式分别减完整基线。使用未取整的每攻击 AUC，其等权均值为数据集宏平均；以种子配对。

每个数据集的十探针 × 三档位 × 三对比构成一个 90 格宏平均检验族，使用配对 t 检验与 BH 校正；Wilcoxon 为稳健性检查，TOST 的 ±0.005 AUC 等价界使用 Holm 校正。每攻击对比单独构成探索性检验族。数值恒定的种子差异仅作描述，不给推断置信区间或 p 值。原始基线 AUC <0.55 的探针明确标记，保留完整结果。

区间反映给定记录上的删除与模型随机性，不反映不同车辆或采集日的不确定性。这里不增加 DR 目标映射。LSTM、Transformer 和后续 GNN／TGN 模型扩展与本次 dimension 实验分别安排。

## 运行

按照[安装说明](../../../docs/INSTALL.md)激活 Python 环境，并按照[数据说明](../../../docs/DATA.md)配置原始数据。从仓库根目录打开 PowerShell 运行以下命令。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:LOKY_MAX_CPU_COUNT = '1'
python -B -m step3.availability.run --workers 4 --output 'outputs/runs/availability_NEW'
```

`--datasets car_hacking` 可以仅执行一个数据集；不同数据集可以并行，但同一输出目录中的同一数据集只能有一个运行器父进程写入共享检查点。--workers 控制独立条件的并行数，默认 1；每个工作进程持有独立的数据副本和特征缓存。串行与并行评分一致性另有测试。每个数据集首次拟合前冻结代码、配置、处理后的输入和运行环境。相同目录重启会验证冻结签名并跳过完整检查点；代码或协议变化需要新的输出目录。

`checkpoint.jsonl` 用临时文件与原子替换保存，避免中断留下半行结果。有效输入完全相同的探针在本次运行内部复用结果，种子参与随机模型缓存键；不使用历史实验的 AUC 充当新基线。

完成后，在同一环境中运行 `python -B -m step3.availability.report --input outputs/runs/availability_NEW` 生成中文报告、CSV 和 PNG/PDF 图。报告重新核验冻结签名与源文件哈希，并从原始检查点重算全部统计表。

主要输出包括 `FREEZE.json`、`protocol.json`、`checkpoint.jsonl`、每条件的 `masks/*.npz` 与 `diagnostics/*.json`、`results.json`、宏平均及每攻击对比 CSV。完整性检查确认原始训练和固定测试数组未改变。日志保留模型警告；诊断表记录时序过滤规则涉及的间隔，但不包含 GMM 每次拟合的全部内部回退状态。

## 验证

```powershell
python -B -m pytest tests/test_availability_transform.py tests/test_availability_run.py tests/test_availability_parallel.py tests/test_availability_report.py tests/test_followup_reuse.py -q -p no:cacheprovider
```

测试涵盖匹配数量、首尾保护、平均间隔一致、嵌套掩码、连续性、稀疏 ID、输入不变、真实探针运行、种子配对、攻击覆盖和冻结恢复。
