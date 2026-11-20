# StatGraph 方法的 ROAD 适配补充

这个独立插件使用已有 ROAD fabrication 的 capture-disjoint 数据成员，加入轻量图模型，先评估未修改训练基线，再比较随机与连续训练记录缺失。源论文为 [StatGraph](https://arxiv.org/abs/2311.07056)，[作者仓库](https://github.com/wangkai-tech23/StatGraph)提供方法核查依据。本插件用标准 PyTorch 算子独立实现，未复制或分发作者无明确许可证的源文件。

## 预先固定的设计

- 复用 `outputs/runs/road_prepared/road_development.npz` 的 W15/S15 成员与 capture 1/2/3 的 train/validation/test 划分。按 [ROAD 数据准备说明](../../../external/road_transformer/README.md) 从自行取得的 ROAD 数据生成新输入；历史输入与结果保留。
- 精确节点标签依据原始记录的整数微秒、ID 和完整 payload 模式恢复，再核对冻结的窗口标签。五种攻击与正常类组成六个有支持的类别。
- 每个原始选中窗口形成一张图。节点是幸存消息；边连接相邻消息及同 ID 的最近五个历史消息，随后对称化、加入自环并逐行归一化。不同窗口之间不连边。
- 12 个节点特征是 CAN ID、八个 payload 字节，以及窗口内 ID 转移图的不同边数、最大转移重复次数、不同 ID 数。以固定物理常数和原始 W15 长度缩放，不估计测试集统计量。
- 两层 GCN、隐藏维度 32、dropout 0.5、六类线性输出；不输入 timestamp。每个条件使用独立新模型，同种子各条件初始参数相同。
- 缺失作用于每个训练 capture 中**选中的、原本全正常窗口的记录**，调用已有 `availability.omission_masks`。每 ID 首尾受保护，随机和连续条件删除数量相同；连续性按这个选中子集中的每 ID 出现次序定义，不能解释为完整原始 capture 的物理时间段断流。
- 原始窗口归属固定，删除后重新提取图特征并在窗口内重新连边。空窗口不产生节点损失，空窗口数完整报告。攻击窗口全部保留，validation/test 完全不变。
- 三种子 `[1,2,3]`、请求缺失率 `[.05,.10,.25]` 加基线，共 21 次拟合；Adam、30 epoch、batch 128、学习率 .001、weight decay .0005。这些配置在新模型测试评分前写入 config 和运行 FREEZE。
- 按最小 validation **节点**交叉熵选 checkpoint，仅此后计算一次 test。窗口异常分数取节点 `1-P(normal)` 的最大值，提供汇总窗口 AUC、五个 capture 等权宏平均 AUC、每 capture 结果和节点 AUC。
- 三种子为探索性 pilot；保留逐种子值、均值和配对差异，不能用其替代独立车辆或采集日重复。

## 与原方法和既有实验的关系

这是已发表图方法的适配评估，修改包括：fabrication 而非原 ROAD masquerade、W15 而非 W400、冻结的有界窗口集合、固定尺度缩放、六个支持类、节点到窗口评分和新的训练实现。不是原论文成绩复现。作者 ROAD 代码的两层 GCN 与论文表格的一层有差异，本插件明确采用两层。

新模块保留了原缺失算子的配对数量约束，但监督数据的选窗、攻击窗口保护和固定图边界形成单独协议。其绝对 AUC 不与主文 interval-only 标签的 ROAD 帧级 AUC 混合。记录数与跨度相同只意味着两种模式的原始平均 IAT 相同，不控制局部组成、图关系或缺失位置的边际概率。

## 运行与复用

```powershell
$env:PYTHONPATH = 'src'
python -B -m step3.statgraph.run --data 'outputs/runs/road_prepared/road_development.npz' --output 'outputs/runs/statgraph_NEW'
python -B -m step3.statgraph.report --input 'outputs/runs/statgraph_NEW'
```

输出目录必须为新的 `outputs/runs` 子目录。代码、配置、输入哈希、掩码、逐 epoch 记录、最佳参数和连续预测分数均保存。运行失败时保留目录，不自动覆盖或根据测试结果调参。

R8 在主环境（实测 Python 3.13.5 / torch 2.10.0+cu128）运行。它只共享纯 NumPy ROAD 数据适配器，不导入 R7 的作者网络或独立 torch 2.7.1 环境。新 schema-2 sidecar 使用相对路径和包内 adapter ID，仍验证 adapter、NPZ、metadata 与每份 capture 的 SHA；必要时用 `FIDELITY_ROAD_DATA_ROOT` 指定搬移后的原始数据目录。旧 schema-1 sidecar 保持原 producer 绑定，不自动改写或冒称新源码同哈希。

可复用接口：`data.load_data`、`data.make_masks`、`model.graph_features`、`model.StatGraphGCN`。原主探针代码和完成的缺失维度实验保持冻结。
