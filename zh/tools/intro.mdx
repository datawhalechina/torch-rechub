---
title: "研发工具导览"
description: "Torch-RecHub 模型计算图可视化、实验指标追踪、早停回调与标准化基准评测导览"
sidebar: {"label": "概览"}
---

<a id="研发工具导览"></a>

围绕推荐模型从**网络搭建、训练调优到离线基准对比**的完整研发闭环，Torch-RecHub 提供了一组轻量级、可插拔的工程辅助工具。这些组件既深度集成在 `CTRTrainer`、`MatchTrainer`、`MTLTrainer`、`SeqTrainer` 等内置训练器中，也支持作为独立模块嵌入自定义 PyTorch 训练脚本。

使用 `CTRTrainer`、`MatchTrainer` 或 `MTLTrainer` 时，可在 `fit(..., log_interval=1)` 中逐批查看损失和当前学习率。`SeqTrainer.fit(train_dl, val_dl)` 使用默认的损失打印间隔。需要记录实验或比较模型时，可按需使用以下工具。

---

## 工具全景速查

| 工具模块 | 核心入口 | 适用研发阶段 | 解决的核心问题 | 可选依赖组 | 文档入口 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **模型结构图** | `visualize_model` / `trainer.visualization()` | 建模与前向排障 | 自动生成虚拟特征字典并追踪一次前向传播，直观展示嵌套子模块层级与各边张量形状，排查拼接维度错位或分支遗漏 | `visualization`（需配合系统级 Graphviz `dot`） | [模型结构图](/torch-rechub/zh/tools/visualization) |
| **早停与回调** | `EarlyStopper` / `earlystop_patience` | 模型训练与收敛控制 | 监控验证集核心指标（支持最大化 AUC/NDCG 或最小化 Loss/MSE），自动持久化最优检查点并在指标停滞时提前终止训练，抑制高基数 ID 过拟合 | 核心包内置（无需额外安装） | [回调函数](/torch-rechub/zh/tools/callbacks) |
| **实验指标追踪** | `BaseLogger` 及三大内置 Logger | 超参调优与团队协作 | 通过统一的 `model_logger` 接口，将超参数、训练损失、学习率与验证集指标同步记录至本地 TensorBoard 或云端 W&B、SwanLab 看板，支持多后端并行写入与私有平台扩展 | `tracking`（或按需单独安装对应后端） | [实验追踪](/torch-rechub/zh/tools/tracking) |
| **基准评测套件** | `benchmarks.full` / `runner` / `suite` | 选型对比与回归验证 | 基于声明式 YAML 配置在同一数据切分与随机种子下批量运行召回、排序与多任务基线，自动生成 Markdown 指标对照表，并支持 `--check-baseline` 容差回归校验 | `benchmark`（大规模数据加装 `bigdata`，小样本召回加装 `annoy`） | [Benchmark](/torch-rechub/zh/tools/benchmark) |

---

## 典型研发工作流串联

在实际推荐算法迭代中，上述工具通常按以下四个阶段协同工作：

1. **训练前：前向计算图与维度走查**
   完成特征声明（`DenseFeature` / `SparseFeature` / `SequenceFeature`）与模型实例化后，无需等待数据加载，直接调用 `trainer.visualization(depth=3, save_path="arch.svg")` 检查 Embedding 拼接宽度、FM/双塔对齐维度及注意力输入形状是否符合预期。
2. **训练中：早停保护与最优权重持久化**
   稀疏推荐模型普遍存在“One-Epoch 过拟合”现象。实例化训练器时配置 `earlystop_patience` 与 `model_path`，训练器会在每次验证指标严格刷新纪录时立即将检查点落盘，并在训练结束或触发早停时自动将内存模型回滚至最优轮次权重。
3. **调参期：多组实验曲线留档与对比**
   对比不同学习率、正则化系数或特征组合时，为训练器挂载 `TensorBoardXLogger`、`WandbLogger` 或 `SwanLabLogger`，自动按轮对齐 `train/loss`、`learning_rate` 与验证集指标曲线，告别手工翻阅终端日志。
4. **验收期：标准化基准评测与代码回归检验**
   引入新模型或重构算子后，先使用仓库内置小样本运行 `python -m benchmarks.suite ... --check-baseline` 快速校验指标未发生退化，再通过 `python -m benchmarks.full` 在 MovieLens-1M、Criteo、Avazu 等全量数据集上产出可复现的对比报告。

以下代码展示了在单次排序模型训练中同时串联**计算图导出、实验日志追踪与验证集早停**的标准写法：

```python
from pathlib import Path
from torch_rechub.basic.tracking import TensorBoardXLogger
from torch_rechub.trainers import CTRTrainer

ckpt_dir = Path("./saved/deepfm_exp1")
ckpt_dir.mkdir(parents=True, exist_ok=True)

# 1. 配置本地 TensorBoard 实验记录器
logger = TensorBoardXLogger(log_dir="./runs/deepfm_exp1")

# 2. 初始化训练器，托管最优权重保存与早停策略
trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=20,
    earlystop_patience=3,
    device="cuda:0",
    model_path=str(ckpt_dir),
    model_logger=logger,
)

# 3. 训练前导出网络结构矢量图，核对各分支张量形状
trainer.visualization(depth=3, save_path="deepfm_arch.svg")

# 4. 启动训练：自动记录指标、按验证集 AUC 早停并回滚至最优权重
trainer.fit(train_dl, val_dl, log_interval=10)
```

---

## 按需安装可选依赖

为保持核心框架轻量，除 `EarlyStopper` 内置在基础包中外，其余工具依赖均通过可选依赖组（Extras）按需引入。更多平台与硬件后端的配环境细节请参考[安装指南](/torch-rechub/zh/guide/install)。

### 源码克隆开发环境（推荐 `uv`） {#源码克隆开发环境-推荐-uv}

```bash
# 安装模型计算图可视化依赖（另需在操作系统中安装 Graphviz）
uv sync --extra visualization

# 安装全部实验追踪后端（wandb + swanlab + tensorboardX）
uv sync --extra tracking

# 安装 Benchmark 评测套件与大规模 Parquet/CSV 流式读取依赖
uv sync --extra benchmark --extra bigdata

# 一次性安装框架全部可选功能依赖
uv sync --extra all
```

### PyPI 包安装环境（`pip`） {#pypi-包安装环境-pip}

```bash
# 按需组合一个或多个可选依赖组
pip install "torch-rechub[visualization,tracking,benchmark]"
```
