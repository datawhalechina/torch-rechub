---
title: "MMoE 多门控专家混合实战"
description: "基于 Census-Income 多目标数据集详解 MMoE 专家网络配置、门控机制与自适应权重训练"
sidebar: {"label": "MMoE 多门控专家混合"}
---

<a id="mmoe-多门控专家混合实战"></a>

当多个业务目标之间相关性较弱时，传统的 `SharedBottom` 硬参数共享结构容易导致不同任务的梯度在共享底层相互拉扯。**MMoE（Multi-gate Mixture-of-Experts）** 将共享底层拆分为一组并行的专家网络（Experts），并为每个任务配置独立的轻量级 Softmax 门控网络（Gate），根据输入样本自适应调节各专家对不同任务的贡献权重。

**原论文**：[Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (KDD 2018)](https://dl.acm.org/doi/10.1145/3219819.3220007)

---

## 一、实验场景与参数设计要点 {#一、实验场景与参数设计要点}

本实战使用仓库内置的 **Census-Income（人口普查收入）** 标准多任务数据集，同时训练两个二分类目标：
- **任务 0（主任务）**：预测个人年收入是否超过 `$50K`（`income`）；
- **任务 1（辅助任务）**：预测婚姻状态是否为“从未结婚”（`marital status`）。

**关键配置经验：**
1. **控制总参数量公平性**：设专家数为 `n_expert=8`，则单个专家的隐藏层宽度不宜过大（例如 `[32, 16]` 或 `[16]`），避免参数总量远超单模型基线导致在小数据集上过拟合。
2. **`task_types` 与标签列严格对齐**：标签矩阵 `y` 的第 `i` 列、模型 `task_types[i]`、`tower_params_list[i]` 以及 `trainer.evaluate()` 返回列表的第 `i` 个指标严格一一对应。

---

## 二、端到端完整训练代码 {#二、端到端完整训练代码}

请在**仓库根目录**下运行以下脚本：

```python
import os
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import MMOE
from torch_rechub.trainers import MTLTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)
save_dir = "./saved/mmoe_census"
os.makedirs(save_dir, exist_ok=True)

# 1. 加载预划分的 Census-Income 训练 / 验证 / 测试样本
data_dir = "examples/ranking/data/census-income"
df_train = pd.read_csv(f"{data_dir}/census_income_train_sample.csv")
df_val = pd.read_csv(f"{data_dir}/census_income_val_sample.csv")
df_test = pd.read_csv(f"{data_dir}/census_income_test_sample.csv")

train_end = len(df_train)
val_end = train_end + len(df_val)
data = pd.concat([df_train, df_val, df_test], axis=0, ignore_index=True).fillna(0)

label_cols = ["income", "marital status"]
dense_cols = [
    "age", "wage per hour", "capital gains", "capital losses",
    "divdends from stocks", "num persons worked for employer", "weeks worked in year",
]
sparse_cols = [col for col in data.columns if col not in dense_cols and col not in label_cols]

# 2. 仅用训练集范围拟合连续特征归一化器
scaler = MinMaxScaler().fit(data.loc[:train_end - 1, dense_cols])
data[dense_cols] = scaler.transform(data[dense_cols])

# 3. 声明特征并构建多任务 DataLoader
features = [SparseFeature(col, vocab_size=int(data[col].max()) + 1, embed_dim=4) for col in sparse_cols] + [
    DenseFeature(col) for col in dense_cols
]
feature_cols = sparse_cols + dense_cols

def slice_xy(start: int, end: int | None):
    part = data.iloc[start:end]
    return {c: part[c].to_numpy() for c in feature_cols}, part[label_cols].to_numpy()

x_train, y_train = slice_xy(0, train_end)
x_val, y_val = slice_xy(train_end, val_end)
x_test, y_test = slice_xy(val_end, None)

dg = DataGenerator(x_train, y_train)
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=x_val, y_val=y_val, x_test=x_test, y_test=y_test, batch_size=256
)

# 4. 实例化 MMoE 模型（8 个共享专家 + 2 个独立任务门控与顶层塔）
task_types = ["classification", "classification"]
model = MMOE(
    features=features,
    task_types=task_types,
    n_expert=8,
    expert_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [16, 8], "dropout": 0.2, "activation": "relu"},
        {"dims": [16, 8], "dropout": 0.2, "activation": "relu"},
    ],
)

# 5. 使用 MTLTrainer 训练（启用 UWL 不确定性自适应损失权重，以任务 0 收入预测 AUC 控制早停）
trainer = MTLTrainer(
    model,
    task_types=task_types,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    adaptive_params={"method": "uwl"},
    n_epoch=10,
    earlystop_taskid=0,
    earlystop_patience=4,
    device="cpu",  # GPU 环境改为 "cuda:0"
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)

income_auc, marital_auc = trainer.evaluate(trainer.model, test_dl)
print(f"[MMoE] Test Income AUC: {income_auc:.4f}, Marital Status AUC: {marital_auc:.4f}")
```

---

## 三、调参建议与进阶优化 {#三、调参建议与进阶优化}

1. **比较任务损失权重**：
   上例使用 UWL 学习任务权重。去掉 `adaptive_params` 后，训练器会对两个任务的损失取平均。可以在同一验证集上比较两种设置的收入和婚姻状态 AUC。
2. **排查跷跷板效应**：
   若观察到某个任务 AUC 提升而另一任务明显低于单任务基线，说明纯共享专家仍存在表示纠缠，建议升级至显式分离任务专属专家的 [PLE 渐进分层提取实战](/torch-rechub/zh/tutorials/models/multi_task/ple)。
