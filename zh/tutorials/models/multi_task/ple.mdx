---
title: "PLE 渐进分层提取实战"
description: "基于 Census-Income 详解 PLE 分离专属与共享专家的 CGC 结构配置及多层渐进提取实战"
sidebar: {"label": "PLE 渐进分层提取"}
---

<a id="ple-渐进分层提取实战"></a>

在 `MMoE` 中，全部专家对所有任务无差别开放，当任务间存在复杂的正负混合相关性时，专家网络仍容易被强势任务主导而引发**跷跷板效应（Seesaw Phenomenon）**。

**PLE（Progressive Layered Extraction）** 设计了 **CGC（Customized Gate Control）** 单元，在每一层显式划分出**任务专属专家（Task-specific Experts）**与**跨任务共享专家（Shared Experts）**：特定任务门控仅聚合自身专属专家与共享专家，杜绝不同任务专属表征之间的直接干扰；叠加多层（`n_level >= 2`）时，浅层共享门控则汇总全部专家信息向上逐层提炼深层语义。

**原论文**：[Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations (RecSys 2020)](https://dl.acm.org/doi/10.1145/3383313.3412236)

<div align="center">
  <img src="/torch-rechub/img/models/ple_arch.png" alt="PLE Model Architecture" width="600"/>
</div>

---

## 一、结构超参配比建议 {#一、结构超参配比建议}

- **层数 `n_level`**：`n_level=1` 即为论文中的单层 `CGC` 模型，计算开销小、收敛快；在百万级以上复杂业务数据上可设为 `n_level=2` 验证深层渐进提取增益。
- **专属与共享专家数（`n_expert_specific` / `n_expert_shared`）**：总专家数为 `n_task * n_expert_specific + n_expert_shared`。与 `MMoE` 横向对比时，建议保持每层总专家数与单专家宽度相当（例如 2 任务下设 `n_expert_specific=2, n_expert_shared=4`，合计 8 个专家对标 8 专家 `MMoE`）。

---

## 二、端到端完整训练代码 {#二、端到端完整训练代码}

以下脚本在 Census-Income 数据集上训练两层 `PLE`，对两个分类任务的损失取平均，并分别评估收入和婚姻状态预测的 AUC。可在**仓库根目录**下直接运行。

```python
import os
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import PLE
from torch_rechub.trainers import MTLTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)
save_dir = "./saved/ple_census"
os.makedirs(save_dir, exist_ok=True)

# 1. 加载 Census-Income 数据并按训练集拟合连续特征缩放器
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

scaler = MinMaxScaler().fit(data.loc[:train_end - 1, dense_cols])
data[dense_cols] = scaler.transform(data[dense_cols])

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

# 2. 构建 2 层渐进提取的 PLE 模型
task_types = ["classification", "classification"]
model = PLE(
    features=features,
    task_types=task_types,
    n_level=2,
    n_expert_specific=2,  # 每层每个任务分配 2 个专属专家
    n_expert_shared=2,    # 每层配置 2 个跨任务共享专家
    expert_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [16, 8], "dropout": 0.2, "activation": "relu"},
        {"dims": [16, 8], "dropout": 0.2, "activation": "relu"},
    ],
)

# 3. 以两个任务的平均损失训练，用收入预测的验证集 AUC 早停
trainer = MTLTrainer(
    model,
    task_types=task_types,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=10,
    earlystop_taskid=0,
    earlystop_patience=4,
    device="cpu",
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)

income_auc, marital_auc = trainer.evaluate(trainer.model, test_dl)
print(f"[PLE-2] Test Income AUC: {income_auc:.4f}, Marital Status AUC: {marital_auc:.4f}")
```

---

## 三、混合分类与回归任务扩展 {#三、混合分类与回归任务扩展}

若业务同时包含二分类（如点击率预估）与连续值回归（如观看时长预测），只需将 `task_types` 设为 `["classification", "regression"]`，此时模型第 `0` 列输出经 Sigmoid 的概率、第 `1` 列直接输出线性实数预测值；`MTLTrainer` 会自动为第 `0` 列绑定 `BCELoss` + `AUC`、为第 `1` 列绑定 `MSELoss` + `MSE`（详见[训练与评估：MTLTrainer](/torch-rechub/zh/core/evaluation#_3-mtltrainer-多任务联合学习)）。
