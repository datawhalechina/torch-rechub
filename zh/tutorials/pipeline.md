---
title: "多任务联合学习教程"
description: "基于 Ali-CCP 电商样本联合预估点击与购买，对比 MMoE、PLE 与 ESMM"
sidebar: {"label": "多任务联合学习"}
---

<a id="多任务联合学习教程"></a>

在电商推荐场景中，一次商品曝光同时包含**是否点击（`click`）**与**是否购买转化（`purchase`）**两个强关联业务目标。本教程基于仓库内置的 Ali-CCP（Alibaba Click and Conversion Prediction）采样数据，演示如何在同一套数据流水线下依次训练并对比 **`MMOE`**、**`PLE`** 与消除样本选择偏差的 **`ESMM`**。

请在**仓库根目录**下运行以下代码。

---

## 一、加载 Ali-CCP 数据与构建特征工厂 {#一、加载-ali-ccp-数据与构建特征工厂}

仓库自带的 Ali-CCP 训练、验证与测试样本已完成一致的类别整数编码。我们在拼接统计词表容量 `vocab_size` 后仍严格保留原有的三份切分边界，并额外计算出“点击且转化”联合标签 `ctcvr_label = click * purchase` 供后续 `ESMM` 使用：

```python
import os
import pandas as pd
import torch

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import ESMM, MMOE, PLE
from torch_rechub.trainers import MTLTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)

# 1. 读取预划分的 Ali-CCP 训练 / 验证 / 测试样本
df_train = pd.read_csv("examples/ranking/data/ali-ccp/ali_ccp_train_sample.csv")
df_val = pd.read_csv("examples/ranking/data/ali-ccp/ali_ccp_val_sample.csv")
df_test = pd.read_csv("examples/ranking/data/ali-ccp/ali_ccp_test_sample.csv")

train_end = len(df_train)
val_end = train_end + len(df_val)

data = pd.concat([df_train, df_val, df_test], axis=0, ignore_index=True)
data["ctcvr_label"] = data["click"] * data["purchase"]

# 2. 区分连续特征列与离散类别特征列
label_all = ["purchase", "click", "ctcvr_label"]
dense_cols = ["D109_14", "D110_14", "D127_14", "D150_14", "D508", "D509", "D702", "D853"]
sparse_cols = [col for col in data.columns if col not in dense_cols and col not in label_all]

# 定义特征工厂函数，保证每次实例化新模型时拥有各自独立的 Embedding 表
def build_aliccp_features():
    sparse_feas = [SparseFeature(col, vocab_size=int(data[col].max()) + 1, embed_dim=4) for col in sparse_cols]
    dense_feas = [DenseFeature(col) for col in dense_cols]
    return sparse_feas + dense_feas

def build_mtl_dataloaders(feature_cols: list[str], target_cols: list[str], batch_size: int = 256):
    def to_xy(part: pd.DataFrame):
        return {c: part[c].to_numpy() for c in feature_cols}, part[target_cols].to_numpy()

    x_tr, y_tr = to_xy(data.iloc[:train_end])
    x_va, y_va = to_xy(data.iloc[train_end:val_end])
    x_te, y_te = to_xy(data.iloc[val_end:])
    return DataGenerator(x_tr, y_tr).generate_dataloader(
        x_val=x_va, y_val=y_va, x_test=x_te, y_test=y_te, batch_size=batch_size
    )
```

---

## 二、对比两目标专家网络：MMoE vs PLE {#二、对比两目标专家网络-mmoe-vs-ple}

首先固定两列标签顺序为 `["purchase", "click"]`（第 `0` 列表示该次曝光是否产生购买，第 `1` 列表示是否点击），并开启不确定性自适应损失加权（`adaptive_params={"method": "uwl"}`）对比多门控专家混合模型 `MMOE` 与分离专属/共享专家的 `PLE`：

```python
two_task_labels = ["purchase", "click"]
train_dl, val_dl, test_dl = build_mtl_dataloaders(sparse_cols + dense_cols, two_task_labels)

# 1. 训练 MMoE
os.makedirs("./saved/mtl_mmoe", exist_ok=True)
mmoe_model = MMOE(
    features=build_aliccp_features(),
    task_types=["classification", "classification"],
    n_expert=8,
    expert_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[{"dims": [16, 8]}, {"dims": [16, 8]}],
)

mmoe_trainer = MTLTrainer(
    mmoe_model,
    task_types=["classification", "classification"],
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    adaptive_params={"method": "uwl"},
    n_epoch=3,
    earlystop_taskid=1,                 # 以样本更充足的第 1 列（CTR AUC）作为早停监控依据
    device="cpu",
    model_path="./saved/mtl_mmoe",
)
mmoe_trainer.fit(train_dl, val_dl)
mmoe_purchase_auc, mmoe_ctr_auc = mmoe_trainer.evaluate(mmoe_trainer.model, test_dl)
print(f"[MMoE] Test Purchase AUC (all impressions): {mmoe_purchase_auc:.4f}, CTR AUC: {mmoe_ctr_auc:.4f}")

# 2. 训练 PLE（显式分离任务专属专家与跨任务共享专家）
os.makedirs("./saved/mtl_ple", exist_ok=True)
ple_model = PLE(
    features=build_aliccp_features(),
    task_types=["classification", "classification"],
    n_level=1,
    n_expert_specific=2,
    n_expert_shared=4,
    expert_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[{"dims": [16, 8]}, {"dims": [16, 8]}],
)

ple_trainer = MTLTrainer(
    ple_model,
    task_types=["classification", "classification"],
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    adaptive_params={"method": "uwl"},
    n_epoch=3,
    earlystop_taskid=1,
    device="cpu",
    model_path="./saved/mtl_ple",
)
ple_trainer.fit(train_dl, val_dl)
ple_purchase_auc, ple_ctr_auc = ple_trainer.evaluate(ple_trainer.model, test_dl)
print(f"[PLE]  Test Purchase AUC (all impressions): {ple_purchase_auc:.4f}, CTR AUC: {ple_ctr_auc:.4f}")
```

---

## 三、全样本空间转化率预估：ESMM {#三、全样本空间转化率预估-esmm}

`ESMM` 将离散特征划分为用户侧与物品/场景侧，前向固定按 **`[cvr, ctr, ctcvr]`** 顺序返回三列预测值。训练阶段，`MTLTrainer` 仅对在全曝光空间都有无偏监督的 `ctr`（第 1 列）和 `ctcvr`（第 2 列）计算二元交叉熵之和，从而让 CVR 塔无需在有偏的点击子集上直接拟合标签：

```python
# Ali-CCP 中以 '1' 开头的列为用户侧特征，其余离散列归入物品与上下文侧特征
user_sparse_cols = [col for col in sparse_cols if col.startswith("1")]
item_sparse_cols = [col for col in sparse_cols if col not in user_sparse_cols]

esmm_labels = ["purchase", "click", "ctcvr_label"]
esmm_train_dl, esmm_val_dl, esmm_test_dl = build_mtl_dataloaders(sparse_cols, esmm_labels)

user_feas = [SparseFeature(col, vocab_size=int(data[col].max()) + 1, embed_dim=4) for col in user_sparse_cols]
item_feas = [SparseFeature(col, vocab_size=int(data[col].max()) + 1, embed_dim=4) for col in item_sparse_cols]

os.makedirs("./saved/mtl_esmm", exist_ok=True)
esmm_model = ESMM(
    user_features=user_feas,
    item_features=item_feas,
    cvr_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    ctr_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
)

esmm_trainer = MTLTrainer(
    esmm_model,
    task_types=["classification", "classification", "classification"],
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=3,
    earlystop_taskid=2,  # 监控第 2 列 CTCVR 的验证集 AUC
    device="cpu",
    model_path="./saved/mtl_esmm",
)
esmm_trainer.fit(esmm_train_dl, esmm_val_dl)
_, ctr_auc, ctcvr_auc = esmm_trainer.evaluate(esmm_trainer.model, esmm_test_dl)
print(f"[ESMM] Test CTR AUC: {ctr_auc:.4f}, CTCVR AUC: {ctcvr_auc:.4f}")
```

这里汇报全体曝光上的 CTR 和 CTCVR AUC。若要评估点击后的 CVR，应筛选测试集中 `click == 1` 的样本，用 `purchase` 标签与模型第 0 列输出计算 AUC。

## 深入进阶专题

- [MMoE 多门控专家混合实战](/torch-rechub/zh/tutorials/models/multi_task/mmoe)：在 Census-Income 的收入与婚姻状态两个二分类任务上深入配置专家数量与门控网络。
- [PLE 渐进分层提取实战](/torch-rechub/zh/tutorials/models/multi_task/ple)：多层 CGC 结构调优与缓解任务间负迁移的实验对比。
- [多任务模型库](/torch-rechub/zh/models/mtl)：查阅 `SharedBottom`、`AITM` 等全部多任务模型的数学原理与参数约束。
