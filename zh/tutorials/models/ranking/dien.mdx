---
title: "DIEN 兴趣演化排序实战"
description: "基于 Amazon Electronics 构造逐时间步负采样历史序列，训练带辅助损失与 AUGRU 的 DIEN 模型"
sidebar: {"label": "DIEN 兴趣演化排序"}
---

<a id="dien-兴趣演化排序实战"></a>

`DIN` 直接对原始历史商品 Embedding 做目标注意力加权，忽略了行为发生的先后因果顺序与潜在兴趣漂移。**DIEN（Deep Interest Evolution Network）** 在序列层构建了两阶段架构：
1. **兴趣抽取层（GRU + Auxiliary Loss）**：利用 GRU 按时间步捕获行为依赖，并在每个有效时间步引入下一时刻真实点击 $$e^+_{t+1}$$ 与负采样物品 $$e^-_{t+1}$$ 计算二元交叉熵辅助损失 $$L_{\text{aux}}$$，防止长序列梯度消失导致的隐状态退化；
2. **兴趣演化层（AUGRU）**：计算各步隐状态与当前候选物品的 Softmax 相关性得分 $$a_t$$，将其乘入 GRU 更新门（$$\tilde{u}_t = a_t \cdot u_t$$），引导与目标相关的兴趣沿时间轴演化至末态。

**原论文**：[Deep Interest Evolution Network for Click-Through Rate Prediction (AAAI 2019)](https://arxiv.org/abs/1809.03672)

---

## 一、两项必知工程约束 [#一、两项必知工程约束]

:::warning[避免踩坑：负采样根表指向与 `loss_mode=False`]
1. **逐时间步同步负采样序列**：训练 DIEN 除需要正历史序列 `hist_item_id` / `hist_cate_id` 外，还必须为每个非 Padding 时间步抽取一个与该位置正物品不同的物品，并取其对应类目，构造等长同掩码的 `neg_hist_item_id` / `neg_hist_cate_id`。
2. **`shared_with` 必须指向根特征 `target_*`**：`EmbeddingLayer` 仅将 `shared_with=None` 的特征注册为根表，因此 `neg_history_features` 的 `shared_with` **必须指向 `"target_item_id"` / `"target_cate_id"`**，切勿指向 `"hist_item_id"`。
3. **训练器显式开启 `loss_mode=False`**：`DIEN.forward` 返回 `(y_pred, alpha * aux_loss)` 二元组，`CTRTrainer` 必须传入 `loss_mode=False` 以合并主任务点击损失与序列辅助损失。
:::

---

## 二、端到端完整训练代码 [#二、端到端完整训练代码]

以下脚本完整复现了 `examples/ranking/run_dien.py` 中的物品-类目一致性负采样与 `DIEN` 训练评估流程（在**仓库根目录**下直接运行）：

```python
import os
import random
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import DIEN
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator, df_to_dict, generate_seq_feature

random.seed(2022)
np.random.seed(2022)
torch.manual_seed(2022)

save_dir = "./saved/dien_amazon"
os.makedirs(save_dir, exist_ok=True)

# 1. 读取数据并构建编码后的 item_id -> cate_id 映射表（保证负采样物品与负采样类目真实对应）
raw_df = pd.read_csv("examples/ranking/data/amazon-electronics/amazon_electronics_sample.csv")
enc_df = raw_df.copy()
for col in enc_df.columns:
    enc_df[col] = LabelEncoder().fit_transform(enc_df[col]) + 1

item2cate = enc_df[["item_id", "cate_id"]].drop_duplicates().set_index("item_id")["cate_id"].to_dict()
n_users = int(enc_df["user_id"].max())
n_items = int(enc_df["item_id"].max())
n_cates = int(enc_df["cate_id"].max())

# 2. 按时间戳生成正历史序列切分，并为每个有效历史步采样负物品及对应类目
train_df, val_df, test_df = generate_seq_feature(
    data=raw_df,
    user_col="user_id",
    item_col="item_id",
    time_col="time",
    item_attribute_cols=["cate_id"],
)

def build_neg_sequences(split_dict: dict) -> tuple[np.ndarray, np.ndarray]:
    seqs = split_dict["hist_item_id"]  # [N, T]，0 为 Padding
    neg_items = np.zeros_like(seqs)
    neg_cates = np.zeros_like(seqs)
    for r, row in enumerate(seqs):
        for t, pos_item in enumerate(row):
            if pos_item == 0:
                continue
            neg_item = pos_item
            while neg_item == pos_item:
                neg_item = random.randint(1, n_items)
            neg_items[r, t] = neg_item
            neg_cates[r, t] = item2cate.get(neg_item, 1)
    return neg_items, neg_cates

splits = []
for df_part in (train_df, val_df, test_df):
    d = df_to_dict(df_part)
    d["neg_hist_item_id"], d["neg_hist_cate_id"] = build_neg_sequences(d)
    y = d.pop("label")
    splits.append((d, y))

(train_x, train_y), (val_x, val_y), (test_x, test_y) = splits

# 3. 声明四组特征（history 与 neg_history 的 shared_with 均指向根表 target_*）
features = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
target_features = [
    SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
    SparseFeature("target_cate_id", vocab_size=n_cates + 1, embed_dim=8, padding_idx=0),
]
history_features = [
    SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
    SequenceFeature("hist_cate_id", vocab_size=n_cates + 1, embed_dim=8,
                    pooling="concat", shared_with="target_cate_id", padding_idx=0),
]
neg_history_features = [
    SequenceFeature("neg_hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
    SequenceFeature("neg_hist_cate_id", vocab_size=n_cates + 1, embed_dim=8,
                    pooling="concat", shared_with="target_cate_id", padding_idx=0),
]

# 4. 构建 DataLoader 与 DIEN 模型
dg = DataGenerator(train_x, train_y)
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=val_x, y_val=val_y, x_test=test_x, y_test=test_y, batch_size=256
)

model = DIEN(
    features=features,
    history_features=history_features,
    neg_history_features=neg_history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    alpha=0.2,  # 辅助损失权重系数
)

# 5. 传入 loss_mode=False 训练并评估
trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=3,
    earlystop_patience=2,
    loss_mode=False,  # 必设：接收 (y_pred, alpha * aux_loss)
    device="cpu",
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
print(f"DIEN Test ROC-AUC: {test_auc:.4f}")
```

---

## 三、调优与部署提示 [#三、调优与部署提示]

1. **调节辅助损失权重 `alpha`**：
   默认 `alpha=0.2`；当用户行为序列较长且稀疏时，适当上调至 `0.5 ~ 1.0` 有助于加速底层物品 Embedding 与兴趣抽取 GRU 的收敛；验证与测试阶段仅使用主分支输出的点击概率 `y_pred` 计算 AUC。
2. **ONNX 导出自动兼容**：
   尽管 `DIEN.forward` 返回 `(y_pred, aux_loss)` 二元组，`ONNXWrapper` 在调用 `trainer.export_onnx("dien.onnx")` 时会自动解包并仅保留主预测概率张量，方便线上服务统一接入。
