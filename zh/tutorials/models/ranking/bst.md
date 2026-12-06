---
title: "BST Transformer 排序实战"
description: "基于 Amazon Electronics 样本详解 BST 行为序列拼接、位置编码、多头整除约束与训练流程"
sidebar: {"label": "BST Transformer 排序"}
---

<a id="bst-transformer-排序实战"></a>

**BST（Behavior Sequence Transformer）** 将自注意力机制引入精排点击率预估：不同于 `DIEN` 顺序逐步递归的 GRU/AUGRU，BST 将用户的历史行为序列与当前候选物品拼接为长度为 `T + 1` 的统一序列，叠加位置编码后通过多层 `TransformerEncoder` 并行建模任意两个行为之间（以及历史行为与当前候选物品之间）的高阶共现关系。

**原论文**：[Behavior Sequence Transformer for E-commerce Recommendation in Alibaba (DLP-KDD 2019)](https://arxiv.org/abs/1905.06874)

---

## 一、核心维度与序列长度约束 [#一、核心维度与序列长度约束]

在 `BST` 的前向计算中，每个时间步会将所有历史属性字段（如物品 ID + 类目 ID）沿特征维拼接为单个时间步向量：

1. **历史与候选总维度相等**：`sum(f.embed_dim for f in history_features)` **必须等于** `sum(f.embed_dim for f in target_features)`（记为 `D_item`），否则候选商品向量无法追加到历史序列末尾。
2. **多头注意力整除约束**：拼接后的单步维度 `D_item` **必须能被注意力头数 `nhead` 整除**（例如 `item_id` 8 维 + `cate_id` 8 维 = `16` 维，则 `nhead` 可选 `1`、`2`、`4`、`8`、`16`）。
3. **位置编码长度上限 `max_seq_len`**：由于末尾追加了 1 个目标候选位置，输入 Transformer 的实际序列长度为 `T + 1`。若 `generate_seq_feature` 的 `max_len=50`，则 `max_seq_len` **至少应设为 `51`**。

---

## 二、端到端完整训练代码 [#二、端到端完整训练代码]

请在**仓库根目录**下执行以下完整代码：

```python
import os
import pandas as pd
import torch

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import BST
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator, df_to_dict, generate_seq_feature

torch.manual_seed(2022)
save_dir = "./saved/bst_amazon"
os.makedirs(save_dir, exist_ok=True)

# 1. 加载 Amazon Electronics 样本并构建最大长度 max_len=50 的历史序列
max_hist_len = 50
data = pd.read_csv("examples/ranking/data/amazon-electronics/amazon_electronics_sample.csv")
train_df, val_df, test_df = generate_seq_feature(
    data=data,
    user_col="user_id",
    item_col="item_id",
    time_col="time",
    item_attribute_cols=["cate_id"],
    max_len=max_hist_len,
)

n_users = int(data["user_id"].max())
n_items = int(data["item_id"].max())
n_cates = int(data["cate_id"].max())

# 2. 声明特征：D_item = 8 + 8 = 16，与 target_features 总维度相等，且可被 nhead=4 整除
features = [
    SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8),
]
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

# 3. 准备 DataLoader
train_x, val_x, test_x = df_to_dict(train_df), df_to_dict(val_df), df_to_dict(test_df)
train_y, val_y, test_y = train_x.pop("label"), val_x.pop("label"), test_x.pop("label")

dg = DataGenerator(train_x, train_y)
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=val_x, y_val=val_y, x_test=test_x, y_test=test_y, batch_size=512
)

# 4. 构建 BST（内部 FFN 采用论文设定的 LeakyReLU，自动屏蔽全 0 Padding 键位置）
model = BST(
    features=features,
    history_features=history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    nhead=4,
    dropout=0.2,
    num_layers=1,                    # 电商短序列通常 1~2 层即可达到最佳性价比
    max_seq_len=max_hist_len + 1,    # 历史长度 50 + 1 个目标位置 = 51
)

# 5. 训练与评估
trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=5,
    earlystop_patience=3,
    device="cpu",  # GPU 环境强烈建议设为 "cuda:0" 以发挥自注意力并行优势
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
print(f"BST Test ROC-AUC: {test_auc:.4f}")
```

---

## 三、调参经验 [#三、调参经验]

- **Transformer 层数（`num_layers`）**：原论文实验表明，在已具备浅层特征关联的电商点击序列上，`num_layers=1` 往往优于堆叠 3～4 层（过深易在小规模点击日志上过拟合且显著增加线上推理 RT）。
- **序列截断长度权衡**：自注意力计算复杂度为 $$O(L^2)$$，线上精排建议根据用户 P90 行为长度将 `max_len` 控制在 `30 ~ 100` 之间。
