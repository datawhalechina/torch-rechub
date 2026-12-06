---
title: "DIN 目标注意力排序实战"
description: "基于 Amazon Electronics 样本详解 DIN 局部激活单元（Activation Unit）、特征对齐契约与完整训练代码"
sidebar: {"label": "DIN 目标注意力排序"}
---

<a id="din-目标注意力排序实战"></a>

传统的深度学习排序模型通常通过均值池化将用户的全部历史点击压缩为一个固定向量——无论当前候选商品是“机械键盘”还是“运动水杯”，用户的历史兴趣向量始终不变，容易造成多元兴趣互相稀释。

**DIN（Deep Interest Network）** 引入**局部激活单元（Activation Unit / Target Attention）**，以当前候选商品向量作为 Query 对每条历史行为动态计算相关性得分并加权求和，实现“千物千面”的候选感知兴趣表征。

**原论文**：[Deep Interest Network for Click-Through Rate Prediction (KDD 2018)](https://arxiv.org/abs/1706.06978)

<div align="center">
  <img src="/torch-rechub/img/models/din_arch.png" alt="DIN Model Architecture" width="600"/>
</div>

---

## 一、核心工程要点 [#一、核心工程要点]

在 Torch-RecHub 中构建 `DIN` 需要严格遵循三项特征声明约定：

1. **三组特征职责分离**：
   - `features`：仅放置用户静态画像与上下文特征（如 `user_id`），**不要重复放入候选商品特征**（模型内部已自动将 `target_features` 拼入顶层 MLP）；
   - `target_features`：当前曝光候选物品的特征列表（如 `[target_item_id, target_cate_id]`）；
   - `history_features`：用户历史行为序列列表（如 `[hist_item_id, hist_cate_id]`），**必须与 `target_features` 在列表长度、字段顺序及 `embed_dim` 上严格按位对齐**。
2. **`pooling="concat"` 与 `shared_with`**：
   `ActivationUnit` 需要逐时间步计算 $$[v_a, h_t, v_a - h_t, v_a \odot h_t]$$ 四元交互，因此 `history_features` 必须指定 `pooling="concat"` 保留时间轴，并通过 `shared_with` 复用对应候选特征的 Embedding 表。
3. **显式配置 `padding_idx=0`**：
   `generate_seq_feature` 默认使用 `0` 填充不足最大长度的历史序列，候选特征与序列特征均需传入 `padding_idx=0`，以确保填充位在注意力加权时被准确屏蔽为零。

---

## 二、端到端完整训练代码 [#二、端到端完整训练代码]

请在**仓库根目录**下运行以下完整脚本（读取内置的 Amazon Electronics 时序样本）：

```python
import os
import pandas as pd
import torch

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import DIN
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator, df_to_dict, generate_seq_feature

torch.manual_seed(2022)
save_dir = "./saved/din_amazon"
os.makedirs(save_dir, exist_ok=True)

# 1. 加载原始交互数据并按时间戳升序生成历史序列样本
data = pd.read_csv("examples/ranking/data/amazon-electronics/amazon_electronics_sample.csv")
train_df, val_df, test_df = generate_seq_feature(
    data=data,
    user_col="user_id",
    item_col="item_id",
    time_col="time",
    item_attribute_cols=["cate_id"],  # 同步生成商品所属类目的历史序列 hist_cate_id
    max_len=50,
)

n_users = int(data["user_id"].max())
n_items = int(data["item_id"].max())
n_cates = int(data["cate_id"].max())

# 2. 按位对齐声明上下文、候选物品与历史序列特征
features = [
    SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8),
]
target_features = [
    SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
    SparseFeature("target_cate_id", vocab_size=n_cates + 1, embed_dim=8, padding_idx=0),
]
history_features = [
    SequenceFeature(
        "hist_item_id",
        vocab_size=n_items + 1,
        embed_dim=8,
        pooling="concat",
        shared_with="target_item_id",
        padding_idx=0,
    ),
    SequenceFeature(
        "hist_cate_id",
        vocab_size=n_cates + 1,
        embed_dim=8,
        pooling="concat",
        shared_with="target_cate_id",
        padding_idx=0,
    ),
]

# 3. 转换为输入字典并构建 DataLoader
train_x, val_x, test_x = df_to_dict(train_df), df_to_dict(val_df), df_to_dict(test_df)
train_y, val_y, test_y = train_x.pop("label"), val_x.pop("label"), test_x.pop("label")

dg = DataGenerator(train_x, train_y)
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=val_x, y_val=val_y, x_test=test_x, y_test=test_y, batch_size=512
)

# 4. 实例化 DIN（顶层 MLP 与 ActivationUnit 均默认使用自适应激活函数 Dice）
model = DIN(
    features=features,
    history_features=history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    attention_mlp_params={
        "dims": [64, 32],
        "activation": "dice",
        "use_softmax": False,  # 保持论文原始设定：不执行 Softmax 归一化以保留用户活跃强度差异
    },
)

# 5. 训练、验证早停与测试集评估
trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=5,
    earlystop_patience=3,
    device="cpu",  # GPU 环境改为 "cuda:0"
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
print(f"DIN Test ROC-AUC: {test_auc:.4f}")
```

---

## 三、调参建议与常见问题 [#三、调参建议与常见问题]

1. **`use_softmax=False` 与 `True` 的选择**：
   原论文指出对注意力权重做 Softmax 归一化会抹平“高度匹配 5 件历史商品”与“高度匹配 1 件历史商品”的总能量差异，因此默认推荐 `use_softmax=False`；若历史序列长度方差极大导致内积和数值不稳定，可开启 `use_softmax=True` 对比验证 AUC。
2. **开启批内负采样加速实验**：
   在 `CTRTrainer` 中设置 `in_batch_neg=True, item_features=["target_item_id", "target_cate_id"]`（同时在 `generate_seq_feature` 中开启 `in_batch_neg=True`），即可利用同批正例构建负样本对。
3. **继续深入时序演化建模**：
   若业务场景中用户兴趣随时间顺序发生显著转移（例如装修阶段从买建材转向买软装），可进一步对比引入循环兴趣演化的 [DIEN 兴趣演化排序实战](/torch-rechub/zh/tutorials/models/ranking/dien) 或 [BST Transformer 排序实战](/torch-rechub/zh/tutorials/models/ranking/bst)。
