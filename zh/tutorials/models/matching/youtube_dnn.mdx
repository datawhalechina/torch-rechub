---
title: "YouTubeDNN 召回实战"
description: "基于 MovieLens-1M 构造 List-wise 多候选样本，训练 YouTubeDNN 并完成向量检索召回评估"
sidebar: {"label": "YouTubeDNN 召回"}
---

<a id="youtubednn-召回实战"></a>

在工业界海量候选池召回中，逐条二分类（Point-wise）往往难以直接优化全库排序顶部（Top-K）的区分度。**YouTubeDNN** 将下一物品召回建模为**超大规模多分类问题（Extreme Multiclass Classification）**：用户侧聚合用户画像与历史观看序列经多层 ReLU MLP 映射为用户表征，训练期采用 **List-wise 负采样交叉熵（`mode=2`）** 将正样本排在多个采样负样本之前，推理期直接通过最近邻内积检索候选视频。

**原论文**：[Deep Neural Networks for YouTube Recommendations (RecSys 2016)](https://dl.acm.org/doi/10.1145/2959100.2959190)

<div align="center">
  <img src="/torch-rechub/img/models/youtube_dnn_arch.png" alt="YoutubeDNN Model Architecture" width="480"/>
</div>

---

## 一、List-wise 样本与维度对齐契约 [#一、list-wise-样本与维度对齐契约]

与基础双塔 `DSSM` 相比，`YoutubeDNN` 在数据与模型配置上有三处关键差异：

1. **List-wise 样本构造（`mode=2`）**：
   调用 `generate_seq_feature_match(..., mode=2, neg_ratio=3)` 时，每条训练样本不会拆分成多行，而是保留一行正目标 `movie_id` 并额外附带一列长度为 `3` 的负样本序列 `neg_items`。模型前向将正样本拼在第 `0` 列，输出形状为 `(B, 1 + neg_ratio)` 的候选 logits，因此训练标签 `y_train` **全为整数 `0`**（指示第 `0` 列为正类别），交由 `MatchTrainer(mode=2)` 计算多分类交叉熵。
2. **`neg_items` 必须使用 `pooling="concat"`**：
   负样本序列需保留全部候选位置以便逐个与用户向量做内积，不可做均值压缩，并通过 `shared_with="movie_id"` 与正样本共用物品 Embedding 表。
3. **末层维度严格对齐**：
   物品侧直接查出 `movie_id` 的 Embedding 向量而不再经过额外 MLP，因此用户塔 `user_params["dims"][-1]` **必须等于 `movie_id` 的 `embed_dim`**。

---

## 二、端到端训练与全库检索评估代码 [#二、端到端训练与全库检索评估代码]

先确保已安装向量检索依赖（`uv sync --extra faiss`），在**仓库根目录**下执行以下完整脚本：

```python
import os
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.basic.metric import topk_metrics
from torch_rechub.models.matching import YoutubeDNN
from torch_rechub.serving import builder_factory
from torch_rechub.trainers import MatchTrainer
from torch_rechub.utils.data import MatchDataGenerator, df_to_dict
from torch_rechub.utils.match import gen_model_input, generate_seq_feature_match

torch.manual_seed(2022)
save_dir = "./saved/youtubednn_ml"
os.makedirs(save_dir, exist_ok=True)

# 1. 加载数据并编码离散特征（索引 0 预留给序列 Padding）
data = pd.read_csv("examples/matching/data/ml-1m/ml-1m_sample.csv")
data["cate_id"] = data["genres"].apply(lambda s: s.split("|")[0])

user_col, item_col = "user_id", "movie_id"
sparse_cols = ["user_id", "movie_id", "gender", "age", "occupation", "zip", "cate_id"]

raw_id_maps = {}
feature_max_idx = {}
for col in sparse_cols:
    lbe = LabelEncoder()
    data[col] = lbe.fit_transform(data[col]) + 1
    feature_max_idx[col] = int(data[col].max()) + 1
    if col in (user_col, item_col):
        raw_id_maps[col] = dict(enumerate(lbe.classes_, start=1))

user_cols = ["user_id", "gender", "age", "occupation", "zip"]
user_profile = data[user_cols].drop_duplicates("user_id")
item_profile = data[["movie_id"]].drop_duplicates("movie_id").reset_index(drop=True)

# 2. 生成 List-wise (mode=2) 训练样本：正样本位于第 0 位，故交叉熵类别标签全为 0
df_train, df_test = generate_seq_feature_match(
    data,
    user_col=user_col,
    item_col=item_col,
    time_col="timestamp",
    item_attribute_cols=[],
    sample_method=1,  # 流行度 0.75 次幂负采样
    mode=2,           # List-wise 模式，自动生成 neg_items 列
    neg_ratio=5,
    min_item=0,
)

x_train = gen_model_input(df_train, user_profile, user_col, item_profile, item_col, seq_max_len=50)
y_train = np.zeros(len(df_train), dtype=np.int64)
x_test = gen_model_input(df_test, user_profile, user_col, item_profile, item_col, seq_max_len=50)
all_item = df_to_dict(item_profile)

# 3. 声明特征（user_params 最后一维 32 与 movie_id 的 embed_dim=32 严格相等）
emb_dim = 32
user_features = [
    SparseFeature(col, vocab_size=feature_max_idx[col], embed_dim=emb_dim) for col in user_cols
] + [
    SequenceFeature("hist_movie_id", vocab_size=feature_max_idx["movie_id"], embed_dim=emb_dim,
                    pooling="mean", shared_with="movie_id", padding_idx=0)
]
item_features = [
    SparseFeature("movie_id", vocab_size=feature_max_idx["movie_id"], embed_dim=emb_dim, padding_idx=0)
]
neg_item_feature = [
    SequenceFeature("neg_items", vocab_size=feature_max_idx["movie_id"], embed_dim=emb_dim,
                    pooling="concat", shared_with="movie_id", padding_idx=0)
]

# 4. 训练 YouTubeDNN 并导出双塔归一化表征向量
dg = MatchDataGenerator(x=x_train, y=y_train)
train_dl, test_user_dl, item_dl = dg.generate_dataloader(x_test, all_item, batch_size=256, num_workers=0)

model = YoutubeDNN(
    user_features=user_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    user_params={"dims": [128, 64, emb_dim], "dropout": 0.2, "activation": "relu"},
    temperature=0.05,
)

trainer = MatchTrainer(
    model,
    mode=2,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-6},
    n_epoch=5,
    device="cpu",
    model_path=save_dir,
)
trainer.fit(train_dl)

user_emb = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path=save_dir)
item_emb = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path=save_dir)

# 5. 使用 Faiss 内积检索并计算 Recall@10 / NDCG@10
user_map, item_map = raw_id_maps[user_col], raw_id_maps[item_col]
builder = builder_factory("faiss", index_type="Flat", metric="IP")
pred_dict = {}
with builder.from_embeddings(item_emb.cpu().float()) as indexer:
    row_ids, _ = indexer.query(user_emb.cpu().float(), top_k=10)
    for i, enc_uid in enumerate(x_test[user_col]):
        rows = row_ids[i].numpy()
        enc_mids = all_item[item_col][rows[rows >= 0]]
        pred_dict[user_map[enc_uid]] = [item_map[m] for m in enc_mids]

gt_df = pd.DataFrame({
    user_col: pd.Series(x_test[user_col]).map(user_map),
    item_col: pd.Series(x_test[item_col]).map(item_map),
})
ground_truth = gt_df.groupby(user_col)[item_col].apply(list).to_dict()
print(topk_metrics(y_true=ground_truth, y_pred=pred_dict, topKs=[5, 10]))
```

---

## 三、调参要点与延伸阅读 [#三、调参要点与延伸阅读]

1. **温度系数 `temperature` 调优**：
   由于双塔向量均经过 L2 归一化，点积范围被限制在 $$[-1, 1]$$，未经缩放直接送入 Softmax 会导致梯度过于平缓。通常在 `0.02 ~ 0.1` 区间内网格搜索可显著提升 Top-K 命中率（数学推导见[召回模型训练与检索度量指南](/torch-rechub/zh/blog/match)）。
2. **向量索引部署**：
   大规模生产物品库可将上例的 `"Flat"` 切换为 `"HNSW"` 或 `"IVF"` 近似索引，参数配置见[向量检索封装](/torch-rechub/zh/serving/vector_index)与[双塔候选召回教程](/torch-rechub/zh/tutorials/retrieval)。
