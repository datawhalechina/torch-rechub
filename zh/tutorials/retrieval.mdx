---
title: "双塔候选召回教程"
description: "基于 MovieLens-1M 完成双塔样本构建、显式负采样与批内负采样训练、向量检索及 Top-K 评估全流程"
sidebar: {"label": "双塔候选召回"}
---

<a id="双塔候选召回教程"></a>

召回阶段的目标是从全量物品池中为每位用户快速检出 Top-K 候选集合。本教程以 MovieLens-1M 样本为例，完整走通**离散特征编码 → 时序滑窗样本生成（支持显式负采样与批内负采样一键切换）→ DSSM 双塔训练与单侧表征提取 → Faiss 向量索引检索与 `Recall@K` / `NDCG@K` 评估**的端到端闭环。

请在仓库根目录下先确保已安装向量检索依赖（`uv sync --extra faiss`），随后依次运行下方代码。

---

## 一、数据编码与用户/物品画像提取 [#一、数据编码与用户-物品画像提取]

我们将评分交互日志转化为隐式反馈召回任务。所有离散特征经 `LabelEncoder` 编码后整体 `+ 1`，把索引 `0` 专门预留给历史序列的定长 Padding 位，并保存编码到原始业务 ID 的映射字典供最终评估还原：

```python
import os
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.basic.metric import topk_metrics
from torch_rechub.models.matching import DSSM
from torch_rechub.serving import builder_factory
from torch_rechub.trainers import MatchTrainer
from torch_rechub.utils.data import MatchDataGenerator, df_to_dict
from torch_rechub.utils.match import gen_model_input, generate_seq_feature_match

torch.manual_seed(2022)
save_dir = "./saved/tutorial_dssm"
os.makedirs(save_dir, exist_ok=True)

# 1. 读取 MovieLens 样本并提取主电影题材
data = pd.read_csv("examples/matching/data/ml-1m/ml-1m_sample.csv")
data["cate_id"] = data["genres"].apply(lambda s: s.split("|")[0])

user_col, item_col = "user_id", "movie_id"
sparse_cols = ["user_id", "movie_id", "gender", "age", "occupation", "zip", "cate_id"]

# 2. 编码离散特征并保留 user_id / movie_id 的反向还原映射表
raw_id_maps = {}
feature_max_idx = {}
for col in sparse_cols:
    lbe = LabelEncoder()
    data[col] = lbe.fit_transform(data[col]) + 1
    feature_max_idx[col] = int(data[col].max()) + 1
    if col in (user_col, item_col):
        raw_id_maps[col] = dict(enumerate(lbe.classes_, start=1))

user_cols = ["user_id", "gender", "age", "occupation", "zip"]
item_cols = ["movie_id", "cate_id"]
user_profile = data[user_cols].drop_duplicates("user_id")
item_profile = data[item_cols].drop_duplicates("movie_id").reset_index(drop=True)
```

---

## 二、构建时序召回样本（显式负采样 vs 批内负采样） [#二、构建时序召回样本-显式负采样-vs-批内负采样]

`generate_seq_feature_match` 会按用户时间戳升序排列交互序列，将每位用户最后一次交互留作测试集（`df_test`），其余前置交互展开为训练集（`df_train`）：

- **显式流行度负采样（`use_in_batch_neg = False`）**：每条正交互标为 `1`，再按全局物品频次的 0.75 次幂抽取 `neg_ratio=3` 个物品作为负样本，标为 `0`，由 `DSSM` 默认 Point-wise BCE 损失训练。
- **批内负采样（`use_in_batch_neg = True`）**：训练集仅保留正交互记录，`MatchTrainer` 在前向计算时利用同批次其他样本的正物品构成全批对比候选集，除以 `temperature` 后通过交叉熵损失训练。

```python
use_in_batch_neg = False  # 改为 True 即可一键对比批内负采样模式

df_train, df_test = generate_seq_feature_match(
    data,
    user_col=user_col,
    item_col=item_col,
    time_col="timestamp",
    item_attribute_cols=[],
    sample_method=1,        # 按物品流行度 0.75 次幂平滑采样
    mode=0,                 # Point-wise 样本格式
    in_batch_neg=use_in_batch_neg,
    neg_ratio=3,
    min_item=0,
)

x_train = gen_model_input(df_train, user_profile, user_col, item_profile, item_col, seq_max_len=50)
y_train = x_train.pop("label")
x_test = gen_model_input(df_test, user_profile, user_col, item_profile, item_col, seq_max_len=50)
all_item = df_to_dict(item_profile)
```

---

## 三、声明双塔特征、训练与提取向量 [#三、声明双塔特征、训练与提取向量]

在 DSSM 中，用户塔通过 `pooling="mean"` 将变长历史观影序列聚合为定长向量，并通过 `shared_with="movie_id"` 与物品塔共用同一张电影 Embedding 表：

```python
user_features = [
    SparseFeature(col, vocab_size=feature_max_idx[col], embed_dim=16)
    for col in user_cols
] + [
    SequenceFeature(
        "hist_movie_id",
        vocab_size=feature_max_idx["movie_id"],
        embed_dim=16,
        pooling="mean",
        shared_with="movie_id",
        padding_idx=0,
    )
]
item_features = [
    SparseFeature(col, vocab_size=feature_max_idx[col], embed_dim=16, padding_idx=0)
    for col in item_cols
]

dg = MatchDataGenerator(x=x_train, y=y_train)
train_dl, test_user_dl, item_dl = dg.generate_dataloader(
    x_test, all_item, batch_size=256, num_workers=0
)

model = DSSM(
    user_features=user_features,
    item_features=item_features,
    temperature=0.05,  # 开启 use_in_batch_neg=True 时用于缩放全批余弦相似度
    user_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "prelu"},
    item_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "prelu"},
)

trainer = MatchTrainer(
    model,
    mode=0,
    in_batch_neg=use_in_batch_neg,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-6},
    n_epoch=3,
    device="cpu",
    model_path=save_dir,
)
trainer.fit(train_dl)

# 分别提取测试用户向量 (N_test_users, 64) 与全库物品向量 (N_items, 64)
user_emb = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path=save_dir)
item_emb = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path=save_dir)
```

---

## 四、构建 ANN 索引并评估 Top-K 召回指标 [#四、构建-ann-索引并评估-top-k-召回指标]

由于 `DSSM` 输出的双塔向量已做过 L2 归一化，我们使用 Faiss 的内积索引（`metric="IP"`）执行全库检索，将返回的矩阵行号还原为原始 `movie_id`，并计算测试集上的 `Recall@10`、`Hit@10` 与 `NDCG@10`：

```python
topk = 10
user_map, item_map = raw_id_maps[user_col], raw_id_maps[item_col]

# 1. 构建精确内积索引并为每位测试用户检索 Top-10 候选电影
builder = builder_factory("faiss", index_type="Flat", metric="IP")
pred_recommendations = {}
with builder.from_embeddings(item_emb.cpu().float()) as indexer:
    row_ids, _ = indexer.query(user_emb.cpu().float(), top_k=topk)
    for i, enc_uid in enumerate(x_test[user_col]):
        rows = row_ids[i].numpy()
        enc_movie_ids = all_item[item_col][rows[rows >= 0]]
        pred_recommendations[user_map[enc_uid]] = [item_map[mid] for mid in enc_movie_ids]

# 2. 整理留出测试集的真实目标电影并计算 Top-K 排序/召回指标
gt_df = pd.DataFrame({
    user_col: pd.Series(x_test[user_col]).map(user_map),
    item_col: pd.Series(x_test[item_col]).map(item_map),
})
ground_truth = gt_df.groupby(user_col)[item_col].apply(list).to_dict()

metrics_res = topk_metrics(y_true=ground_truth, y_pred=pred_recommendations, topKs=[5, 10])
for metric_name, values in metrics_res.items():
    print(f"{metric_name}: {values}")
```

## 深入进阶专题

- [YouTubeDNN 召回实战](/torch-rechub/zh/tutorials/models/matching/youtube_dnn)：学习 List-wise（`mode=2`）样本构造与候选多分类交叉熵训练。
- [MIND 多兴趣召回实战](/torch-rechub/zh/tutorials/models/matching/mind)：利用胶囊网络动态路由提取每位用户的多路兴趣向量并归并检索结果。
- [向量检索封装](/torch-rechub/zh/serving/vector_index)：对比 Faiss（Flat / HNSW / IVF）、Annoy 与 Milvus 的索引参数配置。
- [召回模型训练与检索度量指南](/torch-rechub/zh/blog/match)：理解内积、余弦与欧氏距离的等价性及温度系数 $$\tau$$ 的梯度缩放原理。
