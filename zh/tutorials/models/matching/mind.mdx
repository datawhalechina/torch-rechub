---
title: "MIND 多兴趣召回实战"
description: "基于 MovieLens-1M 训练 MIND 胶囊网络动态路由模型，实现多兴趣向量检索与候选归并评估"
sidebar: {"label": "MIND 多兴趣召回"}
---

<a id="mind-多兴趣召回实战"></a>

单向量双塔模型（如 `DSSM`、`YouTubeDNN`）强制将用户的所有历史行为挤压进单个低维向量，当用户同时拥有“硬核科幻”与“亲子动画”等跨度较大的多元偏好时，均值化的中心向量反而可能落在两类兴趣之间的空白地带。

**MIND（Multi-Interest Network with Dynamic Routing）** 引入**胶囊网络动态路由（Dynamic Routing Capsule Network）**，将用户的变长行为序列自适应聚类为 `interest_num`（记为 $$K$$）个兴趣胶囊，在推理阶段为每位用户输出 **`(K, embed_dim)` 多兴趣表征矩阵**，支持分路检索后再归并候选。

**原论文**：[Multi-Interest Network with Dynamic Routing for Recommendation at Tmall (CIKM 2019)](https://arxiv.org/abs/1904.08030)

---

## 一、多兴趣训练与在线归并机制 [#一、多兴趣训练与在线归并机制]

1. **序列保留与填充方式**：
   胶囊路由层需要逐位置读取定长历史物品序列（长度为 `max_length`），因此 `history_features` 必须设置 **`pooling="concat"`**；配合 `gen_model_input(..., padding="post", truncating="post")` 生成定长序列。
2. **训练期标签感知选择与推理期多向量输出**：
   - 训练阶段（`mode=2`）：模型利用目标正样本与 $$K$$ 个兴趣胶囊计算点积，自动激活匹配度最高的兴趣胶囊与候选集计算温度缩放交叉熵；
   - 推理阶段（`mode="user"`）：`trainer.inference_embedding` 输出三维张量 **`(N_users, K, D)`**。在线检索时可将前两维展平为 `(N_users * K, D)` 一次性批量查询 Faiss 索引，再对同一用户不同兴趣召回的候选按最高相似度合并去重，截取全局 Top-K。
3. **可选动态活跃胶囊数（`dynamic_interest`）**：
   设 `dynamic_interest=True` 时，模型会按论文公式 $$K'_u = \max(1, \min(K, \lfloor \log_2 |I_u| \rfloor))$$ 为短历史用户将多余胶囊置零（可通过 `model.active_interest_mask(x)` 获取有效掩码跳过零向量查询）。

---

## 二、端到端多兴趣训练与归并检索代码 [#二、端到端多兴趣训练与归并检索代码]

先确保已安装 Faiss（`uv sync --extra faiss`），在**仓库根目录**下运行以下完整脚本：

```python
import collections
import os
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.basic.metric import topk_metrics
from torch_rechub.models.matching import MIND
from torch_rechub.serving import builder_factory
from torch_rechub.trainers import MatchTrainer
from torch_rechub.utils.data import MatchDataGenerator, df_to_dict
from torch_rechub.utils.match import gen_model_input, generate_seq_feature_match

torch.manual_seed(2022)
save_dir = "./saved/mind_ml"
os.makedirs(save_dir, exist_ok=True)

# 1. 加载 MovieLens 样本并完成 ID 编码
seq_max_len = 50
interest_num = 4
emb_dim = 16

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

# 2. 构建 List-wise (mode=2) 样本
df_train, df_test = generate_seq_feature_match(
    data, user_col=user_col, item_col=item_col, time_col="timestamp",
    item_attribute_cols=[], sample_method=1, mode=2, neg_ratio=5, min_item=0,
)
x_train = gen_model_input(
    df_train, user_profile, user_col, item_profile, item_col,
    seq_max_len=seq_max_len, padding="post", truncating="post",
)
y_train = np.zeros(len(df_train), dtype=np.int64)
x_test = gen_model_input(
    df_test, user_profile, user_col, item_profile, item_col,
    seq_max_len=seq_max_len, padding="post", truncating="post",
)
all_item = df_to_dict(item_profile)

# 3. 声明特征与实例化 MIND
user_features = [SparseFeature(col, vocab_size=feature_max_idx[col], embed_dim=emb_dim) for col in user_cols]
history_features = [
    SequenceFeature("hist_movie_id", vocab_size=feature_max_idx["movie_id"], embed_dim=emb_dim,
                    pooling="concat", shared_with="movie_id", padding_idx=0)
]
item_features = [SparseFeature("movie_id", vocab_size=feature_max_idx["movie_id"], embed_dim=emb_dim, padding_idx=0)]
neg_item_feature = [
    SequenceFeature("neg_items", vocab_size=feature_max_idx["movie_id"], embed_dim=emb_dim,
                    pooling="concat", shared_with="movie_id", padding_idx=0)
]

dg = MatchDataGenerator(x=x_train, y=y_train)
train_dl, test_user_dl, item_dl = dg.generate_dataloader(x_test, all_item, batch_size=256, num_workers=0)

model = MIND(
    user_features=user_features,
    history_features=history_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    max_length=seq_max_len,
    interest_num=interest_num,
    temperature=0.02,
    dynamic_interest=False,
)

trainer = MatchTrainer(model, mode=2, optimizer_params={"lr": 1e-3}, n_epoch=5, device="cpu", model_path=save_dir)
trainer.fit(train_dl)

# 4. 提取用户多兴趣张量 [N_users, K, D] 与物品表征 [N_items, D]
user_multi_emb = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path=save_dir)
item_emb = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path=save_dir)
print(f"用户多兴趣向量形状: {user_multi_emb.shape}, 物品向量形状: {item_emb.shape}")

# 5. 多兴趣分路检索并按同一物品最高相似度（Max-Aggregation）归并取全局 Top-10
topk = 10
n_users, k_caps, dim = user_multi_emb.shape
flat_queries = user_multi_emb.reshape(n_users * k_caps, dim).cpu().float()

user_map, item_map = raw_id_maps[user_col], raw_id_maps[item_col]
builder = builder_factory("faiss", index_type="Flat", metric="IP")

pred_dict = {}
with builder.from_embeddings(item_emb.cpu().float()) as indexer:
    row_ids, scores = indexer.query(flat_queries, top_k=topk)
    row_ids = row_ids.reshape(n_users, k_caps, topk).numpy()
    scores = scores.reshape(n_users, k_caps, topk).numpy()

    for u_idx, enc_uid in enumerate(x_test[user_col]):
        item_best_score = collections.defaultdict(lambda: -float("inf"))
        for k_idx in range(k_caps):
            for r_id, sc in zip(row_ids[u_idx, k_idx], scores[u_idx, k_idx]):
                if r_id < 0:
                    continue
                raw_mid = item_map[all_item[item_col][r_id]]
                if sc > item_best_score[raw_mid]:
                    item_best_score[raw_mid] = float(sc)
        ranked_items = sorted(item_best_score.keys(), key=item_best_score.get, reverse=True)[:topk]
        pred_dict[user_map[enc_uid]] = ranked_items

gt_df = pd.DataFrame({
    user_col: pd.Series(x_test[user_col]).map(user_map),
    item_col: pd.Series(x_test[item_col]).map(item_map),
})
ground_truth = gt_df.groupby(user_col)[item_col].apply(list).to_dict()
print(topk_metrics(y_true=ground_truth, y_pred=pred_dict, topKs=[5, 10]))
```

---

## 三、延伸对比建议 [#三、延伸对比建议]

- 若想免去迭代路由开销，可使用自注意力模型 `ComirecSA`。`ComirecDR` 同样使用动态路由，默认迭代三次（用法对比见[召回模型库](/torch-rechub/zh/models/matching)）。
- 在全量 MovieLens-1M 上十种召回模型的横向评测指标可参考 [Benchmark 基准评测](/torch-rechub/zh/tools/benchmark)。
