---
title: "Two-Tower Candidate Retrieval"
description: "Build retrieval examples on MovieLens-1M, train with explicit or in-batch negatives, search the item catalog, and evaluate Top-K results"
sidebar: {"label": "Two-tower retrieval"}
---

<a id="two-tower-candidate-retrieval"></a>

Candidate retrieval selects the Top-K items for each user from the full catalog. With the MovieLens-1M sample, this tutorial covers **encoding categorical features, generating sliding-window examples with explicit or in-batch negatives, training DSSM and exporting each tower's embeddings, and evaluating Faiss retrieval with `Recall@K` and `NDCG@K`**.

From the repository root, install the vector search extra (`uv sync --extra faiss`), then run the following code in order.

---

## 1. Encode the Data and Build User and Item Profiles [#_1-encode-the-data-and-build-user-and-item-profiles]

Treat rating interactions as implicit feedback. Encode each categorical feature with `LabelEncoder` and add `1` so index `0` is reserved for padding fixed-length histories. Keep a mapping from encoded values to the original IDs for evaluation.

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

# 1. Load the MovieLens sample and select each movie's primary genre
data = pd.read_csv("examples/matching/data/ml-1m/ml-1m_sample.csv")
data["cate_id"] = data["genres"].apply(lambda s: s.split("|")[0])

user_col, item_col = "user_id", "movie_id"
sparse_cols = ["user_id", "movie_id", "gender", "age", "occupation", "zip", "cate_id"]

# 2. Encode categorical features and keep reverse mappings for user_id and movie_id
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

## 2. Build Chronological Retrieval Examples: Explicit or In-Batch Negatives [#_2-build-chronological-retrieval-examples-explicit-or-in-batch-negatives]

`generate_seq_feature_match` sorts each user's interactions by ascending timestamp. It holds out the last interaction per user for testing (`df_test`) and expands earlier interactions into training examples (`df_train`).

- **Explicit popularity-based negatives (`use_in_batch_neg = False`).** Label each observed interaction `1`. Draw `neg_ratio=3` items per positive with probabilities proportional to global item frequency raised to the power of 0.75, label them `0`, and train `DSSM` with its default pointwise BCE loss.
- **In-batch negatives (`use_in_batch_neg = True`).** Keep only positive interactions for training. During the forward pass, `MatchTrainer` uses the other examples' positive items as candidates, divides the scores by `temperature`, and computes cross-entropy over the batch.

```python
use_in_batch_neg = False  # Set to True to compare in-batch negative sampling

df_train, df_test = generate_seq_feature_match(
    data,
    user_col=user_col,
    item_col=item_col,
    time_col="timestamp",
    item_attribute_cols=[],
    sample_method=1,        # Sample proportional to item frequency raised to the power of 0.75
    mode=0,                 # Pointwise example format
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

## 3. Declare the Tower Features, Train DSSM, and Extract Embeddings [#_3-declare-the-tower-features-train-dssm-and-extract-embeddings]

The DSSM user tower aggregates a variable-length viewing history into a fixed-size vector with `pooling="mean"`. Set `shared_with="movie_id"` so the history and item tower share the same movie embedding table.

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
    temperature=0.05,  # Scales the batch cosine similarities when use_in_batch_neg=True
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

# Extract test user embeddings (N_test_users, 64) and full-catalog item embeddings (N_items, 64)
user_emb = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path=save_dir)
item_emb = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path=save_dir)
```

---

## 4. Build an ANN Index and Evaluate Top-K Retrieval [#_4-build-an-ann-index-and-evaluate-top-k-retrieval]

Both `DSSM` towers output L2-normalized vectors. Use Faiss inner-product search (`metric="IP"`) over the entire catalog, map the returned row indices back to original `movie_id` values, and calculate `Recall@10`, `Hit@10`, and `NDCG@10` on the test set.

```python
topk = 10
user_map, item_map = raw_id_maps[user_col], raw_id_maps[item_col]

# 1. Build an exact inner-product index and retrieve the top 10 candidate movies for each test user
builder = builder_factory("faiss", index_type="Flat", metric="IP")
pred_recommendations = {}
with builder.from_embeddings(item_emb.cpu().float()) as indexer:
    row_ids, _ = indexer.query(user_emb.cpu().float(), top_k=topk)
    for i, enc_uid in enumerate(x_test[user_col]):
        rows = row_ids[i].numpy()
        enc_movie_ids = all_item[item_col][rows[rows >= 0]]
        pred_recommendations[user_map[enc_uid]] = [item_map[mid] for mid in enc_movie_ids]

# 2. Collect the held-out target movies and compute Top-K ranking and retrieval metrics
gt_df = pd.DataFrame({
    user_col: pd.Series(x_test[user_col]).map(user_map),
    item_col: pd.Series(x_test[item_col]).map(item_map),
})
ground_truth = gt_df.groupby(user_col)[item_col].apply(list).to_dict()

metrics_res = topk_metrics(y_true=ground_truth, y_pred=pred_recommendations, topKs=[5, 10])
for metric_name, values in metrics_res.items():
    print(f"{metric_name}: {values}")
```

## In-Depth Tutorials

- [YouTubeDNN Retrieval](/torch-rechub/tutorials/models/matching/youtube_dnn) builds listwise (`mode=2`) examples and trains with multiclass cross-entropy over candidates.
- [MIND Multi-Interest Retrieval](/torch-rechub/tutorials/models/matching/mind) uses capsule dynamic routing to extract multiple interest vectors per user and merges their retrieval results.
- [Vector Indexing](/torch-rechub/serving/vector_index) compares index settings for Faiss (Flat / HNSW / IVF), Annoy, and Milvus.
- [Retrieval Model Training and Similarity Metrics](/torch-rechub/blog/match) explains when inner product, cosine similarity, and Euclidean distance give equivalent rankings, and how temperature $$\tau$$ scales gradients.
