---
title: "YouTubeDNN Retrieval"
description: "Build listwise candidate sets on MovieLens-1M, train YouTubeDNN, and evaluate retrieval with vector search"
sidebar: {"label": "YouTubeDNN retrieval"}
---

<a id="youtubednn-retrieval"></a>

For very large catalogs, pointwise binary classification can struggle to distinguish the items at the top of a ranking. **YouTubeDNN** frames next-item retrieval as **extreme multiclass classification**. A multilayer ReLU MLP combines the user's profile and viewing history into a user embedding. During training, **listwise cross-entropy with sampled negatives (`mode=2`)** ranks the positive ahead of sampled alternatives. At inference time, inner-product nearest-neighbor search retrieves candidate videos.

**Paper:** [Deep Neural Networks for YouTube Recommendations (RecSys 2016)](https://dl.acm.org/doi/10.1145/2959100.2959190)

<div align="center">
  <img src="/torch-rechub/img/models/youtube_dnn_arch.png" alt="YoutubeDNN Model Architecture" width="480"/>
</div>

---

## 1. Listwise Examples and Embedding Dimensions [#_1-listwise-examples-and-embedding-dimensions]

`YoutubeDNN` differs from the basic `DSSM` two-tower setup in three aspects of its data and model configuration:

1. **Construct listwise examples (`mode=2`).**
   With `generate_seq_feature_match(..., mode=2, neg_ratio=3)`, each training example stays on one row. It contains the positive `movie_id` and a `neg_items` sequence of length `3`. The forward pass places the positive in column `0` and returns candidate logits of shape `(B, 1 + neg_ratio)`. All `y_train` labels are therefore **integer `0`**, indicating the positive class at column `0`. `MatchTrainer(mode=2)` computes multiclass cross-entropy.
2. **Use `pooling="concat"` for `neg_items`.**
   Keep every negative candidate position for a separate inner product with the user vector. Averaging would collapse the candidates. Use `shared_with="movie_id"` to share the positive item's embedding table.
3. **Match the final dimensions.**
   The item side looks up the `movie_id` embedding directly, without an additional MLP. The user tower's `user_params["dims"][-1]` **must equal the `embed_dim` of `movie_id`**.

---

## 2. Train the Model and Evaluate Full-Catalog Retrieval [#_2-train-the-model-and-evaluate-full-catalog-retrieval]

Install the vector search extra (`uv sync --extra faiss`) and run the complete script from the **repository root**:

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

# 1. Load the data and encode categorical features; reserve index 0 for sequence padding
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

# 2. Generate listwise (mode=2) examples. The positive is at position 0, so all cross-entropy class labels are 0.
df_train, df_test = generate_seq_feature_match(
    data,
    user_col=user_col,
    item_col=item_col,
    time_col="timestamp",
    item_attribute_cols=[],
    sample_method=1,  # Sample negatives with probabilities proportional to popularity raised to the power of 0.75
    mode=2,           # Listwise mode automatically generates the neg_items column
    neg_ratio=5,
    min_item=0,
)

x_train = gen_model_input(df_train, user_profile, user_col, item_profile, item_col, seq_max_len=50)
y_train = np.zeros(len(df_train), dtype=np.int64)
x_test = gen_model_input(df_test, user_profile, user_col, item_profile, item_col, seq_max_len=50)
all_item = df_to_dict(item_profile)

# 3. Declare features. The final user_params width of 32 matches the movie_id embed_dim of 32.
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

# 4. Train YouTubeDNN and export normalized embeddings for both towers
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

# 5. Run Faiss inner-product search and compute Recall@10 and NDCG@10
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

## 3. Tuning and Further Reading [#_3-tuning-and-further-reading]

1. **Tune `temperature`.**
   L2 normalization restricts the tower dot products to $$[-1, 1]$$. Feeding these values directly into softmax can yield small gradients. A grid search from `0.02` to `0.1` can substantially improve the Top-K hit rate. For the derivation, see [Retrieval Model Training and Similarity Metrics](/torch-rechub/blog/match).
2. **Deploy the vector index.**
   For large production catalogs, replace the `"Flat"` index in this example with an approximate `"HNSW"` or `"IVF"` index. See [Vector Indexing](/torch-rechub/serving/vector_index) and the [Two-Tower Candidate Retrieval tutorial](/torch-rechub/tutorials/retrieval) for the configuration options.
