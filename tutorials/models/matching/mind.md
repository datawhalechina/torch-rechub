---
title: "MIND Multi-Interest Retrieval"
description: "Train MIND with capsule dynamic routing on MovieLens-1M, retrieve candidates for multiple interests, and evaluate the merged results"
sidebar: {"label": "MIND: Multi-interest retrieval"}
---

<a id="mind-multi-interest-retrieval"></a>

Single-vector two-tower models such as `DSSM` and `YouTubeDNN` compress all of a user's past behavior into one low-dimensional vector. If the user enjoys both hard science fiction and family animation, the average vector may lie between those interests, close to neither.

**MIND (Multi-Interest Network with Dynamic Routing)** uses a **dynamic routing capsule network** to cluster a variable-length history into `interest_num` (denoted $$K$$) interest capsules. At inference time, it returns a **`(K, embed_dim)` multi-interest matrix** per user, so each interest can retrieve candidates before the results are merged.

**Paper:** [Multi-Interest Network with Dynamic Routing for Recommendation at Tmall (CIKM 2019)](https://arxiv.org/abs/1904.08030)

---

## 1. Multi-Interest Training and Online Candidate Merging [#_1-multi-interest-training-and-online-candidate-merging]

1. **Preserve sequence positions and pad the history.**
   The capsule routing layer reads the fixed-length history (of length `max_length`) one item at a time. Set **`pooling="concat"`** on `history_features` and use `gen_model_input(..., padding="post", truncating="post")` to generate fixed-length inputs.
2. **Select an interest using the training label and return multiple vectors at inference.**
   - During training (`mode=2`), the model computes the dot product between the positive target and each of the $$K$$ interest capsules. It selects the best-matching capsule and computes temperature-scaled cross-entropy over the candidates.
   - At inference (`mode="user"`), `trainer.inference_embedding` returns a **`(N_users, K, D)`** tensor. Flatten the first two dimensions to `(N_users * K, D)` for a batched Faiss query. Within each user, keep each retrieved item's highest score across interests, then select the overall Top-K.
3. **Optional dynamic number of active capsules (`dynamic_interest`).**
   With `dynamic_interest=True`, the model uses the paper's formula $$K'_u = \max(1, \min(K, \lfloor \log_2 |I_u| \rfloor))$$ and zeros unused capsules for users with short histories. Use `model.active_interest_mask(x)` to skip queries for those zero vectors.

---

## 2. Train MIND and Merge Retrieval Results [#_2-train-mind-and-merge-retrieval-results]

Install Faiss (`uv sync --extra faiss`) and run the following complete script from the **repository root**:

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

# 1. Load the MovieLens sample and encode IDs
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

# 2. Build listwise (mode=2) examples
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

# 3. Declare the features and instantiate MIND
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

# 4. Extract the user interest tensor [N_users, K, D] and item embeddings [N_items, D]
user_multi_emb = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path=save_dir)
item_emb = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path=save_dir)
print(f"User interest embedding shape: {user_multi_emb.shape}, item embedding shape: {item_emb.shape}")

# 5. Retrieve candidates per interest and take each item's maximum similarity before selecting the overall top 10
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

## 3. Further Comparisons [#_3-further-comparisons]

- To avoid iterative routing, try the self-attention model `ComirecSA`. `ComirecDR` also uses dynamic routing, with three iterations by default. See [Retrieval Models](/torch-rechub/models/matching) to compare the two.
- For results from ten retrieval models on the full MovieLens-1M dataset, see [Benchmarks](/torch-rechub/tools/benchmark).
