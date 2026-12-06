---
title: "DIEN Interest Evolution Ranking"
description: "Build per-step negative histories on Amazon Electronics and train DIEN with its auxiliary loss and AUGRU"
sidebar: {"label": "DIEN: Interest evolution for ranking"}
---

<a id="dien-interest-evolution-ranking"></a>

`DIN` applies target attention directly to the original historical item embeddings. It does not model the chronological dependencies between events or potential shifts in interest. **DIEN (Deep Interest Evolution Network)** processes the sequence in two stages:
1. **Interest extraction (GRU and auxiliary loss).** The GRU captures dependencies at each step. At every valid step, it uses the actual next click $$e^+_{t+1}$$ and a sampled negative item $$e^-_{t+1}$$ to compute an auxiliary binary cross-entropy loss $$L_{\text{aux}}$$. This supervises the hidden states over long sequences, where gradients can otherwise vanish.
2. **Interest evolution (AUGRU).** Compute a softmax relevance score $$a_t$$ between each hidden state and the candidate, then multiply it into the GRU update gate ($$\tilde{u}_t = a_t \cdot u_t$$). The final state reflects how target-relevant interests evolve over time.

**Paper:** [Deep Interest Evolution Network for Click-Through Rate Prediction (AAAI 2019)](https://arxiv.org/abs/1809.03672)

---

## 1. Input and Loss Requirements [#_1-input-and-loss-requirements]

:::warning[Point negative histories at the root embeddings and set `loss_mode=False`]
1. **Align positive and negative histories at every time step.** Alongside `hist_item_id` and `hist_cate_id`, sample an item different from the positive at each non-padding position and look up that item's category. The resulting `neg_hist_item_id` and `neg_hist_cate_id` sequences must have the same length and padding mask as the positive histories.
2. **Set `shared_with` to the root `target_*` feature.** `EmbeddingLayer` registers only features with `shared_with=None` as root tables. For `neg_history_features`, **point `shared_with` to `"target_item_id"` or `"target_cate_id"`** as appropriate. A reference to `"hist_item_id"` would point to another alias.
3. **Set `loss_mode=False` explicitly.** `DIEN.forward` returns `(y_pred, alpha * aux_loss)`. Pass `loss_mode=False` to `CTRTrainer` to combine the click prediction loss with the auxiliary sequence loss.
:::

---

## 2. End-to-End Training [#_2-end-to-end-training]

Run the following script from the **repository root**. It reproduces the training and evaluation in `examples/ranking/run_dien.py`, including negative sampling that preserves item-category pairs.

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

# 1. Load interactions and map encoded item_id to cate_id so each sampled negative has its actual category
raw_df = pd.read_csv("examples/ranking/data/amazon-electronics/amazon_electronics_sample.csv")
enc_df = raw_df.copy()
for col in enc_df.columns:
    enc_df[col] = LabelEncoder().fit_transform(enc_df[col]) + 1

item2cate = enc_df[["item_id", "cate_id"]].drop_duplicates().set_index("item_id")["cate_id"].to_dict()
n_users = int(enc_df["user_id"].max())
n_items = int(enc_df["item_id"].max())
n_cates = int(enc_df["cate_id"].max())

# 2. Split the positive histories by timestamp, then sample a negative item and its category for each valid history position
train_df, val_df, test_df = generate_seq_feature(
    data=raw_df,
    user_col="user_id",
    item_col="item_id",
    time_col="time",
    item_attribute_cols=["cate_id"],
)

def build_neg_sequences(split_dict: dict) -> tuple[np.ndarray, np.ndarray]:
    seqs = split_dict["hist_item_id"]  # [N, T], with 0 indicating padding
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

# 3. Declare four feature groups. Both history and neg_history share their corresponding root target_* tables.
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

# 4. Build the DataLoaders and DIEN model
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
    alpha=0.2,  # Auxiliary loss weight
)

# 5. Train and evaluate with loss_mode=False
trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=3,
    earlystop_patience=2,
    loss_mode=False,  # Required to handle the pair (y_pred, alpha * aux_loss)
    device="cpu",
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
print(f"DIEN Test ROC-AUC: {test_auc:.4f}")
```

---

## 3. Tuning and Deployment [#_3-tuning-and-deployment]

1. **Tune the auxiliary loss weight `alpha`.**
   The default is `alpha=0.2`. For long, sparse histories, increasing it to between `0.5` and `1.0` can help the item embeddings and interest extraction GRU converge faster. Validation and test AUC use only the main click probability `y_pred`.
2. **Export to ONNX.**
   When you call `trainer.export_onnx("dien.onnx")`, `ONNXWrapper` unpacks the `(y_pred, aux_loss)` pair returned by `DIEN.forward` and exports just the main probability tensor, giving the serving system the same prediction interface.
