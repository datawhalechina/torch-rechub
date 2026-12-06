---
title: "BST Transformer Ranking"
description: "Build behavior sequences on Amazon Electronics, configure positional encodings and attention heads, and train BST"
sidebar: {"label": "BST: Transformer ranking"}
---

<a id="bst-transformer-ranking"></a>

**BST (Behavior Sequence Transformer)** applies self-attention to CTR prediction. DIEN processes a sequence step by step with GRU/AUGRU. BST appends the candidate item to the user's history to form a sequence of length `T + 1`, adds positional encodings, and applies a multi-layer `TransformerEncoder`. It can model higher-order co-occurrences between any pair of behaviors and between a past behavior and the candidate in parallel.

**Paper:** [Behavior Sequence Transformer for E-commerce Recommendation in Alibaba (DLP-KDD 2019)](https://arxiv.org/abs/1905.06874)

---

## 1. Dimensions and Sequence Length [#_1-dimensions-and-sequence-length]

At each time step, `BST` concatenates all historical item attributes, such as item ID and category ID, along the feature dimension to form one vector.

1. **Match the total history and candidate dimensions.** `sum(f.embed_dim for f in history_features)` **must equal** `sum(f.embed_dim for f in target_features)` (denoted `D_item`) so that the candidate can be appended to the history.
2. **Choose a compatible number of attention heads.** The per-step width `D_item` **must be divisible by `nhead`**. For example, an 8-dimensional `item_id` and an 8-dimensional `cate_id` give `16` dimensions, allowing `1`, `2`, `4`, `8`, or `16` heads.
3. **Set the positional encoding limit (`max_seq_len`).** Appending the candidate adds one position, so the Transformer receives a sequence of length `T + 1`. If `generate_seq_feature` uses `max_len=50`, **set `max_seq_len` to at least `51`**.

---

## 2. End-to-End Training [#_2-end-to-end-training]

Run the complete example from the **repository root**:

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

# 1. Load the Amazon Electronics sample and build histories with max_len=50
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

# 2. Declare features. D_item = 8 + 8 = 16, matches the total target_features dimension, and is divisible by nhead=4.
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

# 3. Prepare the DataLoaders
train_x, val_x, test_x = df_to_dict(train_df), df_to_dict(val_df), df_to_dict(test_df)
train_y, val_y, test_y = train_x.pop("label"), val_x.pop("label"), test_x.pop("label")

dg = DataGenerator(train_x, train_y)
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=val_x, y_val=val_y, x_test=test_x, y_test=test_y, batch_size=512
)

# 4. Build BST. The FFN uses LeakyReLU as in the paper, and all-zero padding key positions are masked automatically.
model = BST(
    features=features,
    history_features=history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    nhead=4,
    dropout=0.2,
    num_layers=1,                    # One or two layers usually provide a good cost-performance trade-off for short e-commerce sequences
    max_seq_len=max_hist_len + 1,    # 50 history positions + one target position = 51
)

# 5. Train and evaluate
trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=5,
    earlystop_patience=3,
    device="cpu",  # Use "cuda:0" on a GPU to take advantage of parallel self-attention
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
print(f"BST Test ROC-AUC: {test_auc:.4f}")
```

---

## 3. Tuning [#_3-tuning]

- **Transformer depth (`num_layers`).** In the original experiments, `num_layers=1` often outperformed three or four layers on e-commerce click sequences with shallow feature relationships. A deeper network can overfit a small click log and increase online inference latency considerably.
- **History truncation.** Self-attention has $$O(L^2)$$ complexity. For online ranking, use the 90th percentile of user history lengths to choose `max_len`, typically between `30` and `100`.
