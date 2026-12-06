---
title: "DIN Target-Attention Ranking"
description: "Use the Amazon Electronics sample to configure DIN's local activation unit, align target and history features, and train the model"
sidebar: {"label": "DIN: Target attention for ranking"}
---

<a id="din-target-attention-ranking"></a>

Traditional deep ranking models often mean-pool all of a user's past clicks into one fixed vector. Whether the candidate is a mechanical keyboard or a sports bottle, the user embedding stays the same, and distinct interests can dilute one another.

**DIN (Deep Interest Network)** introduces a **local activation unit (target attention)**. It uses the candidate item embedding as a query, calculates a relevance weight for each historical action, and takes a weighted sum. The resulting representation of the user's interests is specific to the candidate.

**Paper:** [Deep Interest Network for Click-Through Rate Prediction (KDD 2018)](https://arxiv.org/abs/1706.06978)

<div align="center">
  <img src="/torch-rechub/img/models/din_arch.png" alt="DIN Model Architecture" width="600"/>
</div>

---

## 1. Feature Configuration [#_1-feature-configuration]

Follow these three conventions when declaring features for `DIN` in Torch-RecHub:

1. **Give the three feature groups distinct roles.**
   - `features` contains static user and context features, such as `user_id`. **Keep candidate item features out of this list.** The model already appends `target_features` to the top MLP input.
   - `target_features` contains the current candidate's fields, such as `[target_item_id, target_cate_id]`.
   - `history_features` contains historical fields, such as `[hist_item_id, hist_cate_id]`. **Match `target_features` in list length, field order, and `embed_dim` at each position.**
2. **Use `pooling="concat"` and `shared_with`.**
   At every time step, `ActivationUnit` computes the four-way interaction $$[v_a, h_t, v_a - h_t, v_a \odot h_t]$$. Set `pooling="concat"` on `history_features` to preserve the time axis, and use `shared_with` to reuse the corresponding candidate embedding table.
3. **Set `padding_idx=0` explicitly.**
   By default, `generate_seq_feature` uses `0` to pad histories shorter than the maximum length. Pass `padding_idx=0` for both candidate and sequence features so padded positions receive zero attention weight.

---

## 2. End-to-End Training [#_2-end-to-end-training]

Run the following complete script from the **repository root**. It reads the bundled Amazon Electronics interaction sample.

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

# 1. Load raw interactions and generate historical sequences in ascending timestamp order
data = pd.read_csv("examples/ranking/data/amazon-electronics/amazon_electronics_sample.csv")
train_df, val_df, test_df = generate_seq_feature(
    data=data,
    user_col="user_id",
    item_col="item_id",
    time_col="time",
    item_attribute_cols=["cate_id"],  # Also generate the category history hist_cate_id for the items
    max_len=50,
)

n_users = int(data["user_id"].max())
n_items = int(data["item_id"].max())
n_cates = int(data["cate_id"].max())

# 2. Declare context, candidate, and history features, aligning corresponding fields by position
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

# 3. Convert the data to feature dictionaries and create DataLoaders
train_x, val_x, test_x = df_to_dict(train_df), df_to_dict(val_df), df_to_dict(test_df)
train_y, val_y, test_y = train_x.pop("label"), val_x.pop("label"), test_x.pop("label")

dg = DataGenerator(train_x, train_y)
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=val_x, y_val=val_y, x_test=test_x, y_test=test_y, batch_size=512
)

# 4. Instantiate DIN. Both the top MLP and the ActivationUnit use the adaptive Dice activation by default.
model = DIN(
    features=features,
    history_features=history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    attention_mlp_params={
        "dims": [64, 32],
        "activation": "dice",
        "use_softmax": False,  # Keep the paper's setting: skip softmax normalization to retain differences in user activity
    },
)

# 5. Train, use validation for early stopping, and evaluate on the test set
trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=5,
    earlystop_patience=3,
    device="cpu",  # Use "cuda:0" for GPU training
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
print(f"DIN Test ROC-AUC: {test_auc:.4f}")
```

---

## 3. Tuning and Common Questions [#_3-tuning-and-common-questions]

1. **Choose between `use_softmax=False` and `True`.**
   As the paper explains, softmax normalization removes the difference in total attention weight between matching five past items strongly and matching only one. The recommended default is `use_softmax=False`. If large differences in history length make the summed inner products numerically unstable, try `use_softmax=True` and compare validation AUC.
2. **Use in-batch negatives for faster experiments.**
   Set `in_batch_neg=True, item_features=["target_item_id", "target_cate_id"]` in `CTRTrainer` and `in_batch_neg=True` in `generate_seq_feature` to form negative pairs using positives from the same batch.
3. **Explore how interests change over time.**
   When the order of actions matters, such as a shopper moving from building materials to furnishings during a renovation, compare [DIEN Interest Evolution](/torch-rechub/tutorials/models/ranking/dien), which models interest changes recurrently, or [BST Transformer Ranking](/torch-rechub/tutorials/models/ranking/bst).
