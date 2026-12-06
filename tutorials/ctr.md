---
title: "Click Prediction and Ranking"
description: "Train rankers with tabular feature interactions and user behavior sequences on Criteo and Amazon Electronics samples"
sidebar: {"label": "CTR prediction and ranking"}
---

<a id="click-prediction-and-ranking"></a>

This tutorial takes two ranking (CTR prediction) tasks from input data to evaluation:
1. **Ranking with tabular feature interactions.** Compare `DeepFM`, `WideDeep`, and `DCN` on the same Criteo ad-click split with preprocessing fitted on training data.
2. **Ranking with user behavior sequences.** Build histories from timestamped Amazon Electronics interactions and train `DIN` and `BST`.

Start Python or Jupyter at the **repository root** and run the code below.

---

## 1. Tabular Ranking: Compare DeepFM, WideDeep, and DCN [#_1-tabular-ranking-compare-deepfm-widedeep-and-dcn]

### 1. Split the Data and Encode Features Without Leakage [#_1-split-the-data-and-encode-features-without-leakage]

**Split the data into training, validation, and test sets before computing scaling bounds or building categorical vocabularies from the training set alone.** Map missing values and previously unseen (OOV) categories in the validation and test sets to index `0`.

```python
import os
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.ranking import DCN, DeepFM, WideDeep
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)

# 1. Read the bundled Criteo sample and split into 70% training, 10% validation, and 20% test
data = pd.read_csv("examples/ranking/data/criteo/criteo_sample.csv")
dense_cols = [f"I{i}" for i in range(1, 14)]
sparse_cols = [f"C{i}" for i in range(1, 27)]

train_df, holdout_df = train_test_split(data, test_size=0.3, stratify=data["label"], random_state=2022)
val_df, test_df = train_test_split(holdout_df, test_size=2 / 3, stratify=holdout_df["label"], random_state=2022)

# 2. Fit MinMaxScaler and categorical vocabularies on training data only; reserve 0 for OOV and missing values
scaler = MinMaxScaler().fit(train_df[dense_cols].fillna(0))
vocabs = {
    col: {val: i for i, val in enumerate(train_df[col].dropna().astype(str).unique(), start=1)}
    for col in sparse_cols
}

def encode_criteo(df: pd.DataFrame) -> dict:
    dense_arr = scaler.transform(df[dense_cols].fillna(0)).astype("float32")
    x = {col: dense_arr[:, i] for i, col in enumerate(dense_cols)}
    for col in sparse_cols:
        x[col] = df[col].astype("string").map(vocabs[col]).fillna(0).to_numpy(dtype="int64")
    return x

dg = DataGenerator(encode_criteo(train_df), train_df["label"].to_numpy())
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=encode_criteo(val_df), y_val=val_df["label"].to_numpy(),
    x_test=encode_criteo(test_df), y_test=test_df["label"].to_numpy(),
    batch_size=256,
)
```

### 2. Compare Three Architectures with a Feature Factory [#_2-compare-three-architectures-with-a-feature-factory]

:::warning[Why create fresh Feature instances?]
A `SparseFeature` caches its `nn.Embedding` table when first used to build a model. Calling `build_criteo_features()` for each model gives it fresh feature instances, so all three start with randomly initialized weights and their training runs are independent.
:::

```python
def build_criteo_features():
    dense_feas = [DenseFeature(col) for col in dense_cols]
    sparse_feas = [
        SparseFeature(col, vocab_size=len(vocabs[col]) + 1, embed_dim=16, padding_idx=0)
        for col in sparse_cols
    ]
    return dense_feas, sparse_feas

def run_experiment(name: str, model_fn):
    dense_feas, sparse_feas = build_criteo_features()
    model = model_fn(dense_feas, sparse_feas)
    save_dir = f"./saved/ctr_compare/{name}"
    os.makedirs(save_dir, exist_ok=True)

    trainer = CTRTrainer(
        model,
        optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
        n_epoch=3,
        earlystop_patience=2,
        device="cpu",  # Use "cuda:0" on a GPU
        model_path=save_dir,
    )
    trainer.fit(train_dl, val_dl)
    auc = trainer.evaluate(trainer.model, test_dl)
    print(f"[{name}] Test ROC-AUC: {auc:.4f}")

# Compare WideDeep, DeepFM, and DCN in order
run_experiment(
    "WideDeep",
    lambda d_feas, s_feas: WideDeep(
        wide_features=s_feas,
        deep_features=d_feas + s_feas,
        mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    ),
)
run_experiment(
    "DeepFM",
    lambda d_feas, s_feas: DeepFM(
        deep_features=d_feas + s_feas,
        fm_features=s_feas,
        mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    ),
)
run_experiment(
    "DCN",
    lambda d_feas, s_feas: DCN(
        features=d_feas + s_feas,
        n_cross_layers=3,
        mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    ),
)
```

For parameters of other feature interaction models, including `DCNv2`, `EDCN`, `FiBiNet`, `AutoInt`, and `FatDeepFFM`, see [Ranking Models](/torch-rechub/models/ranking).

---

## 2. Sequence Ranking: Build Chronological Features for DIN and BST [#_2-sequence-ranking-build-chronological-features-for-din-and-bst]

When predicting whether a user will click a candidate at time `t`, **only interactions before `t` can be used as history**. `generate_seq_feature` groups events by user, sorts by ascending timestamp, and generates positive and negative examples with fixed-length histories padded with `0`.

### 1. Build the Amazon Electronics Sequence Dataset [#_1-build-the-amazon-electronics-sequence-dataset]

```python
import pandas as pd
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import BST, DIN
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator, df_to_dict, generate_seq_feature

seq_data = pd.read_csv("examples/ranking/data/amazon-electronics/amazon_electronics_sample.csv")

# Generate target_item_id and target_cate_id and their respective histories hist_item_id and hist_cate_id in timestamp order
train_seq, val_seq, test_seq = generate_seq_feature(
    data=seq_data,
    user_col="user_id",
    item_col="item_id",
    time_col="time",
    item_attribute_cols=["cate_id"],
)

n_users = int(seq_data["user_id"].max())
n_items = int(seq_data["item_id"].max())
n_cates = int(seq_data["cate_id"].max())

def build_seq_features():
    context_feas = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
    target_feas = [
        SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
        SparseFeature("target_cate_id", vocab_size=n_cates + 1, embed_dim=8, padding_idx=0),
    ]
    # Sequence models apply attention or self-attention at each time step, so set pooling to "concat"
    history_feas = [
        SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                        pooling="concat", shared_with="target_item_id", padding_idx=0),
        SequenceFeature("hist_cate_id", vocab_size=n_cates + 1, embed_dim=8,
                        pooling="concat", shared_with="target_cate_id", padding_idx=0),
    ]
    return context_feas, target_feas, history_feas

train_dict, val_dict, test_dict = df_to_dict(train_seq), df_to_dict(val_seq), df_to_dict(test_seq)
y_train, y_val, y_test = train_dict.pop("label"), val_dict.pop("label"), test_dict.pop("label")

seq_dg = DataGenerator(train_dict, y_train)
seq_train_dl, seq_val_dl, seq_test_dl = seq_dg.generate_dataloader(
    x_val=val_dict, y_val=y_val, x_test=test_dict, y_test=y_test, batch_size=512,
)
```

### 2. Train DIN (Target Attention) and BST (Transformer) [#_2-train-din-target-attention-and-bst-transformer]

```python
import os

# 1. Train DIN
os.makedirs("./saved/seq_din", exist_ok=True)
ctx_feas, tgt_feas, hist_feas = build_seq_features()
din_model = DIN(
    features=ctx_feas,
    history_features=hist_feas,
    target_features=tgt_feas,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    attention_mlp_params={"dims": [64, 32], "activation": "dice", "use_softmax": False},
)
din_trainer = CTRTrainer(din_model, n_epoch=2, device="cpu", model_path="./saved/seq_din")
din_trainer.fit(seq_train_dl, seq_val_dl)
print(f"[DIN] Test ROC-AUC: {din_trainer.evaluate(din_trainer.model, seq_test_dl):.4f}")

# 2. Train BST. The concatenated item dimension is 8 + 8 = 16, divisible by nhead=4. The default limit is 50 history steps + 1 target = 51.
os.makedirs("./saved/seq_bst", exist_ok=True)
ctx_feas, tgt_feas, hist_feas = build_seq_features()
bst_model = BST(
    features=ctx_feas,
    history_features=hist_feas,
    target_features=tgt_feas,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    nhead=4,
    num_layers=1,
    max_seq_len=51,
)
bst_trainer = CTRTrainer(bst_model, n_epoch=2, device="cpu", model_path="./saved/seq_bst")
bst_trainer.fit(seq_train_dl, seq_val_dl)
print(f"[BST] Test ROC-AUC: {bst_trainer.evaluate(bst_trainer.model, seq_test_dl):.4f}")
```

## In-Depth Tutorials

- [DIN Target-Attention Ranking](/torch-rechub/tutorials/models/ranking/din) explains the local activation unit and how to tune attention parameters.
- [DIEN Interest Evolution](/torch-rechub/tutorials/models/ranking/dien) constructs per-step negative histories and configures `loss_mode=False` to train AUGRU.
- [BST Transformer Ranking](/torch-rechub/tutorials/models/ranking/bst) explains how to align concatenated field dimensions and set the sequence length limit.
- [Training, Evaluating, and Tuning Ranking Models](/torch-rechub/blog/rank) covers GAUC, probability calibration with LogLoss, and one-epoch overfitting.
