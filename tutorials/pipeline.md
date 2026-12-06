---
title: "Multi-Task Learning"
description: "Compare MMoE, PLE, and ESMM for joint click and purchase prediction on an Ali-CCP shopping sample"
sidebar: {"label": "Multi-task learning"}
---

<a id="multi-task-learning"></a>

In e-commerce, a product impression has two closely related outcomes: **whether the user clicks (`click`)** and **whether the user purchases (`purchase`)**. Using the bundled Ali-CCP (Alibaba Click and Conversion Prediction) sample, train and compare **`MMOE`**, **`PLE`**, and **`ESMM`**, which addresses sample selection bias, in the same data pipeline.

Run the following code from the **repository root**.

---

## 1. Load Ali-CCP and Build a Feature Factory {#_1-load-ali-ccp-and-build-a-feature-factory}

The bundled Ali-CCP training, validation, and test samples use consistent integer encodings for categorical features. Concatenate the splits to determine the vocabulary sizes (`vocab_size`), preserve their original boundaries, and create the joint click-and-purchase label `ctcvr_label = click * purchase` for `ESMM`.

```python
import os
import pandas as pd
import torch

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import ESMM, MMOE, PLE
from torch_rechub.trainers import MTLTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)

# 1. Read the pre-split Ali-CCP training, validation, and test samples
df_train = pd.read_csv("examples/ranking/data/ali-ccp/ali_ccp_train_sample.csv")
df_val = pd.read_csv("examples/ranking/data/ali-ccp/ali_ccp_val_sample.csv")
df_test = pd.read_csv("examples/ranking/data/ali-ccp/ali_ccp_test_sample.csv")

train_end = len(df_train)
val_end = train_end + len(df_val)

data = pd.concat([df_train, df_val, df_test], axis=0, ignore_index=True)
data["ctcvr_label"] = data["click"] * data["purchase"]

# 2. Separate numerical feature columns from categorical ones
label_all = ["purchase", "click", "ctcvr_label"]
dense_cols = ["D109_14", "D110_14", "D127_14", "D150_14", "D508", "D509", "D702", "D853"]
sparse_cols = [col for col in data.columns if col not in dense_cols and col not in label_all]

# Create fresh feature instances so that each model has independent embedding tables
def build_aliccp_features():
    sparse_feas = [SparseFeature(col, vocab_size=int(data[col].max()) + 1, embed_dim=4) for col in sparse_cols]
    dense_feas = [DenseFeature(col) for col in dense_cols]
    return sparse_feas + dense_feas

def build_mtl_dataloaders(feature_cols: list[str], target_cols: list[str], batch_size: int = 256):
    def to_xy(part: pd.DataFrame):
        return {c: part[c].to_numpy() for c in feature_cols}, part[target_cols].to_numpy()

    x_tr, y_tr = to_xy(data.iloc[:train_end])
    x_va, y_va = to_xy(data.iloc[train_end:val_end])
    x_te, y_te = to_xy(data.iloc[val_end:])
    return DataGenerator(x_tr, y_tr).generate_dataloader(
        x_val=x_va, y_val=y_va, x_test=x_te, y_test=y_te, batch_size=batch_size
    )
```

---

## 2. Compare Two-Task Expert Networks: MMoE and PLE {#_2-compare-two-task-expert-networks-mmoe-and-ple}

Keep the labels in the order `["purchase", "click"]`. Column `0` indicates whether the impression produced a purchase, and column `1` indicates whether it produced a click. Enable uncertainty-based loss weighting (`adaptive_params={"method": "uwl"}`) to compare `MMOE`, with multiple gates over shared experts, and `PLE`, with task-specific and shared experts.

```python
two_task_labels = ["purchase", "click"]
train_dl, val_dl, test_dl = build_mtl_dataloaders(sparse_cols + dense_cols, two_task_labels)

# 1. Train MMoE
os.makedirs("./saved/mtl_mmoe", exist_ok=True)
mmoe_model = MMOE(
    features=build_aliccp_features(),
    task_types=["classification", "classification"],
    n_expert=8,
    expert_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[{"dims": [16, 8]}, {"dims": [16, 8]}],
)

mmoe_trainer = MTLTrainer(
    mmoe_model,
    task_types=["classification", "classification"],
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    adaptive_params={"method": "uwl"},
    n_epoch=3,
    earlystop_taskid=1,                 # Monitor column 1 (CTR AUC) for early stopping, since clicks are more plentiful
    device="cpu",
    model_path="./saved/mtl_mmoe",
)
mmoe_trainer.fit(train_dl, val_dl)
mmoe_purchase_auc, mmoe_ctr_auc = mmoe_trainer.evaluate(mmoe_trainer.model, test_dl)
print(f"[MMoE] Test Purchase AUC (all impressions): {mmoe_purchase_auc:.4f}, CTR AUC: {mmoe_ctr_auc:.4f}")

# 2. Train PLE with separate task-specific and shared experts
os.makedirs("./saved/mtl_ple", exist_ok=True)
ple_model = PLE(
    features=build_aliccp_features(),
    task_types=["classification", "classification"],
    n_level=1,
    n_expert_specific=2,
    n_expert_shared=4,
    expert_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[{"dims": [16, 8]}, {"dims": [16, 8]}],
)

ple_trainer = MTLTrainer(
    ple_model,
    task_types=["classification", "classification"],
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    adaptive_params={"method": "uwl"},
    n_epoch=3,
    earlystop_taskid=1,
    device="cpu",
    model_path="./saved/mtl_ple",
)
ple_trainer.fit(train_dl, val_dl)
ple_purchase_auc, ple_ctr_auc = ple_trainer.evaluate(ple_trainer.model, test_dl)
print(f"[PLE]  Test Purchase AUC (all impressions): {ple_purchase_auc:.4f}, CTR AUC: {ple_ctr_auc:.4f}")
```

---

## 3. Entire-Space Conversion Modeling with ESMM {#_3-entire-space-conversion-modeling-with-esmm}

`ESMM` divides categorical features into user features and item/context features. Its forward pass always returns three columns in the order **`[cvr, ctr, ctcvr]`**. During training, `MTLTrainer` adds the binary cross-entropy losses for `ctr` (column 1) and `ctcvr` (column 2), both of which have supervision across all impressions. The CVR tower thus learns without fitting labels directly on the biased subset of clicked impressions.

```python
# Ali-CCP columns beginning with '1' are user features; the other categorical fields represent items and context
user_sparse_cols = [col for col in sparse_cols if col.startswith("1")]
item_sparse_cols = [col for col in sparse_cols if col not in user_sparse_cols]

esmm_labels = ["purchase", "click", "ctcvr_label"]
esmm_train_dl, esmm_val_dl, esmm_test_dl = build_mtl_dataloaders(sparse_cols, esmm_labels)

user_feas = [SparseFeature(col, vocab_size=int(data[col].max()) + 1, embed_dim=4) for col in user_sparse_cols]
item_feas = [SparseFeature(col, vocab_size=int(data[col].max()) + 1, embed_dim=4) for col in item_sparse_cols]

os.makedirs("./saved/mtl_esmm", exist_ok=True)
esmm_model = ESMM(
    user_features=user_feas,
    item_features=item_feas,
    cvr_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    ctr_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
)

esmm_trainer = MTLTrainer(
    esmm_model,
    task_types=["classification", "classification", "classification"],
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=3,
    earlystop_taskid=2,  # Monitor validation CTCVR AUC in column 2
    device="cpu",
    model_path="./saved/mtl_esmm",
)
esmm_trainer.fit(esmm_train_dl, esmm_val_dl)
_, ctr_auc, ctcvr_auc = esmm_trainer.evaluate(esmm_trainer.model, esmm_test_dl)
print(f"[ESMM] Test CTR AUC: {ctr_auc:.4f}, CTCVR AUC: {ctcvr_auc:.4f}")
```

This example reports CTR and CTCVR AUC across all impressions. For post-click CVR, select test examples with `click == 1` and calculate AUC using the `purchase` label and column 0 of the model output.

## In-Depth Tutorials

- [Multi-gate Mixture-of-Experts](/torch-rechub/tutorials/models/multi_task/mmoe) configures the number of experts and the gates for two binary Census-Income tasks: income and marital status.
- [Progressive Layered Extraction](/torch-rechub/tutorials/models/multi_task/ple) tunes a multi-layer CGC architecture and compares its effect on negative transfer.
- [Multi-Task Models](/torch-rechub/models/mtl) describes the mathematics and parameter constraints for the full model catalog, including `SharedBottom` and `AITM`.
