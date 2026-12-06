---
title: "Multi-gate Mixture-of-Experts (MMoE)"
description: "Configure MMoE experts, gates, and adaptive task weighting for multi-task learning on Census-Income"
sidebar: {"label": "MMoE: Multi-gate mixture of experts"}
---

<a id="multi-gate-mixture-of-experts-mmoe"></a>

When business objectives are only weakly correlated, their gradients can pull the shared layers of a `SharedBottom` model in different directions. **MMoE (Multi-gate Mixture-of-Experts)** replaces this shared base with parallel expert networks. Each task has its own lightweight softmax gate, which uses the input example to determine how much each expert contributes to that task.

**Paper:** [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (KDD 2018)](https://dl.acm.org/doi/10.1145/3219819.3220007)

---

## 1. Tasks and Configuration {#_1-tasks-and-configuration}

This example uses the bundled **Census-Income** multi-task dataset to train two binary classifiers jointly:
- **Task 0 (main task):** Predict whether the person's annual income exceeds `$50K` (`income`).
- **Task 1 (auxiliary task):** Predict whether their marital status is “never married” (`marital status`).

**Configuration tips**
1. **Keep parameter counts comparable.** With `n_expert=8`, use modest hidden-layer widths for each expert, such as `[32, 16]` or `[16]`. An expert model with far more parameters than a single-model baseline can overfit a small dataset.
2. **Align `task_types` with the label columns.** Column `i` of label matrix `y`, the model's `task_types[i]`, `tower_params_list[i]`, and metric `i` returned by `trainer.evaluate()` all refer to the same task.

---

## 2. End-to-End Training {#_2-end-to-end-training}

Run the following script from the **repository root**:

```python
import os
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import MMOE
from torch_rechub.trainers import MTLTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)
save_dir = "./saved/mmoe_census"
os.makedirs(save_dir, exist_ok=True)

# 1. Load the pre-split Census-Income training, validation, and test samples
data_dir = "examples/ranking/data/census-income"
df_train = pd.read_csv(f"{data_dir}/census_income_train_sample.csv")
df_val = pd.read_csv(f"{data_dir}/census_income_val_sample.csv")
df_test = pd.read_csv(f"{data_dir}/census_income_test_sample.csv")

train_end = len(df_train)
val_end = train_end + len(df_val)
data = pd.concat([df_train, df_val, df_test], axis=0, ignore_index=True).fillna(0)

label_cols = ["income", "marital status"]
dense_cols = [
    "age", "wage per hour", "capital gains", "capital losses",
    "divdends from stocks", "num persons worked for employer", "weeks worked in year",
]
sparse_cols = [col for col in data.columns if col not in dense_cols and col not in label_cols]

# 2. Fit the numerical feature scaler on the training range only
scaler = MinMaxScaler().fit(data.loc[:train_end - 1, dense_cols])
data[dense_cols] = scaler.transform(data[dense_cols])

# 3. Declare features and build the multi-task DataLoaders
features = [SparseFeature(col, vocab_size=int(data[col].max()) + 1, embed_dim=4) for col in sparse_cols] + [
    DenseFeature(col) for col in dense_cols
]
feature_cols = sparse_cols + dense_cols

def slice_xy(start: int, end: int | None):
    part = data.iloc[start:end]
    return {c: part[c].to_numpy() for c in feature_cols}, part[label_cols].to_numpy()

x_train, y_train = slice_xy(0, train_end)
x_val, y_val = slice_xy(train_end, val_end)
x_test, y_test = slice_xy(val_end, None)

dg = DataGenerator(x_train, y_train)
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=x_val, y_val=y_val, x_test=x_test, y_test=y_test, batch_size=256
)

# 4. Instantiate MMoE with eight shared experts, two task-specific gates, and two output towers
task_types = ["classification", "classification"]
model = MMOE(
    features=features,
    task_types=task_types,
    n_expert=8,
    expert_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [16, 8], "dropout": 0.2, "activation": "relu"},
        {"dims": [16, 8], "dropout": 0.2, "activation": "relu"},
    ],
)

# 5. Train with MTLTrainer using UWL loss weighting and task 0 (income) AUC for early stopping
trainer = MTLTrainer(
    model,
    task_types=task_types,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    adaptive_params={"method": "uwl"},
    n_epoch=10,
    earlystop_taskid=0,
    earlystop_patience=4,
    device="cpu",  # Use "cuda:0" for GPU training
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)

income_auc, marital_auc = trainer.evaluate(trainer.model, test_dl)
print(f"[MMoE] Test Income AUC: {income_auc:.4f}, Marital Status AUC: {marital_auc:.4f}")
```

---

## 3. Tuning and Further Improvements {#_3-tuning-and-further-improvements}

1. **Compare task loss weights.**
   The example uses UWL to learn task weights. Omit `adaptive_params` to average the two task losses. Compare income and marital status AUC under both settings on the same validation set.
2. **Check for a seesaw effect.**
   If one task's AUC improves while the other falls substantially below its single-task baseline, the shared experts may still be entangling their representations. Try [Progressive Layered Extraction](/torch-rechub/tutorials/models/multi_task/ple), which separates task-specific experts explicitly.
