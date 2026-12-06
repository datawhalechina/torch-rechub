---
title: "Progressive Layered Extraction (PLE)"
description: "Configure task-specific and shared experts in PLE's CGC layers and train a multi-layer model on Census-Income"
sidebar: {"label": "PLE: Progressive layered extraction"}
---

<a id="progressive-layered-extraction-ple"></a>

In `MMoE`, every expert is available to every task. When task relationships involve both positive and negative correlations, one task may dominate the experts and improve at another's expense. This is the **seesaw effect**.

**PLE (Progressive Layered Extraction)** uses **Customized Gate Control (CGC)** to separate **task-specific experts** from **shared experts** in each layer. A task gate combines only its own experts and the shared experts, preventing direct interference between task-specific representations. When several layers are stacked (`n_level >= 2`), a shared gate in each lower layer aggregates information from all experts, refining their representations as the network gets deeper.

**Paper:** [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations (RecSys 2020)](https://dl.acm.org/doi/10.1145/3383313.3412236)

<div align="center">
  <img src="/torch-rechub/img/models/ple_arch.png" alt="PLE Model Architecture" width="600"/>
</div>

---

## 1. Choose the Model Size {#_1-choose-the-model-size}

- **Layer count (`n_level`).** Setting `n_level=1` gives the single-layer `CGC` model in the paper. It has low computational cost and converges quickly. On more complex datasets with a million or more examples, try `n_level=2` to measure the benefit of deeper extraction.
- **Task-specific and shared expert counts (`n_expert_specific` / `n_expert_shared`).** Each layer has `n_task * n_expert_specific + n_expert_shared` experts. For comparison with `MMoE`, keep the total number of experts per layer and each expert's width comparable. For example, with two tasks, `n_expert_specific=2, n_expert_shared=4` gives eight experts, matching an eight-expert `MMoE`.

---

## 2. End-to-End Training {#_2-end-to-end-training}

The following script trains a two-layer `PLE` on Census-Income. It averages the two classification losses and evaluates income and marital status AUC separately. Run it from the **repository root**.

```python
import os
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import PLE
from torch_rechub.trainers import MTLTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)
save_dir = "./saved/ple_census"
os.makedirs(save_dir, exist_ok=True)

# 1. Load Census-Income and fit the continuous feature scaler on the training set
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

scaler = MinMaxScaler().fit(data.loc[:train_end - 1, dense_cols])
data[dense_cols] = scaler.transform(data[dense_cols])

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

# 2. Build a two-layer PLE model
task_types = ["classification", "classification"]
model = PLE(
    features=features,
    task_types=task_types,
    n_level=2,
    n_expert_specific=2,  # Allocate two task-specific experts per task in each layer
    n_expert_shared=2,    # Use two shared experts per layer
    expert_params={"dims": [32, 16], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [16, 8], "dropout": 0.2, "activation": "relu"},
        {"dims": [16, 8], "dropout": 0.2, "activation": "relu"},
    ],
)

# 3. Train with the mean of the two task losses and use validation income AUC for early stopping
trainer = MTLTrainer(
    model,
    task_types=task_types,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=10,
    earlystop_taskid=0,
    earlystop_patience=4,
    device="cpu",
    model_path=save_dir,
)
trainer.fit(train_dl, val_dl)

income_auc, marital_auc = trainer.evaluate(trainer.model, test_dl)
print(f"[PLE-2] Test Income AUC: {income_auc:.4f}, Marital Status AUC: {marital_auc:.4f}")
```

---

## 3. Combine Classification and Regression {#_3-combine-classification-and-regression}

For a binary classification task (such as click prediction) and a regression task (such as watch time), set `task_types` to `["classification", "regression"]`. Output column `0` is a sigmoid probability, and column `1` is a real-valued linear prediction. `MTLTrainer` uses `BCELoss` and `AUC` for column `0`, and `MSELoss` and `MSE` for column `1`. See [Training and Evaluation: MTLTrainer](/torch-rechub/core/evaluation#_3-mtltrainer-for-multi-task-learning).
