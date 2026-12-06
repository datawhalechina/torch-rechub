---
title: "Training and Evaluation"
description: "The four Torch-RecHub trainers (CTR, Match, MTL, and Seq), adaptive multi-task optimization, losses, and recommendation metrics"
sidebar: {"label": "Training and Evaluation"}
---

<a id="training-and-evaluation"></a>

Torch-RecHub provides four task-specific trainers that handle training loops, negative sampling, regularization, and offline evaluation:

- **`CTRTrainer`** trains click-through rate and single-objective ranking models such as `DeepFM`, `DCNv2`, `DIN`, and `DIEN`.
- **`MatchTrainer`** trains two-tower, multi-interest, and session-based retrieval models such as `DSSM`, `YouTubeDNN`, `MIND`, and `SASRec`.
- **`MTLTrainer`** trains multi-task models such as `SharedBottom`, `ESMM`, `MMOE`, `PLE`, and `AITM`.
- **`SeqTrainer`** trains large autoregressive sequential recommenders (`HSTUModel` and `HLLMModel`).

![Trainer lifecycle: monitor validation metrics each epoch, save improving checkpoints, and restore the best weights at the end](/torch-rechub/img/diagrams/en/trainer_lifecycle.svg)

---

## Trainer workflow and device configuration

Configure validation, logging, and devices as follows.

1. **Validation and restoring the best weights**
   With `fit(train_dl, val_dl)`, the trainer evaluates the validation set after each epoch. It saves the weights immediately when the metric reaches a new best and restores them at the end of training. `MTLTrainer.fit` requires a validation set. `CTRTrainer`, `MatchTrainer`, and `SeqTrainer` also accept the training set alone, in which case they save the final epoch's weights.
2. **Logging and experiment tracking**
   For `CTRTrainer`, `MatchTrainer`, and `MTLTrainer`, `fit(..., log_interval=10)` updates the average loss every 10 batches by default. Set the interval to `1` for a per-batch update. `SeqTrainer.fit(train_dl, val_dl)` uses a built-in logging interval. All trainers accept a `model_logger` for [experiment tracking](/torch-rechub/tools/tracking).
3. **Single-device, multi-GPU, and accelerator configuration**
   - For a CPU or a single accelerator, pass `device="cpu"`, `device="cuda:0"` (NVIDIA CUDA or AMD ROCm), or `device="npu:0"` (Huawei Ascend).
   - On a machine with multiple GPUs, passing `device="cuda:0", gpus=[0, 1]` enables `torch.nn.DataParallel`. The saved weight keys carry a `module.` prefix. Remove the prefix when loading them into an unwrapped single-device model.

:::warning[Create the checkpoint directory]
Before calling `fit()`, create the directory specified by `model_path` (for example, with `os.makedirs(save_dir, exist_ok=True)`) so the first checkpoint can be written.
:::

---

## The four trainers

### 1. `CTRTrainer` for ranking and click-through rate prediction [#_1-ctrtrainer-for-ranking-and-click-through-rate-prediction]

The default training loss is `torch.nn.BCELoss`. The trainer uses `roc_auc_score` for validation-based early stopping and test evaluation. For a complete data preparation example, see [Quick start: splitting data and encoding features](/torch-rechub/guide/quick_start#criteo-input).

```python
import os
import torch
from torch_rechub.models.ranking import DeepFM
from torch_rechub.trainers import CTRTrainer

os.makedirs("saved/deepfm", exist_ok=True)
model = DeepFM(
    deep_features=dense_feas + sparse_feas,
    fm_features=sparse_feas,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
)

trainer = CTRTrainer(
    model=model,
    optimizer_fn=torch.optim.Adam,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    regularization_params={"embedding_l2": 1e-5, "dense_l2": 1e-5},
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    scheduler_params={"step_size": 2, "gamma": 0.8},
    n_epoch=20,
    earlystop_patience=5,
    loss_mode=True,  # Set to False for models such as DIEN that return (y_pred, aux_loss).
    device="cuda:0",
    model_path="saved/deepfm",
)

trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
y_preds = trainer.predict(trainer.model, test_dl)

# Export the ONNX graph and draw the network architecture.
example_batch, _ = next(iter(test_dl))
trainer.export_onnx("saved/deepfm/deepfm.onnx", dummy_input=example_batch)
trainer.visualization(save_path="saved/deepfm/deepfm_arch.pdf")
```

**Parameters to check**
- `loss_mode` (default `True`): the `forward` method of a standard ranker returns just the predicted probability `y_pred`. For `DIEN` and other models that return `(y_pred, aux_loss)`, **set `loss_mode=False`**. The trainer adds the auxiliary loss to the primary loss before backpropagation.
- `in_batch_neg`, `item_features`, and `in_batch_neg_ratio` let a ranking model construct negatives using item features from other positives in the batch. See [Ranking models: in-batch negative sampling](/torch-rechub/models/ranking#training-and-in-batch-negatives).

---

### 2. `MatchTrainer` for candidate retrieval [#_2-matchtrainer-for-candidate-retrieval]

The `mode` parameter selects one of three forms of supervision. The trainer also provides `inference_embedding` for batch extraction of tower embeddings and can export each tower to ONNX independently.

| `mode` | Training objective | Loss | Example models |
| :---: | :--- | :--- | :--- |
| `0` | **Pointwise** (binary classification of user–item pairs) | `torch.nn.BCELoss` | `DSSM` |
| `1` | **Pairwise** (rank a positive item ahead of a negative) | `BPRLoss` | `FaceBookDSSM` |
| `2` | **Listwise** (classify over several candidates) | `torch.nn.CrossEntropyLoss` | `YoutubeDNN`, `YoutubeSBC`, `MIND`, `ComiRec`, `GRU4Rec`, `SASRec`, `NARM`, `STAMP`, `SINE` |

```python
import os
from torch_rechub.models.matching import DSSM
from torch_rechub.trainers import MatchTrainer

os.makedirs("saved/dssm", exist_ok=True)
model = DSSM(
    user_features=user_features,
    item_features=item_features,
    temperature=0.05,
    user_params={"dims": [256, 128, 64]},
    item_params={"dims": [256, 128, 64]},
)

# Enable single-device in-batch sampling: pass positive interactions and use other items in the batch as contrastive candidates.
trainer = MatchTrainer(
    model=model,
    mode=0,
    in_batch_neg=True,
    in_batch_neg_ratio=None,  # None uses every other example in the batch as a negative (full-batch cross-entropy).
    hard_negative=False,      # With in_batch_neg_ratio=K, set to True to mine the highest-scoring hard negatives.
    optimizer_params={"lr": 1e-3},
    n_epoch=20,
    device="cuda:0",
    model_path="saved/dssm",
)

trainer.fit(train_dl)

# Extract user and item embeddings separately and export each tower to ONNX.
user_embs = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path="saved/dssm")
item_embs = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path="saved/dssm")
trainer.export_onnx("saved/dssm/user_tower.onnx", mode="user")
trainer.export_onnx("saved/dssm/item_tower.onnx", mode="item")
```

:::info[Device requirements for in-batch sampling]
With `in_batch_neg=True`, `MatchTrainer` requires a single device such as `device="cuda:0"` or `"cpu"`. Keep `DataParallel` disabled so the embeddings for the entire batch are on the same device for matrix multiplication and temperature scaling (using `model.temperature`).
:::

---

### 3. `MTLTrainer` for multi-task learning [#_3-mtltrainer-for-multi-task-learning]

Multi-task models return tensors of shape `(batch_size, n_task)`. The columns in the label tensor `ys` must follow the order of `task_types`. For `ESMM`, the order is fixed at `[cvr, ctr, ctcvr]`. The trainer computes losses for `ctr` and `ctcvr` over all impressions.

`MTLTrainer` weights tasks equally by default. To learn task weights during training, enable UWL for the models indicated below.

| `adaptive_params` | Method | How tasks are weighted | Applicable models |
| :--- | :--- | :--- | :--- |
| `None` (default) | Equal weights | Arithmetic mean of task losses (`ESMM` uses `L_ctr + L_ctcvr`). | All multi-task models |
| `{"method": "uwl"}` | **Uncertainty weighting** | Learn homoscedastic uncertainty parameters $$w_i$$ by minimizing $$\sum (2 L_i e^{-w_i} + w_i)$$. | All multi-task models except `ESMM` |

```python
import os
from torch_rechub.models.multi_task import MMOE
from torch_rechub.trainers import MTLTrainer

os.makedirs("saved/mmoe", exist_ok=True)
model = MMOE(
    features=features,
    task_types=["classification", "regression"],
    n_expert=8,
    expert_params={"dims": [64, 32]},
    tower_params_list=[{"dims": [32, 16]}, {"dims": [32, 16]}],
)

trainer = MTLTrainer(
    model=model,
    task_types=["classification", "regression"],
    optimizer_params={"lr": 1e-3},
    adaptive_params={"method": "uwl"},
    n_epoch=30,
    earlystop_taskid=0,    # Monitor task 0 (classification AUC) for early stopping. Set earlystop_mode="min" when monitoring regression MSE.
    earlystop_mode="max",
    device="cuda:0",
    model_path="saved/mmoe",
)

trainer.fit(train_dl, val_dl)
val_scores = trainer.evaluate(trainer.model, test_dl)  # Returns a list of metrics in task_types order.
trainer.export_onnx("saved/mmoe/mmoe.onnx")
```

---

### 4. `SeqTrainer` for autoregressive sequence generation [#_4-seqtrainer-for-autoregressive-sequence-generation]

Designed for `HSTUModel` and `HLLMModel`, this trainer supports sampled losses for large vocabularies, CUDA automatic mixed precision (AMP), and gradient accumulation:

```python
import os
from torch_rechub.trainers import SeqTrainer

os.makedirs("saved/hstu", exist_ok=True)
trainer = SeqTrainer(
    model=hstu_model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=10,
    earlystop_patience=5,
    device="cuda:0",
    model_path="saved/hstu",
    loss_type="sampled_softmax",          # Options: "cross_entropy" | "sampled_softmax" | "nce"
    loss_params={"num_negatives": 128},   # Number of negative items sampled for each positive target with sampled_softmax
    accumulation_steps=2,                 # Number of gradient accumulation steps
    amp=True,                             # Enable automatic FP16 mixed precision on CUDA.
)

history = trainer.fit(train_dl, val_dl)
test_loss, top1_acc = trainer.evaluate(test_dl)

# One row of item IDs per input sequence, sorted by descending score, up to 10 items.
top_items = trainer.predict(test_dl, top_k=10)
trainer.export_onnx("saved/hstu/hstu.onnx", vocab_size=hstu_model.vocab_size)
```

---

## Built-in losses (`torch_rechub.basic.loss_func`) [#built-in-losses-torch-rechub-basic-loss-func]

| Class | Purpose and calculation |
| :--- | :--- |
| `RegularizationLoss(embedding_l1=0.0, embedding_l2=0.0, dense_l1=0.0, dense_l2=0.0)` | Computes separate L1/L2 penalties for `nn.Embedding` parameters and dense linear/MLP parameters. Configure it through each trainer's `regularization_params` dictionary. |
| `BPRLoss()` | Bayesian personalized ranking loss $$-\frac{1}{N}\sum \ln \sigma(s^+ - s^-)$$, which increases the score gap between positive and negative items. |
| `HingeLoss(margin=1.0)` | Pairwise maximum-margin loss $$\max(0, \text{margin} - s^+ + s^-)$$. |
| `NCELoss(temperature=0.07)` / `InBatchNCELoss(temperature=0.07)` | Temperature-scaled contrastive cross-entropy. Padding positions labeled `0` are ignored. |

---

## Offline evaluation metrics (`torch_rechub.basic.metric`) [#offline-evaluation-metrics-torch-rechub-basic-metric]

In addition to the default `roc_auc_score` and `mean_squared_error` metrics, `torch_rechub.basic.metric` provides functions for **per-example accuracy, user-level ranking, Top-K list retrieval, and beyond-accuracy evaluation**:

```python
from torch_rechub.basic.metric import (
    auc_score,
    coverage_score,
    diversity_score,
    gauc_score,
    log_loss,
    novelty_score,
    topk_metrics,
)

# 1. CTR and probability metrics: pass one-dimensional arrays of labels and probabilities; returns a float.
auc = auc_score(y_true, y_score)
logloss = log_loss(y_true, y_score)
gauc = gauc_score(y_true, y_score, user_ids, weights=None)  # Compute AUC by user, weighting by impression count.

# 2. Top-K retrieval and ranking: both inputs are {user_id: [item_id, ...]} dictionaries. Recommendation lists must have length >= max(topKs).
ranking_res = topk_metrics(ground_truth, recommendations, topKs=[5, 10])
# Returns a dictionary, e.g. ranking_res["NDCG"] -> ["NDCG@5: 0.0686", "NDCG@10: 0.0884"].

# 3. Diversity, catalog coverage, and long-tail novelty. Each item_popularity_dict value is the item's share of total interactions.
ild = diversity_score(recommendations, item_embeddings_dict, topKs=[10])
cov = coverage_score(recommendations, all_item_ids_set, topKs=[10])
nov = novelty_score(recommendations, item_popularity_dict, topKs=[10])
```

| Metric | Inputs | Return value and interpretation |
| :--- | :--- | :--- |
| `auc_score(y_true, y_pred)` | One-dimensional arrays of labels and predicted scores | `float` (higher is better): probability of ranking a positive above a negative across the full dataset. |
| `log_loss(y_true, y_pred)` | One-dimensional binary labels and predicted probabilities in `[0, 1]` | `float` (lower is better): cross-entropy log loss measures how closely the predicted probabilities match the outcomes. |
| `gauc_score(y_true, y_pred, users, weights=None)` | Per-example labels, scores, and matching `user_id` array; optional `{uid: weight}` | `float` (higher is better): computes within-user AUC to avoid cross-user score bias, excluding users whose labels all belong to one class. |
| `topk_metrics(y_true, y_pred, topKs=[5])` | `y_true` (ground-truth positives) and `y_pred` (ordered recommendations) | `dict[str, list[str]]`: calculates `NDCG`, `MRR`, `Recall`, `Hit`, and `Precision` in one call. Individual wrappers such as `ndcg_score` are also available. |
| `diversity_score(y_pred, item_embeddings, topKs=[5])` | Recommendations and a `{item_id: vec}` vector mapping | Dictionary; `result["Diversity"]` lists one result string per K. Measures the mean pairwise cosine distance between items in a list. |
| `coverage_score(y_pred, all_items, topKs=[5])` | Recommendations and all item IDs in the catalog | Dictionary; `result["Coverage"]` lists one result string per K. Measures the fraction of the catalog covered by recommendations. |
| `novelty_score(y_pred, item_popularity, topKs=[5])` | Recommendations and `{item_id: item interaction count / total interactions}` | Dictionary; `result["Novelty"]` lists one result string per K. Measures the mean self-information $$-\log_2 p(i)$$ of the recommended items. |
