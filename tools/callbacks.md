---
title: "Callbacks (early stopping and checkpoints)"
description: "How EarlyStopper tracks a validation metric, when trainers save the best weights, and how to use it in a custom loop"
seo: {"title": "Callbacks"}
sidebar: {"label": "Callbacks"}
---

<a id="callbacks-early-stopping-and-checkpoints"></a>

Recommendation models with large sparse ID spaces often converge in the first few epochs, then start memorizing individual IDs as validation performance declines. This is commonly called one-epoch overfitting. `torch_rechub.basic.callback.EarlyStopper` tracks **early stopping on a validation set and a snapshot of the best weights**. The main built-in trainers use it by default. You can also use it in a custom PyTorch loop.

---

## How EarlyStopper decides when to stop

`EarlyStopper` tracks the best value of a scalar validation metric and decides whether training should continue.

1. **Optimization direction (`mode`)**
   - `mode="max"` (default) is for metrics such as **AUC, GAUC, accuracy, and NDCG@K**, where higher is better. The starting value is $$-\infty$$.
   - `mode="min"` is for losses and errors such as **BCELoss, LogLoss, MSE, and MAE**, where lower is better. The starting value is $$+\infty$$.
2. **Strict improvement**
   The first completed validation establishes the baseline. A later epoch counts as an improvement only if its metric is **strictly better**: `score > best_auc` for `mode="max"`, or `score < best_auc` for `mode="min"`. **A tie (`==`) counts toward the patience limit.**
3. **Nonfinite values**
   Each call to `stop_training` checks that the validation metric is finite using `math.isfinite`. A `NaN` or `Inf` raises a `ValueError` immediately, protecting the previous valid weights.
4. **In-memory snapshot and patience**
   When the metric improves, `EarlyStopper` resets `trial_counter` to zero and uses `copy.deepcopy` to snapshot the weights in `best_weights`. After `patience` consecutive validation rounds without improvement, `stop_training` returns `True` so the outer loop can stop.

Here is how the state changes when monitoring validation AUC with `patience=3, mode="max"`:

| Epoch | Validation AUC | Strict improvement? | `best_auc` | `trial_counter` | Action and return value |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `0.7000` | Yes (first epoch) | `0.7000` | `0` | Copy epoch 0 weights and return `False` |
| `1` | `0.7500` | Yes (`> 0.7000`) | `0.7500` | `0` | Replace the snapshot with epoch 1 weights and return `False` |
| `2` | `0.7500` | No (tie) | `0.7500` | `1` | Keep epoch 1 weights and return `False` |
| `3` | `0.7420` | No | `0.7500` | `2` | Keep epoch 1 weights and return `False` |
| `4` | `0.7380` | No (3 epochs without improvement) | `0.7500` | `2` | Trigger early stopping and return `True` to exit the loop |

---

## Early stopping in the built-in trainers

`CTRTrainer`, `MatchTrainer`, `MTLTrainer`, and `SeqTrainer` use `EarlyStopper` when you supply a `val_dataloader`. See [Training and evaluation](/torch-rechub/core/evaluation) for each trainer's inputs and metrics.

### 1. Basic ranking and retrieval training [#_1-basic-ranking-and-retrieval-training]

```python
from pathlib import Path
from torch_rechub.trainers import CTRTrainer

model_dir = Path("saved/deepfm")
model_dir.mkdir(parents=True, exist_ok=True)

trainer = CTRTrainer(
    model,
    n_epoch=20,
    earlystop_patience=3,        # Stop after 3 consecutive epochs without an improvement in validation AUC
    model_path=str(model_dir),   # Directory for the best checkpoint
    device="cuda:0",
)
trainer.fit(train_dl, val_dl)
```

### 2. When trainers save and restore the best weights [#_2-when-trainers-save-and-restore-the-best-weights]

The checkpoint lifecycle determines which weights you evaluate or export:

- **Save during training.** Whenever a completed validation improves on the previous best, the trainer **immediately** writes weights to a checkpoint under `model_path`. The filename is `model.pth` for `CTRTrainer`, `MatchTrainer`, and `SeqTrainer`, and `model_{mode}_{seed}.pth` (default `model_base_0.pth`) for `MTLTrainer`. If you interrupt a later epoch with `Ctrl+C`, the best completed checkpoint is already on disk.
- **Restore when `fit()` returns.** Whether training reaches `n_epoch` or stops early, the trainer calls `self.model.load_state_dict(self.early_stopper.best_weights)` before returning. **After `fit()`, `trainer.model`, `trainer.evaluate`, and `trainer.export_onnx` use the best validation epoch's weights** without a manual reload.

:::warning[Create the `model_path` directory first]
`CTRTrainer`, `MatchTrainer`, and `MTLTrainer` expect `model_path` to exist (default `"./"`). If using a nested directory such as `"saved/deepfm"`, create it with `Path(model_dir).mkdir(parents=True, exist_ok=True)` or `os.makedirs(..., exist_ok=True)` so that the first checkpoint can be written without a `FileNotFoundError`.
:::

### 3. Choose the monitored task and optimization direction [#_3-choose-the-monitored-task-and-optimization-direction]

Multi-task models such as `MMOE`, `PLE`, and `ESMM` produce a validation metric for each task. Two `MTLTrainer` parameters control early stopping:

- `earlystop_taskid` (default `0`) selects the task by its index in `task_types`. Only this task's validation score determines early stopping and checkpoint selection.
- `earlystop_mode` (default `"max"`) can stay at its default for a `"classification"` task evaluated by ROC AUC. **For a `"regression"` task evaluated by MSE, set `earlystop_mode="min"` explicitly.**

```python
from torch_rechub.trainers import MTLTrainer

# Task 0 is click classification (AUC); task 1 is watch-time regression (MSE)
# Monitor task 1, where a lower MSE is better
mtl_trainer = MTLTrainer(
    model,
    task_types=["classification", "regression"],
    n_epoch=20,
    earlystop_taskid=1,
    earlystop_patience=3,
    earlystop_mode="min",
    model_path="saved/ple",
)
mtl_trainer.fit(train_dl, val_dl)
```

### Early stopping settings by trainer

| Trainer | Parameters and defaults | Validation metric | Direction | Checkpoint filename |
| :--- | :--- | :--- | :--- | :--- |
| `CTRTrainer` | `earlystop_patience=10` | Validation `roc_auc_score` | Fixed at `"max"` | `model.pth` |
| `MatchTrainer` | `earlystop_patience=10` | Validation `roc_auc_score` | Fixed at `"max"` | `model.pth` |
| `SeqTrainer` | `earlystop_patience=10` | Next-item top-1 `val_accuracy`; snapshots are moved to CPU to save GPU memory | Fixed at `"max"` | `model.pth` |
| `MTLTrainer` | `earlystop_patience=10`, `earlystop_taskid=0`, `earlystop_mode="max"` | Validation metric for task `earlystop_taskid`: AUC for classification, MSE for regression | `"max"` or `"min"` | `model_{mode}_{seed}.pth` |

---

## Use EarlyStopper in a custom PyTorch training loop

Import and instantiate `EarlyStopper` in a training script to monitor a metric such as full-catalog validation `NDCG@10` or validation cross-entropy.

### `EarlyStopper` API

```python
from torch_rechub.basic.callback import EarlyStopper

stopper = EarlyStopper(patience=3, mode="max")
```

**Constructor parameters**

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `patience` | `int` | Number of consecutive validation epochs without strict improvement to tolerate. Must be an integer `>= 1`. | Required |
| `mode` | `str` | `"max"` for higher-is-better metrics and `"min"` for lower-is-better metrics | `"max"` |

**Methods and attributes**

| Member | Type or signature | Description |
| :--- | :--- | :--- |
| `stop_training` | `(val_auc: float, weights: Any) -> bool` | Pass the current validation score and `model.state_dict()`. Returns `True` when patience is exhausted and `False` to continue. The name `val_auc` is retained for compatibility and accepts any finite floating-point metric. |
| `best_auc` | `float` | Best validation score so far. In `mode="min"` this is the lowest loss. |
| `best_weights` | `dict \| None` | Deep copy of the weights at the best validation score, initially `None` |
| `trial_counter` | `int` | Number of consecutive epochs without improvement since the last best score |

### Example training loop

:::info[Saving snapshots in a custom loop]
On its own, `EarlyStopper` **maintains a copy of `best_weights` in memory**. The calling loop is responsible for writing a checkpoint and restoring the model. At the end of training, call `model.load_state_dict(stopper.best_weights)` and use `torch.save` if you need a file.
:::

```python
from pathlib import Path
import torch
from torch_rechub.basic.callback import EarlyStopper

ckpt_path = Path("saved/custom_model/best_model.pth")
ckpt_path.parent.mkdir(parents=True, exist_ok=True)

# Monitor validation loss, where lower is better
stopper = EarlyStopper(patience=3, mode="min")

for epoch in range(n_epoch):
    train_one_epoch(model, train_dl, optimizer)
    val_loss = evaluate_loss(model, val_dl)

    prev_best = stopper.best_auc
    should_stop = stopper.stop_training(val_loss, model.state_dict())

    # Write each new best to disk so the checkpoint survives an interruption
    if val_loss < prev_best:
        torch.save(stopper.best_weights, ckpt_path)

    if should_stop:
        print(f"Early stopping at epoch {epoch}, best val_loss: {stopper.best_auc:.6f}")
        break

# Restore the best validation weights before evaluating on the test set
if stopper.best_weights is not None:
    model.load_state_dict(stopper.best_weights)
```
