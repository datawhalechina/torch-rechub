---
title: "Development tools"
description: "An overview of computation graphs, experiment tracking, early stopping, and reproducible benchmarks in Torch-RecHub"
sidebar: {"label": "Overview"}
---

<a id="development-tools"></a>

Torch-RecHub provides tools for **building networks, tuning training runs, and comparing offline baselines**. They integrate with `CTRTrainer`, `MatchTrainer`, `MTLTrainer`, and `SeqTrainer`, and can also be used separately in custom PyTorch scripts.

With `CTRTrainer`, `MatchTrainer`, or `MTLTrainer`, use `fit(..., log_interval=1)` to view the loss and current learning rate for each batch. `SeqTrainer.fit(train_dl, val_dl)` uses its default loss reporting interval. The tools below record experiments and compare models.

---

## Tools at a glance

| Tool | Entry point | When to use it | What it does | Optional extra | Documentation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model diagrams** | `visualize_model` / `trainer.visualization()` | Building models and debugging forward passes | Generate a dummy feature dictionary and trace a forward pass. Inspect nested modules and tensor shapes to find mismatched dimensions or missing branches. | `visualization` and the system Graphviz `dot` executable | [Model diagrams](/torch-rechub/tools/visualization) |
| **Early stopping and callbacks** | `EarlyStopper` / `earlystop_patience` | Training and convergence | Monitor a validation metric, maximizing AUC/NDCG or minimizing loss/MSE. Save the best checkpoint and stop when the metric stalls to limit overfitting on high-cardinality IDs. | Included in the core package | [Callbacks](/torch-rechub/tools/callbacks) |
| **Experiment tracking** | `BaseLogger` and three built-in loggers | Hyperparameter tuning and team collaboration | Use `model_logger` to record hyperparameters, training loss, learning rate, and validation metrics to local TensorBoard or hosted W&B and SwanLab dashboards. Log to multiple backends at once or add a private platform. | `tracking`, or install individual backends | [Experiment tracking](/torch-rechub/tools/tracking) |
| **Benchmark suite** | `benchmarks.full` / `runner` / `suite` | Model selection and regression testing | Define retrieval, ranking, and multi-task baselines in YAML and run them on the same splits with the same seed. Generate Markdown comparison tables and check results against tolerances with `--check-baseline`. | `benchmark`; add `bigdata` for large datasets and `annoy` for small retrieval runs | [Benchmark](/torch-rechub/tools/benchmark) |

---

## A typical development workflow

These tools can be used at four stages of model development.

1. **Before training: inspect the forward graph and tensor shapes**
   After declaring features (`DenseFeature`, `SparseFeature`, and `SequenceFeature`) and creating the model, call `trainer.visualization(depth=3, save_path="arch.svg")` before loading any data. Check concatenated embedding widths, FM or tower dimensions, and attention input shapes.
2. **During training: stop early and save the best weights**
   Sparse recommendation models can overfit after a single epoch. Set `earlystop_patience` and `model_path` on the trainer. It saves a checkpoint each time the validation metric strictly improves and restores the best weights on completion or early stopping.
3. **During tuning: record and compare learning curves**
   Attach a `TensorBoardXLogger`, `WandbLogger`, or `SwanLabLogger` when comparing learning rates, regularization, or feature sets. Inspect `train/loss`, `learning_rate`, and validation metrics on the same epoch axis.
4. **Before accepting a change: benchmark and check for regressions**
   After introducing a model or refactoring an operator, run `python -m benchmarks.suite ... --check-baseline` on the bundled samples to check for regressions. Then run `python -m benchmarks.full` for a reproducible comparison on full datasets such as MovieLens-1M, Criteo, and Avazu.

This ranking example combines **graph export, experiment tracking, and validation-based early stopping** in a single run.

```python
from pathlib import Path
from torch_rechub.basic.tracking import TensorBoardXLogger
from torch_rechub.trainers import CTRTrainer

ckpt_dir = Path("./saved/deepfm_exp1")
ckpt_dir.mkdir(parents=True, exist_ok=True)

# 1. Set up local TensorBoard logging
logger = TensorBoardXLogger(log_dir="./runs/deepfm_exp1")

# 2. Configure the trainer to save the best weights and stop early
trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=20,
    earlystop_patience=3,
    device="cuda:0",
    model_path=str(ckpt_dir),
    model_logger=logger,
)

# 3. Export the network diagram and inspect branch shapes before training
trainer.visualization(depth=3, save_path="deepfm_arch.svg")

# 4. Train, record metrics, stop based on validation AUC, and restore the best weights
trainer.fit(train_dl, val_dl, log_interval=10)
```

---

## Install optional dependencies

`EarlyStopper` is included in the core package. Other tools use extras that can be installed as needed. See the [installation guide](/torch-rechub/guide/install) for platform and accelerator setup.

### From a source checkout (recommended: `uv`)

```bash
# Install model visualization dependencies (also install Graphviz on the system)
uv sync --extra visualization

# Install all tracking backends (wandb, swanlab, tensorboardX)
uv sync --extra tracking

# Install the benchmark suite and dependencies for streaming large Parquet/CSV datasets
uv sync --extra benchmark --extra bigdata

# Install all optional framework dependencies
uv sync --extra all
```

### From PyPI (`pip`)

```bash
# Combine the extras you need
pip install "torch-rechub[visualization,tracking,benchmark]"
```
