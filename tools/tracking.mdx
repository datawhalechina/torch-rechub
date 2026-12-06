---
title: "Experiment tracking"
description: "Record training metrics in TensorBoard, Weights & Biases, SwanLab, or an internal monitoring platform using the BaseLogger interface"
sidebar: {"label": "Experiment Tracking"}
---

<a id="experiment-tracking"></a>

Tuning a recommender can involve dozens of runs with different feature sets, embedding dimensions, learning rate schedules, and regularization strengths. For a single run, the terminal `tqdm` progress bar shows whether the loss is falling. To **save learning curves, compare hyperparameters, or share dashboards with your team**, use the logging interface in `torch_rechub.basic.tracking`.

The `BaseLogger` abstract class separates the training loop from storage. Pass a local file logger (`TensorBoardXLogger`) or a collaboration platform logger (`WandbLogger` or `SwanLabLogger`) through the trainer's `model_logger` argument. You can switch or combine backends with the same training code.

---

## Install dependencies

Install all three tracking backends at once, or install only the one your project uses:

```bash
# From a source checkout, install wandb, swanlab, and tensorboardX together
uv sync --extra tracking

# Install all tracking backends from PyPI
pip install "torch-rechub[tracking]"

# Or install an individual backend. For local TensorBoard, also install the tensorboard viewer.
pip install tensorboardX tensorboard
pip install wandb
pip install swanlab
```

---

## Built-in tracking backends

All three loggers are in `torch_rechub.basic.tracking`. Their constructors and typical uses are listed below.

| Logger class | Backend | Constructor | Typical use |
| :--- | :--- | :--- | :--- |
| `TensorBoardXLogger` | Local event files, fully offline | `TensorBoardXLogger(log_dir, comment="", **kwargs)` | Individual experiments on one machine or quick inspection in an environment without internet access |
| `WandbLogger` | Cloud or self-hosted W&B | `WandbLogger(project, name=None, config=None, tags=None, notes=None, dir=None, **kwargs)` | Combine runs across machines, explore hyperparameters with parallel coordinates, and share team dashboards |
| `SwanLabLogger` | Cloud or offline SwanLab | `SwanLabLogger(project=None, experiment_name=None, description=None, config=None, logdir=None, **kwargs)` | Compare runs locally or in the cloud and share reports, with cloud access suited to networks in China |

:::tip[Pass native initialization arguments]
The loggers forward `**kwargs` unchanged to `tensorboardX.SummaryWriter`, `wandb.init`, and `swanlab.init`, respectively. For example, `WandbLogger` accepts `entity`, `group`, and `mode="offline"`.
:::

### 1. Record learning curves locally with TensorBoardX [#_1-record-learning-curves-locally-with-tensorboardx]

This example uses `model`, `train_dl`, and `val_dl` from the [quick start](/torch-rechub/guide/quick_start) and writes epoch metrics under `./runs/`.

```python
from torch_rechub.basic.tracking import TensorBoardXLogger
from torch_rechub.trainers import CTRTrainer

logger = TensorBoardXLogger(log_dir="./runs/deepfm_lr1e-3")

trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3},
    n_epoch=5,
    device="cpu",
    model_logger=logger,
)
trainer.fit(train_dl, val_dl)
```

After training, the event files are in `./runs/deepfm_lr1e-3`. Use a different subdirectory for the next experiment (for example, `./runs/deepfm_lr5e-4`). Launch TensorBoard from the parent directory to compare curves in the same chart:

```bash
tensorboard --logdir ./runs
```

### 2. Sync to a W&B or SwanLab dashboard [#_2-sync-to-a-w-b-or-swanlab-dashboard]

Run `wandb login` or `swanlab login` to authorize your account before the first run. You can also supply the API key as an environment variable in the shell that launches training:

```bash
# Linux / macOS (bash/zsh)
export WANDB_API_KEY="your_wandb_api_key"
export SWANLAB_API_KEY="your_swanlab_api_key"
```

```powershell
# Windows (PowerShell)
$env:WANDB_API_KEY = "your_wandb_api_key"
$env:SWANLAB_API_KEY = "your_swanlab_api_key"
```

Create a logger and pass it as `model_logger`. `WandbLogger` uses `name` for a run name, while `SwanLabLogger` uses `experiment_name`.

```python
from torch_rechub.basic.tracking import SwanLabLogger, WandbLogger
from torch_rechub.trainers import CTRTrainer

# Option A: Weights & Biases
logger = WandbLogger(
    project="rechub-ctr",
    name="deepfm-embed16-lr1e-3",
    tags=["criteo", "deepfm"],
)

# Option B: SwanLab
# logger = SwanLabLogger(
#     project="rechub-ctr",
#     experiment_name="deepfm-embed16-lr1e-3",
#     description="Baseline DeepFM with 16d embeddings",
# )

trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=10,
    device="cuda:0",
    model_logger=logger,  # Leave the default None if logging is unnecessary
)
trainer.fit(train_dl, val_dl)
```

### 3. Log to multiple backends [#_3-log-to-multiple-backends]

To keep an offline TensorBoard copy while sending live metrics to a team W&B or SwanLab project, pass a list or tuple of logger instances as `model_logger`. The trainer sends each update to every logger.

```python
from torch_rechub.basic.tracking import SwanLabLogger, TensorBoardXLogger, WandbLogger

tb_logger = TensorBoardXLogger(log_dir="./runs/exp1")
wb_logger = WandbLogger(project="rechub-ctr", name="exp1")
sl_logger = SwanLabLogger(project="rechub-ctr", experiment_name="exp1")

trainer = CTRTrainer(model, model_logger=[tb_logger, wb_logger, sl_logger])
trainer.fit(train_dl, val_dl)
```

---

## Metrics reported by each trainer

At the start of `fit()`, the trainers call `log_hyperparams` once to record the basic hyperparameters. After each epoch, they call `log_metrics` with `step=epoch_i`, starting at `0`. Validation metrics under `val/*` are reported when a validation loader is supplied or when an evaluation is due.

| Trainer | Hyperparameters at startup (`log_hyperparams`) | Epoch metrics (`log_metrics`) | Notes |
| :--- | :--- | :--- | :--- |
| `CTRTrainer` | `n_epoch`, `learning_rate`, `loss_mode` | `train/loss`, `learning_rate`, `val/auc` | `val/auc` requires a `val_dataloader`. |
| `MatchTrainer` | `n_epoch`, `learning_rate`, `loss_mode` | `train/loss`, `learning_rate`, `val/auc` | `loss_mode` is the retrieval training `mode` (`0`, `1`, or `2`). |
| `MTLTrainer` | `n_epoch`, `learning_rate`, `adaptive_method` | `train/task_{i}_loss`, `learning_rate`, `val/task_{i}_score`, `auc`, `loss_weight/task_{i}` | Task index `i` starts at `0` and follows `task_types`. `auc` records the score of `earlystop_taskid`. `loss_weight/*` is reported when `uwl` adaptive task weighting is enabled. |
| `SeqTrainer` | `n_epoch`, `learning_rate`, `loss_type` | `train/loss`, `learning_rate`, `val/loss`, `val/accuracy`, `auc` | `val/accuracy`, also recorded as `auc`, is the exact full-catalog top-1 hit rate for the held-out next item. |
| `RQVAETrainer` | `n_epoch`, `learning_rate` | `train/loss`, `train/recon_loss`, `train/epoch_time`, `val/collision_rate`, `val/epoch_time`, `best/train_loss`, `best/collision_rate` | Defined in `torch_rechub.trainers.rqvae_trainer.Trainer`. It evaluates semantic code collisions every `eval_step` epochs and at the last epoch. |

---

## Logger lifetime and test metrics after `fit()`

:::warning[Automatic shutdown]
When `fit()` returns normally, the trainer calls `logger.finish()` on each logger passed in `model_logger`. This flushes buffers and releases background network connections. **A logger that the trainer has closed cannot receive test metrics after `fit()` returns.**
:::

To record separate test metrics after training, such as `test/auc` or retrieval `Recall@10`, use either of the following approaches.

### Option 1: Create a separate run for test evaluation

Let the trainer manage the training logger. After `fit()`, create a logger with a distinct name for the final test metrics and call `finish()` yourself:

```python
train_logger = WandbLogger(project="rechub-ctr", name="deepfm-exp1-train")
trainer = CTRTrainer(model, n_epoch=10, model_logger=train_logger)
trainer.fit(train_dl, val_dl)  # fit() closes train_logger automatically

# Evaluate the restored best validation weights on the test set and log the results separately
test_auc = trainer.evaluate(trainer.model, test_dl)
test_logger = WandbLogger(project="rechub-ctr", name="deepfm-exp1-test")
test_logger.log_metrics({"test/auc": test_auc})
test_logger.finish()
```

### Option 2: Manage the entire run yourself

To keep epoch curves and post-training offline metrics in one run, manage the logger with a custom wrapper. Alternatively, call `log_metrics` and `finish()` manually during offline evaluation only:

```python
logger = WandbLogger(project="rechub-ctr", name="deepfm-eval-only")

# Keep the logger outside the trainer's lifecycle by passing model_logger=None
trainer = CTRTrainer(model, n_epoch=10, model_logger=None)
trainer.fit(train_dl, val_dl)

# Record the application configuration and final offline results, then close the logger
logger.log_hyperparams({"model": "DeepFM", "embed_dim": 16})
test_auc = trainer.evaluate(trainer.model, test_dl)
logger.log_metrics({"test/auc": test_auc})
logger.finish()
```

---

## Connect an internal monitoring platform

To integrate with a self-hosted MLflow instance, internal HTTP metrics gateway, Prometheus Pushgateway, or relational database, subclass `torch_rechub.basic.tracking.BaseLogger` and implement three abstract methods. The resulting logger works with the built-in trainers.

| Abstract method | Signature | Responsibility |
| :--- | :--- | :--- |
| `log_hyperparams` | `(self, params: Dict[str, Any]) -> None` | Called once when training starts to save hyperparameters and experiment metadata |
| `log_metrics` | `(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None` | Called after each epoch. `metrics` maps metric names to values, and `step` is the current epoch index. |
| `finish` | `(self) -> None` | Called once when `fit()` ends to flush queued events, close connections, or mark the run complete |

The following logger writes training events to a local JSON Lines audit file. You can replace the file writer with an internal SDK or HTTP POST request.

```python
import json
from pathlib import Path
from typing import Any, Dict, Optional

from torch_rechub.basic.tracking import BaseLogger
from torch_rechub.trainers import CTRTrainer


class JsonlAuditLogger(BaseLogger):
    """Write hyperparameters and per-epoch metrics to JSONL for an internal collection pipeline."""

    def __init__(self, log_file: str, run_id: str):
        self.path = Path(log_file)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self._fp = self.path.open("a", encoding="utf-8")

    def log_hyperparams(self, params: Dict[str, Any]) -> None:
        record = {"run_id": self.run_id, "event": "hyperparams", "payload": params}
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fp.flush()

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        record = {"run_id": self.run_id, "event": "metrics", "step": step, "payload": metrics}
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fp.flush()

    def finish(self) -> None:
        if not self._fp.closed:
            self._fp.close()


# Attach to any built-in trainer, or include it in a list with TensorBoardXLogger and other loggers
audit_logger = JsonlAuditLogger("./logs/experiment_audit.jsonl", run_id="ctr_2026_001")
trainer = CTRTrainer(model, n_epoch=10, model_logger=audit_logger)
trainer.fit(train_dl, val_dl)
```
