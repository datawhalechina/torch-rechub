---
title: "实验追踪"
description: "使用统一的 BaseLogger 接口将训练指标同步记录至 TensorBoard、Weights & Biases、SwanLab 或企业内部监控平台"
sidebar: {"label": "实验追踪"}
---

<a id="实验追踪"></a>

在推荐模型调优过程中，往往需要围绕特征组合、Embedding 维度、学习率调度与正则化系数开展数十组对照实验。若只需在单次运行时确认模型是否正常下降，直接观察终端 `tqdm` 进度条即可；当需要**留存训练曲线、横向对比多组超参或与团队共享实验看板**时，可通过 `torch_rechub.basic.tracking` 提供的统一日志接口接管实验记录。

框架通过抽象基类 `BaseLogger` 解耦了训练循环与底层存储后端：无论是本地文件（`TensorBoardXLogger`）还是云端协作平台（`WandbLogger`、`SwanLabLogger`），均通过训练器相同的 `model_logger` 参数注入，切换或组合后端无需改动任何训练逻辑。

---

## 安装依赖

你可以一次性安装全部三个实验追踪后端，也可仅安装项目当前使用的单一工具：

```bash
# 源码开发环境（一次性安装 wandb、swanlab、tensorboardX）
uv sync --extra tracking

# PyPI 环境一次性安装
pip install "torch-rechub[tracking]"

# 或仅按需安装单个后端（使用本地 TensorBoard 时建议同时安装查看器 tensorboard）
pip install tensorboardX tensorboard
pip install wandb
pip install swanlab
```

---

## 内置追踪后端用法

内置的三个 Logger 均位于 `torch_rechub.basic.tracking`，核心构造参数对比如下：

| Logger 类 | 后端类型 | 核心构造签名 | 适用场景 |
| :--- | :--- | :--- | :--- |
| `TensorBoardXLogger` | 纯离线本地事件文件 | `TensorBoardXLogger(log_dir, comment="", **kwargs)` | 本机单人调参、无外网隔离环境快速查看曲线 |
| `WandbLogger` | 云端 / 私有化 W&B | `WandbLogger(project, name=None, config=None, tags=None, notes=None, dir=None, **kwargs)` | 跨机实验汇总、超参平行坐标分析与团队看板协作 |
| `SwanLabLogger` | 云端 / 离线 SwanLab | `SwanLabLogger(project=None, experiment_name=None, description=None, config=None, logdir=None, **kwargs)` | 国内网络友好的云端/本地双模实验对比与报告分享 |

:::tip[透传原生初始化参数]
三个内置 Logger 的 `**kwargs` 会分别原样透传给 `tensorboardX.SummaryWriter`、`wandb.init` 和 `swanlab.init`（例如为 `WandbLogger` 传入 `entity`、`group` 或 `mode="offline"`）。
:::

### 1. 使用 TensorBoardX 记录本地曲线 [#_1-使用-tensorboardx-记录本地曲线]

以下示例衔接[快速上手](/torch-rechub/zh/guide/quick_start)中已构建好的 `model`、`train_dl` 和 `val_dl`，将每轮指标写入本地 `./runs/` 目录：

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

训练完成后，事件文件已保存在 `./runs/deepfm_lr1e-3`。下次调整超参时只需更换子目录名（如 `./runs/deepfm_lr5e-4`），再从父目录启动 TensorBoard 即可在同一图表中叠加对比多条曲线：

```bash
tensorboard --logdir ./runs
```

### 2. 使用 W&B 或 SwanLab 同步云端看板 [#_2-使用-w-b-或-swanlab-同步云端看板]

首次使用前，可先执行 `wandb login` / `swanlab login` 完成账号授权，或在启动训练的终端会话中通过环境变量注入 API Key：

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

随后实例化对应的 Logger 并传入 `model_logger`（注意 `WandbLogger` 使用 `name` 命名单次运行，而 `SwanLabLogger` 使用 `experiment_name`）：

```python
from torch_rechub.basic.tracking import SwanLabLogger, WandbLogger
from torch_rechub.trainers import CTRTrainer

# 方式 A：使用 Weights & Biases
logger = WandbLogger(
    project="rechub-ctr",
    name="deepfm-embed16-lr1e-3",
    tags=["criteo", "deepfm"],
)

# 方式 B：使用 SwanLab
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
    model_logger=logger,  # 不需要记录时保持默认 None 即可
)
trainer.fit(train_dl, val_dl)
```

### 3. 多后端并行记录 [#_3-多后端并行记录]

若希望既在本机保留一份离线 TensorBoard 日志备份，又实时向团队 W&B 或 SwanLab 项目推送指标，只需将多个 Logger 实例组装为列表（`list` 或 `tuple`）传入 `model_logger`，训练器内部会自动遍历分发：

```python
from torch_rechub.basic.tracking import SwanLabLogger, TensorBoardXLogger, WandbLogger

tb_logger = TensorBoardXLogger(log_dir="./runs/exp1")
wb_logger = WandbLogger(project="rechub-ctr", name="exp1")
sl_logger = SwanLabLogger(project="rechub-ctr", experiment_name="exp1")

trainer = CTRTrainer(model, model_logger=[tb_logger, wb_logger, sl_logger])
trainer.fit(train_dl, val_dl)
```

---

## 各训练器自动上报的指标规范

调用 `fit()` 时，所有训练器均会在训练开始前调用一次 `log_hyperparams` 归档基础超参，并在每个 Epoch 结束时以 `step=epoch_i`（从 `0` 开始计数）调用 `log_metrics` 记录标量指标。其中 `val/*` 验证指标仅在传入验证集加载器（或达到评估步频）时上报。

| 训练器 | 启动时记录的超参数（`log_hyperparams`） | 按轮上报的标量指标（`log_metrics`） | 补充说明 |
| :--- | :--- | :--- | :--- |
| `CTRTrainer` | `n_epoch`、`learning_rate`、`loss_mode` | `train/loss`、`learning_rate`、`val/auc` | `val/auc` 需传入 `val_dataloader` |
| `MatchTrainer` | `n_epoch`、`learning_rate`、`loss_mode` | `train/loss`、`learning_rate`、`val/auc` | `loss_mode` 对应召回训练范式 `mode`（`0`/`1`/`2`） |
| `MTLTrainer` | `n_epoch`、`learning_rate`、`adaptive_method` | `train/task_{i}_loss`、`learning_rate`、`val/task_{i}_score`、`auc`、`loss_weight/task_{i}` | `i` 从 `0` 起按 `task_types` 顺序编号；`auc` 记录 `earlystop_taskid` 对应任务得分；`loss_weight/*` 仅在启用 `uwl` 自适应任务加权时上报 |
| `SeqTrainer` | `n_epoch`、`learning_rate`、`loss_type` | `train/loss`、`learning_rate`、`val/loss`、`val/accuracy`、`auc` | `val/accuracy`（同步映射至 `auc`）为留出下一物品的精确全库 Top-1 命中率 |
| `RQVAETrainer` | `n_epoch`、`learning_rate` | `train/loss`、`train/recon_loss`、`train/epoch_time`、`val/collision_rate`、`val/epoch_time`、`best/train_loss`、`best/collision_rate` | 位于 `torch_rechub.trainers.rqvae_trainer.Trainer`；每逢 `eval_step` 轮或末轮触发语义码冲突率评估 |

---

## 生命周期管理与 `fit()` 后追加测试指标

:::warning[自动关闭机制]
凡是交给训练器 `model_logger` 托管的 Logger，在 `fit()` 正常执行完毕时均会被训练器自动调用 `logger.finish()`，以刷盘缓冲区并释放后台网络连接。因此 **`fit()` 返回后不能继续向同一个已关闭的 Logger 实例写入测试集指标**。
:::

若需在训练结束后额外上报独立测试集的评估结果（如 `test/auc` 或召回 `Recall@10`），可根据习惯采用以下两种方式之一：

### 方式一：为测试集单独创建评估记录 [#方式一-为测试集单独创建评估记录]

保持训练期的自动托管不变，`fit()` 结束后新建一个带区分命名的 Logger 专门归档测试集最终指标，并手动调用 `finish()`：

```python
train_logger = WandbLogger(project="rechub-ctr", name="deepfm-exp1-train")
trainer = CTRTrainer(model, n_epoch=10, model_logger=train_logger)
trainer.fit(train_dl, val_dl)  # fit() 结束时 train_logger 已自动 finish()

# 使用回滚后的验证集最优权重评估测试集，并单独归档
test_auc = trainer.evaluate(trainer.model, test_dl)
test_logger = WandbLogger(project="rechub-ctr", name="deepfm-exp1-test")
test_logger.log_metrics({"test/auc": test_auc})
test_logger.finish()
```

### 方式二：手动控制完整实验生命周期 [#方式二-手动控制完整实验生命周期]

若希望同一次运行（Run）中既包含逐轮训练曲线，又包含训练后的多维度离线测试指标，可在外部创建自定义包装或仅在离线评估阶段手动调用 `log_metrics` 与 `finish()`：

```python
logger = WandbLogger(project="rechub-ctr", name="deepfm-eval-only")

# 训练期不交由 Trainer 自动关闭（传 model_logger=None）
trainer = CTRTrainer(model, n_epoch=10, model_logger=None)
trainer.fit(train_dl, val_dl)

# 统一记录业务配置与最终离线评测结果，并手动关闭
logger.log_hyperparams({"model": "DeepFM", "embed_dim": 16})
test_auc = trainer.evaluate(trainer.model, test_dl)
logger.log_metrics({"test/auc": test_auc})
logger.finish()
```

---

## 自定义扩展：接入企业内部监控平台 [#自定义扩展-接入企业内部监控平台]

许多企业研发团队使用自建的实验管理服务（如私有部署的 MLflow、内部 HTTP 指标网关、Prometheus Pushgateway 或关系型数据库）。此时只需继承 `torch_rechub.basic.tracking.BaseLogger` 并实现三个抽象方法，即可无缝接入全部内置训练器：

| 抽象方法 | 方法签名 | 职责说明 |
| :--- | :--- | :--- |
| `log_hyperparams` | `(self, params: Dict[str, Any]) -> None` | 训练启动时调用一次，用于持久化超参数与实验元信息 |
| `log_metrics` | `(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None` | 每轮结束时调用，`metrics` 为指标名到数值的字典，`step` 为当前轮次索引 |
| `finish` | `(self) -> None` | `fit()` 结束时调用一次，用于刷新缓冲队列、关闭连接或标记实验完成状态 |

下面给出一个将训练日志写入 JSON Lines 本地审计文件（可替换为企业内部 SDK 或 HTTP POST 请求）的完整示例：

```python
import json
from pathlib import Path
from typing import Any, Dict, Optional

from torch_rechub.basic.tracking import BaseLogger
from torch_rechub.trainers import CTRTrainer


class JsonlAuditLogger(BaseLogger):
    """自定义 Logger 示例：将超参数与逐轮指标落盘为 JSONL，便于接入内部采集流水线。"""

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


# 直接挂载至任意内置训练器，也可与 TensorBoardXLogger 等组合放入列表同时使用
audit_logger = JsonlAuditLogger("./logs/experiment_audit.jsonl", run_id="ctr_2026_001")
trainer = CTRTrainer(model, n_epoch=10, model_logger=audit_logger)
trainer.fit(train_dl, val_dl)
```
