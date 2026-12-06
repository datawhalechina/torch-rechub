---
title: "回调函数（早停与检查点）"
description: "EarlyStopper 早停机制原理、最优权重持久化时机与自定义训练循环接入指南"
seo: {"title": "回调函数"}
sidebar: {"label": "回调函数"}
---

<a id="回调函数-早停与检查点"></a>

在含大规模稀疏 ID 特征的推荐模型训练中，模型往往在前几个 Epoch 快速收敛，随后便开始记忆高频长尾 ID 导致验证集指标回落（即常见的 One-Epoch 过拟合现象）。`torch_rechub.basic.callback.EarlyStopper` 提供了轻量可靠的**验证集早停（Early Stopping）与最优参数快照**机制，既被所有主流内置训练器默认集成，也可单独用于自定义 PyTorch 训练循环。

---

## 核心判定逻辑与状态流转

`EarlyStopper` 通过追踪验证集标量指标的历史极值来决定是否继续训练：

1. **优化方向（`mode`）**：
   - `mode="max"`（默认）：适用于 **AUC、GAUC、Accuracy、NDCG@K** 等越大越优的指标，初始基准设为 $$-\infty$$；
   - `mode="min"`：适用于 **BCELoss、LogLoss、MSE、MAE** 等越小越优的损失或误差指标，初始基准设为 $$+\infty$$。
2. **严格提升判定（Strict Improvement）**：
   仅当首轮验证完成，或当前轮验证指标**严格优于**历史最优值（`mode="max"` 时 `score > best_auc`，`mode="min"` 时 `score < best_auc`）时，才判定为有效提升。**指标与历史最高分完全持平（`==`）不视为提升**，仍会累加未改善计数。
3. **异常值保护**：
   每次调用 `stop_training` 时都会校验验证指标是否为有限实数（`math.isfinite`）；一旦检测到 `NaN` 或 `Inf` 会立即抛出 `ValueError`，防止数值溢出污染已保存的正常模型权重。
4. **内存深拷贝与耐心值触发**：
   每次刷新最优指标时，计数器 `trial_counter` 归零，并通过 `copy.deepcopy` 将当前权重完整快照至内存属性 `best_weights`；若连续 `patience` 轮验证均未刷新最优纪录，`stop_training` 返回 `True` 通知外层循环终止训练。

以 `patience=3, mode="max"` 监控验证集 AUC 为例，各轮状态变化如下：

| Epoch | 验证集 AUC | 是否严格提升 | `best_auc` | `trial_counter` | 动作与返回值 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `0.7000` | 是（首轮） | `0.7000` | `0` | 深拷贝保存 Epoch 0 权重，返回 `False` |
| `1` | `0.7500` | 是（`> 0.7000`） | `0.7500` | `0` | 更新快照为 Epoch 1 权重，返回 `False` |
| `2` | `0.7500` | 否（持平不计提升） | `0.7500` | `1` | 保留 Epoch 1 权重，返回 `False` |
| `3` | `0.7420` | 否 | `0.7500` | `2` | 保留 Epoch 1 权重，返回 `False` |
| `4` | `0.7380` | 否（已满 3 轮未提升） | `0.7500` | `2` | 触发早停，返回 `True` 跳出训练循环 |

---

## 在内置训练器中使用早停

`CTRTrainer`、`MatchTrainer`、`MTLTrainer` 与 `SeqTrainer` 内部均已内置 `EarlyStopper`，传入验证集 `val_dataloader` 后即自动生效。各训练器的输入契约与评估指标计算方式详见[训练与评估](/torch-rechub/zh/core/evaluation)。

### 1. 基础排序与召回训练 [#_1-基础排序与召回训练]

```python
from pathlib import Path
from torch_rechub.trainers import CTRTrainer

model_dir = Path("saved/deepfm")
model_dir.mkdir(parents=True, exist_ok=True)

trainer = CTRTrainer(
    model,
    n_epoch=20,
    earlystop_patience=3,        # 连续 3 轮验证集 AUC 未提升则提前结束
    model_path=str(model_dir),   # 最优检查点保存目录
    device="cuda:0",
)
trainer.fit(train_dl, val_dl)
```

### 2. 最优权重的内存回滚与磁盘落盘时机 [#_2-最优权重的内存回滚与磁盘落盘时机]

理解内置训练器的权重保存机制，有助于避免评估或导出时拿错模型版本：

- **训练期即时落盘**：每轮验证结束后，只要当前轮刷新了历史最优指标，训练器会**立即**将最新最优权重写入 `model_path` 下的检查点文件（`CTRTrainer`、`MatchTrainer`、`SeqTrainer` 文件名为 `model.pth`；`MTLTrainer` 文件名为 `model_{mode}_{seed}.pth`，默认即 `model_base_0.pth`）。即使你在后续轮次按 `Ctrl+C` 中断训练，磁盘中也已经完整保留了中断前的最佳检查点。
- **`fit()` 结束自动恢复**：无论是触发早停提前退出，还是跑满全部 `n_epoch` 轮次结束，`fit()` 返回前都会自动执行 `self.model.load_state_dict(self.early_stopper.best_weights)`。因此 **`fit()` 结束后直接访问 `trainer.model`（或调用 `trainer.evaluate`、`trainer.export_onnx`），使用的就已经是验证集表现最好的那一轮权重**，无需再次手动从磁盘加载。

:::warning[提前创建 `model_path` 目录]
`CTRTrainer`、`MatchTrainer` 与 `MTLTrainer` 默认假定 `model_path` 目录已存在（默认值为 `"./"`）。指定多级自定义路径（如 `"saved/deepfm"`）时，请务必先调用 `Path(model_dir).mkdir(parents=True, exist_ok=True)` 或 `os.makedirs(..., exist_ok=True)` 创建目录，以免首次保存最优权重时报 `FileNotFoundError`。
:::

### 3. 多任务训练的主任务选择与优化方向 [#_3-多任务训练的主任务选择与优化方向]

多任务模型（如 `MMOE`、`PLE`、`ESMM`）会同时输出多个子任务的验证指标列表。`MTLTrainer` 额外提供两个参数精确控制早停行为：

- `earlystop_taskid`（默认 `0`）：指定以第几个任务（与 `task_types` 列表下标一致）的验证集分数作为早停与保存权重的唯一判据。
- `earlystop_mode`（默认 `"max"`）：当被选作主监控任务的类型为 `"classification"`（评估 ROC AUC）时保持默认 `"max"`；**若主监控任务为 `"regression"`（评估均方误差 MSE），必须显式设置 `earlystop_mode="min"`**：

```python
from torch_rechub.trainers import MTLTrainer

# 任务 0 为点击分类（AUC），任务 1 为观看时长回归（MSE）
# 此处指定以任务 1（MSE 越小越优）作为早停依据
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

### 各训练器早停配置速查

| 训练器 | 关联参数与默认值 | 监控的验证指标 | 优化方向 | 检查点文件名 |
| :--- | :--- | :--- | :--- | :--- |
| `CTRTrainer` | `earlystop_patience=10` | 验证集 `roc_auc_score` | 固定 `"max"` | `model.pth` |
| `MatchTrainer` | `earlystop_patience=10` | 验证集 `roc_auc_score` | 固定 `"max"` | `model.pth` |
| `SeqTrainer` | `earlystop_patience=10` | 验证集下一物品 Top-1 `val_accuracy`（快照自动转存至 CPU 节省显存） | 固定 `"max"` | `model.pth` |
| `MTLTrainer` | `earlystop_patience=10`、`earlystop_taskid=0`、`earlystop_mode="max"` | 第 `earlystop_taskid` 个子任务的验证指标（分类为 AUC，回归为 MSE） | 可选 `"max"` / `"min"` | `model_{mode}_{seed}.pth` |

---

## 在自定义 PyTorch 训练循环中使用

当你为新算法编写自定义训练脚本（例如按验证集全库检索 `NDCG@10` 或验证集交叉熵损失监控早停）时，可直接导入并实例化 `EarlyStopper`。

### `EarlyStopper` API 说明

```python
from torch_rechub.basic.callback import EarlyStopper

stopper = EarlyStopper(patience=3, mode="max")
```

**构造函数参数：**

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `patience` | `int` | 验证指标连续未取得严格提升的最大容忍轮数（必须为 `>= 1` 的正整数） | 必填 |
| `mode` | `str` | 指标比较模式：`"max"` 表示越大越优，`"min"` 表示越小越优 | `"max"` |

**核心方法与实例属性：**

| 成员 | 类型 / 签名 | 说明 |
| :--- | :--- | :--- |
| `stop_training` | `(val_auc: float, weights: Any) -> bool` | 传入当前轮验证指标与 `model.state_dict()`；返回 `True` 表示已达耐心上限应终止训练，返回 `False` 表示继续训练（形参名保留 `val_auc` 以向后兼容，可传入任意有限浮点指标） |
| `best_auc` | `float` | 记录迄今为止的最优验证指标值（`mode="min"` 时同样存储最小损失值） |
| `best_weights` | `dict \| None` | 最优验证指标对应的权重深拷贝快照（初始为 `None`） |
| `trial_counter` | `int` | 自上次刷新最优纪录以来连续未改善的轮数计数 |

### 标准接入示例

:::info[内存快照与落盘职责边界]
单独使用 `EarlyStopper` 时，它**仅在内存中维护 `best_weights` 副本，不会主动向磁盘写文件，也不会自动修改原模型的参数**。请在训练循环结束后显式调用 `model.load_state_dict(stopper.best_weights)`，并按需调用 `torch.save` 持久化到磁盘。
:::

```python
from pathlib import Path
import torch
from torch_rechub.basic.callback import EarlyStopper

ckpt_path = Path("saved/custom_model/best_model.pth")
ckpt_path.parent.mkdir(parents=True, exist_ok=True)

# 监控验证集 Loss，越小越优
stopper = EarlyStopper(patience=3, mode="min")

for epoch in range(n_epoch):
    train_one_epoch(model, train_dl, optimizer)
    val_loss = evaluate_loss(model, val_dl)

    prev_best = stopper.best_auc
    should_stop = stopper.stop_training(val_loss, model.state_dict())

    # 若本轮刷新了更低 Loss，及时同步写入磁盘防止中途断电丢失
    if val_loss < prev_best:
        torch.save(stopper.best_weights, ckpt_path)

    if should_stop:
        print(f"Early stopping at epoch {epoch}, best val_loss: {stopper.best_auc:.6f}")
        break

# 训练结束后，将模型恢复至验证集最优状态再执行测试评估
if stopper.best_weights is not None:
    model.load_state_dict(stopper.best_weights)
```
