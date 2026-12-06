---
title: "训练与评估"
description: "Torch-RecHub 四大训练器（CTR / Match / MTL / Seq）、自适应多任务优化、损失函数与推荐评估指标详解"
sidebar: {"label": "训练与评估"}
---

<a id="训练与评估"></a>

Torch-RecHub 将不同推荐学习范式的训练循环、负采样逻辑、正则化约束与离线评估解耦到四个专用训练器中，避免编写重复的样板训练代码：

- **`CTRTrainer`**：面向点击率预估与单目标精排模型（如 `DeepFM`、`DCNv2`、`DIN`、`DIEN`）；
- **`MatchTrainer`**：面向双塔、多兴趣与会话序列召回模型（如 `DSSM`、`YouTubeDNN`、`MIND`、`SASRec`）；
- **`MTLTrainer`**：面向多目标联合学习模型（如 `SharedBottom`、`ESMM`、`MMOE`、`PLE`、`AITM`）；
- **`SeqTrainer`**：面向大规模自回归序列推荐模型（`HSTUModel`、`HLLMModel`）。

![训练器生命周期：逐轮监控验证指标，动态更新最优检查点并在结束时自动回滚至最佳权重](/torch-rechub/img/diagrams/zh/trainer_lifecycle.svg)

---

## 训练器通用工作流与设备配置

训练时，验证集、日志和设备可以按以下方式配置。

1. **验证监控与最优权重自动回滚**：
   调用 `fit(train_dl, val_dl)` 后，每轮结束时评估验证集。指标达到新的最佳值时立即保存权重，训练结束时恢复这组权重。`MTLTrainer.fit` 必须传入验证集。`CTRTrainer`、`MatchTrainer` 和 `SeqTrainer` 也支持只传训练集，此时保存最后一轮权重。
2. **日志打印与实验追踪**：
   `CTRTrainer`、`MatchTrainer` 和 `MTLTrainer` 的 `fit(..., log_interval=10)` 默认每 10 个 batch 更新一次平均损失，设为 `1` 可逐批查看。`SeqTrainer.fit(train_dl, val_dl)` 使用内置的日志间隔。各训练器都可通过 `model_logger` 接入[实验追踪](/torch-rechub/zh/tools/tracking)。
3. **单卡、多卡与异构加速卡配置**：
   - CPU 或单张加速卡：传入 `device="cpu"`、`device="cuda:0"`（NVIDIA CUDA / AMD ROCm）或 `device="npu:0"`（华为昇腾）；
   - 单机多卡：传入 `device="cuda:0", gpus=[0, 1]` 时，训练器使用 `torch.nn.DataParallel`。保存的权重键带有 `module.` 前缀，加载到未包装的单卡模型时需先去掉该前缀。

:::warning[检查点目录准备]
调用 `fit()` 前，请确保 `model_path` 指向的目录已创建（如 `os.makedirs(save_dir, exist_ok=True)`），以免首次落盘时触发路径不存在异常。
:::

---

## 四大训练器详解

### 1. `CTRTrainer`（排序与点击率预估） [#_1-ctrtrainer-排序与点击率预估]

默认使用 `torch.nn.BCELoss` 训练，使用 `roc_auc_score` 进行验证集早停与测试评估。完整数据准备可参考[快速上手：数据切分与特征编码](/torch-rechub/zh/guide/quick_start#criteo-input)。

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
    loss_mode=True,  # 若模型返回 (y_pred, aux_loss) 如 DIEN，需设为 False
    device="cuda:0",
    model_path="saved/deepfm",
)

trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
y_preds = trainer.predict(trainer.model, test_dl)

# 导出 ONNX 计算图与绘制网络结构图
example_batch, _ = next(iter(test_dl))
trainer.export_onnx("saved/deepfm/deepfm.onnx", dummy_input=example_batch)
trainer.visualization(save_path="saved/deepfm/deepfm_arch.pdf")
```

**关键参数提示：**
- `loss_mode`（默认 `True`）：标准排序模型的 `forward` 仅返回预测概率 `y_pred`；当训练 `DIEN` 等在前向过程中额外返回辅助损失元组 `(y_pred, aux_loss)` 的模型时，**必须设置 `loss_mode=False`**，训练器会自动将两项损失相加反向传播。
- `in_batch_neg` / `item_features` / `in_batch_neg_ratio`：支持在排序任务中利用同批其他正样本的物品特征组合成负例训练，详见[排序模型：批内负采样](/torch-rechub/zh/models/ranking#统一训练入口与批内负采样)。

---

### 2. `MatchTrainer`（候选召回） [#_2-matchtrainer-候选召回]

通过 `mode` 参数统一覆盖召回领域的三种经典监督范式，并提供单塔向量批量提取接口 `inference_embedding` 与分塔 ONNX 导出：

| `mode` 值 | 训练范式 | 损失函数 | 典型适配模型 |
| :---: | :--- | :--- | :--- |
| `0` | **Point-wise**（用户-物品对二分类） | `torch.nn.BCELoss` | `DSSM` |
| `1` | **Pair-wise**（正负物品成对排序） | `BPRLoss` | `FaceBookDSSM` |
| `2` | **List-wise**（多候选多分类） | `torch.nn.CrossEntropyLoss` | `YoutubeDNN`、`YoutubeSBC`、`MIND`、`ComiRec`、`GRU4Rec`、`SASRec`、`NARM`、`STAMP`、`SINE` |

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

# 开启单设备批内负采样：输入纯正样本交互，利用同批其他物品构造对比学习目标
trainer = MatchTrainer(
    model=model,
    mode=0,
    in_batch_neg=True,
    in_batch_neg_ratio=None,  # None 表示使用同批全部其他样本作为负例（全批交叉熵）
    hard_negative=False,      # 配合 in_batch_neg_ratio=K 时，可设为 True 挖掘得分最高的困难负例
    optimizer_params={"lr": 1e-3},
    n_epoch=20,
    device="cuda:0",
    model_path="saved/dssm",
)

trainer.fit(train_dl)

# 分别推理提取用户表征与物品表征，并独立导出双塔 ONNX 模型
user_embs = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path="saved/dssm")
item_embs = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path="saved/dssm")
trainer.export_onnx("saved/dssm/user_tower.onnx", mode="user")
trainer.export_onnx("saved/dssm/item_tower.onnx", mode="item")
```

:::info[批内负采样设备约束]
开启 `in_batch_neg=True` 时，`MatchTrainer` 要求在单个设备上运行（如 `device="cuda:0"` 或 `"cpu"`，不可同时开启 `DataParallel` 多卡切分），以确保整个 Batch 的物品表征在同一设备张量空间内完成矩阵乘法与温度缩放（读取 `model.temperature`）。
:::

---

### 3. `MTLTrainer`（多任务联合学习） [#_3-mtltrainer-多任务联合学习]

多任务模型的输出张量形状为 `(batch_size, n_task)`，标签 `ys` 的列顺序必须与 `task_types` 完全一致（对于 `ESMM`，固定按 `[cvr, ctr, ctcvr]` 三列排列，训练器内部仅使用全样本空间的 `ctr` 与 `ctcvr` 两列计算损失）。

`MTLTrainer` 默认等权计算各任务的损失。如果需要在训练中学习任务权重，可为下表中的模型启用 UWL。

| `adaptive_params` 配置 | 算法名称 | 核心平衡机制 | 适用模型范围 |
| :--- | :--- | :--- | :--- |
| `None`（默认） | 等权平均 | 各子任务损失取算术平均（`ESMM` 为 `L_ctr + L_ctcvr`） | 全部多任务模型 |
| `{"method": "uwl"}` | **Uncertainty Weighting** | 引入可学习同方差不确定性参数 $$w_i$$，最小化 $$\sum (2 L_i e^{-w_i} + w_i)$$ | 全部多任务模型（非 `ESMM`） |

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
    earlystop_taskid=0,    # 以第 0 个任务（分类 AUC）作为早停监控依据；若监控回归 MSE 请同时设 earlystop_mode="min"
    earlystop_mode="max",
    device="cuda:0",
    model_path="saved/mmoe",
)

trainer.fit(train_dl, val_dl)
val_scores = trainer.evaluate(trainer.model, test_dl)  # 返回按 task_types 顺序排列的指标列表
trainer.export_onnx("saved/mmoe/mmoe.onnx")
```

---

### 4. `SeqTrainer`（自回归序列生成） [#_4-seqtrainer-自回归序列生成]

专为 `HSTUModel` 与 `HLLMModel` 设计，支持大词表场景下的负采样损失、CUDA 自动混合精度（AMP）与梯度累积：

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
    loss_type="sampled_softmax",          # 可选 "cross_entropy" | "sampled_softmax" | "nce"
    loss_params={"num_negatives": 128},   # sampled_softmax 下每个正目标采样的负物品数
    accumulation_steps=2,                 # 梯度累积步数
    amp=True,                             # CUDA 上开启 FP16 自动混合精度
)

history = trainer.fit(train_dl, val_dl)
test_loss, top1_acc = trainer.evaluate(test_dl)

# 每条输入序列对应一行物品 ID，按得分从高到低排列，最多返回 10 个
top_items = trainer.predict(test_dl, top_k=10)
trainer.export_onnx("saved/hstu/hstu.onnx", vocab_size=hstu_model.vocab_size)
```

---

## 内置损失函数（`torch_rechub.basic.loss_func`） [#内置损失函数-torch-rechub-basic-loss-func]

| 类名 | 用途与计算逻辑 |
| :--- | :--- |
| `RegularizationLoss(embedding_l1=0.0, embedding_l2=0.0, dense_l1=0.0, dense_l2=0.0)` | 将模型的 `nn.Embedding` 参数与线性/MLP 稠密层参数分离统计 L1/L2 范数惩罚；可直接通过各 Trainer 的 `regularization_params` 字典配置 |
| `BPRLoss()` | 贝叶斯个性化排序成对损失 $$-\frac{1}{N}\sum \ln \sigma(s^+ - s^-)$$，最大化正样本相对于负样本的排序间隔 |
| `HingeLoss(margin=1.0)` | 成对最大间隔损失 $$\max(0, \text{margin} - s^+ + s^-)$$ |
| `NCELoss(temperature=0.07)` / `InBatchNCELoss(temperature=0.07)` | 带温度缩放的对比学习交叉熵损失（忽略标签为 `0` 的 Padding 位置） |

---

## 离线评估指标体系（`torch_rechub.basic.metric`） [#离线评估指标体系-torch-rechub-basic-metric]

除训练器默认调用的 `roc_auc_score` 与 `mean_squared_error` 外，`torch_rechub.basic.metric` 提供了涵盖**逐样本准确性、用户级分组排序、Top-K 列表检索以及超越准确性（Beyond-Accuracy）**的完整推荐评估函数：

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

# 1. 点击率 / 概率预估指标（输入为一维真实标签与预测概率数组，返回 float）
auc = auc_score(y_true, y_score)
logloss = log_loss(y_true, y_score)
gauc = gauc_score(y_true, y_score, user_ids, weights=None)  # 按用户分组计算 AUC 并按曝光数加权

# 2. Top-K 召回与排序指标（输入均为 {user_id: [item_id, ...]} 字典，推荐列表长度需 >= max(topKs)）
ranking_res = topk_metrics(ground_truth, recommendations, topKs=[5, 10])
# 返回字典，例如 ranking_res["NDCG"] -> ["NDCG@5: 0.0686", "NDCG@10: 0.0884"]

# 3. 多样性、目录覆盖率与长尾新颖度。item_popularity_dict 的值为物品交互次数占总交互次数的比例
ild = diversity_score(recommendations, item_embeddings_dict, topKs=[10])
cov = coverage_score(recommendations, all_item_ids_set, topKs=[10])
nov = novelty_score(recommendations, item_popularity_dict, topKs=[10])
```

| 指标函数 | 输入契约 | 返回格式与物理意义 |
| :--- | :--- | :--- |
| `auc_score(y_true, y_pred)` | 一维标签数组与预测分数 | `float`（越大越优）：全局正样本排在负样本之前的概率 |
| `log_loss(y_true, y_pred)` | 一维二值标签与 `[0, 1]` 预测概率 | `float`（越小越优）：交叉熵对数损失，衡量预测概率校准度 |
| `gauc_score(y_true, y_pred, users, weights=None)` | 逐样本标签、分数与对应 `user_id` 数组；可选 `{uid: weight}` | `float`（越大越优）：自动剔除仅有单一类别标签的用户，消除跨用户打分偏置 |
| `topk_metrics(y_true, y_pred, topKs=[5])` | `y_true`（真实正例字典）与 `y_pred`（有序推荐列表字典） | `dict[str, list[str]]`：一次性计算 `NDCG`、`MRR`、`Recall`、`Hit`、`Precision`（亦有独立同名包装函数如 `ndcg_score`） |
| `diversity_score(y_pred, item_embeddings, topKs=[5])` | 推荐字典与 `{item_id: vec}` 向量映射 | 字典，`result["Diversity"]` 为各 K 对应的结果字符串列表；度量列表内物品的平均两两余弦距离 |
| `coverage_score(y_pred, all_items, topKs=[5])` | 推荐字典与全库物品 ID 集合 | 字典，`result["Coverage"]` 为各 K 对应的结果字符串列表；度量推荐结果覆盖物品目录的比例 |
| `novelty_score(y_pred, item_popularity, topKs=[5])` | 推荐字典与 `{item_id: 物品交互次数 / 总交互次数}` | 字典，`result["Novelty"]` 为各 K 对应的结果字符串列表；度量推荐物品的平均自信息 $$-\log_2 p(i)$$ |
