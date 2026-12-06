---
title: "多任务模型（Multi-Task Learning）"
description: "Torch-RecHub 多任务联合学习模型（SharedBottom / ESMM / MMoE / PLE / AITM）原理与工程实践"
seo: {"title": "多任务模型"}
sidebar: {"label": "多任务模型"}
---

<a id="多任务模型-multi-task-learning"></a>

在实际推荐与广告系统中，单次曝光往往需要同时衡量多个业务目标——例如电商场景下的**点击率（CTR）与转化率（CVR）**，或短视频场景下的**有效播放、点赞、转发与停留时长**。多任务学习（MTL）通过在底层共享特征表征并联合优化多个任务塔，既能利用高密度任务（如点击）辅助稀疏任务（如购买）缓解冷启动，又能在一次前向推理中产出全部目标分数，大幅降低线上服务算力成本。

完整的 Ali-CCP 多目标数据处理与训练闭环请参考[多任务联合学习教程](/torch-rechub/zh/tutorials/pipeline)。

---

## 模型横向选型对比

Torch-RecHub 内置 5 种工业界经典多任务架构，均由 `MTLTrainer` 统一驱动训练：

| 模型类 | 核心结构特征 | 解决的核心痛点 | 支持的任务类型 | 输出张量形态 |
| :--- | :--- | :--- | :--- | :--- |
| `SharedBottom` | 硬参数共享底层 MLP + 独立任务塔 | 减少参数量、利用主任务辅助稀疏子任务泛化 | `"classification"` / `"regression"` 任意组合 | `(B, T)` |
| `MMOE` | 多专家网络并行 + 任务专属 Softmax 门控 | 缓解任务相关性较低时的梯度冲突与负迁移 | `"classification"` / `"regression"` 任意组合 | `(B, T)` |
| `PLE` | 任务专属专家 + 共享专家 + 多层渐进提取（CGC） | 根治多任务训练中的**跷跷板效应**（Seesaw Phenomenon） | `"classification"` / `"regression"` 任意组合 | `(B, T)` |
| `ESMM` | 共享 Embedding + CTR/CVR 双塔概率相乘 | 消除后验 CVR 预估的**样本选择偏差（SSB）**与数据稀疏（DS） | 固定三列二分类 `[cvr, ctr, ctcvr]` | `(B, 3)` |
| `AITM` | 独立底层 + 跨阶段门控注意力信息传递 | 建模“点击 → 加购 → 购买”等严格有序漏斗的级联依赖 | 固定 $$T$$ 个有序二分类任务 | `(B, T)` |

---

## 1. SharedBottom [#_1-sharedbottom]

**SharedBottom** 采用最基础的**硬参数共享（Hard Parameter Sharing）**架构：所有任务共用同一个 `EmbeddingLayer` 和底层 `bottom_mlp`，提取出的共享隐向量再分别输入各任务独立的顶层网络（Task Tower）得到预测结果。

- **适用性**：实现极简、适合作为多任务实验的第一组基线；当各子任务高度正相关时泛化增益显著，但若任务间存在目标冲突，共享底层易受主导梯度拉扯而发生负迁移。

```python
from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import SharedBottom

common_features = [
    SparseFeature("user_id", vocab_size=10000, embed_dim=32),
    SparseFeature("item_id", vocab_size=50000, embed_dim=32),
    DenseFeature("price", embed_dim=1),
]

model = SharedBottom(
    features=common_features,
    task_types=["classification", "classification"],
    bottom_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
    ],
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 所有任务共享的输入特征列表 | 必填 |
| `task_types` | `list[str]` | 按标签列顺序排列的任务类型，元素取 `"classification"` 或 `"regression"` | 必填 |
| `bottom_params` | `dict` | 共享底层 MLP 参数 | 必填 |
| `tower_params_list` | `list[dict]` | 各任务独立顶层塔的 MLP 参数列表（长度需等于 `len(task_types)`） | 必填 |

---

## 2. ESMM [#_2-esmm]

传统转化率（CVR）模型仅在**已点击样本子集**上训练，而线上推理却要对**全部曝光样本**打分，导致严重的**样本选择偏差（Sample Selection Bias, SSB）**与点击后正样本极度稀疏（Data Sparsity, DS）问题。

**ESMM（Entire Space Multi-Task Model）** 利用全概率乘法法则建立点击率（pCTR）、点击后转化率（pCVR）与点击且转化率（pCTCVR）之间的显式约束：

$$
\underbrace{p(y=1, z=1 \mid x)}_{\text{pCTCVR}} = \underbrace{p(y=1 \mid x)}_{\text{pCTR}} \times \underbrace{p(z=1 \mid y=1, x)}_{\text{pCVR}}
$$

训练阶段仅对在**全曝光空间**均有无偏标签的 **CTR** 和 **CTCVR** 两项计算交叉熵损失，使 CVR 塔隐式地在全量样本空间上获得监督信号并与 CTR 塔共享底层 Embedding 表。

:::warning[ESMM 的三列标签契约与特征维度约束]
1. **输出与标签顺序固定为 `[cvr, ctr, ctcvr]`**：`ESMM.forward` 返回形状为 `(B, 3)` 的张量；传给 `MTLTrainer` 的标签矩阵 `ys` 必须按 `[cvr_label, ctr_label, ctcvr_label]`（其中 `ctcvr_label = ctr_label * cvr_label`）顺序组装，`task_types` 固定填 `["classification", "classification", "classification"]`。`MTLTrainer` 内部会自动识别 `ESMM` 实例并仅对后两列（`ctr` 与 `ctcvr`）求和反传。
2. **输入特征约束**：`user_features` 内部各稀疏/池化序列特征的 `embed_dim` 需一致，`item_features` 内部各特征的 `embed_dim` 亦需一致。
:::

```python
from torch_rechub.models.multi_task import ESMM

model = ESMM(
    user_features=user_sparse_features,
    item_features=item_sparse_features,
    cvr_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    ctr_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[SparseFeature \| SequenceFeature]` | 用户侧特征列表（内部各特征 `embed_dim` 需一致） | 必填 |
| `item_features` | `list[SparseFeature \| SequenceFeature]` | 物品侧特征列表（内部各特征 `embed_dim` 需一致） | 必填 |
| `cvr_params` | `dict` | CVR 预测塔 MLP 参数 | 必填 |
| `ctr_params` | `dict` | CTR 预测塔 MLP 参数 | 必填 |

**论文**：Ma, Xiao, et al. *"Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate."* SIGIR 2018.

---

## 3. MMOE [#_3-mmoe]

为克服硬参数共享在低相关任务上的冲突，**MMoE（Multi-gate Mixture-of-Experts）** 将共享底层拆分为 $$K$$ 个并行的专家子网络 $$\{f_i(x)\}_{i = 1}^K$$，并为第 $$t$$ 个任务配备专属的线性 Softmax 门控网络 $$g^t(x) = \text{Softmax}(W_g^t x)$$，按样本动态加权组合各专家输出后送入对应任务塔：

$$
h^t(x) = \sum_{i = 1}^{K} g^t_i(x) f_i(x)
$$

```python
from torch_rechub.models.multi_task import MMOE

model = MMOE(
    features=common_features,
    task_types=["classification", "regression"],
    n_expert=8,
    expert_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
    ],
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 共享输入特征列表 | 必填 |
| `task_types` | `list[str]` | 任务类型列表（`"classification"` 或 `"regression"`） | 必填 |
| `n_expert` | `int` | 并行专家子网络数量 $$K$$ | 必填 |
| `expert_params` | `dict` | 每个专家网络的 MLP 参数 | 必填 |
| `tower_params_list` | `list[dict]` | 各任务顶层塔的 MLP 参数列表 | 必填 |

**论文**：Ma, Jiaqi, et al. *"Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts."* KDD 2018.

---

## 4. PLE [#_4-ple]

在 MMoE 中，所有专家对全部任务完全开放共享，复杂场景下仍会出现某任务指标上升而另一任务受损的**跷跷板效应（Seesaw Phenomenon）**。**PLE（Progressive Layered Extraction）** 构建了显式分离**任务专属专家（Task-specific Experts）**与**任务共享专家（Shared Experts）**的 **CGC（Customized Gate Control）** 模块，并支持多层渐进堆叠：
- 在每层 CGC 中，特定任务的门控仅融合**自身专属专家**与**共享专家**的输出，不直接读取其他任务的专属专家；
- 非末层的共享门控则融合当层全部专家输出，向上一层继续传递跨任务共性表征。

```python
from torch_rechub.models.multi_task import PLE

model = PLE(
    features=common_features,
    task_types=["classification", "regression"],
    n_level=2,             # 堆叠 2 层 CGC 提取网络；设为 1 即退化为单层 CGC
    n_expert_specific=4,   # 每层每个任务的专属专家数量
    n_expert_shared=4,     # 每层的跨任务共享专家数量
    expert_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
    ],
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 共享输入特征列表 | 必填 |
| `task_types` | `list[str]` | 任务类型列表 | 必填 |
| `n_level` | `int` | CGC 渐进提取层的堆叠层数 | 必填 |
| `n_expert_specific` | `int` | 每层为单个任务分配的专属专家数 | 必填 |
| `n_expert_shared` | `int` | 每层所有任务共用的共享专家数 | 必填 |
| `expert_params` | `dict` | 专家子网络 MLP 参数 | 必填 |
| `tower_params_list` | `list[dict]` | 各任务顶层塔 MLP 参数列表 | 必填 |

**论文**：Tang, Hongyan, et al. *"Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations."* RecSys 2020.

---

## 5. AITM [#_5-aitm]

当多个二分类目标满足严格的业务先后因果顺序（如广告投放中的“曝光 → 点击 → 表单提交 → 付费转化”）时，后置稀疏阶段高度依赖前置阶段传递的表征信息。**AITM（Adaptive Information Transfer Multi-task）** 按任务排列顺序从第 $$t-1$$ 阶段向第 $$t$$ 阶段建立门控映射与缩放点积自注意力模块（**AIT Module**），自适应决定从上一转化环节继承多少有效信息。

:::info[任务排列与类型约束]
`AITM` 所有子任务固定为二分类（前向直接经 `torch.sigmoid` 输出概率），且信息严格沿 `0 -> 1 -> ... -> n_task - 1` 单向传递。准备标签矩阵 `ys` 时，务必按**业务漏斗从浅到深**的顺序（如 `[click_label, cart_label, pay_label]`）排列各列，并为 `MTLTrainer` 传入等长的 `["classification", ...]`。
:::

```python
from torch_rechub.models.multi_task import AITM

model = AITM(
    features=common_features,
    n_task=2,  # 例如第 0 列为点击，第 1 列为转化
    bottom_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
    ],
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 共享 Embedding 的输入特征列表 | 必填 |
| `n_task` | `int` | 有序二分类任务的数量 | 必填 |
| `bottom_params` | `dict` | 每个任务独立底层网络的 MLP 参数 | 必填 |
| `tower_params_list` | `list[dict]` | 各任务顶层预测塔的 MLP 参数列表 | 必填 |

**论文**：Xi, Dongbo, et al. *"Modeling the Sequential Dependence among Audience Multi-step Conversions with Multi-task Learning in Targeted Display Advertising."* KDD 2021.

---

## 多任务训练与验证核对要点

1. **严格核对标签列序与打印指标名称**：
   `MTLTrainer.evaluate()` 返回一个长度为 `n_task` 的分数列表，下标与 `ys` 列顺序严格对应。例如在 Ali-CCP 数据集中若按 `[cvr_label, ctr_label]` 喂入数据，则 `scores[0]` 是 CVR 的 AUC、`scores[1]` 是 CTR 的 AUC，切勿在日志打印时将顺序颠倒。
2. **动态平衡多任务损失与梯度**：
   当点击与转化样本正例率相差数十倍、或分类交叉熵与回归 MSE 损失量级悬殊时，可在非 `ESMM` 模型上设置 `adaptive_params={"method": "uwl"}` 来学习任务权重（详见[训练与评估：MTLTrainer](/torch-rechub/zh/core/evaluation#_3-mtltrainer-多任务联合学习)），并在同一验证集上逐任务对比各项指标变化。
