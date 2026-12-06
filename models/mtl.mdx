---
title: "Multi-Task Learning Models"
description: "Architectures and practical use of SharedBottom, ESMM, MMoE, PLE, and AITM in Torch-RecHub"
seo: {"title": "Multi-Task Models"}
sidebar: {"label": "Multi-Task Models"}
---

<a id="multi-task-learning-models"></a>

A single impression in a recommender or advertising system often has several outcomes. An e-commerce site may track **click-through rate (CTR) and conversion rate (CVR)**; a short-video service may track **qualified views, likes, shares, and watch time**. Multi-task learning (MTL) shares lower-level feature representations and trains multiple task towers jointly. A task with abundant labels, such as clicks, can help a sparse task, such as purchases, during cold start. One forward pass produces all the scores, reducing the compute cost of serving them.

The [multi-task learning tutorial](/torch-rechub/tutorials/pipeline) covers the complete Ali-CCP data preparation and training workflow.

---

## Choosing a multi-task model

Torch-RecHub includes five widely used production architectures, all trained with `MTLTrainer`.

| Model | Architecture | What it addresses | Supported tasks | Output shape |
| :--- | :--- | :--- | :--- | :--- |
| `SharedBottom` | Shared bottom MLP and independent task towers | Reduces the parameter count and lets a primary task help sparse tasks generalize | Any combination of `"classification"` and `"regression"` | `(B, T)` |
| `MMOE` | Parallel expert networks and a separate softmax gate per task | Reduces gradient conflicts and negative transfer when tasks are weakly correlated | Any combination of `"classification"` and `"regression"` | `(B, T)` |
| `PLE` | Task-specific and shared experts with multiple progressive extraction layers (CGC) | Addresses the **seesaw effect**, where gains on one task come at another task's expense | Any combination of `"classification"` and `"regression"` | `(B, T)` |
| `ESMM` | Shared embeddings and the product of CTR and CVR tower probabilities | Addresses **sample selection bias (SSB)** and data sparsity (DS) in post-click CVR estimation | Three binary outputs in the order `[cvr, ctr, ctcvr]` | `(B, 3)` |
| `AITM` | Independent bottom networks and gated attention transfer between stages | Models dependencies in a strictly ordered funnel such as click → add to cart → purchase | $$T$$ ordered binary classification tasks | `(B, T)` |

---

## 1. SharedBottom [#_1-sharedbottom]

**SharedBottom** uses **hard parameter sharing**. Every task uses the same `EmbeddingLayer` and `bottom_mlp`. The resulting shared hidden vector feeds an independent top network (task tower) for each prediction.

- **When to use it.** Its simple implementation makes it a useful first baseline. Strongly positively correlated tasks can improve one another's generalization. With conflicting objectives, a dominant task's gradients can pull the shared bottom toward that task and cause negative transfer.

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

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Input features shared by all tasks | Required |
| `task_types` | `list[str]` | Task types in label-column order. Each entry is `"classification"` or `"regression"`. | Required |
| `bottom_params` | `dict` | MLP parameters for the shared bottom | Required |
| `tower_params_list` | `list[dict]` | MLP parameters for the individual task towers. The list length must equal `len(task_types)`. | Required |

---

## 2. ESMM [#_2-esmm]

Conventional CVR models train on **clicked impressions** and score **all impressions** when serving. This introduces **sample selection bias (SSB)** and leaves very few positive post-click examples (**data sparsity, DS**).

**ESMM (Entire Space Multi-Task Model)** uses the probability product rule to relate click-through probability (pCTR), post-click conversion probability (pCVR), and the probability of both a click and a conversion (pCTCVR):

$$
\underbrace{p(y=1, z=1 \mid x)}_{\text{pCTCVR}} = \underbrace{p(y=1 \mid x)}_{\text{pCTR}} \times \underbrace{p(z=1 \mid y=1, x)}_{\text{pCVR}}
$$

Training uses cross-entropy for **CTR** and **CTCVR**, both of which have unbiased labels across **all impressions**. The CVR tower receives indirect supervision over the full sample space and shares its embedding table with the CTR tower.

:::warning[ESMM label order and feature dimensions]
1. **Outputs and labels follow the order `[cvr, ctr, ctcvr]`.** `ESMM.forward` returns a `(B, 3)` tensor. Assemble the `ys` matrix passed to `MTLTrainer` as `[cvr_label, ctr_label, ctcvr_label]`, where `ctcvr_label = ctr_label * cvr_label`, and set `task_types` to `["classification", "classification", "classification"]`. `MTLTrainer` detects `ESMM` and backpropagates the sum of the losses for the last two columns (`ctr` and `ctcvr`).
2. **Input dimensions.** Sparse and pooled sequence features within `user_features` must have the same `embed_dim`. The same rule applies within `item_features`.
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

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[SparseFeature \| SequenceFeature]` | User-side features with equal `embed_dim` within the list | Required |
| `item_features` | `list[SparseFeature \| SequenceFeature]` | Item-side features with equal `embed_dim` within the list | Required |
| `cvr_params` | `dict` | MLP parameters for the CVR tower | Required |
| `ctr_params` | `dict` | MLP parameters for the CTR tower | Required |

**Paper:** Ma, Xiao, et al. *"Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate."* SIGIR 2018.

---

## 3. MMOE [#_3-mmoe]

**MMoE (Multi-gate Mixture-of-Experts)** replaces the shared bottom with $$K$$ parallel expert networks $$\{f_i(x)\}_{i = 1}^K$$ to address conflicts between weakly related tasks. Task $$t$$ has its own linear softmax gate $$g^t(x) = \text{Softmax}(W_g^t x)$$. The gate weights the experts for each example and sends the weighted combination to the task tower:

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

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Shared input features | Required |
| `task_types` | `list[str]` | List of task types (`"classification"` or `"regression"`) | Required |
| `n_expert` | `int` | Number of parallel expert networks $$K$$ | Required |
| `expert_params` | `dict` | MLP parameters for each expert network | Required |
| `tower_params_list` | `list[dict]` | MLP parameters for each task tower | Required |

**Paper:** Ma, Jiaqi, et al. *"Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts."* KDD 2018.

---

## 4. PLE [#_4-ple]

In MMoE, all tasks can use all experts. In complex settings, one task's metric can still rise while another's falls, the **seesaw effect**. **PLE (Progressive Layered Extraction)** stacks **CGC (Customized Gate Control)** modules that explicitly separate **task-specific experts** from **shared experts**.
- Each task gate combines the outputs of its own experts and the shared experts. The other tasks' dedicated experts are outside that gate.
- At all but the final layer, a shared gate combines all expert outputs and passes a representation of what the tasks have in common to the next layer.

```python
from torch_rechub.models.multi_task import PLE

model = PLE(
    features=common_features,
    task_types=["classification", "regression"],
    n_level=2,             # Stack two CGC extraction layers. Set to 1 for a single CGC layer.
    n_expert_specific=4,   # Task-specific experts per task per layer
    n_expert_shared=4,     # Experts shared across tasks per layer
    expert_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
    ],
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Shared input features | Required |
| `task_types` | `list[str]` | List of task types | Required |
| `n_level` | `int` | Number of stacked CGC extraction layers | Required |
| `n_expert_specific` | `int` | Task-specific experts per task at each layer | Required |
| `n_expert_shared` | `int` | Experts shared by all tasks at each layer | Required |
| `expert_params` | `dict` | MLP parameters for the expert networks | Required |
| `tower_params_list` | `list[dict]` | MLP parameters for the task towers | Required |

**Paper:** Tang, Hongyan, et al. *"Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations."* RecSys 2020.

---

## 5. AITM [#_5-aitm]

When binary objectives follow a strict business sequence, such as impression → click → form submission → paid conversion in advertising, later, sparse stages depend on representations passed from earlier stages. **AITM (Adaptive Information Transfer Multi-task)** connects stage $$t-1$$ to stage $$t$$ in task order. Its **AIT module** uses gated mappings and scaled dot-product self-attention to learn how much information to carry over from the preceding conversion stage.

:::info[Task order and task types]
Every `AITM` task is binary. The forward pass uses `torch.sigmoid` to return probabilities, and information flows only in the direction `0 -> 1 -> ... -> n_task - 1`. Arrange the columns of the label matrix `ys` **in funnel order**, for example `[click_label, cart_label, pay_label]`, and pass a matching-length `["classification", ...]` list to `MTLTrainer`.
:::

```python
from torch_rechub.models.multi_task import AITM

model = AITM(
    features=common_features,
    n_task=2,  # For example, column 0 is click and column 1 is conversion
    bottom_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    tower_params_list=[
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
        {"dims": [64, 32], "dropout": 0.2, "activation": "relu"},
    ],
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Input features that share embeddings | Required |
| `n_task` | `int` | Number of ordered binary classification tasks | Required |
| `bottom_params` | `dict` | MLP parameters for each task's independent bottom network | Required |
| `tower_params_list` | `list[dict]` | MLP parameters for each task's prediction tower | Required |

**Paper:** Xi, Dongbo, et al. *"Modeling the Sequential Dependence among Audience Multi-step Conversions with Multi-task Learning in Targeted Display Advertising."* KDD 2021.

---

## Checking multi-task training and validation

1. **Match metric names to label-column order.**
   `MTLTrainer.evaluate()` returns a list of `n_task` scores in the same order as the columns in `ys`. For example, if you supply `[cvr_label, ctr_label]` in Ali-CCP, `scores[0]` is the AUC for the CVR label and `scores[1]` is the CTR AUC. Keep the same order in the logs.
2. **Balance task losses and gradients during training.**
   Click and conversion rates can differ by a factor of ten or more, and classification cross-entropy and regression MSE can be on very different scales. On models other than `ESMM`, set `adaptive_params={"method": "uwl"}` to learn task weights. Compare the metrics for each task on the same validation set. See [Training and evaluation: MTLTrainer](/torch-rechub/core/evaluation#_3-mtltrainer-for-multi-task-learning).
