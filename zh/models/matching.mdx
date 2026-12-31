---
title: "召回模型（Matching / Retrieval）"
description: "Torch-RecHub 双塔匹配、多兴趣动态路由与序列会话召回模型原理、参数签名与检索流程详解"
seo: {"title": "召回模型"}
sidebar: {"label": "召回模型"}
---

<a id="召回模型-matching-retrieval"></a>

召回处于推荐系统的第一阶段，负责从百万乃至亿级全量物品池中快速筛选出数百个与用户兴趣相关的候选集。为满足线上毫秒级低延迟要求，召回模型普遍采用**用户侧（User Tower）与物品侧（Item Tower）表征解耦**的设计：离线批量计算全库物品向量并写入 ANN 索引（Faiss / Annoy / Milvus），线上请求到来时仅运行一次用户塔得到查询向量，通过近似最近邻内积或余弦检索召回 Top-K 候选。

完整的序列构造、向量导出与检索评估闭环可参见[双塔候选召回教程](/torch-rechub/zh/tutorials/retrieval)及[召回模型训练与检索度量指南](/torch-rechub/zh/blog/match)。

---

## 召回模型全景与选型速查

Torch-RecHub 内置 13 种召回模型，均由 `MatchTrainer` 驱动训练，并支持通过 `model.mode = "user" | "item"` 分别提取单侧表征向量：

| 模型类 | 技术分类 | `MatchTrainer` 默认 `mode` | 用户表征形态 | 核心机制与适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| `DSSM` | 经典双塔 | `0`（Point-wise，亦支持 `in_batch_neg`） | 单向量 `(B, D)` | 两侧独立 MLP + L2 归一化余弦匹配，通用双塔基线 |
| `FM` | 轻量双塔 | `0`（Point-wise，亦支持 `in_batch_neg`） | 单向量 `(B, D)` | 双塔各自对字段 Embedding 求和并 L2 归一化，无 MLP 层，适合高吞吐轻量基线 |
| `FaceBookDSSM` | 双塔成对排序 | `1`（Pair-wise BPR） | 单向量 `(B, D)` | 同一样本输入一正一负物品共用物品塔，最大化正负得分差 |
| `YoutubeDNN` | 深度序列双塔 | `2`（List-wise Softmax） | 单向量 `(B, D)` | 历史序列池化拼接画像经 MLP 投影，与物品 Embedding 做温度缩放点积 |
| `YoutubeSBC` | 采样偏差校正双塔 | `2`（批内采样纠偏） | 单向量 `(B, D)` | 在批内负采样余弦得分上减去 $$\ln p_j$$ 校正热门物品过采样偏差 |
| `MIND` | 多兴趣动态路由 | `2`（List-wise） | 多向量 `(B, K, D)` | 胶囊网络动态路由聚类出 $$K$$ 个兴趣胶囊，支持按历史长度自适应截断活跃胶囊数 |
| `ComiRecDR` | 可控多兴趣（路由） | `2`（List-wise） | 多向量 `(B, K, D)` | 双线性路由胶囊网络提取多兴趣表示，支持后续多样性可控重排 |
| `ComiRecSA` | 可控多兴趣（注意力） | `2`（List-wise） | 多向量 `(B, K, D)` | 多头自注意力权重矩阵并行聚合出 $$K$$ 组差异化兴趣向量，训练更轻量 |
| `SINE` | 稀疏概念多意图 | `2`（List-wise） | 单融合向量 `(B, D)` | 从全局概念原型池中为每个用户稀疏激活少量意图并自适应融合 |
| `GRU4Rec` | 循环序列召回 | `2`（List-wise） | 单向量 `(B, D)` | GRU 编码行为时序隐状态并与用户画像拼接，经 MLP 映射至物品向量空间 |
| `NARM` | 注意力会话召回 | `2`（List-wise） | 单向量 `(B, D)` | 联合 GRU 末态（全局意图）与历史各步局部注意力（当前主要意图） |
| `STAMP` | 短期记忆优先召回 | `2`（List-wise） | 单向量 `(B, D)` | 显式强化会话最后一次点击物品与全局历史记忆的交互权重 |
| `SASRec` | 自注意力序列召回 | `1`（正负序列）或 `2` + `in_batch_neg=True`（基准示例） | 单向量 `(B, D)` | 因果掩码自注意力（Causal Self-Attention）逐位置建模长短期序列依赖 |

---

## 一、经典双塔与采样纠偏模型 [#一、经典双塔与采样纠偏模型]

### 1. DSSM [#_1-dssm]

**DSSM（Deep Structured Semantic Model）** 将用户侧特征与物品侧特征分别输入两座独立的 MLP 塔，对两侧最后一层输出分别执行 **L2 归一化**以投射至单位超球面。

:::info[`temperature` 参数生效路径说明]
- **默认 Point-wise 模式**（`MatchTrainer(mode=0, in_batch_neg=False)`）：`DSSM.forward` 直接计算归一化双塔向量的余弦内积并经 `torch.sigmoid` 输出概率，此时**不进行温度缩放**。
- **批内负采样模式**（`MatchTrainer(mode=0, in_batch_neg=True)`）：训练器将模型切换至 `mode="in_batch"` 取出两侧单位向量，计算全批相似度矩阵并**除以 `model.temperature`** 后送入交叉熵损失，此时建议将 `temperature` 设为 `0.02 ~ 0.1` 以拉大梯度区分度。
:::

```python
from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.matching import DSSM

user_features = [
    SparseFeature("user_id", vocab_size=10000, embed_dim=32),
    DenseFeature("age", embed_dim=1),
]
item_features = [
    SparseFeature("item_id", vocab_size=100000, embed_dim=32),
    SparseFeature("category", vocab_size=1000, embed_dim=32),
]

model = DSSM(
    user_features=user_features,
    item_features=item_features,
    user_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "prelu"},
    item_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "prelu"},
    temperature=0.05,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | 用户塔输入特征列表 | 必填 |
| `item_features` | `list[Feature]` | 物品塔输入特征列表 | 必填 |
| `user_params` | `dict` | 用户塔 MLP 参数（最后一层维度需与 `item_params` 最后一层相等） | 必填 |
| `item_params` | `dict` | 物品塔 MLP 参数 | 必填 |
| `temperature` | `float` | 批内负采样交叉熵训练时的相似度缩放温度系数（需 `> 0`） | `1.0` |

**论文**：Huang, Po-Sen, et al. *"Learning Deep Structured Semantic Models for Web Search using Clickthrough Data."* CIKM 2013.

---

### 2. FaceBookDSSM [#_2-facebookdssm]

面向 **Pair-wise（成对排序）** 训练设计的双塔变体：单条训练样本同时携带一个正例物品与一个负采样物品，两者共享同一座物品塔权重，前向返回 `(pos_score, neg_score)`，配合 `MatchTrainer(mode=1)` 通过 `BPRLoss` 最大化正负样本得分间隔。

```python
from torch_rechub.models.matching import FaceBookDSSM

model = FaceBookDSSM(
    user_features=user_features,
    pos_item_features=pos_item_features,
    neg_item_features=neg_item_features,  # 通过 shared_with 与 pos_item_features 共用 Embedding 表
    user_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    item_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | 用户塔特征列表 | 必填 |
| `pos_item_features` | `list[Feature]` | 正样本物品特征列表 | 必填 |
| `neg_item_features` | `list[Feature]` | 负样本物品特征列表（各字段需通过 `shared_with` 指向对应正样本特征） | 必填 |
| `user_params` / `item_params` | `dict` | 用户塔 / 正负样本共用的物品塔 MLP 参数 | 必填 |

**论文**：Huang, Jui-Ting, et al. *"Embedding-based Retrieval in Facebook Search."* KDD 2020.

---

### 3. YoutubeDNN [#_3-youtubednn]

**YouTubeDNN** 将召回建模为候选集合上的多分类问题（**List-wise，`mode=2`**）：用户侧将画像特征与均值池化后的历史交互序列拼接，经多层 MLP 与 L2 归一化生成用户向量；物品侧直接查出正样本（位于第 0 列）及 $$K$$ 个负采样物品的 Embedding 并做 L2 归一化，点积除以 `temperature` 后经 Softmax 计算交叉熵。

:::warning[维度对齐与负样本序列配置]
1. 用户塔 MLP 最后一层输出维度 `user_params["dims"][-1]` **必须等于 `item_features` 的 `embed_dim`**。
2. `neg_item_feature` 必须使用 `pooling="concat"` 以保留 `(B, num_neg, embed_dim)` 形状，并通过 `shared_with` 指向正样本物品 ID 特征。
:::

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.matching import YoutubeDNN

user_features = [
    SparseFeature("user_id", vocab_size=10000, embed_dim=32),
    SequenceFeature("hist_item_id", vocab_size=100000, embed_dim=32,
                    pooling="mean", shared_with="item_id", padding_idx=0),
]
item_features = [SparseFeature("item_id", vocab_size=100000, embed_dim=32, padding_idx=0)]
neg_item_feature = [
    SequenceFeature("neg_items", vocab_size=100000, embed_dim=32,
                    pooling="concat", shared_with="item_id", padding_idx=0),
]

model = YoutubeDNN(
    user_features=user_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    user_params={"dims": [128, 64, 32], "dropout": 0.2},
    temperature=0.02,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | 用户画像与池化历史序列特征列表 | 必填 |
| `item_features` | `list[SparseFeature]` | 目标正样本物品 ID 特征 | 必填 |
| `neg_item_feature` | `list[SequenceFeature]` | 负样本 ID 序列（需设 `pooling="concat"` 并共享物品表） | 必填 |
| `user_params` | `dict` | 用户塔 MLP 参数，末层维度需等于物品 `embed_dim` | 必填 |
| `temperature` | `float` | 余弦相似度缩放温度系数 | `1.0` |

**论文**：Covington, Paul, Jay Adams, and Emre Sargin. *"Deep Neural Networks for YouTube Recommendations."* RecSys 2016.

---

### 4. YoutubeSBC [#_4-youtubesbc]

**YoutubeSBC（Sampling-Bias-Corrected Neural Modeling）** 用采样概率校正批内物品的余弦得分。设 $$p_j$$ 为物品 $$j$$ 的采样概率，本实现先减去 $$\ln p_j$$，再除以温度，即 $$s^c(u, v_j) = (s(u, v_j) - \ln p_j) / \tau$$。在 batch 的 `item_prob` 列提供每个正样本物品的采样概率。

```python
from torch_rechub.basic.features import DenseFeature
from torch_rechub.models.matching import YoutubeSBC

model = YoutubeSBC(
    user_features=user_features,
    item_features=item_features,
    sample_weight_feature=[DenseFeature("item_prob")],
    user_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    item_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    batch_size=256,  # 训练 DataLoader 需开启 drop_last=True 保持批大小恒定
    n_neg=3,
    temperature=0.05,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` / `item_features` | `list[Feature]` | 用户塔 / 物品塔特征列表 | 必填 |
| `sample_weight_feature` | `list[DenseFeature]` | 单列数值特征，取值为每行物品的采样概率 | 必填 |
| `user_params` / `item_params` | `dict` | 两侧 MLP 网络参数 | 必填 |
| `batch_size` | `int` | 固定训练批大小（需与训练 `DataLoader` 一致） | 必填 |
| `n_neg` | `int` | 每个样本在同批次内循环抽取的负样本数（需 `< batch_size`） | `3` |
| `temperature` | `float` | 相似度温度缩放系数 | `1.0` |

**论文**：Yi, Xinyang, et al. *"Sampling-bias-corrected Neural Modeling for Large Corpus Item Recommendations."* RecSys 2019.

---

### 5. FM [#_5-fm]

**双塔 FM（DeepMatch 召回变体）** 不设置全连接隐藏层，而是在用户塔和物品塔内部分别将各离散字段（及均值/求和池化后的历史序列）的 Embedding 直接求和并执行 **L2 归一化**，通过单位向量余弦相似度刻画用户侧字段集合与物品侧字段集合的二阶跨塔内积交互：

$$
\hat{y} = \sigma\left(\left\langle \text{L2Norm}\left(\sum_{a \in U} v_a\right),\; \text{L2Norm}\left(\sum_{b \in I} v_b\right) \right\rangle\right)
$$

与 `DSSM` 一致，默认 Point-wise 前向直接输出 $$\sigma(\langle u, v \rangle)$$ 而不做温度缩放；开启 `MatchTrainer(..., in_batch_neg=True)` 批内对比训练时，全批余弦相似度矩阵会除以 `temperature`（默认 `0.05`）再送入交叉熵损失。两侧所有输入特征须为相同 `embed_dim` 的 `SparseFeature` 或 `pooling in ("mean", "sum")` 的 `SequenceFeature`。

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.matching import FM

user_features = [
    SparseFeature("user_id", vocab_size=10000, embed_dim=32),
    SequenceFeature("hist_item_id", vocab_size=100000, embed_dim=32,
                    pooling="mean", shared_with="item_id", padding_idx=0),
]
item_features = [
    SparseFeature("item_id", vocab_size=100000, embed_dim=32, padding_idx=0),
    SparseFeature("category", vocab_size=1000, embed_dim=32, padding_idx=0),
]

model = FM(
    user_features=user_features,
    item_features=item_features,
    temperature=0.05,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | 用户侧 `SparseFeature` 或 `mean`/`sum` 池化 `SequenceFeature` 列表 | 必填 |
| `item_features` | `list[Feature]` | 物品侧特征列表，所有特征 `embed_dim` 须与 `user_features` 一致 | 必填 |
| `temperature` | `float` | 批内负采样交叉熵训练时的余弦相似度温度缩放系数（需 `> 0`） | `0.05` |

**论文与参考实现**：Rendle, Steffen. *"Factorization Machines."* ICDM 2010（双塔召回结构对齐 DeepMatch `FM`）。

---

## 二、多兴趣动态路由召回模型 [#二、多兴趣动态路由召回模型]

单一用户向量难以同时表征跨度较大的多元兴趣。`MIND`、`ComiRecDR` 与 `ComiRecSA` 在用户塔输出形状为 **`(batch_size, interest_num, embed_dim)`** 的 $$K$$ 个正交/差异化兴趣向量：
- **训练阶段**：利用标签感知注意力（Label-aware Hard Selection）自动选出与当前目标正样本内积最大的一个兴趣胶囊参与损失更新；
- **在线检索阶段**：分别用 $$K$$ 个兴趣向量查询物品 ANN 索引，再按相似度归并去重得到多样化候选集。

### 6. MIND [#_6-mind]

**MIND** 引入胶囊网络（**Dynamic Routing Capsule Network**）将历史行为序列聚类为 `interest_num` 个高层兴趣胶囊，并支持开启论文提出的动态胶囊数量启发式规则 $$K'_u = \max(1, \min(K, \lfloor \log_2 |I_u| \rfloor))$$，避免行为稀疏的新用户产生冗余噪声胶囊。

```python
from torch_rechub.models.matching import MIND

model = MIND(
    user_features=user_features,          # 非序列用户静态特征
    history_features=history_features,    # pooling="concat" 的历史物品序列
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    max_length=50,
    temperature=0.02,
    interest_num=4,
    dynamic_interest=False,               # 设为 True 时按用户有效历史长度动态截断胶囊数
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | 用户静态画像特征列表 | 必填 |
| `history_features` | `list[SequenceFeature]` | `pooling="concat"` 的历史物品序列特征 | 必填 |
| `item_features` | `list[SparseFeature]` | 目标正样本物品特征 | 必填 |
| `neg_item_feature` | `list[SequenceFeature]` | `pooling="concat"` 的负采样物品序列 | 必填 |
| `max_length` | `int` | 输入历史序列的定长 Padding 长度 | 必填 |
| `temperature` | `float` | 温度缩放系数 | `1.0` |
| `interest_num` | `int` | 最大兴趣胶囊数量 $$K$$ | `4` |
| `dynamic_interest` | `bool` | 是否按历史长度自动屏蔽多余胶囊（推理时可通过 `model.active_interest_mask(x)` 获取有效胶囊布尔掩码） | `False` |

**论文**：Li, Chao, et al. *"Multi-Interest Network with Dynamic Routing for Recommendation at Tmall."* CIKM 2019.

---

### 7. ComiRecDR 与 ComiRecSA [#_7-comirecdr-与-comirecsa]

**ComiRec** 框架提供了两种多兴趣抽取器实现：
- **`ComiRecDR`**：采用双线性映射的动态路由胶囊网络聚类多兴趣；
- **`ComiRecSA`**：采用轻量化的多头自注意力矩阵直接从历史序列提取 `interest_num` 组注意力池化表示，无需迭代路由，训练吞吐更高。

```python
from torch_rechub.models.matching import ComirecDR, ComirecSA

dr_model = ComirecDR(
    user_features=user_features,
    history_features=history_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    max_length=50,
    interest_num=4,
    temperature=0.02,
)

sa_model = ComirecSA(
    user_features=user_features,
    history_features=history_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    interest_num=4,
    temperature=0.02,
)
```

| 参数 | 适用类 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` / `history_features` / `item_features` / `neg_item_feature` | 两者共用 | 与 `MIND` 输入约定一致 | 必填 |
| `max_length` | 仅 `ComirecDR` | 历史序列固定长度 | 必填 |
| `interest_num` | 两者共用 | 提取的用户兴趣向量个数 $$K$$ | `4` |
| `temperature` | 两者共用 | 相似度缩放温度系数 | `1.0` |

**论文**：Cen, Yukuo, et al. *"Controllable Multi-Interest Framework for Recommendation."* KDD 2020.

---

### 8. SINE [#_8-sine]

**SINE（Sparse Interest Network）** 维护一个全站共享的宏观概念原型池（大小 `num_concept`），针对每个用户的行为序列稀疏激活 Top-`num_intention` 个概念原型，再通过意图注意力分配机制聚合为单一融合用户向量 `(B, embedding_dim)`，兼顾多兴趣表达力与单向量 ANN 检索的高效性。

```python
from torch_rechub.models.matching import SINE

model = SINE(
    history_features=["hist_item_id"],
    item_features=["item_id"],
    neg_item_features=["neg_items"],
    num_items=100000,   # 包含 Padding=0 的物品词表总容量
    embedding_dim=32,
    hidden_dim=64,
    num_concept=100,    # 全局概念原型总数
    num_intention=4,    # 每个用户稀疏激活的意图原型数
    seq_max_len=50,
    num_heads=4,
    temperature=0.05,
)
```

**论文**：Tan, Qiaoyu, et al. *"Sparse-Interest Network for Sequential Recommendation."* WSDM 2021.

---

## 三、序列会话召回模型 [#三、序列会话召回模型]

以下四个模型专注挖掘用户交互序列的**先后次序与长短期意图切换**，输出单向量用户表征 `(B, D)`：

### 9. GRU4Rec [#_9-gru4rec]

将 `pooling="concat"` 的历史物品序列输入 `GRU` 提取末步隐状态，与用户静态特征拼接后经 MLP 映射至物品 Embedding 维度，配合 `MatchTrainer(mode=2)` 训练：

```python
from torch_rechub.models.matching import GRU4Rec

model = GRU4Rec(
    user_features=user_features,
    history_features=history_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    user_params={"dims": [128, 64, 32], "dropout": 0.2},  # 末层维度需等于物品 embed_dim
    temperature=0.02,
)
```

**论文**：Hidasi, Balázs, et al. *"Session-based Recommendations with Recurrent Neural Networks."* ICLR 2016.

---

### 10. NARM 与 11. STAMP [#_10-narm-与-11-stamp]

`NARM` 与 `STAMP` 均为经典的纯会话推荐（Session-based Recommendation）模型，默认对全物品词表计算得分（训练标签直接为目标物品 ID），传入可选 `item_feature` 时亦支持双塔独立导出与批内负采样：

- **`NARM`**：将 GRU 最后一步隐状态（全局序列编码器）与历史各步关于末步隐状态的注意力加权和（局部编码器）拼接，双线性投影至物品空间。
- **`STAMP`**：计算全会话均值记忆 $$m_s$$ 与**最后一次点击物品 $$x_t$$**，通过短期注意力优先机制生成增强记忆 $$m_a$$，经双分支三线性交互捕捉即时意图突变。

```python
from torch_rechub.models.matching import NARM, STAMP

narm_model = NARM(
    item_history_feature=hist_seq_fea,  # SequenceFeature，0 为 Padding
    hidden_dim=64,
    emb_dropout_p=0.2,
    session_rep_dropout_p=0.2,
    item_feature=target_item_fea,       # 可选：开启独立 item_tower 或批内负采样时传入
)

stamp_model = STAMP(
    item_history_feature=hist_seq_fea,
    weight_std=0.05,
    emb_std=0.1,
    item_feature=target_item_fea,
)
```

**论文**：
- Li, Jing, et al. *"Neural Attentive Session-based Recommendation."* CIKM 2017.
- Liu, Qiao, et al. *"STAMP: Short-Term Attention/Memory Priority Model for Session-based Recommendation."* KDD 2018.

---

### 12. SASRec [#_12-sasrec]

**SASRec（Self-Attentive Sequential Recommendation）** 采用带可学习位置编码与因果下三角掩码（Causal Mask）的多层单向自注意力模块建模用户序列：
- 逐位置训练时，`features` 按顺序传入历史、正样本、负样本三个 `SequenceFeature`，均使用 `pooling="concat"`。保留默认的 `item_feature=None`，用 `MatchTrainer(mode=1)` 对成对得分计算 BPR 损失。
- 批内采样时，每行提供一段历史和一个正物品。仓库的 [MovieLens 基准](/torch-rechub/zh/tools/benchmark) 使用 `SASRec(features=[seq_feature], item_feature=item_fea)` 和 `MatchTrainer(mode=2, in_batch_neg=True)`。

```python
from torch_rechub.basic.features import SequenceFeature
from torch_rechub.models.matching import SASRec

seq_feature = SequenceFeature("seq", vocab_size=100000, embed_dim=32, pooling="concat", padding_idx=0)
pos_feature = SequenceFeature("pos", vocab_size=100000, embed_dim=32, pooling="concat", shared_with="seq")
neg_feature = SequenceFeature("neg", vocab_size=100000, embed_dim=32, pooling="concat", shared_with="seq")
model = SASRec(
    features=[seq_feature, pos_feature, neg_feature],
    max_len=50,
    dropout_rate=0.2,
    num_blocks=2,
    num_heads=2,              # 需整除特征的 embed_dim
)
```

**论文**：Kang, Wang-Cheng, and Julian McAuley. *"Self-Attentive Sequential Recommendation."* ICDM 2018.

---

## 离线建库与 Top-K 评估要点

1. **保存行号到原始物品 ID 的映射表**：
   `trainer.inference_embedding(..., mode="item")` 输出矩阵的第 $$i$$ 行严格对应 `item_dataloader` 输入表的第 $$i$$ 行。构建 Faiss / Annoy 索引时，务必同步保存该顺序下的原始业务 `item_id` 数组，检索返回索引行号后据此还原真实物品 ID（完整代码见[端到端推理与检索校验](/torch-rechub/zh/serving/demo)）。
2. **多兴趣模型的候选聚合**：
   `MIND`、`ComiRecDR` 与 `ComiRecSA` 为每个用户输出 $$K$$ 个兴趣向量；在线检索时对每个兴趣分别召回候选，对重复命中的同一物品通常取**最大相似度得分**（Max-Pooling over Interests）后取全局 Top-K。
