---
title: "排序模型（Ranking / CTR）"
description: "Torch-RecHub 点击率预估与精排模型原理、参数签名与工程约束详解"
seo: {"title": "排序模型"}
sidebar: {"label": "排序模型"}
---

<a id="排序模型-ranking-ctr"></a>

排序模型（精排 / CTR 预估）处于推荐链路的后端，负责对召回阶段筛选出的候选集合进行逐一打分。给定一条包含**用户画像、候选物品属性、上下文环境及历史行为序列**的样本字典 `x_dict`，模型输出形状为 `(batch_size,)` 的点击或转化概率（`DIEN` 额外返回序列辅助损失），线上服务据此对候选物品重排。

如需运行完整的数据预处理与训练闭环，可先阅读[快速上手](/torch-rechub/zh/guide/quick_start)与[排序模型教程](/torch-rechub/zh/tutorials/ctr)；本页聚焦各模型的**核心机制、构造函数签名与工程约束**。

---

## 模型全景与选型速查

Torch-RecHub 内置 19 种主流排序模型，按核心建模重点可分为**特征交叉（Feature Interaction）**与**用户行为序列建模（Sequential Behavior Modeling）**两大脉络：

| 模型类 | 技术脉络 | 核心机制 | 关键输入约束 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `WideDeep` | 特征交叉 | 一阶线性记忆（LR） + 高阶隐式交叉（MLP） | Wide 和 Deep 分别展平拼接特征 | 具备手工交叉特征或高基数 ID 的基础 CTR 基线 |
| `FNN` | 特征交叉 | 串行特征 Embedding（支持 FM 预训练初始化）+ `tanh` MLP | 支持稀疏、稠密及 `mean`/`sum` 池化序列特征 | 理解深度 CTR 演进起点或复用预训练 FM 隐向量 |
| `PNN` | 特征交叉 | 展平 Embedding 与上三角两两字段内积拼接输入 MLP（IPNN） | 至少 2 个等维稀疏特征；`dense_features` 仅传连续特征 | 强化字段间显式二阶内积信号的无人工交叉基线 |
| `DeepFM` | 特征交叉 | 二阶 FM 内积 + MLP 共享稀疏 Embedding | `fm_features` 内各特征 `embed_dim` 必须一致 | 无需人工特征工程的通用强基线 |
| `NFM` | 特征交叉 | 一阶线性项 + 二阶 Bi-Interaction 池化经 BN/Dropout 送入 MLP | 至少 2 个等维稀疏特征；`dense_features` 仅传连续特征 | 用单向量池化压缩二阶交叉后再做深层非线性变换 |
| `xDeepFM` | 特征交叉 | 一阶线性项 + 向量级显式高阶交互（CIN）+ 并联 MLP | `sparse_features` 须等维；`split_half=True` 时非末层通道 `>= 2` | 需要字段向量级有界高阶显式交叉的表格精排 |
| `AFM` | 特征交叉 | 对二阶逐元素乘积交互项引入注意力加权 | `fm_features` 仅含等维稀疏特征，且与 `embed_dim` 一致 | 字段数量适中、需增强二阶交互可解释性 |
| `DeepFFM` / `FatDeepFFM` | 特征交叉 | 域感知二阶交互（FFM）+ CENet 字段注意力（FAT） | `cross_features` 词表需设为 `原词表大小 × 字段数` | 多类别字段精细交互（需注意显存开销） |
| `FiBiNet` | 特征交叉 | SENET 字段重要性动态重标定 + 双线性特征交互 | `features` 需为等维且独立的 `SparseFeature` | 噪声字段较多、需区分字段间非对称交互强度 |
| `DCN` | 特征交叉 | 向量级显式有界阶多项式交叉（CrossNet） + MLP | 支持任意维度的稠密与稀疏特征展平拼接 | 参数量极省的显式高阶交叉基线 |
| `DCNv2` | 特征交叉 | 矩阵级显式交叉 + 低秩专家混合（MoE） | 支持 `"parallel"` / `"stacked"` / `"crossnet_only"` | 工业级大规模表格与稀疏特征精排主力模型 |
| `EDCN` | 特征交叉 | Cross 与 Deep 逐层桥接互融 + 字段级软门控调节 | 内部自动将各层 MLP 宽度对齐至输入总维度 | 缓解并行双分支信息割裂的深层交叉场景 |
| `AutoInt` | 特征交叉 | 多头残差自注意力自动学习任意高阶特征组合 | 至少含 1 个稀疏特征，且所有稀疏特征 `embed_dim` 一致 | 关注高阶组合表征学习与注意力权重分析 |
| `NCF` | 协同过滤与交叉 | 独立 Embedding 表的广义矩阵分解（GMF）与 MLP 双路融合（NeuMF） | `user_features` 与 `item_features` 拼接总维度须相等 | 用户—物品隐式反馈协同过滤打分基线 |
| `MLR` | 分片线性混合 | Softmax 区域门控对多组独立逻辑回归专家预测做凸组合（LS-PLM） | 支持稀疏、稠密与池化序列特征，`region_num >= 1` | 无需深层 MLP 的超大规模高维稀疏分片线性建模 |
| `DIN` | 序列建模 | 基于候选物品的目标注意力（Target Attention）+ Dice | `history_features` 与 `target_features` 按位严格对齐 | 用户兴趣多元、具备中短期历史点击序列 |
| `DIEN` | 序列建模 | GRU 兴趣抽取（含正负序列辅助损失）+ AUGRU 兴趣演化 | `CTRTrainer` 需设 `loss_mode=False`；需提供负采样历史 | 用户兴趣随时间明显漂移的电商/内容推荐 |
| `BST` | 序列建模 | 位置编码 + Transformer Encoder 联合建模历史与目标 | 历史总维度等于目标总维度且可被 `nhead` 整除 | 捕获行为序列内部长距离依赖与共现模式 |

---

## 统一训练入口与批内负采样

所有排序模型均通过 `CTRTrainer` 训练，默认使用二元交叉熵（`BCELoss`）拟合真实曝光下的 `0/1` 点击标签。

当训练数据仅包含正向交互记录，或希望利用同批次其他用户的正向物品增强负例多样性时，可在 `CTRTrainer` 中开启**批内负采样（In-batch Negative Sampling）**：

```python
from torch_rechub.trainers import CTRTrainer

trainer = CTRTrainer(
    model,
    in_batch_neg=True,
    item_features=["item_id", "cate_id"],  # 指定随候选物品整体替换的字段列表
    in_batch_neg_ratio=3,                  # 每个正样本配对的批内负样本数，None 表示使用同批全部其他正例
    sampler_seed=2022,
)
```

**采样机制说明：**
1. 训练器先筛选出当前 batch 内 `label == 1` 的正样本行，固定每行的用户画像、历史行为序列与上下文列不变，将其他正样本行的 `item_features` **成组替换**进来构造负样本（`label = 0`）。
2. **字段完整性要求**：`item_features`（支持传入特征名字符串或 `Feature` 实例）必须包含物品 ID 及其全部从属属性（如类目 `cate_id`、品牌 `brand_id`），否则会出现“物品 ID 已替换但类目仍属于原物品”的特征穿越。若样本中含有“用户近 7 天在该类目下的点击次数”等预计算交叉特征，批内采样不会自动重算此类字段。
3. **评估准则**：批内构造的负例仅用于训练阶段优化排序间隔；验证集与测试集仍应使用真实曝光日志计算 AUC 与 LogLoss。

---

## 一、特征交叉排序模型 [#一、特征交叉排序模型]

以下示例假定已定义好连续特征列表 `dense_features` 与等维稀疏特征列表 `sparse_features`：

```python
from torch_rechub.basic.features import DenseFeature, SparseFeature

dense_features = [DenseFeature("age", embed_dim=1), DenseFeature("income", embed_dim=1)]
sparse_features = [
    SparseFeature("city", vocab_size=100, embed_dim=16),
    SparseFeature("gender", vocab_size=3, embed_dim=16),
]
```

### 1. WideDeep [#_1-widedeep]

**Wide & Deep** 将单层线性模型（Wide 分支，负责**记忆**高频共现特征组合）与前馈神经网络（Deep 分支，基于低维稠密 Embedding **泛化**未见过的特征组合）并联，两侧 logits 相加后经 Sigmoid 输出点击概率：

$$
\hat{y} = \sigma\left(w_{\text{wide}}^\top x_{\text{wide}} + b + f_{\text{MLP}}(e_{\text{deep}})\right)
$$

两个分支共用的稀疏特征在底层 `EmbeddingLayer` 中共享同一张 Embedding 表。

```python
from torch_rechub.models.ranking import WideDeep

model = WideDeep(
    wide_features=sparse_features,
    deep_features=sparse_features + dense_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `wide_features` | `list[Feature]` | 输入线性层（LR）的特征列表 | 必填 |
| `deep_features` | `list[Feature]` | 输入深度网络（MLP）的特征列表 | 必填 |
| `mlp_params` | `dict` | MLP 配置字典，支持 `dims`、`dropout`、`activation` 等 | 必填 |

**论文**：Cheng, Heng-Tze, et al. *"Wide & Deep Learning for Recommender Systems."* DLRS 2016.

---

### 2. DeepFM [#_2-deepfm]

**DeepFM** 用因子分解机（FM）替代 Wide & Deep 的线性部分，无需人工构造交叉特征即可同时建模一阶线性项、二阶特征内积交互与高阶非线性特征组合。FM 分支利用代数恒等式将二阶交互复杂度从 `O(kn²)` 降至线性复杂度 `O(kn)`：

$$
y_{\text{FM}} = \langle w, x \rangle + \frac{1}{2} \sum_{f = 1}^{k} \left[ \left( \sum_{i = 1}^{n} v_{i,f} x_i \right)^2 - \sum_{i = 1}^{n} v_{i,f}^2 x_i^2 \right]
$$

:::warning[维度约束]
FM 算子需要将各字段向量沿字段维堆叠为 `(batch_size, num_fields, embed_dim)`，因此 `fm_features` 中所有特征的 `embed_dim` **必须相同**（通常传入等维的 `SparseFeature` 列表）。同时出现在 `deep_features` 与 `fm_features` 中的特征自动共享 Embedding 表。
:::

```python
from torch_rechub.models.ranking import DeepFM

model = DeepFM(
    deep_features=sparse_features + dense_features,
    fm_features=sparse_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `deep_features` | `list[Feature]` | Deep 分支特征列表（可混合稠密特征与稀疏特征，同一分支内各稀疏特征的 `embed_dim` 需一致） | 必填 |
| `fm_features` | `list[Feature]` | FM 分支特征列表（同时计算一阶线性项与二阶内积项，要求 `embed_dim` 一致） | 必填 |
| `mlp_params` | `dict` | MLP 配置字典 | 必填 |

**论文**：Guo, Huifeng, et al. *"DeepFM: A Factorization-Machine based Neural Network for CTR Prediction."* IJCAI 2017.

---

### 3. AFM [#_3-afm]

标准 FM 对所有字段对的二阶交互赋予相同权重 `1`，而无关字段交叉可能引入噪声。**AFM（Attentional Factorization Machine）** 在二阶交互表示上叠加单隐层注意力网络，自适应调整交互特征的贡献度后与一阶线性项相加输出。

```python
from torch_rechub.models.ranking import AFM

model = AFM(
    fm_features=sparse_features,
    embed_dim=16,  # 必须与 fm_features 中各特征的 embed_dim 一致
    t=64,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `fm_features` | `list[SparseFeature]` | 参与一阶与二阶交互的稀疏特征列表，各特征 `embed_dim` 需一致 | 必填 |
| `embed_dim` | `int` | 稀疏特征的 Embedding 维度 | 必填 |
| `t` | `int` | 注意力网络隐藏层维度（Attention Factor） | `64` |

**论文**：Xiao, Jun, et al. *"Attentional Factorization Machines: Learning the Weight of Feature Interactions via Attention Networks."* IJCAI 2017.

---

### 4. DeepFFM 与 FatDeepFFM [#_4-deepffm-与-fatdeepffm]

在普通 FM 中，一个特征与其他任意字段交叉时始终复用同一个隐向量；**FFM（Field-aware FM）** 则让每个特征针对不同目标字段维护专属隐向量。

- **DeepFFM**：提取全部 `F(F - 1) / 2` 对域感知二阶哈达玛积向量，展平后送入多层 MLP，并与一阶线性得分相加。
- **FatDeepFFM（FAT-DeepFFM）**：在 FFM 二阶交叉输出进入 MLP 之前，引入 **CENet（Compose-Excitation Network）** 字段注意力机制，先对各交叉向量加权缩放再做高阶非线性融合。

:::warning[词表大小偏移约定]
为避免创建 `F × F` 个零散 Embedding 模块，框架内部将同一特征面向 `F` 个字段的隐向量紧凑存储在一张连续 Embedding 表中，并在前向时通过 `x[name] * F + field_offset` 偏移寻址。因此构造 `cross_features` 时，**必须将每个特征的 `vocab_size` 设为 `原始词表大小 × len(cross_features)`**。
:::

```python
from torch_rechub.models.ranking import DeepFFM, FatDeepFFM

num_fields = len(sparse_features)
ffm_linear_features = [
    SparseFeature(f.name, vocab_size=f.vocab_size, embed_dim=1)
    for f in sparse_features
]
ffm_cross_features = [
    SparseFeature(f.name, vocab_size=f.vocab_size * num_fields, embed_dim=10)
    for f in sparse_features
]

model = DeepFFM(
    linear_features=ffm_linear_features,
    cross_features=ffm_cross_features,
    embed_dim=10,
    mlp_params={"dims": [512, 256], "dropout": 0.5, "activation": "relu"},
)

fat_model = FatDeepFFM(
    linear_features=ffm_linear_features,
    cross_features=ffm_cross_features,
    embed_dim=10,
    reduction_ratio=2,
    mlp_params={"dims": [512, 256], "dropout": 0.5, "activation": "relu"},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `linear_features` | `list[SparseFeature]` | 一阶线性特征列表，通常设 `embed_dim=1` | 必填 |
| `cross_features` | `list[SparseFeature]` | FFM 交叉特征列表，`vocab_size` 需乘以字段总数 | 必填 |
| `embed_dim` | `int` | FFM 交叉向量的 Embedding 维度 | 必填 |
| `reduction_ratio` | `int` | 仅 `FatDeepFFM` 使用：CENet 激励层的通道压缩比 | 必填（`FatDeepFFM`） |
| `mlp_params` | `dict` | 顶层预测 MLP 配置字典 | 必填 |

**论文**：Zhang, Junlin, et al. *"FAT-DeepFFM: Field Attentive Deep Field-aware Factorization Machine."* arXiv:1905.06336 (2019).

---

### 5. FiBiNet [#_5-fibinet]

**FiBiNet** 通过两个核心组件提升特征交互质量：
1. **SENET 层**：对各字段 Embedding 做全局均值池化，经两层瓶颈全连接网络动态生成字段级重要性权重，抑制低信息量特征；
2. **双线性交互层（Bilinear Interaction）**：在两两字段内积/哈达玛积中间引入可学习矩阵 $$W$$（$$p_{i,j} = v_i W \odot v_j$$），分别对原始 Embedding 和 SENET 加权后的 Embedding 计算双线性交互，拼接后交由 MLP 预测。

:::warning[输入特征限制]
`FiBiNet` 仅处理独立拥有 Embedding 表（`shared_with=None`）且 `embed_dim` 完全相同的 `SparseFeature` 列表。如有连续数值特征，请先离散化分桶后再作为 `SparseFeature` 传入。
:::

```python
from torch_rechub.models.ranking import FiBiNet

model = FiBiNet(
    features=sparse_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    reduction_ratio=3,
    bilinear_type="field_interaction",
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[SparseFeature]` | 参与 SENET 与双线性交互的等维稀疏特征列表 | 必填 |
| `mlp_params` | `dict` | 顶层预测 MLP 配置字典 | 必填 |
| `reduction_ratio` | `int` | SENET 挤压-激励隐藏层的维度压缩比（需小于字段数） | `3` |
| `bilinear_type` | `str` | 双线性矩阵共享粒度：`"field_all"`（全局共享单个 $$W$$）、`"field_each"`（每个源字段一个 $$W_i$$）、`"field_interaction"`（每对字段独立 $$W_{ij}$$） | `"field_interaction"` |

**论文**：Huang, Tongwen, Zhiqi Zhang, and Junlin Zhang. *"FiBiNET: Combining Feature Importance and Bilinear Feature Interaction for Click-Through Rate Prediction."* RecSys 2019.

---

### 6. DCN [#_6-dcn]

**DCN（Deep & Cross Network）** 用轻量级的 **Cross Network** 显式构造有界阶特征交叉。设拼接后的初始输入向量为 $$x_0 \in \mathbb{R}^d$$，第 $$l$$ 层交叉计算为：

$$
x_{l+1} = x_0 x_l^\top w_l + b_l + x_l
$$

经过 $$L$$ 层交叉后，输出包含最高 $$L+1$$ 阶的多项式交叉项，且每层仅引入 $$2d$$ 个可学习参数。Cross 分支与并行 MLP 分支的输出拼接后通过线性层映射为预测概率。

```python
from torch_rechub.models.ranking import DCN

model = DCN(
    features=sparse_features + dense_features,
    n_cross_layers=3,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Cross 与 Deep 分支共用的特征列表（可混合稠密特征与稀疏特征，各稀疏特征的 `embed_dim` 需一致） | 必填 |
| `n_cross_layers` | `int` | Cross Network 堆叠层数 | 必填 |
| `mlp_params` | `dict` | 并行 MLP 配置字典 | 必填 |

**论文**：Wang, Ruoxi, et al. *"Deep & Cross Network for Ad Click Predictions."* ADKDD 2017.

---

### 7. DCNv2 [#_7-dcnv2]

原始 DCN 的向量权重限制了交叉矩阵的秩（Rank-1）。**DCNv2** 将每层的向量权重升级为全秩权重矩阵 $$W_l \in \mathbb{R}^{d \times d}$$：

$$
x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l
$$

为兼顾大规模工业场景下的计算效率，本实现默认启用 **CrossNetMix（低秩专家混合）**，利用多组秩为 `low_rank` 的低秩分解专家配合非线性激活与门控融合近似满秩矩阵，并支持并联（`parallel`）、串联（`stacked`）或纯交叉网络（`crossnet_only`）三种结构。

```python
from torch_rechub.models.ranking import DCNv2

model = DCNv2(
    features=sparse_features + dense_features,
    n_cross_layers=3,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    model_structure="parallel",
    use_low_rank_mixture=True,
    low_rank=32,
    num_experts=4,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 模型输入特征列表 | 必填 |
| `n_cross_layers` | `int` | 交叉网络层数 | 必填 |
| `mlp_params` | `dict` | DNN 分支参数（`model_structure="crossnet_only"` 时不生效） | 必填 |
| `model_structure` | `str` | 拓扑结构：`"parallel"`（并联）、`"stacked"`（先 Cross 后 DNN）、`"crossnet_only"` | `"parallel"` |
| `use_low_rank_mixture` | `bool` | 是否启用低秩专家混合版 `CrossNetMix`；设为 `False` 时使用全矩阵 `CrossNetV2` | `True` |
| `low_rank` | `int` | `CrossNetMix` 中单个专家的低秩子空间维度 | `32` |
| `num_experts` | `int` | `CrossNetMix` 的专家数量 | `4` |

**论文**：Wang, Ruoxi, et al. *"DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems."* WWW 2021.

---

### 8. EDCN [#_8-edcn]

在传统的并行双塔精排结构（如 DeepFM、DCN）中，显式交叉分支与隐式深度分支直到最后一层才拼接，训练过程缺乏中间信息交互。**EDCN** 引入两个协同模块：
- **Bridge Module（桥接模块）**：在每一层之后融合同层的 Cross 输出与 Deep 输出，作为下一层的共同输入；
- **Regulation Module（调节模块）**：为每一层的两个分支学习受温度系数 $$\tau$$ 控制的字段级软门控权重，生成分支差异化的特征视图。

:::info[隐藏层维度自动对齐]
由于每一层的 `BridgeModule` 要求 Deep 分支输出维度与 Cross 分支维度 `D = sum(embed_dim)` 完全一致，框架内部会自动将每层子 MLP 的 `dims` 设为 `[D, D]`，你传入的 `mlp_params` 主要用于控制 `activation` 与 `dropout`。
:::

```python
from torch_rechub.models.ranking import EDCN

model = EDCN(
    features=sparse_features + dense_features,
    n_cross_layers=3,
    mlp_params={"activation": "relu", "dropout": 0.2},
    bridge_type="hadamard_product",
    use_regulation_module=True,
    temperature=1,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 模型输入特征列表 | 必填 |
| `n_cross_layers` | `int` | 协同交叉层数（对应相同数量的 Cross 层、MLP 块与桥接层） | 必填 |
| `mlp_params` | `dict` | 各层 MLP 的激活函数与 Dropout 配置（`dims` 由内部自动对齐） | 必填 |
| `bridge_type` | `str` | 逐层桥接方式：`"hadamard_product"`、`"pointwise_addition"`、`"concatenation"`、`"attention_pooling"` | `"hadamard_product"` |
| `use_regulation_module` | `bool` | 是否启用字段级门控调节模块 | `True` |
| `temperature` | `float \| int` | 调节模块 Softmax 门控分布的温度系数 $$\tau$$ | `1` |

**论文**：Chen, Bo, et al. *"Enhancing Explicit and Implicit Feature Interactions via Information Sharing for Parallel Deep CTR Models."* CIKM 2021.

---

### 9. AutoInt [#_9-autoint]

**AutoInt** 借鉴 Transformer 编码器思想，将所有特征映射至统一的维度空间后，通过多层带残差连接的**多头自注意力交互层（Interacting Layer）**自动学习任意高阶特征组合：
- 连续数值特征通过各自独立的无偏置线性层映射到与稀疏特征相同的 `embed_dim` 维度；
- 当 `mlp_params=None` 时运行纯自注意力交互 + 一阶线性残差；传入 `mlp_params` 时则构成论文中的 **AutoInt+**（并联前馈 DNN 分支）。

```python
from torch_rechub.models.ranking import AutoInt

model = AutoInt(
    sparse_features=sparse_features,
    dense_features=dense_features,
    num_layers=3,
    num_heads=2,
    dropout=0.2,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},  # 设为 None 即为标准 AutoInt
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `sparse_features` | `list[SparseFeature]` | 稀疏特征列表（至少包含 1 个特征，且所有特征 `embed_dim` 需一致） | 必填 |
| `dense_features` | `list[DenseFeature]` | 连续特征列表（内部自动线性投影至 `embed_dim`，可传空列表 `[]`） | 必填 |
| `num_layers` | `int` | 多头自注意力交互层堆叠层数 | `3` |
| `num_heads` | `int` | 注意力头数 | `2` |
| `dropout` | `float` | 注意力权重 Dropout 比例 | `0.0` |
| `mlp_params` | `dict \| None` | 并联 MLP 参数；传 `None` 时不启用 DNN 分支 | `None` |

**论文**：Song, Weiping, et al. *"AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks."* CIKM 2019.

---

### 10. FNN [#_10-fnn]

**FNN（Factorization-machine supported Neural Network）** 是早期将因子分解机低维稠密表征引入前馈神经网络的代表结构：模型采用纯串行的 `Embedding -> MLP -> Sigmoid` 拓扑（无直连输出的浅层线性旁路），默认隐藏层激活函数遵循原论文设为 `"tanh"`。若已有预训练好的 FM 参数，可将各字段特征权重通过 `Pretrained(weights, freeze=False)` 注入 `SparseFeature` 完成热启动。

```python
from torch_rechub.models.ranking import FNN

model = FNN(
    features=sparse_features + dense_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2},  # 默认使用 "tanh" 激活
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 串行送入 MLP 的特征列表（支持不同 `embed_dim` 的稀疏特征、连续特征及 `mean`/`sum` 池化序列） | 必填 |
| `mlp_params` | `dict` | MLP 配置字典，未指定 `activation` 时默认采用 `"tanh"` | 必填 |

**论文**：Zhang, Weinan, Tianming Du, and Jun Wang. *"Deep Learning over Multi-field Categorical Data: A Case Study on User Response Prediction."* ECIR 2016.

---

### 11. PNN [#_11-pnn]

**PNN（Product-based Neural Network，内积版 IPNN）** 在底层 Embedding 与全连接层之间引入显式乘积层：同时将各字段展平的一阶线性信号 $$z$$ 与所有 $$F(F-1)/2$$ 对非重复字段的二阶内积 $$p_{i,j} = \langle f_i, f_j \rangle$$（以及可选连续特征）拼接送入 MLP：

$$
\hat{y} = \sigma\left(f_{\text{MLP}}\left([f_1, \dots, f_F,\; \langle f_1, f_2 \rangle, \dots, \langle f_{F-1}, f_F \rangle,\; x_{\text{dense}}]\right)\right)
$$

```python
from torch_rechub.models.ranking import PNN

model = PNN(
    sparse_features=sparse_features,
    dense_features=dense_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `sparse_features` | `list[Feature]` | 参与两两内积交叉的稀疏或池化序列特征（至少 2 个字段，且 `embed_dim` 一致） | 必填 |
| `dense_features` | `list[DenseFeature]` | 连续数值特征列表（无连续特征时传 `[]`） | 必填 |
| `mlp_params` | `dict` | MLP 配置字典 | 必填 |

**论文**：Qu, Yanru, et al. *"Product-based Neural Networks for User Response Prediction."* ICDM 2016.

---

### 12. NFM [#_12-nfm]

标准 FM 仅对二阶交互向量做线性求和，而 **NFM（Neural Factorization Machine）** 提出 **Bi-Interaction 池化层**，在 $$O(kF)$$ 线性复杂度内将所有字段对的哈达玛积汇总为单一 $$k$$ 维向量，经 **BatchNorm** 与可选 Dropout 稳定尺度后送入深层 MLP，再与独立的一阶线性项 `FeatureLinear` 相加：

$$
f_{\text{BI}}(\mathcal{V}_x) = \frac{1}{2}\left[\left(\sum_{i = 1}^{F} v_i\right)^2 - \sum_{i = 1}^{F} v_i^2\right], \quad \hat{y} = \sigma\left(y_{\text{linear}}(x) + f_{\text{MLP}}\left(\text{Dropout}(\text{BN}(f_{\text{BI}}))\;\|\;x_{\text{dense}}\right)\right)
$$

```python
from torch_rechub.models.ranking import NFM

model = NFM(
    sparse_features=sparse_features,
    dense_features=dense_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    bi_dropout=0.1,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `sparse_features` | `list[Feature]` | 参与 Bi-Interaction 池化的稀疏或池化序列特征（至少 2 个字段，且 `embed_dim` 一致） | 必填 |
| `dense_features` | `list[DenseFeature]` | 连续数值特征列表（同时参与一阶线性项与 MLP 输入，无连续特征时传 `[]`） | 必填 |
| `mlp_params` | `dict` | MLP 配置字典（当设 `batchnorm=False` 时，Bi-Interaction 后的 BN 同步关闭） | 必填 |
| `bi_dropout` | `float` | Bi-Interaction 池化与 BatchNorm 之后的 Dropout 比例 | `0.0` |

**论文**：He, Xiangnan, and Tat-Seng Chua. *"Neural Factorization Machines for Sparse Predictive Analytics."* SIGIR 2017.

---

### 13. xDeepFM [#_13-xdeepfm]

DCN 的交叉发生在展平后的**比特（元素）级**，同一字段的 Embedding 维度边界被打散；**xDeepFM** 则提出**压缩交互网络（CIN）**在**字段向量级**构造有界高阶显式交叉：每一层将上一层隐状态 $$X^{k-1} \in \mathbb{R}^{H_{k-1} \times D}$$ 与原始输入 $$X^0 \in \mathbb{R}^{m \times D}$$ 逐维做外积并通过 $$1 \times 1$$ 卷积压缩为 $$H_k$$ 个特征图，沿维度 $$D$$ 求和池化后与一阶线性项及并联 MLP 汇总输出。

```python
from torch_rechub.models.ranking import xDeepFM

model = xDeepFM(
    sparse_features=sparse_features,
    dense_features=dense_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    cin_size=(128, 128),
    split_half=True,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `sparse_features` | `list[Feature]` | 输入 CIN 与 MLP 的等维稀疏或池化序列特征列表（至少 1 个字段） | 必填 |
| `dense_features` | `list[DenseFeature]` | 连续数值特征列表（参与一阶线性项与 MLP 输入，可传 `[]`） | 必填 |
| `mlp_params` | `dict` | 并联 MLP 配置字典 | 必填 |
| `cin_size` | `list \| tuple` | CIN 各层卷积输出通道数（`split_half=True` 时非末层宽度需 `>= 2`） | `(16, 16)` |
| `split_half` | `bool` | 是否将非末层 CIN 特征图对半切分，一半直连输出层、一半继续向下一层交叉 | `True` |

**论文**：Lian, Jianxun, et al. *"xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems."* KDD 2018.

---

### 14. NCF [#_14-ncf]

**NCF（Neural Collaborative Filtering / NeuMF）** 面向用户—物品二部交互打分，并联融合两条拥有**各自独立 Embedding 表**的协同过滤路径：
- **GMF（广义矩阵分解）分支**：计算用户向量与物品向量的逐元素哈达玛积 $$p_u^G \odot q_i^G$$；
- **MLP 分支**：将另一套独立 Embedding 下的用户向量与物品向量拼接经多层非线性网络提取交互隐向量；两路表征拼接后通过线性层与 Sigmoid 输出匹配概率。

```python
from torch_rechub.models.ranking import NCF

user_features = [SparseFeature("user_id", vocab_size=10000, embed_dim=16)]
item_features = [SparseFeature("item_id", vocab_size=50000, embed_dim=16)]

model = NCF(
    user_features=user_features,
    item_features=item_features,
    mlp_params={"dims": [64, 32, 16], "dropout": 0.2, "activation": "relu"},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | 用户侧特征列表（内部自动为 GMF 与 MLP 创建独立副本，不污染外部 `Feature` 缓存） | 必填 |
| `item_features` | `list[Feature]` | 物品侧特征列表，各字段 `embed_dim` 之和须与 `user_features` 总维度相等 | 必填 |
| `mlp_params` | `dict` | MLP 分支隐藏层参数 | 必填 |

**论文**：He, Xiangnan, et al. *"Neural Collaborative Filtering."* WWW 2017.

---

### 15. MLR [#_15-mlr]

**MLR（Mixed Logistic Regression，又称 LS-PLM）** 采用“分而治之”的分片线性思想拟合非线性分类边界：通过一组线性门控 $$u_i^\top x$$ 经 Softmax 将样本软划分到 `region_num` 个局部子空间，并对各子空间内独立逻辑回归专家 $$\sigma(w_i^\top x)$$ 的预测概率加权求和：

$$
\hat{y} = \sum_{i = 1}^{m} \frac{\exp(u_i^\top x)}{\sum_{j = 1}^{m} \exp(u_j^\top x)} \cdot \sigma(w_i^\top x)
$$

```python
from torch_rechub.models.ranking import MLR

model = MLR(
    features=sparse_features + dense_features,
    region_num=4,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 分片门控与线性专家共用的特征列表（支持稀疏、稠密及 `mean`/`sum` 池化序列特征） | 必填 |
| `region_num` | `int` | 局部线性分片（专家）数量 $$m$$（`region_num=1` 时退化为标准逻辑回归） | `4` |

**论文**：Gai, Kun, et al. *"Learning Piece-wise Linear Models from Large Scale Data for Ad Click Prediction."* arXiv:1704.05194 (2017).

---

## 二、用户行为序列排序模型 [#二、用户行为序列排序模型]

当业务日志包含用户按时间排列的历史点击/购买序列时，简单的均值池化会把所有历史商品等权压缩为固定向量，淹没与当前曝光商品强相关的局部兴趣。以下三个模型针对“**历史序列 × 当前候选物品**”进行动态建模。

### 16. DIN [#_16-din]

**DIN（Deep Interest Network）** 提出局部激活单元（**Activation Unit / Target Attention**）：对每一条历史行为向量 $$h_t$$ 与当前候选物品向量 $$v_a$$，构造 $$[v_a, h_t, v_a - h_t, v_a \odot h_t]$$ 四元组输入注意力小网络计算相关性得分，再加权求和得到随候选物品动态变化的用户兴趣表示，配合自适应激活函数 **Dice** 送入顶层 MLP。

:::warning[特征配对与掩码要求]
1. `history_features` 与 `target_features` 在**列表长度、字段排列顺序和 `embed_dim`** 上必须严格一一对应（例如 `[hist_item_id, hist_cate_id]` 对应 `[target_item_id, target_cate_id]`）。
2. `history_features` 必须设置 `pooling="concat"` 以保留序列时间维，并通过 `shared_with` 指向对应的目标特征共享 Embedding 表；若序列使用 `0` 填充，务必同时指定 `padding_idx=0`。
3. `features` 仅放置用户静态画像与上下文特征，切勿重复放入 `target_features`。
:::

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import DIN

features = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
target_features = [
    SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
    SparseFeature("target_cate_id", vocab_size=n_cates + 1, embed_dim=8, padding_idx=0),
]
history_features = [
    SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
    SequenceFeature("hist_cate_id", vocab_size=n_cates + 1, embed_dim=8,
                    pooling="concat", shared_with="target_cate_id", padding_idx=0),
]

model = DIN(
    features=features,
    history_features=history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    attention_mlp_params={"dims": [64, 32], "activation": "dice", "use_softmax": False},
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 用户画像与上下文特征列表 | 必填 |
| `history_features` | `list[SequenceFeature]` | 历史行为序列特征（需设 `pooling="concat"`） | 必填 |
| `target_features` | `list[SparseFeature]` | 与 `history_features` 按位配对的候选物品特征 | 必填 |
| `mlp_params` | `dict` | 顶层预测 MLP 参数（默认使用 `"dice"` 激活） | 必填 |
| `attention_mlp_params` | `dict` | `ActivationUnit` 注意力网络参数，支持 `dims`、`activation`、`use_softmax`（论文默认不经过 Softmax 归一化以保留兴趣强度） | 必填 |

**论文**：Zhou, Guorui, et al. *"Deep Interest Network for Click-Through Rate Prediction."* KDD 2018.

---

### 17. DIEN [#_17-dien]

DIN 将历史行为视作无序集合，而 **DIEN（Deep Interest Evolution Network）** 进一步刻画用户兴趣的时序演化过程，包含两层核心设计：
1. **兴趣抽取层（Interest Extractor Layer）**：使用 `GRU` 按时间步编码行为序列，并引入下一时刻真实点击 $$e^+_{t+1}$$ 与负采样物品 $$e^-_{t+1}$$ 构造**辅助损失（Auxiliary Loss）**，直接监督每一步隐状态 $$h_t$$ 的表征质量：
   $$L_{\text{aux}} = -\frac{1}{N}\sum \left[\log \sigma(h_t \cdot e^+_{t+1}) + \log\left(1 - \sigma(h_t \cdot e^-_{t+1})\right)\right]$$
2. **兴趣演化层（Interest Evolving Layer）**：计算隐状态与目标物品的 Softmax 注意力得分 $$a_t$$，通过 **AUGRU（GRU with Attentional Update Gate）** 缩放更新门 $$\tilde{u}_t = a_t \cdot u_t$$，使相关兴趣顺畅传递、无关兴趣被抑制。

:::warning[DIEN 训练必读约束]
1. **`loss_mode=False`**：`DIEN.forward` 返回 `(y_pred, alpha * aux_loss)` 二元组，创建 `CTRTrainer` 时**必须显式传入 `loss_mode=False`**，否则计算损失时会因元组类型报错。
2. **Embedding 根表指向**：`EmbeddingLayer` 仅将 `shared_with=None` 的特征注册为根表。因此 `history_features` 和 `neg_history_features` 的 `shared_with` **都必须指向对应的 `target_features` 名称**（不能让 `neg_history` 指向 `history`），且三者均需设置 `padding_idx=0`。
:::

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import DIEN
from torch_rechub.trainers import CTRTrainer

features = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
target_features = [
    SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
]
history_features = [
    SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
]
neg_history_features = [
    SequenceFeature("neg_hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
]

model = DIEN(
    features=features,
    history_features=history_features,
    neg_history_features=neg_history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    alpha=0.2,
)

trainer = CTRTrainer(model, loss_mode=False, device="cpu")
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 用户画像与上下文特征列表 | 必填 |
| `history_features` | `list[SequenceFeature]` | 正样本历史序列，`pooling="concat"`，`padding_idx=0`，`shared_with` 指向目标特征 | 必填 |
| `neg_history_features` | `list[SequenceFeature]` | 辅助损失负采样序列，配置约束与 `history_features` 相同 | 必填 |
| `target_features` | `list[SparseFeature]` | 候选物品特征，需设 `padding_idx=0` | 必填 |
| `mlp_params` | `dict` | 顶层 MLP 参数（内部激活函数固定为 `"dice"`） | 必填 |
| `alpha` | `float` | 序列辅助损失权重系数 | `0.2` |

**论文**：Zhou, Guorui, et al. *"Deep Interest Evolution Network for Click-Through Rate Prediction."* AAAI 2019.

---

### 18. BST [#_18-bst]

**BST（Behavior Sequence Transformer）** 将候选物品拼在历史行为序列末尾组成长度为 `T + 1` 的完整序列，叠加可学习位置编码后送入多层 `TransformerEncoder`（前馈层采用 `LeakyReLU` 激活），最终提取序列末尾（即目标物品对应位置）的上下文表示，与候选原始向量及用户画像拼接后经 MLP 输出预测概率。

:::info[序列维度与长度要求]
1. 多个历史序列字段在每个时间步会沿特征维拼接为宽度 `D_item = sum(history_features.embed_dim)` 的单一物品向量，目标字段同理；必须满足 `sum(history_features.embed_dim) == sum(target_features.embed_dim)`，且 **`D_item` 必须能被注意力头数 `nhead` 整除**。
2. 位置编码表大小 `max_seq_len` 必须大于或等于**历史序列长度 + 1**。
:::

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import BST

features = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
target_features = [
    SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
    SparseFeature("target_cate_id", vocab_size=n_cates + 1, embed_dim=8, padding_idx=0),
]
history_features = [
    SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
    SequenceFeature("hist_cate_id", vocab_size=n_cates + 1, embed_dim=8,
                    pooling="concat", shared_with="target_cate_id", padding_idx=0),
]

# D_item = 8 + 8 = 16，可被 nhead=8 整除；历史长度若为 50，则总序列长度为 51
model = BST(
    features=features,
    history_features=history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    nhead=8,
    dropout=0.2,
    num_layers=1,
    max_seq_len=51,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | 用户画像与上下文特征列表 | 必填 |
| `history_features` | `list[SequenceFeature]` | 历史行为序列特征（需设 `pooling="concat"`） | 必填 |
| `target_features` | `list[SparseFeature]` | 候选物品特征，各字段 `embed_dim` 之和需等于 `history_features` 之和 | 必填 |
| `mlp_params` | `dict` | 顶层预测 MLP 参数 | 必填 |
| `nhead` | `int` | 多头自注意力头数，需整除物品拼接总维度 | `8` |
| `dropout` | `float` | Transformer Encoder 内部 Dropout 比例 | `0.2` |
| `num_layers` | `int` | Transformer Encoder 层数 | `1` |
| `max_seq_len` | `int` | 支持的最大序列长度上限（需 `>= 历史最大长度 + 1`） | `51` |

**论文**：Chen, Qiwei, et al. *"Behavior Sequence Transformer for E-commerce Recommendation in Alibaba."* DLP-KDD 2019.

---

## 三、基线运行与实验建议 [#三、基线运行与实验建议]

### 快速运行内置脚本

仓库的 `examples/ranking/` 目录提供了多套标准数据集的训练脚本，例如在 Criteo 样本上对比不同特征交叉模型，或在 Amazon Electronics 样本上运行序列模型：

```bash
cd examples/ranking

# 特征交叉排序模型（支持 widedeep / fnn / pnn / deepfm / nfm / xdeepfm / mlr / dcn / dcn_v2 / edcn / fibinet / autoint / deepffm / fat_deepffm）
uv run python run_criteo.py --model_name deepfm --epoch 2 --device cpu

# 行为序列与协同过滤排序模型（DIN、NCF 与 DIEN）
uv run python run_amazon_electronics.py --epoch 2 --device cpu
uv run python run_amazon_electronics.py --model_name ncf --epoch 2 --device cpu
uv run python run_dien.py --epoch 2 --device cpu
```

### 选型与调优经验

1. **渐进式基线迭代**：
   - 纯表格/上下文特征场景：建议先以 **DeepFM** 建立基础水位，再尝试 **DCNv2** 或 **FiBiNet** 验证显式高阶交叉与特征加权的增益。
   - 含用户历史序列场景：优先上线推理开销可控的 **DIN**；若业务对时序兴趣漂移敏感且可承受循环步计算开销，再进一步对比 **DIEN** 或 **BST**。
2. **警惕高基数 ID 的过拟合（One-Epoch 现象）**：
   稀疏 CTR 模型的大部分参数集中在 `user_id`、`item_id` 等高基数 Embedding 表中，进入第 2～3 个 Epoch 后常出现训练 Loss 持续下降而验证集 AUC 回落的现象。建议：
   - 对低频长尾类别做频次截断（映射至 OOV 索引 `0`）；
   - 通过 `CTRTrainer(..., regularization_params={"embedding_l2": 1e-5, "dense_l2": 1e-5})` 为 Embedding 表与稠密网络分别配置正则化强度，并结合 `earlystop_patience` 自动保留验证集最优权重。
3. **严格对齐评估协议**：
   对比不同模型时，务必固定数据集切分（时间序列推荐按时间戳切分，避免未来信息泄露）、词表编码与数值归一化参数，并同时关注 **AUC**（衡量相对排序区分度）与 **LogLoss**（衡量预测概率校准度）。公开数据集全量复现结果可参考 [Benchmark 基准评测](/torch-rechub/zh/tools/benchmark)。
