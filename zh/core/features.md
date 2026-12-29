---
title: "特征定义"
description: "Torch-RecHub 稠密、稀疏与序列特征声明、Embedding 初始化与跨字段权重共享契约"
sidebar: {"label": "特征定义"}
---

<a id="特征定义"></a>

推荐系统原始样本通常同时包含连续数值（如商品价格、历史点击率）、离散类别 ID（如用户 ID、城市、类目）以及变长历史序列（如近期点击过的物品列表）。Torch-RecHub 在 `torch_rechub.basic.features` 中将输入字段统一抽象为三类特征描述对象，模型的 `EmbeddingLayer` 依据这些声明自动构建 Embedding 表、执行查表与序列掩码池化。

![一条样本中的数值、类别和历史序列输入模型及 Padding 掩码处理流程](/torch-rechub/img/diagrams/zh/feature_types_flow.svg)

---

## 三类基础特征与输入契约

所有特征类的 `name` 参数必须与输入批次字典 `x_dict` 中的键名严格一致。数据进入模型前需完成类别整数编码与序列定长填充，张量形状与取值约定如下：

| 特征类 | 适用数据形态 | 输入张量形状 | 取值与类型约定 | `EmbeddingLayer` 输出行为 |
| :--- | :--- | :--- | :--- | :--- |
| `DenseFeature` | 连续标量或预提取稠密向量 | `(B,)` 或 `(B, embed_dim)` | 可转为 `float32` 的实数 | 不查表，直接转为浮点张量并在 `squeeze_dim=True` 时拼接 |
| `SparseFeature` | 单值离散类别 ID | `(B,)` | `int64` 整数索引，范围 `[0, vocab_size)` | 查表输出 `(B, 1, embed_dim)` |
| `SequenceFeature` | 用户历史行为序列或多值标签（Multi-hot） | `(B, seq_len)` | 定长填充后的整数索引，范围 `[0, vocab_size)` | `mean`/`sum` 池化输出 `(B, 1, embed_dim)`；`concat` 保留时间维 `(B, 1, seq_len, embed_dim)` |

### 1. DenseFeature（连续/稠密特征） [#_1-densefeature-连续-稠密特征]

用于描述无需 Embedding 查表的连续数值特征或外部预计算的定长向量。单列标量保持默认 `embed_dim=1`；若该字段本身是一个 `k` 维特征向量（如 8 维统计特征），则显式指定 `embed_dim=8`。

```python
from torch_rechub.basic.features import DenseFeature

age_fea = DenseFeature(name="age", embed_dim=1)
stat_vec_fea = DenseFeature(name="user_stat_vec", embed_dim=8)
```

### 2. SparseFeature（离散类别特征） [#_2-sparsefeature-离散类别特征]

用于描述单值类别特征。每个未设置 `shared_with` 的 `SparseFeature` 对应一张形状为 `(vocab_size, embed_dim)` 的 `nn.Embedding` 查找表。

```python
from torch_rechub.basic.features import SparseFeature

city_fea = SparseFeature(
    name="city",
    vocab_size=100,    # 词表容量，合法输入索引为 0 .. 99
    embed_dim=16,      # Embedding 维度；传 None 时按经验公式自动推导
    padding_idx=0,     # 可选：指定预留给缺失值/未知类别（OOV）的索引行
    shared_with=None,  # 可选：复用指定根特征的 Embedding 表
)
```

:::tip[自动推导 Embedding 维度与 `vocab_size` 上界]
- 当省略 `embed_dim`（即 `embed_dim=None`）时，框架调用 `get_auto_embedding_dim(vocab_size)` 按 DCN 论文经验公式 $$\lfloor 6 \times \text{vocab\_size}^{0.25} \rfloor$$ 自动计算维度。不同词表推导出的维度可能不同，使用 `squeeze_dim=True` 可以展平拼接。FM 等保留字段维度的算子仍要求各字段的 `embed_dim` 相同。
- 若预处理阶段使用 `LabelEncoder` 编码并整体 `+ 1` 将索引 `0` 留给 Padding / OOV，则最大类别编号为 `N`，此时 `vocab_size` **必须设为 `N + 1`**（即 `data[col].max() + 1`），否则查表会触发索引越界。
:::

### 3. SequenceFeature（变长序列 / 多值特征） [#_3-sequencefeature-变长序列-多值特征]

用于描述用户的历史交互序列（如 `hist_item_id`）或多值标签特征（如电影题材列表）。不同样本的有效长度往往不同，送入模型前需统一填充（Padding）为固定长度 `seq_len`。

```python
from torch_rechub.basic.features import SequenceFeature

hist_fea = SequenceFeature(
    name="hist_item_id",
    vocab_size=10000,
    embed_dim=32,
    pooling="mean",    # 聚合方式："mean" | "sum" | "concat"
    shared_with=None,
    padding_idx=0,     # 必须与预处理填充值一致，池化时自动屏蔽该位置
)
```

**三种 `pooling` 模式的选择：**
- `"mean"`（默认）：利用 `InputMask` 屏蔽等于 `padding_idx` 的填充位后，对有效位置求均值（全填充空序列安全返回零向量），常用于 `DSSM`、`YouTubeDNN` 等双塔模型。
- `"sum"`：屏蔽填充位后对有效位置向量求和。
- `"concat"`：不沿时间步压缩，保留完整的序列张量供下游目标注意力或序列编码器逐位置读取，**`DIN`、`DIEN`、`BST`、`MIND`、`ComiRec` 等序列模型必须设为 `"concat"`**。

保留时间维的序列与普通字段需要分两次调用同一个 `EmbeddingLayer`。`squeeze_dim=True` 时，稀疏特征与经过 mean/sum 池化的特征按传入顺序拼接，稠密特征追加在末尾。`squeeze_dim=False` 时，一起查表的多个未池化序列需要具有相同的填充长度和向量维度。

```python
from torch_rechub.basic.layers import EmbeddingLayer

fields = [SparseFeature("city", 100, 4), SparseFeature("item", 5000, 16, padding_idx=0), DenseFeature("age")]
history = SequenceFeature("history", 5000, 16, pooling="concat", shared_with="item", padding_idx=0)
layer = EmbeddingLayer(fields + [history])
context = layer(x_dict, fields, squeeze_dim=True)  # (B, 4 + 16 + 1)
events = layer(x_dict, [history]).squeeze(1)      # (B, L, 16)
```

:::warning[切勿遗漏 `SequenceFeature` 的 `padding_idx`]
当历史序列使用 `0` 进行定长填充时，**必须显式传入 `padding_idx=0`**。若保持默认 `padding_idx=None`，底层 `InputMask` 默认仅屏蔽值为 `-1` 的位置，填充的 `0` 会被当作真实有效物品参与均值池化，污染用户兴趣表示。
:::

---

## Embedding 权重初始化与预训练向量加载

`SparseFeature` 与 `SequenceFeature` 默认使用极小方差正态分布 `RandomNormal(mean=0.0, std=0.0001)` 初始化 Embedding 表。你可以通过 `torch_rechub.basic.initializers` 切换初始化策略或注入外部预训练表征（如预提取的多模态/LLM 物品向量）：

| 初始化器 | 参数签名与默认值 | 行为说明 |
| :--- | :--- | :--- |
| `RandomNormal` | `(mean=0.0, std=1.0)` | 正态分布初始化；若指定了 `padding_idx`，自动将该行置零 |
| `RandomUniform` | `(minval=0.0, maxval=1.0)` | 均匀分布初始化；自动将 `padding_idx` 行置零 |
| `XavierNormal` | `(gain=1.0)` | Glorot 正态初始化；自动将 `padding_idx` 行置零 |
| `XavierUniform` | `(gain=1.0)` | Glorot 均匀初始化；自动将 `padding_idx` 行置零 |
| `Pretrained` | `(embedding_weight, freeze=True)` | 从形状为 `(vocab_size, embed_dim)` 的二维张量或数组复制权重；`freeze=True` 时冻结不更新，`freeze=False` 时随下游任务微调 |

```python
import torch
from torch_rechub.basic.features import SparseFeature
from torch_rechub.basic.initializers import Pretrained, XavierUniform

item_fea = SparseFeature(
    name="item_id",
    vocab_size=1000,
    embed_dim=32,
    padding_idx=0,
    initializer=XavierUniform(gain=1.0),
)

# 注入预训练矩阵：第 i 行必须严格对应词表中编码为 i 的物品（若 0 为 Padding，建议提前将 weights[0] 置零）
pretrained_weights = torch.randn(1000, 32)
pretrained_weights[0].zero_()

pretrained_item_fea = SparseFeature(
    name="pretrained_item_id",
    vocab_size=1000,
    embed_dim=32,
    padding_idx=0,
    initializer=Pretrained(pretrained_weights, freeze=False),
)
```

---

## 跨字段共享 Embedding 表（`shared_with`） [#跨字段共享-embedding-表-shared-with]

在推荐模型中，候选物品 `movie_id` 与用户历史点击序列 `hist_movie_id` 属于同一个物品 ID 空间。通过 `shared_with="movie_id"` 可以让两者共用同一张底层 `nn.Embedding` 表，既显著减少参数量，又保证同一物品在候选侧与历史侧拥有一致的向量空间表示：

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.basic.layers import EmbeddingLayer

# 根特征（shared_with=None）：负责在 EmbeddingLayer.embed_dict 中创建并持有权重表
target_item = SparseFeature("movie_id", vocab_size=5000, embed_dim=16, padding_idx=0)

# 引用特征：通过 shared_with 指向根特征的 name，前向查表时直接复用根表
hist_item = SequenceFeature(
    "hist_movie_id",
    vocab_size=5000,
    embed_dim=16,
    pooling="mean",
    shared_with="movie_id",
    padding_idx=0,
)

embedding_layer = EmbeddingLayer([target_item, hist_item])
```

**配置 `shared_with` 的三条铁律：**
1. **预处理词表一致**：共享同一张表的各个字段必须使用完全相同的 ID 编码字典映射。
2. **根特征必须一并传入**：`EmbeddingLayer` 仅将 `shared_with=None` 的特征注册到 `embed_dict` 中；若存在多级引用（例如 `DIEN` 同时包含正样本序列与负采样序列），所有引用特征的 `shared_with` **都必须直接指向根特征名**（如 `"target_item_id"`），而不能指向另一个设置了 `shared_with` 的序列特征。
3. **两处 `padding_idx` 职责不同**：根特征 `SparseFeature` 上的 `padding_idx=0` 用于固定 `nn.Embedding` 第 0 行零向量且不更新梯度；`SequenceFeature` 上的 `padding_idx=0` 用于通知 `InputMask` 在池化或注意力计算时跳过填充位置，两者应保持一致。

---

## 多模型对比时的实例隔离 [#feature-实例与-embedding-所有权]

`SparseFeature` 和 `SequenceFeature` 在首次调用 `get_embedding_layer()` 时会将创建好的 `nn.Embedding` 实例缓存在自身的 `self.embed` 属性上。

:::warning[避免跨模型意外共享权重]
如果在同一脚本中横向对比多个模型（如依次训练 `WideDeep` 和 `DeepFM`），**切勿将同一组 `Feature` 实例列表直接传给两个模型**（注意 `features.copy()` 只是浅拷贝外层列表，内部元素仍是同一个对象）。否则第二个模型会直接继承第一个模型已经训练过的 Embedding 参数，导致对比实验失真！
:::

正确做法是定义一个**特征工厂函数**，每次实例化新模型时生成全新的 `Feature` 对象：

```python
from torch_rechub.basic.features import SparseFeature
from torch_rechub.basic.layers import EmbeddingLayer

def build_sparse_features():
    return [
        SparseFeature(name="city", vocab_size=100, embed_dim=16),
        SparseFeature(name="cate_id", vocab_size=50, embed_dim=16),
    ]

# 两个模型拥有各自独立初始化的 Embedding 表，互不干扰
emb_model_a = EmbeddingLayer(build_sparse_features())
emb_model_b = EmbeddingLayer(build_sparse_features())
assert emb_model_a.embed_dict["city"] is not emb_model_b.embed_dict["city"]
```
