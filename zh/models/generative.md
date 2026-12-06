---
title: "序列与生成式推荐模型（Generative Recommendation）"
description: "Torch-RecHub 大规模序列转导与生成式推荐模型（HSTU / HLLM / RQ-VAE / TIGER）原理与用法详解"
seo: {"title": "生成式推荐模型"}
sidebar: {"label": "生成式模型"}
---

<a id="序列与生成式推荐模型-generative-recommendation"></a>

随着大模型与序列自回归架构在推荐领域的演进，以统一序列生成替代传统级联多模块的**生成式推荐（Generative Recommendation）**成为主流前沿方向。Torch-RecHub 在 `torch_rechub.models.generative` 中实现了两类代表性技术路线：

1. **判别式大规模自回归序列模型（`HSTUModel`、`HLLMModel`）**：
   沿用户历史交互时间轴逐位置编码上下文，在每个时间步通过点积或温度余弦相似度直接对候选物品词表打分预测下一交互物品，统一使用 `SeqTrainer` 训练。
2. **离散语义 ID 生成式检索流水线（`RQVAEModel` + `TIGERModel`）**：
   先使用多级残差向量量化器（`RQVAEModel`）将物品内容稠密表征压缩为层次化离散语义码（Semantic ID，如 `<a_12><b_7><c_91>`），再通过编码器-解码器架构（`TIGERModel`）配合前缀树（Trie）受限束搜索直接自回归生成下一物品的语义 ID。

---

## 生成式模型横向对比

| 模型类 | 所属技术路线 | 核心输入数据 | 前向输出形态 | 配套训练组件与深入文档 |
| :--- | :--- | :--- | :--- | :--- |
| `HSTUModel` | 层次化顺序转导自回归 | 物品 ID 序列 `seq_tokens` + 秒级相对时间差 `time_diffs` | `(B, L, vocab_size)` 词表得分 | `SeqTrainer` · [HSTU 复现说明](/torch-rechub/zh/blog/hstu_reproduction) |
| `HLLMModel` | 预提取 LLM 文本表征 + 因果 Transformer | 物品 ID 序列 + 冻结的预计算物品文本向量矩阵 | `(B, L, vocab_size)` 温度余弦 Logits | `SeqTrainer` · [HLLM 复现说明](/torch-rechub/zh/blog/hllm_reproduction) |
| `RQVAEModel` | 多级残差向量量化（码本学习） | 预提取的物品文本/多模态稠密表征 `(N_items, D_in)` | 重建向量、量化损失与离散语义 ID 映射字典 | `RQVAETrainer` · [TIGER 复现说明](/torch-rechub/zh/blog/tiger_reproduction) |
| `TIGERModel` | 基于语义 ID 的自回归生成检索 | 映射为语义 ID Token 的历史交互序列 | 受限 Beam Search 解码出的 Top-K 语义 ID | HuggingFace/PyTorch 循环 · [TIGER 复现说明](/torch-rechub/zh/blog/tiger_reproduction) |

---

## 1. HSTUModel [#_1-hstumodel]

**HSTU（Hierarchical Sequential Transduction Units）** 是面向高基数、非平稳推荐序列设计的自回归架构。不同于标准 Transformer 的 Softmax 注意力，HSTU 在每一层执行联合线性投影生成 $$U, V, Q, K$$，引入**相对位置与分桶时间差偏置 $$rab^{p,t}$$**，并采用**点式归一化 SiLU 激活（Pointwise Aggregated Attention）**保留用户兴趣强度信息，再与门控分支 $$U$$ 相乘残差输出：

$$
\text{Attn}(Q, K, V) = \frac{\text{SiLU}\left(Q K^\top + rab^{p,t}\right)}{N} V, \quad Y = f_2\left(\text{LayerNorm}(\text{Attn}) \odot U\right)
$$

```python
import torch
from torch_rechub.models.generative import HSTUModel

model = HSTUModel(
    vocab_size=5000,       # 含 Padding=0 的物品词表总容量
    d_model=128,
    n_heads=4,
    n_layers=2,
    dqk=32,
    dv=32,
    max_seq_len=200,
    num_time_buckets=128,
    time_bucket_unit="seconds",
)

seq_tokens = torch.randint(1, 5000, (4, 50))
time_diffs = torch.zeros_like(seq_tokens)  # 相对查询时刻的秒级时间差
logits = model(seq_tokens, time_diffs)     # 输出形状: [4, 50, 5000]
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `vocab_size` | `int` | 物品词表大小（索引 `0` 固定保留给 Padding） | 必填 |
| `d_model` | `int` | 序列主干隐藏层维度 | `512` |
| `n_heads` / `n_layers` | `int` | 注意力头数 / 堆叠的 `HSTULayer` 层数 | `8` / `4` |
| `dqk` / `dv` | `int` | 每个注意力头的 Query-Key 维度 / Value 与门控 $$U$$ 维度 | `64` / `64` |
| `max_seq_len` | `int` | 支持的最大输入序列长度 | `256` |
| `dropout` | `float` | Dropout 比例 | `0.1` |
| `use_time_embedding` | `bool` | 是否在输入侧叠加时间分桶 Embedding（`time_diffs` 始终参与注意力偏置 $$rab^{p,t}$$） | `True` |
| `num_time_buckets` | `int` | 相对时间差分桶数量 | `128` |
| `time_bucket_fn` | `{"sqrt", "log"}` | 时间差非线性分桶映射函数 | `"sqrt"` |
| `time_bucket_divisor` | `float` | 时间差缩放除数，用于调节桶覆盖的时间跨度 | `1.0` |
| `tie_embeddings` | `bool` | 输出分类投影层是否与输入物品 Embedding 表共享权重 | `True` |

**论文**：Zhai, Jiaqi, et al. *"Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations."* ICML 2024.

---

## 2. HLLMModel [#_2-hllmmodel]

**HLLM（Hierarchical Large Language Model for Recommendation）** 利用预训练大语言模型理解物品富文本信息（如电影片名与题材、图书标题与简介）。为支持单卡高效实验，框架采用**离线提取物品文本向量 + 在线训练用户侧因果序列 Transformer** 的两阶段解耦实现：先用 LLM 提取所有物品的末位 Token 表征保存为 `.pt` 矩阵，训练时冻结物品向量表，由用户编码器聚合历史序列并计算温度缩放余弦相似度。

:::warning[词表索引与矩阵行号对齐铁律]
`item_embeddings` 矩阵的形状必须为 `[vocab_size, d_item]`，其中第 `0` 行对应 Padding 零向量，**第 `i` 行必须严格对应序列词表中编号为 `i` 的物品文本向量**。若行号与 `seq_tokens` 的编码字典错位，张量形状虽不会报错，但模型读取到的物品语义将完全错乱。
:::

```python
import torch
from torch_rechub.models.generative import HLLMModel

# 加载离线预提取的物品文本表征矩阵 [vocab_size, d_item]
item_embeddings = torch.load("item_embeddings_tinyllama.pt", map_location="cpu")

model = HLLMModel(
    item_embeddings=item_embeddings,
    vocab_size=item_embeddings.shape[0],
    d_model=512,
    project_items=True,  # 当 d_model 与原始 LLM 向量维度（如 2048）不一致时，需开启线性投影对齐
    n_heads=8,
    n_layers=2,
    max_seq_len=50,
    dropout=0.1,
    temperature=0.07,
)

seq_tokens = torch.randint(1, item_embeddings.shape[0], (16, 50))
time_diffs = torch.zeros_like(seq_tokens)
logits = model(seq_tokens, time_diffs)  # 输出形状: [16, 50, vocab_size]
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `item_embeddings` | `Tensor \| str` | 二维物品表征张量或 `torch.load` 可读取的 `.pt` 文件路径 | 必填 |
| `vocab_size` | `int` | 含 `PAD=0` 的词表总行数，必须等于 `item_embeddings.shape[0]` | 必填 |
| `d_model` | `int` | 用户侧 Transformer 隐藏层维度 | `512` |
| `project_items` | `bool` | 当 `d_model != item_embeddings.shape[1]` 时设为 `True` 启用可学习投影层 | `False` |
| `n_heads` / `n_layers` | `int` | 因果 Transformer 头数 / 层数 | `8` / `4` |
| `max_seq_len` | `int` | 最大支持序列长度 | `256` |
| `use_rel_pos_bias` / `use_time_embedding` | `bool` | 是否启用相对位置注意力偏置 / 输入时间差 Embedding | `True` / `True` |
| `temperature` | `float` | 归一化余弦相似度除数温度 $$\tau$$ | `0.07` |

**论文**：Chen, Junyi, et al. *"HLLM: Enhancing Sequential Recommendations via Hierarchical Large Language Models for Item and User Modeling."* arXiv:2409.12740 (2024).

---

## 3. RQVAEModel（残差向量量化与语义 ID 构建） [#_3-rqvaemodel-残差向量量化与语义-id-构建]

**RQ-VAE（Residual-Quantized Variational AutoEncoder）** 负责将连续稠密的物品内容向量压缩为定长离散编码序列（**Semantic ID**）。编码器将输入向量降维至潜空间后，第 1 级码本查找最近邻质心向量，第 2 级码本继续对剩余残差向量做最近邻量化，依此类推。具有相似语义的物品天然共享前几级前缀码（如 `<a_12><b_7><c_91>` 与 `<a_12><b_7><c_15>`），同时支持在末级启用 **Sinkhorn-Knopp 最优传输分配**抑制码本坍缩与 ID 哈希碰撞。

```python
import os
import torch
from torch.utils.data import DataLoader
from torch_rechub.models.generative import RQVAEModel
from torch_rechub.trainers.rqvae_trainer import Trainer as RQVAETrainer
from torch_rechub.utils.data import EmbDataset

dataset = EmbDataset("examples/generative/data/amazon-books/processed/item_embeddings_tinyllama.pt")
model = RQVAEModel(
    in_dim=dataset.dim,
    num_emb_list=[256, 256, 256],  # 3 级残差码本，每级 256 个码字
    e_dim=32,                      # 码本潜空间维度
    layers=[512, 256, 128, 64],    # 对称 MLP 编解码器层宽
    sk_epsilons=[0.0, 0.0, 0.003], # 末级启用 Sinkhorn 均衡分配降低冲突率
)

os.makedirs("saved/rqvae", exist_ok=True)
train_loader = DataLoader(dataset, batch_size=512, shuffle=True, num_workers=0)
trainer = RQVAETrainer(model, n_epoch=50, device="cuda:0", model_path="saved/rqvae", eval_step=5)
trainer.fit(train_loader)

# 导出全库物品语义 ID 时必须设 shuffle=False，确保输出字典的键与原始物品行号严格一致
infer_loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
state = torch.load("saved/rqvae/model_best_collision_rate.pth", map_location="cpu")
model.load_state_dict(state)
model.eval()
semantic_ids = model.generate_semantic_ids(
    dataset,
    infer_loader,
    prefix=["<a_{}>", "<b_{}>", "<c_{}>"],
    device=trainer.device,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `in_dim` | `int` | 原始物品连续表征维度 | 必填 |
| `num_emb_list` | `list[int]` | 各级残差量化器的码本大小，列表长度决定每个语义 ID 的 Token 段数 | 必填 |
| `e_dim` | `int` | 量化潜空间维度 | `64` |
| `layers` | `list[int]` | Encoder 隐藏层宽度列表（Decoder 自动按逆序对称构建） | 必填 |
| `loss_type` | `{"mse", "l1"}` | 特征重建损失函数类型 | `"mse"` |
| `sk_epsilons` / `sk_iters` | `list[float]` / `int` | 各级码本的 Sinkhorn 熵正则系数与迭代次数 | — |

---

## 4. TIGERModel [#_4-tigermodel]

**TIGER（Transformer Index for Generative Recommenders）** 将用户的历史物品序列按 `semantic_ids` 展开为语义 Token 串，输入基于 `T5ForConditionalGeneration` 扩展的编码器-解码器模型自回归预测下一物品的各段语义 Token。在线解码阶段，利用全量合法物品语义 ID 构建**前缀树（Trie）**并注入 `prefix_allowed_tokens_fn`，保证每一步束搜索（Beam Search）仅在真实存在的物品分支中扩展，避免生成无效空号。

```python
from transformers import T5Config
from torch_rechub.models.generative.tiger import TIGERModel

# 将所有语义码片段注册为独立词表 Token
tokenizer = TIGERModel.build_tokenizer(["<a_0>", "<a_1>", "<b_0>", "<b_1>", "<c_0>"])
config = T5Config(
    vocab_size=len(tokenizer),
    d_model=128,
    d_ff=512,
    num_layers=4,
    num_heads=4,
    pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.eos_token_id,
    decoder_start_token_id=tokenizer.pad_token_id,
)

model = TIGERModel(config)
model.set_hyper(temperature=1.0)
```

完整的数据集预处理、RQ-VAE 码本导出与受限束搜索评估命令请参考 [TIGER 复现说明](/torch-rechub/zh/blog/tiger_reproduction)。

**论文**：Rajput, Shashank, et al. *"Recommender Systems with Generative Retrieval."* NeurIPS 2023.

---

## 大词表训练与显存优化实践

当物品库规模达到数万至数十万时，`HSTUModel` 与 `HLLMModel` 全词表 Logits 张量 `[batch_size, seq_len, vocab_size]` 会消耗可观显存。使用 `SeqTrainer` 在单张消费级 GPU 上训练时，可通过以下参数组合控制显存峰值：

1. **切换负采样交叉熵（`sampled_softmax`）**：
   将 `SeqTrainer(..., loss_type="sampled_softmax", loss_params={"num_negatives": 128})` 替代全词表 `"cross_entropy"`，训练期仅对正目标与采样的负物品计算内积，显存复杂度从 `O(B · L · V)` 降至 `O(B · L · K)`。
2. **启用混合精度与梯度累积**：
   例如，单卡训练原本每步处理 128 条序列，可以将 DataLoader 的 `batch_size` 调为 32，并设置 `accumulation_steps=4`。每次前向只需保留 32 条序列的激活，累积 4 步后仍按 128 条序列更新一次参数。CUDA 上还可以设置 `amp=True` 启用 FP16 混合精度。
3. **分块全库检索推理**：
   调用 `trainer.predict(test_dl, top_k=10)` 获取每个测试用户的推荐列表，内部按批次流式提取 Top-K 索引，避免一次性拼接全测试集的全词表得分矩阵。
