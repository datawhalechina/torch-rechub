---
title: "HLLM 模型复现说明"
description: "Torch-RecHub 中两阶段解耦版 HLLM 的文本表征提取、词表行号对齐契约与复现指南"
sidebar: {"label": "HLLM 复现说明"}
---

<a id="hllm-模型复现说明"></a>

**HLLM（Hierarchical Large Language Model for Recommendation）** 通过双层架构桥接开放域语义理解与个性化序列行为：底层 **Item LLM** 将物品标题、类目、简介等富文本压缩为稠密内容表征，上层 **User LLM / 序列编码器** 读取用户历史交互的物品表征序列，预测下一交互目标。

为避免每次实验都在单机上联合反向传播数十亿参数的大语言模型，Torch-RecHub 提供了**离线预提取冻结物品文本表征 + 在线训练轻量因果序列 Transformer** 的高效两阶段复现方案。

---

## 一、代码结构与脚本入口 [#一、代码结构与脚本入口]

| 模块 / 脚本路径 | 说明 |
| :--- | :--- |
| `torch_rechub/models/generative/hllm.py` | `HLLMTransformerBlock` 与 `HLLMModel` 主体实现 |
| `torch_rechub/trainers/seq_trainer.py` | 通用序列训练器（支持 `nce`、`sampled_softmax`、`cross_entropy` 与混合精度 `amp`） |
| `examples/generative/data/ml-1m/preprocess_ml_hstu.py` | MovieLens-1M 交互序列切分与 `vocab.pkl` 构建脚本 |
| `examples/generative/data/ml-1m/preprocess_hllm_data.py` | MovieLens 电影标题/题材文本拼接与 LLM 表征提取脚本 |
| `examples/generative/run_hllm_movielens.py` | MovieLens-1M 训练与全库 Top-K 评估脚本 |
| `examples/generative/data/amazon-books/preprocess_amazon_books*.py` & `run_hllm_amazon_books.py` | Amazon Books 序列构建、图书标题/简介表征提取与训练脚本 |

---

## 二、两阶段计算流程与核心对齐契约 [#二、两阶段计算流程与核心对齐契约]

### 阶段一：离线提取物品文本表征 [#阶段一-离线提取物品文本表征]

预处理脚本支持调用以下两种开源预训练语言模型，按统一指令模板提取每个物品输入文本**最后一个 Token 的隐藏层状态**并保存为 `item_embeddings_<model_type>.pt`：

| `--model_type` | HuggingFace 模型标识 | 输出表征维度 |
| :--- | :--- | ---: |
| `tinyllama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `2048` |
| `baichuan2` | `baichuan-inc/Baichuan2-7B-Chat` | `4096` |

```text
Prompt 模板（MovieLens）：
Compress the following sentence into embedding: title: {title}genres: {genres}
```

:::warning[词表编码与 Embedding 矩阵行号严格对齐]
`item_embeddings_<model_type>.pt` 的张量形状为 `[vocab_size, hidden_dim]`：
- 第 `0` 行固定为全零向量（对应序列 Padding 位 `0`）；
- 对于 `vocab.pkl` 中映射关系 `item_to_idx[raw_item_id] == k` 的任意物品，**矩阵第 `k` 行必须存放该物品对应的文本向量**（缺失文本元数据的物品回退为零向量）。两个预处理脚本必须共享同一个输出目录以复用同一份 `vocab.pkl`，切勿混用不同批次生成的词表与向量矩阵。
:::

### 阶段二：在线训练用户侧因果序列编码器 [#阶段二-在线训练用户侧因果序列编码器]

模型前向计算流程如下：

```text
seq_tokens [B, L]
  ──▶ 冻结 item_embeddings 查表（若 d_model != d_item 则经可训练线性层投影）
  ──▶ 叠加可学习绝对位置 Embedding 与可选时间分桶 Embedding
  ──▶ 多层 Pre-Norm 因果自注意力 Transformer Blocks（屏蔽未来步与 PAD 键）
  ──▶ 输出隐状态 L2 归一化，与 L2 归一化后的全库物品表征做矩阵乘法并除以温度 τ=0.07
  ──▶ 输出全词表得分 logits [B, L, vocab_size]
```

训练阶段对序列中所有非 Padding 位置执行移位下一物品预测（`logits[:, i, :] -> seq_tokens[:, i + 1]`，末位预测留出目标 `targets`）。由于模型内部已除以 `temperature`，外部损失函数保持单位温度 `1.0` 即可。

---

## 三、环境准备与本地模型缓存 [#三、环境准备与本地模型缓存]

1. 在仓库根目录安装生成式推荐可选依赖（若选用 `baichuan2` 等依赖 SentencePiece 分词器的模型，请额外安装 `pip install sentencepiece`）：

```bash
uv sync --extra generative
```

2. **预缓存 HuggingFace 权重**：
   文本表征提取脚本默认以 `local_files_only=True` 检查本地 HuggingFace 缓存目录，避免在无外网计算节点上意外挂起。请先在可联网环境执行 `huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0` 下载模型，或将已有缓存同步至计算节点的 `HF_HOME` 目录。

---

## 四、标准复现命令 [#四、标准复现命令]

### 1. MovieLens-1M 复现流程 [#_1-movielens-1m-复现流程]

以下命令均在**仓库根目录**下执行，产出文件默认保存在 `examples/generative/data/ml-1m/processed/`：

```bash
# 1. 构建按时间留一法切分的交互序列与词表 vocab.pkl
uv run python examples/generative/data/ml-1m/preprocess_ml_hstu.py

# 2. 基于同一份 vocab.pkl 提取 TinyLlama 电影文本向量
uv run --extra generative python examples/generative/data/ml-1m/preprocess_hllm_data.py \
    --model_type tinyllama \
    --device cuda

# 3. 训练用户侧序列编码器并评估测试集 HR@{10,50,200} 与 NDCG@{10,50,200}
mkdir -p outputs/hllm_ml
uv run --extra generative python examples/generative/run_hllm_movielens.py \
    --model_type tinyllama \
    --device cuda \
    --epoch 10 \
    --batch_size 32 \
    --max_seq_len 50 \
    --d_model 256 \
    --loss_type sampled_softmax \
    --num_negatives 128 \
    --amp \
    --save_dir outputs/hllm_ml
```

### 2. Amazon Books 复现流程 [#_2-amazon-books-复现流程]

序列切分与元数据提取需指定相同的 `--data_source`（默认 `bytedance` 处理版，亦可选 `raw` 原始 SNAP 数据）：

```bash
# 1. 构建图书交互序列与词表
uv run python examples/generative/data/amazon-books/preprocess_amazon_books.py \
    --data_source bytedance \
    --max_seq_len 200 \
    --min_seq_len 5

# 2. 提取图书标题与简介的 TinyLlama 表征矩阵
uv run --extra generative python examples/generative/data/amazon-books/preprocess_amazon_books_hllm.py \
    --data_source bytedance \
    --model_type tinyllama \
    --device cuda

# 3. 启动训练与评估
uv run --extra generative python examples/generative/run_hllm_amazon_books.py \
    --data_dir examples/generative/data/amazon-books/processed \
    --model_type tinyllama \
    --batch_size 64 \
    --epochs 5 \
    --learning_rate 1e-3 \
    --n_layers 2 \
    --dropout 0.1 \
    --max_seq_len 200 \
    --loss_type nce \
    --device cuda
```

---

## 五、显存优化与对比说明 [#五、显存优化与对比说明]

- **显存控制**：全词表打分模式（`nce` / `cross_entropy`）需物化 `[B, L, V]` 张量；在大词表场景下切换 `--loss_type sampled_softmax`、通过 `--d_model` 将 2048/4096 维原始文本向量线性降维后再输入用户 Transformer，并开启 `--amp` 与 `--accumulation_steps`，即可在单张 16 GB 消费级显卡上平稳训练。
- **实现边界**：原论文在大规模集群上采用预训练 LLM 初始化用户编码器并与物品侧编码器端到端联合微调；本仓库实现聚焦于验证“冻结预提取 LLM 物品语义表征 + 轻量因果 Transformer 用户建模”在单卡环境下的特征增益与迁移效率。
