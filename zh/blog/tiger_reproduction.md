---
title: "TIGER 复现说明"
description: "基于 RQ-VAE 多级残差向量量化构建离散语义 ID 与 T5 前缀树受限束搜索解码的 TIGER 生成式推荐复现指南"
sidebar: {"label": "TIGER 复现说明"}
---

<a id="tiger-复现说明"></a>

传统双塔召回依赖外部 ANN 向量索引对连续向量做最近邻搜索，而 **TIGER（Transformer Index for Generative Recommenders，NeurIPS 2023）** 开创了基于**离散语义 ID（Semantic ID）**的端到端生成式检索范式：
1. **阶段一（语义索引构建）**：使用多级残差向量量化自编码器（**RQ-VAE**）将每个物品的连续内容向量编码为定长离散码字元组（例如 `<a_12><b_7><c_91>`），语义相近的物品共享相同的高层前缀码；
2. **阶段二（序列自回归生成与受限解码）**：将用户的历史交互物品序列替换为对应的语义 ID Token 串，训练基于 `T5` 的 Seq2Seq 模型直接逐段生成下一物品的语义 ID；推理阶段利用全库合法语义 ID 构建**前缀树（Trie）**约束束搜索（Constrained Beam Search），确保每一步解码生成的编码严格对应物品库中真实存在的候选物品。

---

## 一、核心模块与脚本职责 [#一、核心模块与脚本职责]

| 模块 / 脚本路径 | 核心组件 | 功能说明 |
| :--- | :--- | :--- |
| `torch_rechub/models/generative/rqvae.py` | `RQVAEModel` | 多级残差向量量化编解码器，支持末级 Sinkhorn-Knopp 最优传输分配抑制码本坍缩与哈希碰撞 |
| `torch_rechub/models/generative/tiger.py` | `TIGERModel` | 继承自 `transformers.T5ForConditionalGeneration`，支持语义码词表构建与温度缩放损失 |
| `torch_rechub/utils/data.py` | `TigerSeqDataset`、`Trie` | 将物品 ID 序列展开为语义 Token 串并执行留一法切分；构建合法语义 ID 前缀树回调 `prefix_allowed_tokens_fn` |
| `examples/generative/run_rqvae_amazon_books.py` | RQ-VAE 训练与导出脚本 | 训练残差量化码本并按原始物品索引顺序导出 `semantic_ids.json` |
| `examples/generative/run_tiger_movielens.py` & `run_tiger_amazon_books.py` | TIGER 训练与评估入口 | 支持合成数据烟雾测试、真实数据转换、从头训练 T5 与受限 Beam Search 评估 |

---

## 二、数据格式契约与留一法切分 [#二、数据格式契约与留一法切分]

TIGER 训练与测试阶段读取两份 JSON 文件，两者的物品编号空间必须严格一致：

1. **用户交互序列 `inter.json`**：
   格式为 `{user_id: [item_id_1, item_id_2, ...]}`，按交互时间升序排列，有效 `item_id` 从 `1` 开始编号（`0` 预留给 Padding）。
2. **物品语义 ID 映射表 `semantic_ids.json`**：
   格式为 `{"1": ["<a_12>", "<b_7>", "<c_91>"], ...}`，`inter.json` 中出现的每一个 `item_id` 都必须在 `semantic_ids.json` 中拥有对应的语义 Token 列表。

`TigerSeqDataset` 采用标准留一法（Leave-One-Out）构造三份数据切分：
- **`train`**：对历史前缀 `items[:-2]` 采用滑窗逐位置展开为多条 `(history_prefix, next_item)` 训练样本（因此单个用户至少需要 `4` 次交互才能产生训练样本）；
- **`valid`**：以 `items[:-2]` 为输入历史，预测 `items[-2]`；
- **`test`**：以 `items[:-1]` 为输入历史，预测最后一次交互 `items[-1]`。

---

## 三、运行阶段（`--mode`）说明 [#三、运行阶段-mode-说明]

`run_tiger_movielens.py` 与 `run_tiger_amazon_books.py` 通过 `--mode` 参数控制执行阶段：

| `--mode` 取值 | 行为说明 |
| :--- | :--- |
| `generate-toy-data` | 在本地生成小规模合成交互与语义 ID 文件，用于离线快速验证编码、训练与前缀树解码全通路 |
| `prepare-data` | （MovieLens 专用）读取原始 `ratings.dat`（及可选 `vocab.pkl`）构建真实数据的 `inter.json` |
| `train` | 注册全部语义 ID 独立 Token、调整 Embedding 表维度，随机初始化小型 T5 从头训练并保存词表、配置与模型检查点 |
| `test` | 从检查点目录加载词表与权重，基于 `Trie` 执行受限 Beam Search 并汇报 `Hit@K` 与 `NDCG@K` |
| `all`（默认） | 读取就绪的 `inter.json` 与 `semantic_ids.json`，依次自动执行 `train` 与 `test` |

---

## 四、快速验证与真实数据集复现流程 [#四、快速验证与真实数据集复现流程]

首先在仓库根目录下同步生成式推荐依赖：

```bash
uv sync --extra generative
```

### 1. 使用离线合成数据快速跑通闭环 [#_1-使用离线合成数据快速跑通闭环]

无需下载外部大文件，两条命令即可验证从语义词表构建、T5 训练到受限束搜索评测的完整流程：

```bash
cd examples/generative

# 1. 生成一次离线合成数据（16 位用户、20 件物品）
uv run --extra generative python run_tiger_movielens.py \
    --mode generate-toy-data \
    --data_inter_path ./tmp/tiger-toy/ml/inter.json \
    --data_indice_path ./tmp/tiger-toy/ml/semantic_ids.json \
    --toy_num_users 16 --toy_num_items 20

# 2. 执行训练并在测试集上运行受限 Beam Search 评估
uv run --extra generative python run_tiger_movielens.py \
    --mode all \
    --data_inter_path ./tmp/tiger-toy/ml/inter.json \
    --data_indice_path ./tmp/tiger-toy/ml/semantic_ids.json \
    --output_dir ./tmp/tiger-toy/ml/ckpt \
    --epochs 2 --per_device_batch_size 4 \
    --num_beams 4 --metrics hit@1,ndcg@4 \
    --test_batch_size 2 --num_workers 0
```

> **提示**：评估 `hit@K` / `ndcg@K` 时，束搜索宽度 `--num_beams` 必须大于或等于所评估的最大 $$K$$ 值（例如评估 `hit@10` 时需设置 `--num_beams 10` 或更高）。

### 2. 在真实 MovieLens-1M 数据集上训练 RQ-VAE + TIGER [#_2-在真实-movielens-1m-数据集上训练-rq-vae-tiger]

使用真实数据时，先按 [HLLM 复现说明](/torch-rechub/zh/blog/hllm_reproduction) 生成对齐同一份 `vocab.pkl` 的物品文本向量矩阵 `item_embeddings_tinyllama.pt`（第 `0` 行为 Padding），随后在 `examples/generative/` 目录下依次执行以下三步：

1. **构建对齐同一份 `vocab.pkl` 的交互序列 `inter.json`**：
   ```bash
   uv run --extra generative python run_tiger_movielens.py \
       --mode prepare-data \
       --ratings_path ./data/ml-1m/ratings.dat \
       --vocab_path ./data/ml-1m/processed/vocab.pkl \
       --data_inter_path ./data/ml-1m/tiger/inter.json \
       --min_seq_len 5 --max_his_len 20
   ```

2. **训练 RQ-VAE 残差量化码本并导出 `semantic_ids.json`**：
   ```bash
   uv run --extra generative python run_rqvae_amazon_books.py \
       --data_path ./data/ml-1m/processed/item_embeddings_tinyllama.pt \
       --model_path ./data/ml-1m/tiger \
       --padding_idx 0 --num_workers 0 --device cuda:0
   ```

   在启动 TIGER 训练前，建议运行以下断言脚本确认所有交互物品均已生成合法的语义 ID：
   ```python
   import json

   with open("./data/ml-1m/tiger/inter.json", encoding="utf-8") as f:
       interactions = json.load(f)
   with open("./data/ml-1m/tiger/semantic_ids.json", encoding="utf-8") as f:
       semantic_ids = json.load(f)

   referenced = {str(item) for seq in interactions.values() for item in seq}
   missing = sorted(referenced - set(semantic_ids))
   assert not missing, f"存在缺失语义 ID 的物品编号: {missing[:10]}"
   ```

3. **训练 TIGER 并执行前缀树受限解码评估**：
   ```bash
   uv run --extra generative python run_tiger_movielens.py \
       --mode train \
       --data_inter_path ./data/ml-1m/tiger/inter.json \
       --data_indice_path ./data/ml-1m/tiger/semantic_ids.json \
       --output_dir ./ckpt/tiger_ml

   uv run --extra generative python run_tiger_movielens.py \
       --mode test \
       --ckpt_path ./ckpt/tiger_ml \
       --data_inter_path ./data/ml-1m/tiger/inter.json \
       --data_indice_path ./data/ml-1m/tiger/semantic_ids.json \
       --num_beams 10 --metrics hit@5,hit@10,ndcg@5,ndcg@10
   ```

---

## 五、常见问题排查 [#五、常见问题排查]

1. **`TigerSeqDataset` 报 `KeyError` 找不到物品 ID**：
   说明 `inter.json` 与 `semantic_ids.json` 未共享同一套物品编码词表。请确认 `prepare-data` 阶段传入了与生成 `item_embeddings_*.pt` 相同的 `--vocab_path`，且 RQ-VAE 导出阶段保持 `shuffle=False`。
2. **解码出的语义 ID 被拆碎成普通字符子词，命中率接近零**：
   请确认 `test` 阶段加载的 `--ckpt_path` 指向训练阶段保存了扩展词表（已执行 `add_tokens` 与 `resize_token_embeddings`）的 `--output_dir`，切勿在测试阶段重新加载未经扩展的原始基础分词器。
3. **语义 ID 冲突率（Collision Rate）过高**：
   多个不同物品落入完全相同的码字组合会导致解码歧义。可适当增大 `num_emb_list` 码本容量、增加量化级数，或在 RQ-VAE 末级启用非零 `sk_epsilons`（Sinkhorn 最优传输均衡分配）并在碰撞追加去重后缀索引。
