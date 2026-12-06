---
title: "HSTU 模型复现说明"
description: "Meta HSTU 模型在 Torch-RecHub 中的核心算子公式对齐、相对时空偏置实现与标准复现流程"
sidebar: {"label": "HSTU 复现说明"}
---

<a id="hstu-模型复现说明"></a>

**HSTU（Hierarchical Sequential Transduction Units）** 是 Meta 针对工业级高基数、非平稳序列推荐提出的生成式转导架构（ICML 2024）。本文说明 Torch-RecHub 对 HSTU 核心网络层的算子级复现细节、相对时空偏置计算约定、与原论文大规模系统的简化边界，以及在 MovieLens-1M 和 Amazon Books 上的标准复现命令。

---

## 一、源码模块映射 [#一、源码模块映射]

| 模块路径 | 核心类 | 职责说明 |
| :--- | :--- | :--- |
| `torch_rechub/models/generative/hstu.py` | `HSTUModel` | 物品 Token Embedding、位置/时间输入表征、`HSTUBlock` 堆叠与权重绑定（Tied）输出投影 |
| `torch_rechub/basic/layers.py` | `HSTULayer`、`HSTUBlock` | 实现原论文 Eq. 2～4 的单层顺序转导单元及层外残差连接 `x = x + layer(x)` |
| `torch_rechub/utils/hstu_utils.py` | `RelativeBucketedTimeAndPositionBias`、`VocabMask` | 计算注意力矩阵上的相对位置与分桶时间差偏置 $$rab^{p,t}$$；推理阶段屏蔽 Padding 或非法物品 ID |
| `torch_rechub/utils/data.py` & `trainers/seq_trainer.py` | `SequenceDataGenerator`、`SeqTrainer` | 四元组序列批次构建、移位自回归交叉熵 / Sampled Softmax 训练、AMP 混合精度与 Top-K 评估 |
| `examples/generative/` | `run_hstu_movielens.py`、`run_hstu_amazon_books.py` | 端到端预处理、训练与 `HR@K` / `NDCG@K` 全库排序评估脚本 |

> 注：`hstu_utils.py` 中另保留了旧版 `RelPosBias` 供 `HLLMModel` 使用；阅读 `HSTUModel` 注意力实现时以 `RelativeBucketedTimeAndPositionBias` 为准。

---

## 二、`HSTULayer` 核心算子与论文公式对齐 [#二、hstulayer-核心算子与论文公式对齐]

### 1. 联合投影与点式非线性变换（论文 Eq. 2） [#_1-联合投影与点式非线性变换-论文-eq-2]

`HSTULayer` 采用 Pre-Norm 设计，先对输入做 `LayerNorm`，再经单层线性投影一次性生成门控项 $$U$$、值 $$V$$、查询 $$Q$$ 与键 $$K$$，并在切分前统一施加 `SiLU` 激活：

```python
proj_out = F.silu(self.proj1(self.norm_in(x)))
U, V, Q, K = torch.split(proj_out, [...], dim=-1)
```

### 2. 点式聚合注意力与相对时空偏置（论文 Eq. 3） [#_2-点式聚合注意力与相对时空偏置-论文-eq-3]

不同于标准 Transformer 对注意力得分执行行归一化 `Softmax`（会强制抹平活跃度与相关历史数量的总量信息），HSTU 在加上相对位置与时间差偏置 $$rab^{p,t}$$ 后，使用 **`SiLU` 点式激活除以最大序列长度 $$N$$** 进行归一化，并施加因果下三角与非 Padding 掩码：

```python
scores = Q @ K.transpose(-2, -1) + rab(time_diffs, seq_len)
attn_weights = F.silu(scores) / max_seq_len
attn_weights = attn_weights.masked_fill(~causal_and_valid_mask, 0.0)
AV = attn_weights @ V
```

### 3. 门控交互投影与层外残差（论文 Eq. 4） [#_3-门控交互投影与层外残差-论文-eq-4]

聚合后的上下文向量经 `LayerNorm` 归一化后，与已在第 1 步经过 `SiLU` 激活的门控分支 $$U$$ 逐元素相乘，再通过输出线性层 `proj2` 映射回 `d_model` 维，并由外层 `HSTUBlock` 执行残差相加：

```python
gated = self.norm_attn(AV) * U
layer_out = self.proj2(self.dropout(gated))
x = x + layer_out
```

为彻底阻断位置或时间偏置在填充位产生信号泄漏，模型在输入 Embedding 相加后与主干输出后均显式将 `seq_tokens == 0`（PAD）对应的位置清零。

---

## 三、相对时空偏置 $$rab^{p,t}$$ 与时间差约定 [#三、相对时空偏置-rab-p-t-与时间差约定]

预处理阶段为序列中每个位置计算相对锚点时刻 `query_time`（通常取该样本历史序列末次交互时间戳）的非负秒级时间差：

$$
\text{time\_diffs}[i] = t_{\text{query}} - t_i
$$

当 `RelativeBucketedTimeAndPositionBias` 计算任意两步 $$(i, j)$$ 之间的时间间隔时，公共锚点 $$t_{\text{query}}$$ 自动抵消，还原出两事件之间的真实间隔秒数 $$|t_i - t_j|$$，再按 `time_bucket_unit` 选择分桶单位。直接构造 `HSTUModel` 时默认用分钟；下文的 MovieLens 脚本默认用秒。两种配置都从秒级时间差开始计算：

```text
dt = abs(time_diffs[i] - time_diffs[j])
if time_bucket_unit == "minutes":
    dt = dt / 60.0
bucket_id = clamp(floor(fn(max(dt, 1e-6)) / time_bucket_divisor), 0, num_time_buckets)
```

其中 `fn` 由 `time_bucket_fn` 指定，可选 `sqrt` 或 `log`。当前实现由各注意力头广播共享同一组相对位置与时间桶偏置表；若前向未传入 `time_diffs`，则自动退化为纯相对位置偏置。

---

## 四、训练协议与标准复现流程 [#四、训练协议与标准复现流程]

### 1. 每用户单序列多位置监督（`user_sequence`） [#_1-每用户单序列多位置监督-user-sequence]

MovieLens 预处理脚本默认采用 `user_sequence` 采样策略：按时间留出每位用户最后一次交互作为测试目标、倒数第二次作为验证目标，截取此前最近至多 `max_seq_len + 1` 次交互构造单条训练序列，并在全部非 Padding 位置上并行计算下一物品预测损失（`ignore_index=0`）：

```text
logits[:, i, :]  --> 预测 seq_tokens[:, i + 1]
logits[:, -1, :] --> 预测留出的下一目标物品 targets
```

### 2. MovieLens-1M 复现命令 [#_2-movielens-1m-复现命令]

在仓库根目录下安装可编辑环境并执行预处理与训练：

```bash
uv sync

# 1. 生成预处理数据（若本地缺少原始 ml-1m 数据会自动下载；已有文件可附加 --no_download）
uv run python examples/generative/data/ml-1m/preprocess_ml_hstu.py \
    --training_sampling user_sequence \
    --output_dir outputs/hstu_ml/data

# 2. 全词表交叉熵标准训练（默认 101 轮，按验证集指标保存最佳权重并评估测试集 HR@K / NDCG@K）
mkdir -p outputs/hstu_ml/model
uv run python examples/generative/run_hstu_movielens.py \
    --dataset_path "$PWD/outputs/hstu_ml/data" \
    --save_dir outputs/hstu_ml/model \
    --device cuda --epoch 101 --batch_size 128
```

若在显存受限设备或更大词表数据集（如 Amazon Books，`preprocess_amazon_books.py` + `run_hstu_amazon_books.py`）上运行，可开启负采样 Softmax、梯度累积与 FP16 自动混合精度降低显存峰值：

```bash
uv run python examples/generative/run_hstu_movielens.py \
    --dataset_path "$PWD/outputs/hstu_ml/data" \
    --save_dir outputs/hstu_ml/model_sampled \
    --device cuda --epoch 20 --batch_size 32 --max_seq_len 100 \
    --loss_type sampled_softmax --num_negatives 128 \
    --accumulation_steps 2 --amp
```

---

## 五、与原论文实现的边界对照 [#五、与原论文实现的边界对照]

对照阅读原论文与本仓库实现时，请留意以下工程简化边界：
1. **单任务物品序列预测**：原论文同时将动作类型（点击/点赞/完播）与物品交错编码为统一行动序列（Action + Item Interleaving）做多任务生成；本实现聚焦核心的纯物品序列下一项预测任务。
2. **输入侧辅助表征**：除核心注意力上的相对偏置 $$rab^{p,t}$$ 外，`HSTUModel` 外层保留了可学习绝对位置 Embedding 与可选输入侧时间桶 Embedding（`use_time_embedding`），便于与其他序列基线在同一数据流水线下开展消融实验。
