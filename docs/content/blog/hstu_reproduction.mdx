---
title: "Reproducing HSTU"
description: "How Torch-RecHub implements Meta's HSTU operators and relative time and position bias, with a reproducible training workflow"
sidebar: {"label": "HSTU Reproduction"}
---

<a id="reproducing-hstu"></a>

**HSTU (Hierarchical Sequential Transduction Units)** is Meta's generative transduction architecture for industrial sequential recommendation with large vocabularies and nonstationary behavior (ICML 2024). This guide covers the operators in the Torch-RecHub implementation, the conventions for relative time and position bias, differences from the paper's large-scale system, and commands for MovieLens-1M and Amazon Books.

---

## 1. Source modules [#_1-source-modules]

| Module | Key classes or scripts | Responsibility |
| :--- | :--- | :--- |
| `torch_rechub/models/generative/hstu.py` | `HSTUModel` | Item token embeddings, position and time inputs, stacked `HSTUBlock` layers, and an output projection with tied weights. |
| `torch_rechub/basic/layers.py` | `HSTULayer`, `HSTUBlock` | A sequential transduction layer implementing Eqs. 2–4 of the paper, plus the outer residual connection `x = x + layer(x)`. |
| `torch_rechub/utils/hstu_utils.py` | `RelativeBucketedTimeAndPositionBias`, `VocabMask` | Compute relative position and bucketed time-difference biases $$rab^{p,t}$$ on the attention matrix. Mask padding and invalid item IDs at inference. |
| `torch_rechub/utils/data.py` and `trainers/seq_trainer.py` | `SequenceDataGenerator`, `SeqTrainer` | Construct four-tensor sequence batches; train with shifted autoregressive cross-entropy or sampled softmax; provide AMP and Top-K evaluation. |
| `examples/generative/` | `run_hstu_movielens.py`, `run_hstu_amazon_books.py` | End-to-end preprocessing, training, and full-catalog ranking evaluation with `HR@K` and `NDCG@K`. |

> `hstu_utils.py` also contains the older `RelPosBias` used by `HLLMModel`. For the attention implementation used by `HSTUModel`, see `RelativeBucketedTimeAndPositionBias`.

---

## 2. `HSTULayer` operators and their equations [#_2-hstulayer-operators-and-their-equations]

### 1. Joint projection and pointwise nonlinearity (Eq. 2) [#_1-joint-projection-and-pointwise-nonlinearity-eq-2]

`HSTULayer` uses pre-normalization. Apply `LayerNorm` to the input, then use one linear projection to produce gate $$U$$, values $$V$$, queries $$Q$$, and keys $$K$$. Apply `SiLU` to the whole projection before splitting it:

```python
proj_out = F.silu(self.proj1(self.norm_in(x)))
U, V, Q, K = torch.split(proj_out, [...], dim=-1)
```

### 2. Pointwise aggregation and relative time and position bias (Eq. 3) [#_2-pointwise-aggregation-and-relative-time-and-position-bias-eq-3]

Row-wise `Softmax` in standard Transformer attention normalizes away information about total activity and the number of relevant interactions. HSTU adds the relative position and time-difference bias $$rab^{p,t}$$, applies **pointwise `SiLU` and divides by the maximum sequence length $$N$$**, then applies a lower-triangular causal mask and a mask for non-padding positions:

```python
scores = Q @ K.transpose(-2, -1) + rab(time_diffs, seq_len)
attn_weights = F.silu(scores) / max_seq_len
attn_weights = attn_weights.masked_fill(~causal_and_valid_mask, 0.0)
AV = attn_weights @ V
```

### 3. Gated output projection and outer residual (Eq. 4) [#_3-gated-output-projection-and-outer-residual-eq-4]

Normalize the aggregated context with `LayerNorm`. Multiply it elementwise by the gate $$U$$, which passed through `SiLU` in step 1. The output projection `proj2` maps the result back to `d_model` dimensions, and the outer `HSTUBlock` adds the residual:

```python
gated = self.norm_attn(AV) * U
layer_out = self.proj2(self.dropout(gated))
x = x + layer_out
```

To keep position or time biases from leaking signals into padding, the model zeros the positions where `seq_tokens == 0` (PAD) both after summing input embeddings and after the backbone output.

---

## 3. Relative bias $$rab^{p,t}$$ and time-difference conventions [#_3-relative-bias-rab-p-t-and-time-difference-conventions]

During preprocessing, each sequence position receives a nonnegative offset in seconds from `query_time`, usually the timestamp of the last interaction in the example's history:

$$
\text{time\_diffs}[i] = t_{\text{query}} - t_i
$$

When `RelativeBucketedTimeAndPositionBias` computes the interval between steps $$(i, j)$$, the shared anchor $$t_{\text{query}}$$ cancels, leaving the actual time gap $$|t_i - t_j|$$ in seconds. `time_bucket_unit` selects the unit used to assign buckets. Constructing `HSTUModel` directly defaults to minutes, while the MovieLens script below defaults to seconds. Both start from a difference measured in seconds:

```text
dt = abs(time_diffs[i] - time_diffs[j])
if time_bucket_unit == "minutes":
    dt = dt / 60.0
bucket_id = clamp(floor(fn(max(dt, 1e-6)) / time_bucket_divisor), 0, num_time_buckets)
```

Here `fn` is set by `time_bucket_fn`, either `sqrt` or `log`. The attention heads share the same relative position and time-bucket bias tables through broadcasting. If the forward call omits `time_diffs`, only the relative position bias is used.

---

## 4. Training protocol and reproduction steps [#_4-training-protocol-and-reproduction-steps]

### 1. One sequence per user with supervision at multiple positions (`user_sequence`) [#_1-one-sequence-per-user-with-supervision-at-multiple-positions-user-sequence]

The MovieLens preprocessor defaults to `user_sequence`. In chronological order, reserve each user's last interaction as the test target and the penultimate interaction as the validation target. Take at most the most recent `max_seq_len + 1` earlier interactions to build one training sequence. Compute the next-item loss at every non-padding position in parallel (`ignore_index=0`):

```text
logits[:, i, :]  --> predicts seq_tokens[:, i + 1]
logits[:, -1, :] --> predicts the held-out next item, targets
```

### 2. Reproducing MovieLens-1M [#_2-reproducing-movielens-1m]

From the repository root, install the package in editable mode, preprocess the data, and train:

```bash
uv sync

# 1. Preprocess the data. Missing raw ml-1m data is downloaded automatically; use --no_download if it is already present.
uv run python examples/generative/data/ml-1m/preprocess_ml_hstu.py \
    --training_sampling user_sequence \
    --output_dir outputs/hstu_ml/data

# 2. Train with full-vocabulary cross-entropy (101 epochs by default). Select weights on validation and evaluate test HR@K / NDCG@K.
mkdir -p outputs/hstu_ml/model
uv run python examples/generative/run_hstu_movielens.py \
    --dataset_path "$PWD/outputs/hstu_ml/data" \
    --save_dir outputs/hstu_ml/model \
    --device cuda --epoch 101 --batch_size 128
```

For a memory-limited device or a larger vocabulary such as Amazon Books (`preprocess_amazon_books.py` with `run_hstu_amazon_books.py`), use sampled softmax, gradient accumulation, and automatic FP16 mixed precision to reduce peak memory:

```bash
uv run python examples/generative/run_hstu_movielens.py \
    --dataset_path "$PWD/outputs/hstu_ml/data" \
    --save_dir outputs/hstu_ml/model_sampled \
    --device cuda --epoch 20 --batch_size 32 --max_seq_len 100 \
    --loss_type sampled_softmax --num_negatives 128 \
    --accumulation_steps 2 --amp
```

---

## 5. Scope of the reproduction [#_5-scope-of-the-reproduction]

Keep these implementation choices in mind when comparing the repository with the paper:
1. **Single-task item prediction.** The paper interleaves actions such as clicks, likes, and completed views with items in one sequence for multi-task generation. This version focuses on predicting the next item in an item-only sequence.
2. **Additional input representations.** In addition to the relative attention bias $$rab^{p,t}$$, `HSTUModel` retains learnable absolute position embeddings and optional input-side time-bucket embeddings (`use_time_embedding`) for ablations against other sequence baselines under the same data pipeline.
