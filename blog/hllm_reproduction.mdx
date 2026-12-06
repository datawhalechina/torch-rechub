---
title: "Reproducing HLLM"
description: "Extracting text representations, aligning vocabulary IDs with embedding rows, and reproducing the two-stage HLLM implementation in Torch-RecHub"
sidebar: {"label": "HLLM Reproduction"}
---

<a id="reproducing-hllm"></a>

**HLLM (Hierarchical Large Language Model for Recommendation)** connects text semantics with personalized interaction sequences. An **item LLM** encodes titles, categories, descriptions, and other text into dense content representations. A **user LLM or sequence encoder** reads the representations of items in the user's history to predict the next interaction.

To avoid backpropagating through billions of language model parameters on one machine for every experiment, Torch-RecHub uses two stages: **extract and freeze item text representations offline, then train a lightweight causal sequence Transformer**.

---

## 1. Source modules and scripts [#_1-source-modules-and-scripts]

| Module or script | Purpose |
| :--- | :--- |
| `torch_rechub/models/generative/hllm.py` | Implementations of `HLLMTransformerBlock` and `HLLMModel`. |
| `torch_rechub/trainers/seq_trainer.py` | Shared sequence trainer supporting `nce`, `sampled_softmax`, `cross_entropy`, and mixed precision (`amp`). |
| `examples/generative/data/ml-1m/preprocess_ml_hstu.py` | Split MovieLens-1M interaction sequences and build `vocab.pkl`. |
| `examples/generative/data/ml-1m/preprocess_hllm_data.py` | Combine movie titles and genres and extract their LLM representations. |
| `examples/generative/run_hllm_movielens.py` | Train on MovieLens-1M and evaluate full-catalog Top-K retrieval. |
| `examples/generative/data/amazon-books/preprocess_amazon_books*.py` and `run_hllm_amazon_books.py` | Build Amazon Books sequences, extract title and description representations, and train the model. |

---

## 2. The two stages and how they share item IDs [#_2-the-two-stages-and-how-they-share-item-ids]

### Stage 1: Extract item text representations offline

The preprocessing script supports two open pretrained language models. It formats each item's text with the same instruction template, extracts the **hidden state of the last token**, and saves the results to `item_embeddings_<model_type>.pt`:

| `--model_type` | Hugging Face model ID | Output dimension |
| :--- | :--- | ---: |
| `tinyllama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `2048` |
| `baichuan2` | `baichuan-inc/Baichuan2-7B-Chat` | `4096` |

```text
Prompt template for MovieLens:
Compress the following sentence into embedding: title: {title}genres: {genres}
```

:::warning[Align vocabulary indices with embedding rows]
The tensor in `item_embeddings_<model_type>.pt` has shape `[vocab_size, hidden_dim]`.
- Row `0` is always a zero vector for the sequence padding token `0`.
- For each item in `vocab.pkl` with `item_to_idx[raw_item_id] == k`, **row `k` must contain that item's text vector**. Items with missing text metadata use a zero vector. Give both preprocessing scripts the same output directory so they use the same `vocab.pkl`. Pair each vocabulary with the embedding matrix produced for that vocabulary.
:::

### Stage 2: Train the causal user sequence encoder

The forward pass proceeds as follows:

```text
seq_tokens [B, L]
  ──▶ Look up frozen item_embeddings (use a trainable linear projection if d_model != d_item).
  ──▶ Add learnable absolute position embeddings and optional time-bucket embeddings.
  ──▶ Apply pre-norm causal Transformer blocks, masking future positions and PAD keys.
  ──▶ L2-normalize the hidden states and catalog item representations, multiply them, and divide by the temperature τ=0.07.
  ──▶ Return full-vocabulary logits [B, L, vocab_size].
```

Training uses shifted next-item prediction at every non-padding position (`logits[:, i, :] -> seq_tokens[:, i + 1]`), with the last position predicting the held-out `targets`. The model already divides by `temperature`, so keep the external loss temperature at `1.0`.

---

## 3. Environment and local model cache [#_3-environment-and-local-model-cache]

1. Install the generative recommendation extra from the repository root. If you use `baichuan2` or another model whose tokenizer requires SentencePiece, also run `pip install sentencepiece`.

```bash
uv sync --extra generative
```

2. **Cache the Hugging Face weights in advance.**
   The text extraction script defaults to `local_files_only=True` so it can read the local Hugging Face cache without hanging on compute nodes that lack internet access. Run `huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0` on a machine with internet access first, or copy an existing cache to the compute node's `HF_HOME` directory.

---

## 4. Reproduction commands [#_4-reproduction-commands]

### 1. MovieLens-1M [#_1-movielens-1m]

Run the commands below from the **repository root**. By default, artifacts are written to `examples/generative/data/ml-1m/processed/`:

```bash
# 1. Split interaction sequences chronologically using leave-one-out and build vocab.pkl.
uv run python examples/generative/data/ml-1m/preprocess_ml_hstu.py

# 2. Use the same vocab.pkl to extract TinyLlama representations of movie text.
uv run --extra generative python examples/generative/data/ml-1m/preprocess_hllm_data.py \
    --model_type tinyllama \
    --device cuda

# 3. Train the user sequence encoder and report test HR@{10,50,200} and NDCG@{10,50,200}.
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

### 2. Amazon Books [#_2-amazon-books]

Use the same `--data_source` for sequence splitting and metadata extraction. The default `bytedance` selects the processed dataset; `raw` selects the original SNAP data.

```bash
# 1. Build book interaction sequences and the vocabulary.
uv run python examples/generative/data/amazon-books/preprocess_amazon_books.py \
    --data_source bytedance \
    --max_seq_len 200 \
    --min_seq_len 5

# 2. Extract a TinyLlama representation matrix from book titles and descriptions.
uv run --extra generative python examples/generative/data/amazon-books/preprocess_amazon_books_hllm.py \
    --data_source bytedance \
    --model_type tinyllama \
    --device cuda

# 3. Train and evaluate.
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

## 5. GPU memory and scope of the reproduction [#_5-gpu-memory-and-scope-of-the-reproduction]

- **GPU memory.** Full-vocabulary scoring (`nce` or `cross_entropy`) materializes a `[B, L, V]` tensor. With a large vocabulary, switch to `--loss_type sampled_softmax` and use `--d_model` to project the original 2048- or 4096-dimensional text vectors to a smaller dimension before the user Transformer. Enabling `--amp` and `--accumulation_steps` makes training practical on a single 16 GB consumer GPU.
- **Scope.** The paper initializes the user encoder from a pretrained LLM and fine-tunes it jointly with the item encoder on a large cluster. This implementation focuses on the feature gains and transfer efficiency of combining frozen, pre-extracted LLM item representations with a lightweight causal user Transformer on a single GPU.
