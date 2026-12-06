---
title: "Reproducing TIGER"
description: "Generating discrete semantic IDs with RQ-VAE residual vector quantization and decoding them with trie-constrained T5 beam search"
sidebar: {"label": "TIGER Reproduction"}
---

<a id="reproducing-tiger"></a>

Traditional two-tower retrieval searches continuous vectors using an external approximate nearest-neighbor index. **TIGER (Transformer Index for Generative Recommenders, NeurIPS 2023)** instead performs end-to-end generative retrieval with **discrete semantic IDs**:
1. **Stage 1: Build the semantic index.** A residual vector-quantized autoencoder (**RQ-VAE**) encodes each item's continuous content vector as a fixed-length tuple of discrete codes, for example `<a_12><b_7><c_91>`. Semantically similar items share high-level prefixes.
2. **Stage 2: Generate the next item with constrained decoding.** Replace the items in a user's history with their semantic ID tokens. Train a `T5` sequence-to-sequence model to generate the next item's semantic ID one token at a time. At inference, build a **prefix tree (trie)** of valid catalog IDs and use it to constrain beam search. Every prefix must lead to an existing catalog item.

---

## 1. Modules and entry points [#_1-modules-and-entry-points]

| Module or script | Component | Purpose |
| :--- | :--- | :--- |
| `torch_rechub/models/generative/rqvae.py` | `RQVAEModel` | Multi-stage residual vector quantization encoder and decoder. Supports Sinkhorn–Knopp optimal transport at the final stage to reduce codebook collapse and code collisions. |
| `torch_rechub/models/generative/tiger.py` | `TIGERModel` | Extends `transformers.T5ForConditionalGeneration` with a semantic code vocabulary and temperature-scaled loss. |
| `torch_rechub/utils/data.py` | `TigerSeqDataset`, `Trie` | Expand item sequences into semantic tokens, build leave-one-out splits, and construct the `prefix_allowed_tokens_fn` callback from valid semantic ID prefixes. |
| `examples/generative/run_rqvae_amazon_books.py` | RQ-VAE training and export | Train the residual codebooks and export `semantic_ids.json` in original item-index order. |
| `examples/generative/run_tiger_movielens.py` and `run_tiger_amazon_books.py` | TIGER training and evaluation | Run a synthetic smoke test, convert real data, train T5 from scratch, and evaluate with constrained beam search. |

---

## 2. Input formats and leave-one-out splitting [#_2-input-formats-and-leave-one-out-splitting]

TIGER reads two JSON files for training and testing. Both must use exactly the same item numbering:

1. **User interaction sequences (`inter.json`)**
   Format: `{user_id: [item_id_1, item_id_2, ...]}`, with items in ascending interaction time. Valid `item_id` values start at `1`, and `0` is reserved for padding.
2. **Item-to-semantic-ID mapping (`semantic_ids.json`)**
   Format: `{"1": ["<a_12>", "<b_7>", "<c_91>"], ...}`. Every `item_id` in `inter.json` must have a list of semantic tokens in `semantic_ids.json`.

`TigerSeqDataset` uses a standard leave-one-out strategy to construct the three splits:
- **`train`:** Slide a window over `items[:-2]` to create a `(history_prefix, next_item)` example at each position. A user needs at least `4` interactions to contribute a training example.
- **`valid`:** Use `items[:-2]` as history and predict `items[-2]`.
- **`test`:** Use `items[:-1]` as history and predict the last interaction, `items[-1]`.

---

## 3. Execution stages (`--mode`) [#_3-execution-stages-mode]

`run_tiger_movielens.py` and `run_tiger_amazon_books.py` select the stage using `--mode`:

| `--mode` | What it does |
| :--- | :--- |
| `generate-toy-data` | Generate a small local dataset of synthetic interactions and semantic IDs for an offline check of encoding, training, and trie-based decoding. |
| `prepare-data` | MovieLens only. Read the original `ratings.dat` and optionally `vocab.pkl` to build `inter.json` from real data. |
| `train` | Register each semantic code as a separate token, resize the embedding table, train a small randomly initialized T5 from scratch, and save the vocabulary, configuration, and checkpoints. |
| `test` | Load the vocabulary and weights from a checkpoint, run beam search constrained by the `Trie`, and report `Hit@K` and `NDCG@K`. |
| `all` (default) | Read the prepared `inter.json` and `semantic_ids.json`, then run `train` followed by `test`. |

---

## 4. Quick validation and reproduction on real data [#_4-quick-validation-and-reproduction-on-real-data]

From the repository root, install the optional generative recommendation dependencies:

```bash
uv sync --extra generative
```

### 1. Test the full workflow with synthetic data [#_1-test-the-full-workflow-with-synthetic-data]

These two commands exercise semantic vocabulary construction, T5 training, and constrained beam-search evaluation without downloading a large dataset:

```bash
cd examples/generative

# 1. Generate the offline synthetic dataset once (16 users and 20 items).
uv run --extra generative python run_tiger_movielens.py \
    --mode generate-toy-data \
    --data_inter_path ./tmp/tiger-toy/ml/inter.json \
    --data_indice_path ./tmp/tiger-toy/ml/semantic_ids.json \
    --toy_num_users 16 --toy_num_items 20

# 2. Train, then evaluate on the test set using constrained beam search.
uv run --extra generative python run_tiger_movielens.py \
    --mode all \
    --data_inter_path ./tmp/tiger-toy/ml/inter.json \
    --data_indice_path ./tmp/tiger-toy/ml/semantic_ids.json \
    --output_dir ./tmp/tiger-toy/ml/ckpt \
    --epochs 2 --per_device_batch_size 4 \
    --num_beams 4 --metrics hit@1,ndcg@4 \
    --test_batch_size 2 --num_workers 0
```

> **Tip:** When evaluating `hit@K` or `ndcg@K`, set the beam width `--num_beams` to at least the largest requested $$K$$. For example, evaluating `hit@10` requires `--num_beams 10` or higher.

### 2. Train RQ-VAE and TIGER on MovieLens-1M [#_2-train-rq-vae-and-tiger-on-movielens-1m]

For real data, first follow [Reproducing HLLM](/torch-rechub/blog/hllm_reproduction) to generate an item text matrix `item_embeddings_tinyllama.pt` aligned with the same `vocab.pkl` (row `0` is padding). Then run these three steps in `examples/generative/`:

1. **Build interaction sequences `inter.json` aligned with the same `vocab.pkl`.**
   ```bash
   uv run --extra generative python run_tiger_movielens.py \
       --mode prepare-data \
       --ratings_path ./data/ml-1m/ratings.dat \
       --vocab_path ./data/ml-1m/processed/vocab.pkl \
       --data_inter_path ./data/ml-1m/tiger/inter.json \
       --min_seq_len 5 --max_his_len 20
   ```

2. **Train the RQ-VAE residual codebooks and export `semantic_ids.json`.**
   ```bash
   uv run --extra generative python run_rqvae_amazon_books.py \
       --data_path ./data/ml-1m/processed/item_embeddings_tinyllama.pt \
       --model_path ./data/ml-1m/tiger \
       --padding_idx 0 --num_workers 0 --device cuda:0
   ```

   Before training TIGER, use this assertion to verify that every item in the interactions has a semantic ID:
   ```python
   import json

   with open("./data/ml-1m/tiger/inter.json", encoding="utf-8") as f:
       interactions = json.load(f)
   with open("./data/ml-1m/tiger/semantic_ids.json", encoding="utf-8") as f:
       semantic_ids = json.load(f)

   referenced = {str(item) for seq in interactions.values() for item in seq}
   missing = sorted(referenced - set(semantic_ids))
   assert not missing, f"Item IDs missing a semantic ID: {missing[:10]}"
   ```

3. **Train TIGER and evaluate with trie-constrained decoding.**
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

## 5. Troubleshooting [#_5-troubleshooting]

1. **`TigerSeqDataset` raises a `KeyError` for a missing item ID.**
   The item encodings in `inter.json` and `semantic_ids.json` do not match. Pass the same `--vocab_path` to `prepare-data` that you used to generate `item_embeddings_*.pt`, and keep `shuffle=False` during RQ-VAE export.
2. **The decoder splits semantic IDs into ordinary subwords, and the hit rate is near zero.**
   During `test`, point `--ckpt_path` to the training `--output_dir` that contains the extended vocabulary saved after `add_tokens` and `resize_token_embeddings`. Loading the original base tokenizer at test time loses the semantic tokens.
3. **The semantic ID collision rate is too high.**
   Different items with identical code tuples make decoding ambiguous. Increase the codebook sizes in `num_emb_list`, add quantization stages, or use nonzero `sk_epsilons` for Sinkhorn optimal-transport balancing at the final RQ-VAE stage. Append a distinguishing suffix index to resolve collisions.
