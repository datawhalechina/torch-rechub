---
title: "Sequential and Generative Recommendation Models"
description: "Architectures and usage of HSTU, HLLM, RQ-VAE, and TIGER for large-scale sequential and generative recommendation in Torch-RecHub"
seo: {"title": "Generative Recommendation Models"}
sidebar: {"label": "Generative Models"}
---

<a id="sequential-and-generative-recommendation-models"></a>

Advances in large models and autoregressive sequence architectures have made **generative recommendation** a major research direction: a unified sequence generation task can replace a cascade of recommendation modules. Torch-RecHub implements two representative approaches in `torch_rechub.models.generative`.

1. **Large-scale discriminative autoregressive sequence models (`HSTUModel` and `HLLMModel`)**
   These models encode the context at each position in a user's interaction history. At each step, they predict the next item by scoring the candidate vocabulary with dot products or temperature-scaled cosine similarity. Both use `SeqTrainer`.
2. **Generative retrieval with discrete semantic IDs (`RQVAEModel` and `TIGERModel`)**
   A multi-stage residual vector quantizer (`RQVAEModel`) compresses dense item content representations into hierarchical discrete codes, or semantic IDs, such as `<a_12><b_7><c_91>`. An encoder-decoder (`TIGERModel`) then generates the next item's semantic ID autoregressively with trie-constrained beam search.

---

## Model comparison

| Model | Approach | Main inputs | Output | Training and further reading |
| :--- | :--- | :--- | :--- | :--- |
| `HSTUModel` | Autoregressive hierarchical sequential transduction | Item ID sequence `seq_tokens` and relative time differences `time_diffs` in seconds | Vocabulary scores of shape `(B, L, vocab_size)` | `SeqTrainer` · [Reproducing HSTU](/torch-rechub/blog/hstu_reproduction) |
| `HLLMModel` | Precomputed LLM text representations and a causal Transformer | Item ID sequence and a frozen matrix of precomputed item text embeddings | Temperature-scaled cosine logits of shape `(B, L, vocab_size)` | `SeqTrainer` · [Reproducing HLLM](/torch-rechub/blog/hllm_reproduction) |
| `RQVAEModel` | Multi-stage residual vector quantization (codebook learning) | Precomputed dense text or multimodal item representations `(N_items, D_in)` | Reconstructed vectors, quantization loss, and an exported semantic ID dictionary | `RQVAETrainer` · [Reproducing TIGER](/torch-rechub/blog/tiger_reproduction) |
| `TIGERModel` | Autoregressive retrieval with semantic IDs | Historical interactions mapped to semantic ID tokens | Top-K semantic IDs decoded with constrained beam search | Hugging Face/PyTorch loop · [Reproducing TIGER](/torch-rechub/blog/tiger_reproduction) |

---

## 1. HSTUModel [#_1-hstumodel]

**HSTU (Hierarchical Sequential Transduction Units)** is an autoregressive architecture for high-cardinality, nonstationary recommendation sequences. Each layer jointly projects its inputs into $$U, V, Q, K$$, adds a **relative position and bucketed time bias $$rab^{p,t}$$**, and uses **pointwise aggregation with a SiLU activation** in place of standard Transformer softmax attention. This preserves information about the strength of user interests. The layer multiplies the result by gate $$U$$ before the residual update:

$$
\text{Attn}(Q, K, V) = \frac{\text{SiLU}\left(Q K^\top + rab^{p,t}\right)}{N} V, \quad Y = f_2\left(\text{LayerNorm}(\text{Attn}) \odot U\right)
$$

```python
import torch
from torch_rechub.models.generative import HSTUModel

model = HSTUModel(
    vocab_size=5000,       # Item vocabulary size, including padding ID 0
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
time_diffs = torch.zeros_like(seq_tokens)  # Time differences from the query time, in seconds
logits = model(seq_tokens, time_diffs)     # Output shape: [4, 50, 5000]
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `vocab_size` | `int` | Item vocabulary size. Index `0` is reserved for padding. | Required |
| `d_model` | `int` | Hidden dimension of the sequence model | `512` |
| `n_heads` / `n_layers` | `int` | Number of attention heads / number of stacked `HSTULayer` layers | `8` / `4` |
| `dqk` / `dv` | `int` | Per-head query/key dimension / dimension of the value and gate $$U$$ | `64` / `64` |
| `max_seq_len` | `int` | Maximum input sequence length | `256` |
| `dropout` | `float` | Dropout rate | `0.1` |
| `use_time_embedding` | `bool` | Add a time-bucket embedding to the input. `time_diffs` also contributes to the attention bias $$rab^{p,t}$$ regardless of this setting. | `True` |
| `num_time_buckets` | `int` | Number of relative time buckets | `128` |
| `time_bucket_fn` | `{"sqrt", "log"}` | Nonlinear function for mapping time differences to buckets | `"sqrt"` |
| `time_bucket_divisor` | `float` | Divisor that scales the time difference and controls the time span covered by each bucket | `1.0` |
| `tie_embeddings` | `bool` | Share weights between the output classification projection and the input item embedding table | `True` |

**Paper:** Zhai, Jiaqi, et al. *"Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations."* ICML 2024.

---

## 2. HLLMModel [#_2-hllmmodel]

**HLLM (Hierarchical Large Language Model for Recommendation)** uses a pretrained language model to encode rich item text, such as movie titles and genres or book titles and descriptions. To support efficient single-GPU experiments, the implementation separates **offline item text encoding** from **training the user-side causal Transformer**. An LLM extracts the final token representation of each item and saves the vectors as a `.pt` matrix. During training, the item table stays frozen while the user encoder aggregates the history and computes temperature-scaled cosine similarity.

:::warning[Align vocabulary indices with matrix rows]
`item_embeddings` must have shape `[vocab_size, d_item]`. Row `0` is the zero vector for padding. **Row `i` must contain the text embedding of the item whose sequence vocabulary ID is `i`.** A mismatch with the `seq_tokens` encoding dictionary leaves the tensor shapes valid, but associates the sequence with the wrong items.
:::

```python
import torch
from torch_rechub.models.generative import HLLMModel

# Load precomputed item text representations [vocab_size, d_item]
item_embeddings = torch.load("item_embeddings_tinyllama.pt", map_location="cpu")

model = HLLMModel(
    item_embeddings=item_embeddings,
    vocab_size=item_embeddings.shape[0],
    d_model=512,
    project_items=True,  # Enable the projection when d_model differs from the original LLM dimension (e.g., 2048)
    n_heads=8,
    n_layers=2,
    max_seq_len=50,
    dropout=0.1,
    temperature=0.07,
)

seq_tokens = torch.randint(1, item_embeddings.shape[0], (16, 50))
time_diffs = torch.zeros_like(seq_tokens)
logits = model(seq_tokens, time_diffs)  # Output shape: [16, 50, vocab_size]
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `item_embeddings` | `Tensor \| str` | Two-dimensional item representation tensor, or the path to a `.pt` file readable with `torch.load` | Required |
| `vocab_size` | `int` | Vocabulary size including `PAD=0`. Must equal `item_embeddings.shape[0]`. | Required |
| `d_model` | `int` | Hidden dimension of the user-side Transformer | `512` |
| `project_items` | `bool` | Set to `True` to learn a projection when `d_model != item_embeddings.shape[1]` | `False` |
| `n_heads` / `n_layers` | `int` | Number of heads / layers in the causal Transformer | `8` / `4` |
| `max_seq_len` | `int` | Maximum supported sequence length | `256` |
| `use_rel_pos_bias` / `use_time_embedding` | `bool` | Enable relative position attention bias / time-difference embeddings at the input | `True` / `True` |
| `temperature` | `float` | Temperature $$\tau$$ used to divide normalized cosine scores | `0.07` |

**Paper:** Chen, Junyi, et al. *"HLLM: Enhancing Sequential Recommendations via Hierarchical Large Language Models for Item and User Modeling."* arXiv:2409.12740 (2024).

---

## 3. RQVAEModel (residual vector quantization and semantic IDs) [#_3-rqvaemodel-residual-vector-quantization-and-semantic-ids]

**RQ-VAE (Residual-Quantized Variational AutoEncoder)** compresses dense item content vectors into fixed-length sequences of discrete codes, or **semantic IDs**. The encoder projects an item into latent space. The first codebook selects the nearest centroid; the next quantizes the remaining residual, and subsequent levels repeat this process. Items with similar meanings can share prefix codes, as in `<a_12><b_7><c_91>` and `<a_12><b_7><c_15>`. The final level supports **Sinkhorn-Knopp optimal transport assignment** to reduce codebook collapse and ID collisions.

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
    num_emb_list=[256, 256, 256],  # Three residual codebooks with 256 entries each
    e_dim=32,                      # Latent codebook dimension
    layers=[512, 256, 128, 64],    # Layer widths of the symmetric MLP encoder and decoder
    sk_epsilons=[0.0, 0.0, 0.003], # Use Sinkhorn assignment at the last level to reduce collisions
)

os.makedirs("saved/rqvae", exist_ok=True)
train_loader = DataLoader(dataset, batch_size=512, shuffle=True, num_workers=0)
trainer = RQVAETrainer(model, n_epoch=50, device="cuda:0", model_path="saved/rqvae", eval_step=5)
trainer.fit(train_loader)

# Keep shuffle=False so the dictionary keys follow the original catalog rows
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

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `in_dim` | `int` | Dimension of the original continuous item representation | Required |
| `num_emb_list` | `list[int]` | Size of each residual codebook. The length of the list sets the number of quantization token segments in each semantic ID. | Required |
| `e_dim` | `int` | Quantization latent dimension | `64` |
| `layers` | `list[int]` | Encoder hidden layer widths. The decoder uses the same widths in reverse order. | Required |
| `loss_type` | `{"mse", "l1"}` | Feature reconstruction loss | `"mse"` |
| `sk_epsilons` / `sk_iters` | `list[float]` / `int` | Sinkhorn entropy regularization coefficients per codebook / number of iterations | — |

---

## 4. TIGERModel [#_4-tigermodel]

**TIGER (Transformer Index for Generative Recommenders)** expands a user's history into a sequence of semantic tokens using `semantic_ids`. An encoder-decoder based on `T5ForConditionalGeneration` predicts the next item's semantic ID one segment at a time. For inference, a **prefix trie** built from all valid item IDs is passed to `prefix_allowed_tokens_fn`. Each beam search step can only extend a prefix along a branch that corresponds to an item in the catalog.

```python
from transformers import T5Config
from torch_rechub.models.generative.tiger import TIGERModel

# Register each semantic code segment as a separate vocabulary token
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

For the complete dataset preprocessing, RQ-VAE codebook export, and constrained beam search evaluation commands, see [Reproducing TIGER](/torch-rechub/blog/tiger_reproduction).

**Paper:** Rajput, Shashank, et al. *"Recommender Systems with Generative Retrieval."* NeurIPS 2023.

---

## Training with large vocabularies on a single GPU

With tens or hundreds of thousands of items, the full-vocabulary logits tensor `[batch_size, seq_len, vocab_size]` in `HSTUModel` and `HLLMModel` can consume considerable GPU memory. The following `SeqTrainer` options control peak memory on a single consumer GPU.

1. **Use sampled cross-entropy (`sampled_softmax`).**
   Replace full-vocabulary `"cross_entropy"` with `SeqTrainer(..., loss_type="sampled_softmax", loss_params={"num_negatives": 128})`. Training computes dot products for the positive target and sampled negatives, reducing the memory required for logits from `O(B · L · V)` to `O(B · L · K)`.
2. **Combine mixed precision and gradient accumulation.**
   For example, if a single GPU originally processes 128 sequences per step, set the DataLoader's `batch_size` to 32 and `accumulation_steps=4`. Each forward pass holds activations for 32 sequences, and each parameter update still covers 128 sequences after four steps. Set `amp=True` on CUDA to enable FP16 mixed precision.
3. **Score the full catalog in chunks.**
   Call `trainer.predict(test_dl, top_k=10)` to get each test user's recommendations. The trainer extracts top-K indices in batches without assembling the full score matrix for the entire test set.
