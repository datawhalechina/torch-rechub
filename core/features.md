---
title: "Feature Definitions"
description: "Declaring dense, sparse, and sequence features in Torch-RecHub, initializing embeddings, and sharing weights across fields"
sidebar: {"label": "Feature Columns"}
---

<a id="feature-definitions"></a>

A recommendation example often contains continuous values (such as price and historical click-through rate), categorical IDs (such as user, city, and category), and variable-length histories (such as a user's recent clicks). `torch_rechub.basic.features` provides three feature classes for these inputs. The model's `EmbeddingLayer` uses the declarations to construct embedding tables, look up vectors, and pool sequences with a padding mask.

![How numerical values, categories, and padded histories from one example enter a model](/torch-rechub/img/diagrams/en/feature_types_flow.svg)

---

## Feature classes and input conventions

Each feature's `name` must match its key in the batch dictionary `x_dict`. Encode categories as integers and pad sequences to a fixed length before passing data to the model.

| Feature class | Input data | Input tensor shape | Values and type | `EmbeddingLayer` output |
| :--- | :--- | :--- | :--- | :--- |
| `DenseFeature` | Continuous scalar or precomputed dense vector | `(B,)` or `(B, embed_dim)` | Real numbers convertible to `float32` | Casts to floating point and concatenates when `squeeze_dim=True`. No embedding lookup. |
| `SparseFeature` | One categorical ID | `(B,)` | `int64` indices in `[0, vocab_size)` | Returns `(B, 1, embed_dim)` after lookup. |
| `SequenceFeature` | Interaction history or multi-hot tags | `(B, seq_len)` | Padded integer indices in `[0, vocab_size)` | `mean` and `sum` return `(B, 1, embed_dim)`. `concat` preserves the time axis and returns `(B, 1, seq_len, embed_dim)`. |

### 1. DenseFeature (continuous or dense features) [#_1-densefeature-continuous-or-dense-features]

Use this class for continuous numbers and precomputed fixed-length vectors that do not need an embedding lookup. Keep the default `embed_dim=1` for a scalar. For a `k`-dimensional vector, specify its width explicitly, for example `embed_dim=8` for eight statistics.

```python
from torch_rechub.basic.features import DenseFeature

age_fea = DenseFeature(name="age", embed_dim=1)
stat_vec_fea = DenseFeature(name="user_stat_vec", embed_dim=8)
```

### 2. SparseFeature (categorical features) [#_2-sparsefeature-categorical-features]

Use this class for single-valued categories. Each `SparseFeature` without `shared_with` has an `nn.Embedding` lookup table of shape `(vocab_size, embed_dim)`.

```python
from torch_rechub.basic.features import SparseFeature

city_fea = SparseFeature(
    name="city",
    vocab_size=100,    # Vocabulary size; valid indices are 0 through 99.
    embed_dim=16,      # Embedding dimension; None infers it from the vocabulary size.
    padding_idx=0,     # Optional: index reserved for missing or out-of-vocabulary (OOV) values.
    shared_with=None,  # Optional: reuse the specified root feature's embedding table.
)
```

:::tip[Automatic embedding dimensions and the upper bound on `vocab_size`]
- If you omit `embed_dim` (`embed_dim=None`), the framework calls `get_auto_embedding_dim(vocab_size)` to compute the dimension using the DCN paper's rule of thumb, $$\lfloor 6 \times \text{vocab\_size}^{0.25} \rfloor$$. Different vocabularies may yield different dimensions. Use `squeeze_dim=True` to concatenate them. Layers that keep the field axis, such as FM, require a common `embed_dim`.
- If you encode categories with `LabelEncoder` and shift them all by `+ 1` to reserve index `0` for padding or OOV values, the largest category ID is `N`. Set `vocab_size` to **`N + 1`** (`data[col].max() + 1`) to keep all indices within the lookup table.
:::

### 3. SequenceFeature (variable-length sequences and multi-valued features) [#_3-sequencefeature-variable-length-sequences-and-multi-valued-features]

Use a sequence feature for a user's interaction history (such as `hist_item_id`) or a multi-valued field (such as a movie's genres). As examples can have different numbers of entries, pad them to a fixed `seq_len` before passing them to the model.

```python
from torch_rechub.basic.features import SequenceFeature

hist_fea = SequenceFeature(
    name="hist_item_id",
    vocab_size=10000,
    embed_dim=32,
    pooling="mean",    # Pooling mode: "mean" | "sum" | "concat"
    shared_with=None,
    padding_idx=0,     # Match the padding value used in preprocessing so pooling masks those positions.
)
```

**Choosing a `pooling` mode**
- `"mean"` (default) uses `InputMask` to mask positions equal to `padding_idx` and averages the remaining vectors. An all-padding sequence returns a zero vector. This is common in two-tower models such as `DSSM` and `YouTubeDNN`.
- `"sum"` masks padding, then sums the vectors at valid positions.
- `"concat"` keeps the full sequence so that a target-attention module or sequence encoder can read individual positions. **Sequence models such as `DIN`, `DIEN`, `BST`, `MIND`, and `ComiRec` require `"concat"`.**

Use separate lookups on the same layer for unpooled histories and ordinary fields. With `squeeze_dim=True`, sparse and mean/sum-pooled embeddings appear in lookup order, followed by the dense values. With `squeeze_dim=False`, multiple unpooled histories must share the same padded length and embedding width.

```python
from torch_rechub.basic.layers import EmbeddingLayer

fields = [SparseFeature("city", 100, 4), SparseFeature("item", 5000, 16, padding_idx=0), DenseFeature("age")]
history = SequenceFeature("history", 5000, 16, pooling="concat", shared_with="item", padding_idx=0)
layer = EmbeddingLayer(fields + [history])
context = layer(x_dict, fields, squeeze_dim=True)  # (B, 4 + 16 + 1)
events = layer(x_dict, [history]).squeeze(1)      # (B, L, 16)
```

:::warning[Set `padding_idx` on `SequenceFeature`]
If you pad histories with `0`, **set `padding_idx=0` explicitly**. With the default `padding_idx=None`, `InputMask` masks only values equal to `-1`. Padding values of `0` would be averaged as real items and distort the user's interest representation.
:::

---

## Initializing embeddings and loading pretrained vectors

`SparseFeature` and `SequenceFeature` initialize their embedding tables from a narrow normal distribution using `RandomNormal(mean=0.0, std=0.0001)`. Use `torch_rechub.basic.initializers` to change the initialization or supply pretrained representations such as multimodal or LLM item vectors:

| Initializer | Parameters and defaults | Behavior |
| :--- | :--- | :--- |
| `RandomNormal` | `(mean=0.0, std=1.0)` | Samples from a normal distribution and zeros the `padding_idx` row if specified. |
| `RandomUniform` | `(minval=0.0, maxval=1.0)` | Samples from a uniform distribution and zeros the `padding_idx` row. |
| `XavierNormal` | `(gain=1.0)` | Applies Glorot normal initialization and zeros the `padding_idx` row. |
| `XavierUniform` | `(gain=1.0)` | Applies Glorot uniform initialization and zeros the `padding_idx` row. |
| `Pretrained` | `(embedding_weight, freeze=True)` | Copies weights from a two-dimensional tensor or array of shape `(vocab_size, embed_dim)`. `freeze=True` freezes them, and `freeze=False` fine-tunes them on the downstream task. |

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

# Row i of the pretrained matrix must correspond to the item encoded as i. If 0 denotes padding, zero weights[0] beforehand.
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

## Sharing an embedding table across fields (`shared_with`) [#sharing-an-embedding-table-across-fields-shared-with]

A candidate `movie_id` and a user's click history `hist_movie_id` use the same movie ID space. Set `shared_with="movie_id"` to share a single `nn.Embedding` table. This reduces the parameter count and gives each movie the same vector in the history and the candidate set:

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.basic.layers import EmbeddingLayer

# Root feature (shared_with=None): creates and owns the table in EmbeddingLayer.embed_dict.
target_item = SparseFeature("movie_id", vocab_size=5000, embed_dim=16, padding_idx=0)

# Referring feature: point shared_with to the root feature's name to reuse its table on lookup.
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

**Three rules for `shared_with`**
1. **Use the same vocabulary.** All fields sharing a table must use the same mapping from raw IDs to indices.
2. **Include the root feature.** `EmbeddingLayer` registers only features with `shared_with=None` in `embed_dict`. If several fields share a table (for example, the positive and sampled negative sequences in `DIEN`), each field's `shared_with` **must point directly to the root name** such as `"target_item_id"`. A sequence feature that itself sets `shared_with` cannot serve as an intermediate reference.
3. **Set `padding_idx` in both places.** On the root `SparseFeature`, `padding_idx=0` fixes row 0 of `nn.Embedding` at zero and excludes it from gradient updates. On the `SequenceFeature`, `padding_idx=0` tells `InputMask` to skip padding during pooling or attention. Use the same index in both places.

---

## Isolating feature instances when comparing models [#feature-instances-and-embedding-ownership]

The first time `get_embedding_layer()` is called on a `SparseFeature` or `SequenceFeature`, the feature caches the new `nn.Embedding` instance in `self.embed`.

:::warning[Avoid accidentally sharing weights between models]
When comparing models in one script (for example, training `WideDeep` followed by `DeepFM`), **give each model its own `Feature` instances**. `features.copy()` only copies the outer list. Reusing the objects inside it gives the second model the first model's trained embeddings and compromises the comparison.
:::

Define a **feature factory** that creates fresh `Feature` objects for each model:

```python
from torch_rechub.basic.features import SparseFeature
from torch_rechub.basic.layers import EmbeddingLayer

def build_sparse_features():
    return [
        SparseFeature(name="city", vocab_size=100, embed_dim=16),
        SparseFeature(name="cate_id", vocab_size=50, embed_dim=16),
    ]

# Each model has an independently initialized embedding table.
emb_model_a = EmbeddingLayer(build_sparse_features())
emb_model_b = EmbeddingLayer(build_sparse_features())
assert emb_model_a.embed_dict["city"] is not emb_model_b.embed_dict["city"]
```
