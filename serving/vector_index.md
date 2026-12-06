---
title: "Vector indexing"
description: "Compare Faiss, Annoy, and Milvus, choose a distance metric, and evaluate retrieval using the shared ANN index interface"
sidebar: {"label": "Vector Indexing"}
---

<a id="vector-indexing"></a>

After training a two-tower or multi-interest model, build an **approximate nearest neighbor (ANN)** index over the candidate item vectors. `torch_rechub.serving` exposes **Faiss**, **Annoy**, and **Milvus** through a common builder and indexer context-manager interface. The same queries work for offline retrieval evaluation and online service prototypes.

![Build an index from the item tower's embedding matrix and map the returned row numbers back to the original item IDs](/torch-rechub/img/diagrams/en/vector_index_builder_indexer.svg)

---

## Choose a retrieval backend

| Backend | Optional extra | Storage and runtime | Index types | Distance metrics | Typical use |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Faiss** | `faiss` | In-process, in-memory index. Use `.save()` to serialize it to one file. | `"Flat"`, `"HNSW"`, `"IVF"` | `"IP"` (inner product), `"L2"` | Exact search baselines with `Flat`; high-throughput, single-machine retrieval over millions or tens of millions of items |
| **Annoy** | `annoy` | Static file index built from random projection trees, with `mmap` for sharing pages across processes | Forest of random projection trees (`n_trees`) | `"angular"`, `"dot"`, `"euclidean"` | Lightweight services with a relatively static catalog and multiple workers sharing a read-only local index |
| **Milvus** | `milvus` | Standalone distributed vector database service with a client-server architecture | `"FLAT"`, `"HNSW"`, `"IVF_FLAT"` | `"COSINE"`, `"IP"`, `"L2"` | Testing integration with a vector database for real-time insertion, updates, deletion, search, and horizontal scaling |

:::warning[Distance metrics and score ordering]
The second tensor returned by `indexer.query(user_embeddings, top_k)` depends on the metric. Column 0 contains the closest candidate regardless of the metric's sort order.
- **Similarity (larger is closer).** Faiss `"IP"`, Annoy `"dot"`, and Milvus `"IP"` and `"COSINE"`. For L2-normalized tower embeddings such as those from `DSSM`, `YoutubeDNN`, and `MIND`, inner product equals cosine similarity.
- **Distance (smaller is closer).** Faiss and Milvus `"L2"` return squared Euclidean distance. Annoy supports `"angular"` and `"euclidean"`. When merging retrieval channels for reranking, account for the direction of each score before adding them together.
:::

---

## The builder and indexer interface

Create any backend with the factory function `builder_factory(backend, **config)`.
1. The `builder` holds the index parameters and distance metric.
2. Enter `with builder.from_embeddings(item_embeddings) as indexer:` to get a ready-to-query `BaseIndexer`. Use `builder.from_index_file(path)` to open an index from disk.
3. Call `ids, scores = indexer.query(user_embeddings, top_k=K)` to query a batch.

```python
import torch
from torch_rechub.serving import builder_factory

# Generate 64-dimensional vectors for 1,000 candidate items and 10 query users
item_embeddings = torch.nn.functional.normalize(torch.randn(1000, 64), p=2, dim=1)
user_embeddings = torch.nn.functional.normalize(torch.randn(10, 64), p=2, dim=1)

builder = builder_factory("faiss", index_type="Flat", metric="IP")

# Build the index, query the top 10 for each user, and save it locally
with builder.from_embeddings(item_embeddings) as indexer:
    row_ids, scores = indexer.query(user_embeddings, top_k=10)
    indexer.save("item_flat.index")

# Reload the index and query it directly
with builder.from_index_file("item_flat.index") as indexer:
    row_ids, scores = indexer.query(user_embeddings, top_k=10)
```

:::info[Map index rows to original item IDs]
Valid entries in the `row_ids` tensor returned by `indexer.query` (shape `(n_users, top_k)`, dtype `int64`) are **zero-based row numbers** in `item_embeddings`; for example, `7` refers to `item_embeddings[7]`. Save the original item IDs in the same order alongside the index. Faiss pads results with `-1` if it finds fewer than `top_k` candidates. Filter those rows before looking up IDs. See [Verify inference and retrieval end to end](/torch-rechub/serving/demo).
:::

---

## Backend parameters and examples

### 1. Faiss [#_1-faiss]

Install with `pip install "torch-rechub[faiss]"` or `uv sync --extra faiss`.

| Parameter | Type | Default | Index type | Description |
| :--- | :--- | :--- | :--- | :--- |
| `index_type` | `str` | `"Flat"` | All | `"Flat"` (exact exhaustive search), `"HNSW"` (hierarchical navigable small-world graph), or `"IVF"` (inverted file index) |
| `metric` | `str` | `"L2"` | All | `"L2"` (squared Euclidean distance) or `"IP"` (inner product, recommended for L2-normalized vectors) |
| `m` | `int` | `32` | `"HNSW"` only | Maximum number of neighbor connections per node. A larger value improves recall and uses more memory. |
| `efSearch` | `int \| None` | `None` | `"HNSW"` only | Size of the candidate queue explored during search. A larger value trades latency for accuracy. |
| `nlists` | `int` | `100` | `"IVF"` only | Number of coarse clusters, typically $$\sqrt{N} \sim 4\sqrt{N}$$. The training set must contain at least as many samples as clusters. |
| `nprobe` | `int \| None` | `None` | `"IVF"` only | Number of nearby clusters scanned at query time. Adjust to trade recall against latency. |

```python
from torch_rechub.serving import builder_factory

# Example HNSW graph index
hnsw_builder = builder_factory(
    "faiss",
    index_type="HNSW",
    metric="IP",
    m=32,
    efSearch=64,
)

# Example IVF inverted file index
ivf_builder = builder_factory(
    "faiss",
    index_type="IVF",
    metric="IP",
    nlists=100,
    nprobe=10,
)
```

---

### 2. Annoy [#_2-annoy]

Install with `pip install "torch-rechub[annoy]"`. If no prebuilt package is available on Windows and the C++ build fails, see the [FAQ](/torch-rechub/community/faq) for Visual C++ Build Tools.

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `d` | `int` | Required | Vector dimension. Must match `embeddings.shape[1]`. |
| `metric` | `str` | `"angular"` | `"angular"` (angular distance), `"euclidean"` (Euclidean distance), or `"dot"` (inner product) |
| `n_trees` | `int` | `10` | Number of random projection trees. More trees improve recall but increase index size and build time. |
| `threads` | `int` | `-1` | Number of build threads. `-1` uses all available CPU cores. |
| `searchk` | `int` | `-1` | Maximum number of tree nodes to inspect per query. `-1` uses the default `n_trees * top_k`. |

```python
from torch_rechub.serving import builder_factory

annoy_builder = builder_factory(
    "annoy",
    d=64,
    metric="angular",
    n_trees=50,
    searchk=200,
)

with annoy_builder.from_embeddings(item_embeddings) as indexer:
    row_ids, distances = indexer.query(user_embeddings, top_k=10)
    indexer.save("movies.ann")
```

---

### 3. Milvus [#_3-milvus]

Install the client with `pip install "torch-rechub[milvus]"`. Start a reachable local or remote Milvus Standalone or Cluster instance first. The default address is `localhost:19530`. See the [Milvus deployment guide](https://milvus.io/docs/install_standalone-docker.md).

:::info[Temporary collection lifetime]
`MilvusBuilder.from_embeddings` is designed for offline evaluation and integration testing. Entering the `with` block creates a temporary collection with a random UUID suffix, inserts the vectors, and builds the index. **Leaving the block calls `collection.drop()` and disconnects.** The Milvus backend therefore has no local-file `.save()` or `.from_index_file()`. Manage long-lived production collections separately with the `pymilvus` client.
:::

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `d` | `int` | Required | Vector dimension |
| `index_type` | `str` | `"FLAT"` | `"FLAT"`, `"HNSW"`, or `"IVF_FLAT"` |
| `metric` | `str` | `"COSINE"` | `"COSINE"`, `"IP"`, or `"L2"` |
| `m` / `ef` | `int` / `int \| None` | `30` / `None` | Maximum neighbor connections and search candidate depth for `"HNSW"` |
| `nlist` / `nprobe` | `int` / `int \| None` | `128` / `None` | Number of coarse clusters and number of clusters to probe for `"IVF_FLAT"` |
| `host` / `port` / `name` | `str` / `int` / `str` | `"localhost"` / `19530` / `"rechub"` | Milvus server address, port, and connection alias |

```python
from torch_rechub.serving import builder_factory

milvus_builder = builder_factory(
    "milvus",
    d=64,
    index_type="HNSW",
    metric="COSINE",
    m=32,
    ef=64,
    host="localhost",
    port=19530,
)

with milvus_builder.from_embeddings(item_embeddings) as indexer:
    row_ids, scores = indexer.query(user_embeddings, top_k=10)
```

---

## Evaluate retrieval over the full catalog

This evaluation function queries any ANN backend with embeddings from a two-tower model, recovers the original IDs, and uses `topk_metrics` to compute `Recall@K` and `NDCG@K`. For multi-interest models such as `MIND` or `ComiRec`, query each of a user's $$K$$ interest vectors, then merge and deduplicate the results. See the [MIND tutorial](/torch-rechub/tutorials/models/matching/mind).

```python
import collections
import numpy as np
import pandas as pd
import torch
from torch_rechub.basic.metric import topk_metrics
from torch_rechub.serving import builder_factory

def evaluate_ann_retrieval(
    user_embedding: torch.Tensor,
    item_embedding: torch.Tensor,
    test_user: dict,
    all_item: dict,
    user_col: str = "user_id",
    item_col: str = "movie_id",
    raw_id_maps_path: str = "./raw_id_maps.npy",
    topk: int = 10,
    backend: str = "faiss",
    **backend_kwargs,
) -> dict:
    dim = item_embedding.shape[1]
    defaults = {
        "faiss": {"index_type": "Flat", "metric": "IP"},
        "annoy": {"d": dim, "metric": "angular", "n_trees": 20},
        "milvus": {"d": dim, "index_type": "FLAT", "metric": "IP"},
    }
    if backend not in defaults:
        raise ValueError(f"Unsupported backend: {backend}")

    config = {**defaults[backend], **backend_kwargs}
    builder = builder_factory(backend, **config)

    user_emb_cpu = user_embedding.detach().cpu().float()
    item_emb_cpu = item_embedding.detach().cpu().float()
    user_map, item_map = np.load(raw_id_maps_path, allow_pickle=True)

    # 1. Build the index and map each returned row number to the original item_id
    pred_dict = {}
    with builder.from_embeddings(item_emb_cpu) as indexer:
        row_ids, _ = indexer.query(user_emb_cpu, top_k=topk)
        for i, enc_uid in enumerate(test_user[user_col]):
            rows = row_ids[i].numpy()
            enc_item_ids = all_item[item_col][rows[rows >= 0]]
            pred_dict[user_map[enc_uid]] = [item_map[iid] for iid in enc_item_ids]

    # 2. Collect the test interactions by user and compute top-K metrics
    gt_df = pd.DataFrame({
        user_col: pd.Series(test_user[user_col]).map(user_map),
        item_col: pd.Series(test_user[item_col]).map(item_map),
    })
    ground_truth = gt_df.groupby(user_col)[item_col].apply(list).to_dict()
    return topk_metrics(y_true=ground_truth, y_pred=pred_dict, topKs=[topk])
```
