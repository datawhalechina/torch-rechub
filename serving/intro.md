---
title: "Production deployment"
description: "An overview of offline indexing, online two-tower ANN retrieval, and ONNX ranking in Torch-RecHub"
sidebar: {"label": "Overview"}
---

<a id="production-deployment"></a>

How you serve a trained recommendation model depends on its stage in the pipeline.
- **Candidate retrieval (matching).** Build the item index offline and query it online with the user tower. A scheduled job runs the item tower over the entire catalog and saves the index and an ordered list of item IDs. For each request, the service runs the user tower once and queries the ANN index to retrieve candidate IDs in milliseconds.
- **CTR prediction and ranking (ranking / MTL).** Assemble features online and score the candidates in a batch with ONNX Runtime. Reuse the categorical vocabularies and scaling parameters fitted during training, batch the user and candidate features together, and run the exported ONNX model, optionally quantized, to obtain all ranking scores in one call.

![Deployment pipeline: build the item index offline, retrieve candidates online using the user vector, and score them with the ranking model](/torch-rechub/img/diagrams/en/serving_pipeline.svg)

---

## Deployment artifacts

Version the model and preprocessing metadata together so that training and serving encode features identically.

| Stage | Artifacts to save together | How they are used |
| :--- | :--- | :--- |
| **Ranking / multi-task learning** | `model.onnx` (FP32 / INT8 / FP16), categorical vocabularies (`vocabs`), and numeric scaler (`scaler`) | Encode incoming features and compute click or conversion probabilities with ONNX Runtime. |
| **Two-tower retrieval** | `user_tower.onnx`, the offline vector index (e.g., `item.index`), the ordered item ID map (`item_ids.npy`), and the user-side vocabularies | Run `user_tower.onnx` online, query the index with the user vector, and map the returned row numbers to business `item_id` values. |

---

## Deploy in three steps

### 1. Export an ONNX graph {#_1-export-an-onnx-graph}

The built-in trainers provide an `.export_onnx()` interface. The exporter inspects the feature signature and wraps a `{feature_name: Tensor}` input dictionary as positional tensor inputs for ONNX. See [ONNX export and quantization](/torch-rechub/serving/onnx) for configuration details.

```python
# 1. Export a ranking or multi-task model with a dynamic batch size
ctr_trainer.export_onnx("deepfm_fp32.onnx")

# 2. Export the user and item towers of a retrieval model separately
match_trainer.export_onnx("user_tower.onnx", mode="user")
match_trainer.export_onnx("item_tower.onnx", mode="item")
```

### 2. Quantize for the target hardware {#_2-quantize-for-the-target-hardware}

Keep the original `FP32` model as a baseline. To reduce model size and inference latency, choose dynamic `INT8` for CPU serving or `FP16` for GPU serving.

```python
from torch_rechub.utils.quantization import quantize_model

# Dynamic INT8 weight quantization for CPU inference
quantize_model("deepfm_fp32.onnx", "deepfm_int8.onnx", mode="int8")

# FP16 conversion for GPUs with half-precision acceleration
quantize_model("deepfm_fp32.onnx", "deepfm_fp16.onnx", mode="fp16")
```

### 3. Build and query the ANN index {#_3-build-and-query-the-ann-index}

The context managers returned by `torch_rechub.serving.builder_factory` let you switch between **Faiss**, **Annoy**, and **Milvus** while keeping the same retrieval code. See [vector indexing](/torch-rechub/serving/vector_index).

```python
from torch_rechub.serving import builder_factory

builder = builder_factory("faiss", index_type="HNSW", metric="IP", m=32, efSearch=64)

with builder.from_embeddings(item_embeddings) as indexer:
    row_ids, scores = indexer.query(user_embeddings, top_k=20)
    indexer.save("item_hnsw.index")
```

---

## Verify scores and retrieval before deployment

Run two end-to-end checks locally before putting the model behind a production gateway.
1. Score the same held-out example in PyTorch evaluation mode and ONNX Runtime. Check that the scores agree within floating-point tolerance (e.g., `rtol=1e-4`). For INT8/FP16, also check AUC and LogLoss on the full validation set for significant degradation.
2. Query the two-tower index for one user. Check that converting the returned row numbers with `item_ids.npy` identifies the intended business items.

For complete runnable examples, see [Verify inference and retrieval end to end](/torch-rechub/serving/demo).
