---
title: "Torch-RecHub"
description: "Reproduce 30+ classic and recent recommendation models with a common feature and training interface, from two-tower retrieval, feature crosses for ranking, and multi-task learning to generative recommendation and ONNX deployment."
mode: "custom"
sidebar: {"hidden": true}
---

<div className="rechub-home">
<section className="rechub-hero" aria-labelledby="torch-rechub">
  <h1 id="torch-rechub" className="rechub-brand">
    <img src="/torch-rechub/img/home-banner.webp" alt="Torch-RecHub" width="1440" height="686" fetchpriority="high" data-no-zoom />
  </h1>
  <div className="rechub-hero-copy">
    <h2 id="a-modular-pytorch-framework-for-recommender-systems">A modular PyTorch framework for recommender systems</h2>
    <p>Reproduce 30+ recommendation models with one PyTorch interface, from two-tower retrieval and ranking to generative recommendation and ONNX deployment.</p>
    <div className="rechub-actions">
      <a href="/torch-rechub/guide/quick_start">Quick start</a>
      <a href="/torch-rechub/models/intro">Explore the model library</a>
    </div>
    <div className="rechub-serving"><a href="/torch-rechub/serving/intro">Deployment and quantization</a></div>
  </div>
</section>

<section className="rechub-section">
## Tutorials

**[Run your first model in five minutes](/torch-rechub/guide/quick_start)**

Use the bundled Criteo and MovieLens samples to evaluate DeepFM and extract DSSM user and item embeddings locally.

**[Choose a model for your application](/torch-rechub/models/intro)**

Compare retrieval, ranking, multi-task, and generative models to find a baseline that fits your data.

**[Verify inference and retrieval end to end](/torch-rechub/serving/demo)**

Compare PyTorch and ONNX Runtime predictions on real test samples, then retrieve candidates from a user vector and map them back to the original item IDs.

</section>

<section className="rechub-section">
## Model library and tools

**[Click-through rate prediction and ranking](/torch-rechub/models/ranking)**

Wide&Deep, DeepFM, DCNv2, FiBiNet, and AutoInt model feature interactions, including explicit higher-order crosses. DIN, DIEN, and BST model how user interests evolve over a sequence of events.

Explore ranking models

**[Two-tower and multi-interest retrieval](/torch-rechub/models/matching)**

DSSM, YouTubeDNN, MIND, ComiRec, SASRec, and other models support pointwise, pairwise, or listwise training, in-batch negatives, and separate tower export.

Explore retrieval models

**[Multi-task learning](/torch-rechub/models/mtl)**

Train SharedBottom, ESMM, MMoE, PLE, and AITM. Use uncertainty weighting (UWL) to learn task loss weights during training.

Explore multi-task models

**[Sequential and generative recommendation](/torch-rechub/models/generative)**

Use HSTU and HLLM for large-scale sequential recommendation, or run the TIGER retrieval pipeline with RQ-VAE semantic IDs and trie-constrained decoding.

Explore generative models

**[ONNX export and inference quantization](/torch-rechub/serving/onnx)**

Export models that take dictionary inputs as ONNX graphs with dynamic batch sizes using a wrapper. Apply dynamic INT8 quantization for CPU inference or FP16 conversion for GPU inference.

Explore ONNX deployment

**[ANN retrieval](/torch-rechub/serving/vector_index)**

Use the same builder and indexer interfaces with Faiss, Annoy, or Milvus to build large item-vector indexes and retrieve top-K candidates online.

Explore vector indexes

**[Visualization and benchmarks](/torch-rechub/tools/benchmark)**

Draw forward computation graphs with torchview, track experiments with TensorBoardX, W&B, or SwanLab, and reproduce full-dataset benchmarks on public data.

View benchmarks

**[Feature definitions and streaming data](/torch-rechub/core/data)**

Declare dense, sparse, and fixed-length sequence features, share embeddings across fields, and stream large Parquet shards with PyArrow during training.

Explore the data pipeline

</section>
</div>
