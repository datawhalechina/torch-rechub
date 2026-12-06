---
layout: home

hero:
  name: "Torch-RecHub"
  text: "A modular PyTorch framework for recommender systems"
  tagline: "Reproduce 30+ classic and recent recommendation models with a common feature and training interface, from two-tower retrieval, feature crosses for ranking, and multi-task learning to generative recommendation and ONNX deployment."
  image:
    src: /img/logo.png
    alt: Torch-RecHub
  actions:
    - theme: brand
      text: Quick start
      link: /guide/quick_start
    - theme: alt
      text: Explore the model library
      link: /models/intro
    - theme: alt
      text: Deployment and quantization
      link: /serving/intro

features:
  - icon: Rank
    title: Click-through rate prediction and ranking
    details: Wide&Deep, DeepFM, DCNv2, FiBiNet, and AutoInt model feature interactions, including explicit higher-order crosses. DIN, DIEN, and BST model how user interests evolve over a sequence of events.
    link: /models/ranking
    linkText: Explore ranking models

  - icon: Match
    title: Two-tower and multi-interest retrieval
    details: DSSM, YouTubeDNN, MIND, ComiRec, SASRec, and other models support pointwise, pairwise, or listwise training, in-batch negatives, and separate tower export.
    link: /models/matching
    linkText: Explore retrieval models

  - icon: MTL
    title: Multi-task learning
    details: Train SharedBottom, ESMM, MMoE, PLE, and AITM. Use uncertainty weighting (UWL) to learn task loss weights during training.
    link: /models/mtl
    linkText: Explore multi-task models

  - icon: Gen
    title: Sequential and generative recommendation
    details: Use HSTU and HLLM for large-scale sequential recommendation, or run the TIGER retrieval pipeline with RQ-VAE semantic IDs and trie-constrained decoding.
    link: /models/generative
    linkText: Explore generative models

  - icon: ONNX
    title: ONNX export and inference quantization
    details: Export models that take dictionary inputs as ONNX graphs with dynamic batch sizes using a wrapper. Apply dynamic INT8 quantization for CPU inference or FP16 conversion for GPU inference.
    link: /serving/onnx
    linkText: Explore ONNX deployment

  - icon: ANN
    title: ANN retrieval
    details: Use the same builder and indexer interfaces with Faiss, Annoy, or Milvus to build large item-vector indexes and retrieve top-K candidates online.
    link: /serving/vector_index
    linkText: Explore vector indexes

  - icon: Runs
    title: Visualization and benchmarks
    details: Draw forward computation graphs with torchview, track experiments with TensorBoardX, W&B, or SwanLab, and reproduce full-dataset benchmarks on public data.
    link: /tools/benchmark
    linkText: View benchmarks

  - icon: Data
    title: Feature definitions and streaming data
    details: Declare dense, sparse, and fixed-length sequence features, share embeddings across fields, and stream large Parquet shards with PyArrow during training.
    link: /core/data
    linkText: Explore the data pipeline
---

<div class="home-badges">
  <span>Candidate retrieval</span>
  <span>CTR ranking</span>
  <span>Multi-task learning</span>
  <span>Generative recommendation</span>
  <span>ONNX quantization</span>
  <span>ANN retrieval</span>
  <span>Experiment tracking</span>
  <span>Full-dataset benchmarks</span>
</div>

<div class="home-quick-grid">
  <a class="home-quick-card" href="./guide/quick_start">
    <strong>Run your first model in five minutes</strong>
    <span>Use the bundled Criteo and MovieLens samples to evaluate DeepFM and extract DSSM user and item embeddings locally.</span>
  </a>
  <a class="home-quick-card" href="./models/intro">
    <strong>Choose a model for your application</strong>
    <span>Compare retrieval, ranking, multi-task, and generative models to find a baseline that fits your data.</span>
  </a>
  <a class="home-quick-card" href="./serving/demo">
    <strong>Verify inference and retrieval end to end</strong>
    <span>Compare PyTorch and ONNX Runtime predictions on real test samples, then retrieve candidates from a user vector and map them back to the original item IDs.</span>
  </a>
</div>
