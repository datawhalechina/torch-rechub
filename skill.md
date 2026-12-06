---
name: torch-rechub
description: "Read the torch-rechub docs instead of answering from memory. A lightweight PyTorch framework for recommendation systems with ranking, matching, multi-task, and serving workflows. Use when a task involves torch-rechub: how it works, how to set it up or configure it, or its API."
---

# torch-rechub

A lightweight PyTorch framework for recommendation systems with ranking, matching, multi-task, and serving workflows.

This skill points you at the torch-rechub docs, at https://datawhalechina.github.io/torch-rechub. When a task involves torch-rechub, read the relevant page before relying on what you remember: the docs are the source of truth, and they change.

## Reading the docs

- Any page as Markdown: add `.md` to its URL (the home page is https://datawhalechina.github.io/torch-rechub/index.md). Every page link below already points at the Markdown.
- [llms.txt](https://datawhalechina.github.io/torch-rechub/llms.txt): every page with a one-line summary.
- [llms-full.txt](https://datawhalechina.github.io/torch-rechub/llms-full.txt): every page in one file, for when you need all of it.
- [JSON API](https://datawhalechina.github.io/torch-rechub/api/docs/pages.json): the page index, with each page as JSON and Markdown.

## Pages

### API

- [torch-rechub API Reference](https://datawhalechina.github.io/torch-rechub/api/api.md)

### Blog

- [Training Retrieval Models and Choosing a Search Metric](https://datawhalechina.github.io/torch-rechub/blog/match.md): Pointwise, pairwise, and listwise training, equivalence of vector search metrics, and softmax temperature scaling
- [Training, Evaluating, and Tuning Ranking Models](https://datawhalechina.github.io/torch-rechub/blog/rank.md): CTR and ranking metrics (AUC, GAUC, and LogLoss), calibration after negative sampling, feature preprocessing, and one-epoch overfitting
- [Reproducing HLLM](https://datawhalechina.github.io/torch-rechub/blog/hllm_reproduction.md): Extracting text representations, aligning vocabulary IDs with embedding rows, and reproducing the two-stage HLLM implementation in Torch-RecHub
- [Reproducing HSTU](https://datawhalechina.github.io/torch-rechub/blog/hstu_reproduction.md): How Torch-RecHub implements Meta's HSTU operators and relative time and position bias, with a reproducible training workflow
- [Reproducing TIGER](https://datawhalechina.github.io/torch-rechub/blog/tiger_reproduction.md): Generating discrete semantic IDs with RQ-VAE residual vector quantization and decoding them with trie-constrained T5 beam search

### Community

- [Frequently Asked Questions](https://datawhalechina.github.io/torch-rechub/community/faq.md): Troubleshoot Torch-RecHub installation, working directories, sample metrics, and shared feature embeddings
- [Contributing](https://datawhalechina.github.io/torch-rechub/community/contributing.md): Report issues, set up a Torch-RecHub development environment, run tests, format code, and contribute recommendation models
- [Changelog](https://datawhalechina.github.io/torch-rechub/community/changelog.md): Torch-RecHub version update history

### Core

- [Core Components](https://datawhalechina.github.io/torch-rechub/core/intro.md): How tensors move through Torch-RecHub, from feature declarations and batching to embeddings, training, evaluation, and export
- [Feature Definitions](https://datawhalechina.github.io/torch-rechub/core/features.md): Declaring dense, sparse, and sequence features in Torch-RecHub, initializing embeddings, and sharing weights across fields
- [Data Pipeline](https://datawhalechina.github.io/torch-rechub/core/data.md): In-memory datasets, task-specific data generators, and streaming large Parquet datasets with Torch-RecHub
- [Training and Evaluation](https://datawhalechina.github.io/torch-rechub/core/evaluation.md): The four Torch-RecHub trainers (CTR, Match, MTL, and Seq), adaptive multi-task optimization, losses, and recommendation metrics

### End-to-end tutorials

- [Tutorial Overview](https://datawhalechina.github.io/torch-rechub/tutorials/intro.md): End-to-end recommendation tutorials and seven in-depth model walkthroughs for Torch-RecHub
- [Click Prediction and Ranking](https://datawhalechina.github.io/torch-rechub/tutorials/ctr.md): Train rankers with tabular feature interactions and user behavior sequences on Criteo and Amazon Electronics samples
- [Two-Tower Candidate Retrieval](https://datawhalechina.github.io/torch-rechub/tutorials/retrieval.md): Build retrieval examples on MovieLens-1M, train with explicit or in-batch negatives, search the item catalog, and evaluate Top-K results
- [Multi-Task Learning](https://datawhalechina.github.io/torch-rechub/tutorials/pipeline.md): Compare MMoE, PLE, and ESMM for joint click and purchase prediction on an Ali-CCP shopping sample

#### Model walkthroughs

##### Ranking

- [DIN Target-Attention Ranking](https://datawhalechina.github.io/torch-rechub/tutorials/models/ranking/din.md): Use the Amazon Electronics sample to configure DIN's local activation unit, align target and history features, and train the model
- [DIEN Interest Evolution Ranking](https://datawhalechina.github.io/torch-rechub/tutorials/models/ranking/dien.md): Build per-step negative histories on Amazon Electronics and train DIEN with its auxiliary loss and AUGRU
- [BST Transformer Ranking](https://datawhalechina.github.io/torch-rechub/tutorials/models/ranking/bst.md): Build behavior sequences on Amazon Electronics, configure positional encodings and attention heads, and train BST

##### Matching

- [YouTubeDNN Retrieval](https://datawhalechina.github.io/torch-rechub/tutorials/models/matching/youtube_dnn.md): Build listwise candidate sets on MovieLens-1M, train YouTubeDNN, and evaluate retrieval with vector search
- [MIND Multi-Interest Retrieval](https://datawhalechina.github.io/torch-rechub/tutorials/models/matching/mind.md): Train MIND with capsule dynamic routing on MovieLens-1M, retrieve candidates for multiple interests, and evaluate the merged results

##### Multi-task

- [Multi-gate Mixture-of-Experts (MMoE)](https://datawhalechina.github.io/torch-rechub/tutorials/models/multi_task/mmoe.md): Configure MMoE experts, gates, and adaptive task weighting for multi-task learning on Census-Income
- [Progressive Layered Extraction (PLE)](https://datawhalechina.github.io/torch-rechub/tutorials/models/multi_task/ple.md): Configure task-specific and shared experts in PLE's CGC layers and train a multi-layer model on Census-Income

### Getting Started

- [Project Overview](https://datawhalechina.github.io/torch-rechub/guide/intro.md): Torch-RecHub's design, layered architecture, and choice of models for recommendation tasks
- [Installation Guide](https://datawhalechina.github.io/torch-rechub/guide/install.md): Requirements, installation from PyPI or source, optional components, and PyTorch builds for different hardware
- [Quick Start](https://datawhalechina.github.io/torch-rechub/guide/quick_start.md): Train DeepFM for click prediction and extract two-tower DSSM embeddings using the repository's sample datasets

### Models

- [Model Library](https://datawhalechina.github.io/torch-rechub/models/intro.md): A guide to more than 30 Torch-RecHub recommendation models, how to choose among them, and how to train them with a common interface
- [Ranking and CTR Prediction Models](https://datawhalechina.github.io/torch-rechub/models/ranking.md): Architectures, constructor parameters, and input requirements for CTR prediction and ranking models in Torch-RecHub
- [Matching and Retrieval Models](https://datawhalechina.github.io/torch-rechub/models/matching.md): Architectures, parameters, and retrieval workflows for two-tower, multi-interest, and sequential session models in Torch-RecHub
- [Multi-Task Learning Models](https://datawhalechina.github.io/torch-rechub/models/mtl.md): Architectures and practical use of SharedBottom, ESMM, MMoE, PLE, and AITM in Torch-RecHub
- [Sequential and Generative Recommendation Models](https://datawhalechina.github.io/torch-rechub/models/generative.md): Architectures and usage of HSTU, HLLM, RQ-VAE, and TIGER for large-scale sequential and generative recommendation in Torch-RecHub

### Serving

- [Production deployment](https://datawhalechina.github.io/torch-rechub/serving/intro.md): An overview of offline indexing, online two-tower ANN retrieval, and ONNX ranking in Torch-RecHub
- [ONNX export and quantization](https://datawhalechina.github.io/torch-rechub/serving/onnx.md): Export dictionary-input models and individual towers to ONNX, then benchmark INT8 and FP16 inference
- [Vector indexing](https://datawhalechina.github.io/torch-rechub/serving/vector_index.md): Compare Faiss, Annoy, and Milvus, choose a distance metric, and evaluate retrieval using the shared ANN index interface
- [Verify inference and retrieval end to end](https://datawhalechina.github.io/torch-rechub/serving/demo.md): Standalone examples for comparing DeepFM predictions in PyTorch and ONNX Runtime and mapping DSSM retrieval results back to item IDs

### Tools

- [Development tools](https://datawhalechina.github.io/torch-rechub/tools/intro.md): An overview of computation graphs, experiment tracking, early stopping, and reproducible benchmarks in Torch-RecHub
- [Model diagrams](https://datawhalechina.github.io/torch-rechub/tools/visualization.md): Trace the forward graph with torchview and Graphviz to inspect layer connections and tensor shapes in Jupyter or export them to a file
- [Experiment tracking](https://datawhalechina.github.io/torch-rechub/tools/tracking.md): Record training metrics in TensorBoard, Weights & Biases, SwanLab, or an internal monitoring platform using the BaseLogger interface
- [Callbacks (early stopping and checkpoints)](https://datawhalechina.github.io/torch-rechub/tools/callbacks.md): How EarlyStopper tracks a validation metric, when trainers save the best weights, and how to use it in a custom loop
- [Benchmarks](https://datawhalechina.github.io/torch-rechub/tools/benchmark.md): Evaluation protocols, results, and reproduction commands for Torch-RecHub on five full public datasets
- [Torch-RecHub](https://datawhalechina.github.io/torch-rechub/index.md): Reproduce 30+ classic and recent recommendation models with a common feature and training interface, from two-tower retrieval, feature crosses for ranking, and multi-task learning to generative recommendation and ONNX deployment.
