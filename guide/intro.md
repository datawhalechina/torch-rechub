---
title: "Project Overview"
description: "Torch-RecHub's design, layered architecture, and choice of models for recommendation tasks"
sidebar: {"label": "Overview"}
---

<a id="project-overview"></a>

![Torch-RecHub banner](/torch-rechub/img/banner.png "Torch-RecHub banner")

**Torch-RecHub** is a lightweight, modular recommender systems framework built on PyTorch. It implements more than 30 classic and recent models under a common interface across four areas: **candidate retrieval (matching), click-through rate prediction and ranking, multi-task learning (MTL), and sequential and generative recommendation**.

The framework combines **readable source code** with **support for the full training and serving workflow**. It is designed for three main uses:

- **Studying algorithms and papers.** Each model is a standard `torch.nn.Module`. You can follow feature interactions, attention mechanisms, and two-tower training layer by layer alongside the original paper.
- **Competitions and comparative experiments.** Common data splits, metrics (AUC, GAUC, LogLoss, Recall@K, NDCG@K, and others), and full-dataset benchmarks make it easy to establish and compare baselines under the same experimental conditions.
- **Development and deployment in small and medium-sized teams.** The framework supports multi-GPU training on one machine, streaming large sharded Parquet datasets, and experiment tracking with W&B, SwanLab, or TensorBoardX. It also includes two-tower vector search with Faiss, Annoy, or Milvus, ONNX export, and INT8/FP16 quantization tools.

---

## Framework Architecture

![Torch-RecHub framework architecture](/torch-rechub/img/project_framework_en.png)

A **`{feature_name: Tensor}` input dictionary** provides a common interface for data processing, model forward passes, and deployment. From the bottom up, the framework has four layers:

1. **Data Pipeline**
   Encoded feature columns and labels are wrapped in standard PyTorch `DataLoader` instances. Use `DataGenerator`, `MatchDataGenerator`, or `SequenceDataGenerator` for datasets that fit in memory. For larger logs, `ParquetIterableDataset` scans data in batches with PyArrow. See [Data Pipeline](/torch-rechub/core/data).
2. **Features and Embeddings**
   Declare input fields with `DenseFeature` for continuous values or dense vectors, `SparseFeature` for categorical IDs, and `SequenceFeature` for padded, fixed-length behavior sequences or multivalued features. With `shared_with`, fields can share an embedding table, such as a movie history and a candidate movie. `EmbeddingLayer` uses these declarations to look up embeddings, mask padding, pool sequences, and concatenate tensors. See [Feature Definitions](/torch-rechub/core/features).
3. **Layers and Models**
   Recommendation building blocks include `FeatureLinear`, `FM`, `CrossNetwork`, `CIN`, `SENET`, `BiLinearInteraction`, `ActivationUnit` (target attention), `AUGRU`, and `HSTULayer`. The framework combines its basic layers (`torch_rechub.basic.layers`) and model-specific operations into complete models for each task. To customize an architecture, start with the model's `forward` method.
4. **Trainers and Serving**
   Task-specific trainers handle combined losses, separate regularization of embedding and dense parameters, validation-based early stopping, and saving the best weights. See [Training and Evaluation](/torch-rechub/core/evaluation). After training, ranking and multi-task models can be exported to ONNX for serving. Retrieval models support exporting the user and item towers separately and building an approximate nearest-neighbor (ANN) index. See the [Serving Overview](/torch-rechub/serving/intro).

---

## Choose a Model for Your Task

Use the stage of the recommendation pipeline and the data you have to find the relevant models and tutorial.

| Task | Objective and inputs | Representative models | Trainer | Further reading |
| :--- | :--- | :--- | :--- | :--- |
| **Candidate retrieval** | Quickly select hundreds or thousands of candidates per user from a large catalog using user profiles, interaction histories, and the full item table. | `DSSM`, `FM`, `YouTubeDNN`, `MIND`, `ComiRec`, `SASRec`, `SINE` | `MatchTrainer` (pointwise, pairwise, and listwise training, plus in-batch negative sampling) | [Retrieval models](/torch-rechub/models/matching) · [Retrieval tutorial](/torch-rechub/tutorials/retrieval) |
| **Ranking / CTR prediction** | Estimate click or conversion scores to rerank candidates using user, item, context, and behavior sequence features. | `WideDeep`, `DeepFM`, `xDeepFM`, `NFM`, `PNN`, `DCNv2`, `FiBiNet`, `AutoInt`, `NCF`, `MLR`, `DIN`, `DIEN`, `BST` | `CTRTrainer` | [Ranking models](/torch-rechub/models/ranking) · [Ranking tutorial](/torch-rechub/tutorials/ctr) |
| **Multi-task learning** | Predict related outcomes such as clicks, add-to-cart events, purchases, or duration in one forward pass while addressing sample selection bias and task conflicts. | `SharedBottom`, `ESMM`, `MMoE`, `PLE`, `AITM` | `MTLTrainer` (optional UWL task loss weighting) | [Multi-task models](/torch-rechub/models/mtl) · [Multi-task tutorial](/torch-rechub/tutorials/pipeline) |
| **Sequential and generative recommendation** | Predict the next item autoregressively from chronological interactions, or generate recommendations with residual-quantized semantic IDs. | `HSTU`, `HLLM`, `RQ-VAE`, `TIGER` | `SeqTrainer` / `RQVAETrainer` | [Generative models](/torch-rechub/models/generative) |

---

## Hardware and Runtime Support

The repository includes small samples of Criteo, MovieLens-1M, Ali-CCP, Amazon Electronics, and other datasets. The default **CPU** configuration can complete training and evaluation on these samples in seconds. For production or larger benchmarks, the framework also supports:

- Training on **NVIDIA GPUs** (CUDA) and **AMD GPUs** (ROCm).
- Training on **Huawei Ascend NPUs** (CANN and `torch-npu`).

## Next Steps

1. Follow the **[Installation Guide](/torch-rechub/guide/install)** to configure Python, install the PyTorch build for your hardware, and add optional dependencies such as `onnx`, `faiss`, or `generative`.
2. Use the **[Quick Start](/torch-rechub/guide/quick_start)** to train a DeepFM ranker and a DSSM two-tower retrieval model locally in a few commands.
3. Visit the **[Model Overview](/torch-rechub/models/intro)** or **[Benchmarks](/torch-rechub/tools/benchmark)** for results and hyperparameter settings on public datasets.
