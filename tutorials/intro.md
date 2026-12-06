---
title: "Tutorial Overview"
description: "End-to-end recommendation tutorials and seven in-depth model walkthroughs for Torch-RecHub"
sidebar: {"label": "Tutorial overview"}
---

<a id="tutorial-overview"></a>

The tutorials have two levels. Each page is **self-contained** and uses sample data from the repository. Open a terminal or Jupyter notebook at the repository root and run the examples on the page in order.

---

## 1. End-to-End Tutorials for Three Recommendation Tasks [#_1-end-to-end-tutorials-for-three-recommendation-tasks]

For developers building their first recommendation pipeline, these tutorials cover loading tables or interaction logs, preprocessing without data leakage, declaring features, training several baselines, and evaluating them offline.

| Tutorial | Dataset and task | Topics covered | Start here |
| :--- | :--- | :--- | :--- |
| **Click prediction and ranking** | Criteo ad impressions and Amazon shopping behavior | Fit vocabularies and scalers on training data, isolate features for fair `WideDeep` / `DeepFM` / `DCN` comparisons, generate chronological histories, and begin ranking with sequences. | [Click Prediction and Ranking](/torch-rechub/tutorials/ctr) |
| **Two-tower candidate retrieval** | MovieLens-1M viewing histories | Offset categorical IDs, compare pointwise and in-batch negative sampling (`in_batch_neg`), extract tower embeddings, search the catalog with Faiss/Annoy, and evaluate `Recall@K`. | [Two-Tower Candidate Retrieval](/torch-rechub/tutorials/retrieval) |
| **Multi-task learning** | Ali-CCP click and purchase logs | Set target column order, compare shared experts in `MMOE` with the layered experts in `PLE`, and train the entire-space `ESMM` with three label columns. Explore adaptive task weighting. | [Multi-Task Learning](/torch-rechub/tutorials/pipeline) |

---

## 2. In-Depth Model Tutorials [#_2-in-depth-model-tutorials]

Some models need specific input construction, sequence masks, or loss functions. These walkthroughs explain the tensor shapes and tuning choices involved.

### Ranking with Behavior Sequences
| Model | What it learns | Tutorial |
| :--- | :--- | :--- |
| **DIN** | A local activation unit (target attention) weights the history of clicks for the current candidate. | [DIN Target-Attention Ranking](/torch-rechub/tutorials/models/ranking/din) |
| **DIEN** | Per-step sampled negatives and an auxiliary loss supervise GRU hidden states. AUGRU models how interests evolve (`loss_mode=False`). | [DIEN Interest Evolution](/torch-rechub/tutorials/models/ranking/dien) |
| **BST** | Appends the candidate to the history and uses positional encoding and a Transformer encoder to capture higher-order co-occurrences. | [BST Transformer Ranking](/torch-rechub/tutorials/models/ranking/bst) |

### Deep and Multi-Interest Retrieval
| Model | What it learns | Tutorial |
| :--- | :--- | :--- |
| **YouTubeDNN** | Listwise cross-entropy over multiple candidates, popularity-based negative sampling, and temperature-scaled inner-product retrieval. | [YouTubeDNN Retrieval](/torch-rechub/tutorials/models/matching/youtube_dnn) |
| **MIND** | Capsule dynamic routing extracts multiple interest vectors per user. The retrieved candidates from each interest are merged for evaluation. | [MIND Multi-Interest Retrieval](/torch-rechub/tutorials/models/matching/mind) |

### Multi-Task Expert Networks
| Model | What it learns | Tutorial |
| :--- | :--- | :--- |
| **MMoE** | Parallel expert representations and a separate softmax gate per task, with examples of configuring and tuning both. | [Multi-gate Mixture-of-Experts](/torch-rechub/tutorials/models/multi_task/mmoe) |
| **PLE** | Customized Gate Control (CGC) separates task-specific and shared experts in layers to reduce negative transfer and trade-offs between tasks. | [Progressive Layered Extraction](/torch-rechub/tutorials/models/multi_task/ple) |

:::tip[Interactive Notebooks]
The `tutorials/` directory at the repository root also contains interactive `.ipynb` notebooks, from `00_QuickStart_CTR_DeepFM.ipynb` to `05_Model_Export_and_Serving.ipynb`. Install Jupyter to run them cell by cell and experiment with hyperparameters.
:::
