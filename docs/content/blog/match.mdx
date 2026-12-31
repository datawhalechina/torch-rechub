---
title: "Training Retrieval Models and Choosing a Search Metric"
description: "Pointwise, pairwise, and listwise training, equivalence of vector search metrics, and softmax temperature scaling"
sidebar: {"label": "Matching Models Guide"}
---

<a id="training-retrieval-models-and-choosing-a-search-metric"></a>

Two-tower and sequential retrieval models combine **offline representation learning** with **online approximate nearest-neighbor (ANN) search**. A mismatch between the training objective, vector normalization, and search metric can produce a low online recall rate even when training loss converges. It can also put the least relevant items first when merging results from several retrievers. This guide covers the mathematical conventions and tuning choices for retrieval in Torch-RecHub.

---

## 1. Training objectives and `MatchTrainer` modes [#_1-training-objectives-and-matchtrainer-modes]

The same interaction log can supply three forms of supervision. In `MatchTrainer`, select one with `mode`:

| `mode` | Objective | One training example | Loss | Example models |
| :---: | :--- | :--- | :--- | :--- |
| `0` | **Pointwise** binary classification | `(user, item, label ∈ {0, 1})` | Binary cross-entropy `BCELoss`; enabling `in_batch_neg=True` switches to full-batch cross-entropy. | `DSSM`, `FM` |
| `1` | **Pairwise** ranking | `(user, pos_item, neg_item)` | Bayesian personalized ranking loss `BPRLoss` | `FaceBookDSSM`, `SASRec` (positive and negative sequences) |
| `2` | **Listwise** classification over candidates | `(user, pos_item, [neg_1, ..., neg_K])`, with the target at index `0` | Multiclass cross-entropy `CrossEntropyLoss` | `YoutubeDNN`, `MIND`, `ComiRec`, `GRU4Rec`, `SINE` |

### 1. Point-wise (`mode = 0`) [#_1-point-wise-mode-0]

Label positive interactions `1` and sampled negatives `0`, then fit the match probability $$\hat{y} = \sigma(\langle u, v \rangle)$$ for each pair. It is easy to vary the positive-to-negative ratio. Without temperature scaling, the default loss exerts less pressure on fine ranking differences in the tail than a contrastive loss.

### 2. Pair-wise (`mode = 1`) [#_2-pair-wise-mode-1]

For a given user, optimize the difference between the positive score $$s_i^+$$ and negative score $$s_i^-$$ directly, without constraining either score's absolute value. The BPR loss is:

$$
\mathcal{L}_{\text{BPR}} = -\frac{1}{N} \sum_{i = 1}^{N} \ln \sigma\left(s_i^+ - s_i^-\right)
$$

### 3. Listwise training and in-batch negatives (`mode = 2` / `in_batch_neg = True`) [#_3-listwise-training-and-in-batch-negatives-mode-2-in-batch-neg-true]

Treat retrieval as multiclass classification: identify the single positive among the candidates $$\{v^+, v_1^-, \dots, v_K^-\}$$ using temperature-scaled softmax cross-entropy:

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{N} \sum_{i = 1}^{N} \ln \frac{\exp\left(\langle u_i, v_i^+ \rangle / \tau\right)}{\exp\left(\langle u_i, v_i^+ \rangle / \tau\right) + \sum_{k = 1}^{K} \exp\left(\langle u_i, v_{i,k}^- \rangle / \tau\right)}
$$

Enabling `in_batch_neg=True` in `MatchTrainer` removes the need to generate a `neg_items` column offline. The trainer reuses the item vectors from other positive interactions in the same batch as negative candidates, making more efficient use of the examples on the GPU.

:::warning[Popularity bias in in-batch sampling]
With random batches, the probability of drawing an item as a negative is proportional to its impression or interaction count. Popular items therefore receive more negative gradients. If recall is unusually low for popular items, try explicit sampling with a smoothed frequency distribution (for example, `sample_method=1`, which uses $$p(i) \propto f(i)^{0.75}$$), or use `YoutubeSBC` with its log-prior correction.
:::

---

## 2. When inner product, cosine similarity, and Euclidean distance give the same ranking [#_2-when-inner-product-cosine-similarity-and-euclidean-distance-give-the-same-ranking]

In common Torch-RecHub two-tower implementations such as `DSSM`, `YoutubeDNN`, `MIND`, and `ComiRec`, both `user_tower` and `item_tower` finish with `F.normalize(emb, p=2, dim=-1)`. The exported vectors have L2 norm `1` ($$\lVert u \rVert_2 = \lVert v \rVert_2 = 1$$).

On this **unit hypersphere**, three common search metrics induce the same ranking:

1. **Cosine similarity equals the inner product.**
   $$\cos(u, v) = \frac{u^\top v}{\lVert u \rVert_2 \cdot \lVert v \rVert_2} = u^\top v$$
   A Faiss inner-product index (`metric="IP"`) therefore scores vectors by their exact cosine similarity without a division by their norms at query time.

2. **Squared Euclidean distance decreases as cosine similarity increases.**
   Expanding the squared Euclidean distance between unit vectors gives:
   $$\lVert u - v \rVert_2^2 = \lVert u \rVert_2^2 + \lVert v \rVert_2^2 - 2 u^\top v = 2 - 2 \cos(u, v)$$
   **Maximizing inner product or cosine similarity** ranks candidates in the same order as **minimizing Euclidean distance (`L2`) or angular distance (Annoy `"angular"`)**.

:::tip[Checks for your search index]
1. **Keep the trained metric for unnormalized vectors.** Session models that do not L2-normalize their tower outputs, such as `NARM` and `STAMP`, train with the raw inner product $$u^\top v$$. Item-vector magnitudes can encode popularity bias. **Use inner product in the serving index** (Faiss `"IP"` or Annoy `"dot"`); changing it to `"COSINE"` or `"L2"` changes the ranking.
2. **Check the score direction when merging results.** A **smaller** `L2` or `angular` distance means a closer match. Convert distances to similarities before merging and truncating the lists (for example, $$\cos = 1 - d_{\text{L2}}^2 / 2$$).
:::

---

## 3. How the softmax temperature $$\tau$$ affects gradients and how to tune it [#_3-how-the-softmax-temperature-tau-affects-gradients-and-how-to-tune-it]

After L2 normalization, every user–item inner product lies in $$[-1, 1]$$. If raw cosine scores go into cross-entropy ($$\tau = 1.0$$), even a positive score of `1.0` against three negatives at `-1.0` receives a softmax probability of only $$\frac{e^1}{e^1 + 3e^{-1}} \approx 0.711$$. The loss remains `0.341`, limiting the model's ability to distinguish high-similarity **hard negatives** late in training.

A temperature $$\tau \in (0, 1)$$ amplifies the logits to $$z_k = \langle u, v_k \rangle / \tau$$. The gradient magnitude for negative $$k$$ is proportional to its softmax probability:

$$
\frac{\partial \mathcal{L}_{\text{CE}}}{\partial \langle u, v_k^- \rangle} = \frac{1}{\tau} \cdot \frac{\exp(\langle u, v_k^- \rangle / \tau)}{\sum_{j} \exp(\langle u, v_j \rangle / \tau)}
$$

- **Large $$\tau$$ (for example, `>= 0.5`).** The distribution approaches uniform, and easy negatives share the gradient, reducing precision at the top of the ranking.
- **Small $$\tau$$ (for example, `< 0.005`).** Almost all of the gradient goes to the single highest-scoring negative. With false negatives, such as unexposed items the user would actually like, training can oscillate or overflow numerically.
- **Suggested search values.** For normalized two-tower models trained with listwise objectives or in-batch negatives, start with a grid search over **`[0.02, 0.05, 0.07, 0.1]`** using validation `Recall@10` or `NDCG@10`.
