---
title: "Matching and Retrieval Models"
description: "Architectures, parameters, and retrieval workflows for two-tower, multi-interest, and sequential session models in Torch-RecHub"
seo: {"title": "Retrieval Models"}
sidebar: {"label": "Matching Models"}
---

<a id="matching-and-retrieval-models"></a>

Retrieval is the first stage of a recommender system. It narrows a catalog of millions or hundreds of millions of items to a few hundred candidates relevant to the user. To serve requests in milliseconds, retrieval models often **separate the user tower from the item tower**. Compute item vectors offline in batches and store them in an ANN index such as Faiss, Annoy, or Milvus. For each online request, run the user tower once and find the top-K candidates by approximate nearest-neighbor search using inner product or cosine similarity.

For the complete workflow from sequence construction to vector export and retrieval evaluation, see the [two-tower retrieval tutorial](/torch-rechub/tutorials/retrieval) and the [guide to training and retrieval metrics](/torch-rechub/blog/match).

---

## Retrieval model comparison

Torch-RecHub includes 13 retrieval models trained with `MatchTrainer`. Set `model.mode` to `"user"` or `"item"` to extract the corresponding tower's representations.

| Model | Family | Default `MatchTrainer` mode | User representation | Mechanism and use |
| :--- | :--- | :---: | :--- | :--- |
| `DSSM` | Two-tower baseline | `0` (pointwise, also supports `in_batch_neg`) | One vector `(B, D)` | Independent MLPs and L2-normalized cosine matching for general-purpose retrieval |
| `FM` | Lightweight two-tower | `0` (pointwise, also supports `in_batch_neg`) | One vector `(B, D)` | Sums field embeddings per tower with L2 normalization and no MLP layers for fast baseline retrieval |
| `FaceBookDSSM` | Pairwise two-tower ranking | `1` (pairwise BPR) | One vector `(B, D)` | The positive and negative item in each example share an item tower. Training maximizes their score difference. |
| `YoutubeDNN` | Deep sequential two-tower model | `2` (listwise softmax) | One vector `(B, D)` | Concatenates a pooled history with profile features, projects them through an MLP, and takes a temperature-scaled dot product with item embeddings |
| `YoutubeSBC` | Sampling-bias-corrected two-tower model | `2` (in-batch sampling correction) | One vector `(B, D)` | Subtracts $$\ln p_j$$ from in-batch cosine scores to correct oversampling of popular items |
| `MIND` | Multi-interest dynamic routing | `2` (listwise) | Multiple vectors `(B, K, D)` | Dynamic routing clusters history into $$K$$ interest capsules and can limit the number of active capsules based on history length |
| `ComiRecDR` | Controllable multi-interest retrieval with routing | `2` (listwise) | Multiple vectors `(B, K, D)` | A bilinear routing capsule network extracts multiple interests for downstream diversity-controlled reranking |
| `ComiRecSA` | Controllable multi-interest retrieval with attention | `2` (listwise) | Multiple vectors `(B, K, D)` | A multi-head attention matrix pools $$K$$ distinct interest vectors in parallel for lighter training |
| `SINE` | Sparse concept-based interest modeling | `2` (listwise) | One fused vector `(B, D)` | Selects a small set of interests for each user from global concept prototypes and adaptively combines them |
| `GRU4Rec` | Recurrent sequential retrieval | `2` (listwise) | One vector `(B, D)` | Concatenates the GRU state with the user profile and projects them into the item vector space with an MLP |
| `NARM` | Attention-based session retrieval | `2` (listwise) | One vector `(B, D)` | Combines the final GRU state (global intent) with local attention over history (the current main intent) |
| `STAMP` | Short-term attention and memory priority | `2` (listwise) | One vector `(B, D)` | Emphasizes the interaction between the last clicked item and overall session memory |
| `SASRec` | Self-attentive sequential retrieval | `1` (positive/negative sequences) or `2` + `in_batch_neg=True` (benchmark) | One vector `(B, D)` | Causal self-attention models short- and long-term dependencies at each position |

---

## 1. Two-tower models and sampling-bias correction [#_1-two-tower-models-and-sampling-bias-correction]

### 1. DSSM [#_1-dssm]

**DSSM (Deep Structured Semantic Model)** feeds user and item features into two independent MLP towers. **L2 normalization** maps the last layer's output on each side onto the unit hypersphere.

:::info[When temperature scaling applies]
- **Default pointwise mode** (`MatchTrainer(mode=0, in_batch_neg=False)`). `DSSM.forward` computes the dot product of the normalized vectors (cosine similarity) and applies `torch.sigmoid` to return a probability. This path uses no temperature scaling.
- **In-batch negative sampling** (`MatchTrainer(mode=0, in_batch_neg=True)`). The trainer sets `mode="in_batch"` to retrieve both unit vectors, computes the full batch similarity matrix, and **divides by `model.temperature`** before cross-entropy. A `temperature` of `0.02 ~ 0.1` helps distinguish gradients across candidates.
:::

```python
from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.matching import DSSM

user_features = [
    SparseFeature("user_id", vocab_size=10000, embed_dim=32),
    DenseFeature("age", embed_dim=1),
]
item_features = [
    SparseFeature("item_id", vocab_size=100000, embed_dim=32),
    SparseFeature("category", vocab_size=1000, embed_dim=32),
]

model = DSSM(
    user_features=user_features,
    item_features=item_features,
    user_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "prelu"},
    item_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "prelu"},
    temperature=0.05,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | Input features for the user tower | Required |
| `item_features` | `list[Feature]` | Input features for the item tower | Required |
| `user_params` | `dict` | User tower MLP parameters. The final dimension must match the last layer of `item_params`. | Required |
| `item_params` | `dict` | Item tower MLP parameters | Required |
| `temperature` | `float` | Similarity temperature for cross-entropy training with in-batch negatives. Must be `> 0`. | `1.0` |

**Paper:** Huang, Po-Sen, et al. *"Learning Deep Structured Semantic Models for Web Search using Clickthrough Data."* CIKM 2013.

---

### 2. FaceBookDSSM [#_2-facebookdssm]

This two-tower variant uses **pairwise ranking**. Each training example carries one positive item and one sampled negative. Both use the same item tower weights. The forward pass returns `(pos_score, neg_score)`; `MatchTrainer(mode=1)` uses `BPRLoss` to increase the gap between the positive and negative scores.

```python
from torch_rechub.models.matching import FaceBookDSSM

model = FaceBookDSSM(
    user_features=user_features,
    pos_item_features=pos_item_features,
    neg_item_features=neg_item_features,  # Share the embedding table with pos_item_features via shared_with
    user_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    item_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | User tower features | Required |
| `pos_item_features` | `list[Feature]` | Positive item features | Required |
| `neg_item_features` | `list[Feature]` | Negative item features. Use `shared_with` on each field to reference its positive counterpart. | Required |
| `user_params` / `item_params` | `dict` | MLP parameters for the user tower / the item tower shared by positive and negative items | Required |

**Paper:** Huang, Jui-Ting, et al. *"Embedding-based Retrieval in Facebook Search."* KDD 2020.

---

### 3. YoutubeDNN [#_3-youtubednn]

**YouTubeDNN** treats retrieval as multiclass classification over a candidate set (**listwise, `mode=2`**). The user tower concatenates profile features and the mean-pooled interaction history, then applies an MLP and L2 normalization. The item tower looks up and L2-normalizes the positive item (column 0) and $$K$$ sampled negatives. Softmax cross-entropy uses the dot products divided by `temperature`.

:::warning[Match the dimensions and configure negative sequences]
1. The last user MLP dimension `user_params["dims"][-1]` **must equal the `embed_dim` of `item_features`**.
2. Set `pooling="concat"` on `neg_item_feature` to preserve the shape `(B, num_neg, embed_dim)`. Use `shared_with` to point to the positive item ID feature.
:::

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.matching import YoutubeDNN

user_features = [
    SparseFeature("user_id", vocab_size=10000, embed_dim=32),
    SequenceFeature("hist_item_id", vocab_size=100000, embed_dim=32,
                    pooling="mean", shared_with="item_id", padding_idx=0),
]
item_features = [SparseFeature("item_id", vocab_size=100000, embed_dim=32, padding_idx=0)]
neg_item_feature = [
    SequenceFeature("neg_items", vocab_size=100000, embed_dim=32,
                    pooling="concat", shared_with="item_id", padding_idx=0),
]

model = YoutubeDNN(
    user_features=user_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    user_params={"dims": [128, 64, 32], "dropout": 0.2},
    temperature=0.02,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | User profile and pooled interaction history features | Required |
| `item_features` | `list[SparseFeature]` | ID feature for the positive target item | Required |
| `neg_item_feature` | `list[SequenceFeature]` | Negative item ID sequence. Use `pooling="concat"` and share the item table. | Required |
| `user_params` | `dict` | User tower MLP parameters. Its last dimension must equal the item `embed_dim`. | Required |
| `temperature` | `float` | Temperature for scaling cosine similarity | `1.0` |

**Paper:** Covington, Paul, Jay Adams, and Emre Sargin. *"Deep Neural Networks for YouTube Recommendations."* RecSys 2016.

---

### 4. YoutubeSBC [#_4-youtubesbc]

**YoutubeSBC (Sampling-Bias-Corrected Neural Modeling)** uses sampling probabilities to correct in-batch item cosine scores. If $$p_j$$ is the sampling probability of item $$j$$, this implementation first subtracts $$\ln p_j$$ and then divides by the temperature: $$s^c(u, v_j) = (s(u, v_j) - \ln p_j) / \tau$$. The `item_prob` column of each batch holds the sampling probability for the positive item on that row.

```python
from torch_rechub.basic.features import DenseFeature
from torch_rechub.models.matching import YoutubeSBC

model = YoutubeSBC(
    user_features=user_features,
    item_features=item_features,
    sample_weight_feature=[DenseFeature("item_prob")],
    user_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    item_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    batch_size=256,  # Use drop_last=True on the training DataLoader for a fixed batch size
    n_neg=3,
    temperature=0.05,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` / `item_features` | `list[Feature]` | User and item tower features | Required |
| `sample_weight_feature` | `list[DenseFeature]` | One numeric feature giving the sampling probability of the item on each row | Required |
| `user_params` / `item_params` | `dict` | MLP parameters for both towers | Required |
| `batch_size` | `int` | Fixed training batch size. Must match the training `DataLoader`. | Required |
| `n_neg` | `int` | Number of in-batch negatives selected cyclically for each example. Must be `< batch_size`. | `3` |
| `temperature` | `float` | Temperature for scaling similarity scores | `1.0` |

**Paper:** Yi, Xinyang, et al. *"Sampling-bias-corrected Neural Modeling for Large Corpus Item Recommendations."* RecSys 2019.

---

### 5. FM [#_5-fm]

**Two-tower FM (DeepMatch retrieval variant)** omits hidden MLP layers. Each tower sums its categorical embeddings (and mean- or sum-pooled sequence embeddings) and applies **L2 normalization**, capturing cross-tower inner products through cosine similarity:

$$
\hat{y} = \sigma\left(\left\langle \text{L2Norm}\left(\sum_{a \in U} v_a\right),\; \text{L2Norm}\left(\sum_{b \in I} v_b\right) \right\rangle\right)
$$

Like `DSSM`, the pointwise forward pass outputs $$\sigma(\langle u, v \rangle)$$ without temperature division, while `MatchTrainer(..., in_batch_neg=True)` divides the batch cosine similarity matrix by `temperature` (default `0.05`) before cross-entropy. Every feature across both towers must be a `SparseFeature` or a `mean`-/`sum`-pooled `SequenceFeature` sharing the same `embed_dim`.

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.matching import FM

user_features = [
    SparseFeature("user_id", vocab_size=10000, embed_dim=32),
    SequenceFeature("hist_item_id", vocab_size=100000, embed_dim=32,
                    pooling="mean", shared_with="item_id", padding_idx=0),
]
item_features = [
    SparseFeature("item_id", vocab_size=100000, embed_dim=32, padding_idx=0),
    SparseFeature("category", vocab_size=1000, embed_dim=32, padding_idx=0),
]

model = FM(
    user_features=user_features,
    item_features=item_features,
    temperature=0.05,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | User `SparseFeature` and `mean`-/`sum`-pooled `SequenceFeature` fields | Required |
| `item_features` | `list[Feature]` | Item fields sharing the same `embed_dim` as `user_features` | Required |
| `temperature` | `float` | Similarity temperature for cross-entropy training with in-batch negatives. Must be `> 0`. | `0.05` |

**Paper & reference:** Rendle, Steffen. *"Factorization Machines."* ICDM 2010 (following the two-tower retrieval formulation in DeepMatch `FM`).

---

## 2. Multi-interest retrieval and dynamic routing [#_2-multi-interest-retrieval-and-dynamic-routing]

A single user vector can struggle to represent widely separated interests. `MIND`, `ComiRecDR`, and `ComiRecSA` produce $$K$$ orthogonal or otherwise distinct interest vectors in the user tower, with shape **`(batch_size, interest_num, embed_dim)`**.
- **Training.** Label-aware hard selection chooses the interest capsule with the largest inner product with the current positive item and uses it to update the loss.
- **Online retrieval.** Query the item ANN index separately for each of the $$K$$ interests, merge results by similarity, and deduplicate the candidates.

### 6. MIND [#_6-mind]

**MIND** clusters interaction history into `interest_num` high-level interest capsules with a **dynamic routing capsule network**. The optional adaptive capsule count follows the paper's heuristic $$K'_u = \max(1, \min(K, \lfloor \log_2 |I_u| \rfloor))$$, reducing redundant, noisy capsules for new users with short histories.

```python
from torch_rechub.models.matching import MIND

model = MIND(
    user_features=user_features,          # Static, non-sequential user features
    history_features=history_features,    # Item history sequence with pooling="concat"
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    max_length=50,
    temperature=0.02,
    interest_num=4,
    dynamic_interest=False,               # Set to True to limit active capsules by the user's valid history length
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | Static user profile features | Required |
| `history_features` | `list[SequenceFeature]` | Item history features with `pooling="concat"` | Required |
| `item_features` | `list[SparseFeature]` | Positive target item features | Required |
| `neg_item_feature` | `list[SequenceFeature]` | Sampled negative item sequence with `pooling="concat"` | Required |
| `max_length` | `int` | Fixed padded length of the input history | Required |
| `temperature` | `float` | Temperature scaling factor | `1.0` |
| `interest_num` | `int` | Maximum number of interest capsules $$K$$ | `4` |
| `dynamic_interest` | `bool` | Mask surplus capsules based on history length. During inference, `model.active_interest_mask(x)` returns a Boolean mask of active capsules. | `False` |

**Paper:** Li, Chao, et al. *"Multi-Interest Network with Dynamic Routing for Recommendation at Tmall."* CIKM 2019.

---

### 7. ComiRecDR and ComiRecSA [#_7-comirecdr-and-comirecsa]

**ComiRec** provides two multi-interest extractors:
- **`ComiRecDR`** clusters interests with a dynamic routing capsule network that uses a bilinear mapping.
- **`ComiRecSA`** uses a lightweight multi-head self-attention matrix to pool `interest_num` representations directly from the history. It avoids iterative routing and offers higher training throughput.

```python
from torch_rechub.models.matching import ComirecDR, ComirecSA

dr_model = ComirecDR(
    user_features=user_features,
    history_features=history_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    max_length=50,
    interest_num=4,
    temperature=0.02,
)

sa_model = ComirecSA(
    user_features=user_features,
    history_features=history_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    interest_num=4,
    temperature=0.02,
)
```

| Parameter | Applies to | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` / `history_features` / `item_features` / `neg_item_feature` | Both | Same inputs as `MIND` | Required |
| `max_length` | `ComirecDR` only | Fixed history length | Required |
| `interest_num` | Both | Number of extracted user interest vectors $$K$$ | `4` |
| `temperature` | Both | Temperature for scaling similarity scores | `1.0` |

**Paper:** Cen, Yukuo, et al. *"Controllable Multi-Interest Framework for Recommendation."* KDD 2020.

---

### 8. SINE [#_8-sine]

**SINE (Sparse Interest Network)** maintains a site-wide pool of `num_concept` concept prototypes. For each behavior sequence, it activates the top `num_intention` prototypes and uses intent attention to combine them into a single user vector `(B, embedding_dim)`. This retains multi-interest modeling while allowing efficient single-vector ANN retrieval.

```python
from torch_rechub.models.matching import SINE

model = SINE(
    history_features=["hist_item_id"],
    item_features=["item_id"],
    neg_item_features=["neg_items"],
    num_items=100000,   # Item vocabulary size, including padding ID 0
    embedding_dim=32,
    hidden_dim=64,
    num_concept=100,    # Total number of global concept prototypes
    num_intention=4,    # Number of intent prototypes activated per user
    seq_max_len=50,
    num_heads=4,
    temperature=0.05,
)
```

**Paper:** Tan, Qiaoyu, et al. *"Sparse-Interest Network for Sequential Recommendation."* WSDM 2021.

---

## 3. Sequential and session-based retrieval models [#_3-sequential-and-session-based-retrieval-models]

The following four models capture **interaction order and shifts between short- and long-term intent**. Each returns one user vector `(B, D)`.

### 9. GRU4Rec [#_9-gru4rec]

A `GRU` encodes an item history with `pooling="concat"`. The model concatenates its final hidden state with static user features and uses an MLP to project into the item embedding space. Train it with `MatchTrainer(mode=2)`.

```python
from torch_rechub.models.matching import GRU4Rec

model = GRU4Rec(
    user_features=user_features,
    history_features=history_features,
    item_features=item_features,
    neg_item_feature=neg_item_feature,
    user_params={"dims": [128, 64, 32], "dropout": 0.2},  # The last dimension must equal the item embed_dim
    temperature=0.02,
)
```

**Paper:** Hidasi, Balázs, et al. *"Session-based Recommendations with Recurrent Neural Networks."* ICLR 2016.

---

### 10. NARM and 11. STAMP [#_10-narm-and-11-stamp]

`NARM` and `STAMP` are classic session-based recommenders. By default they score the full item vocabulary and use the target item ID as the training label. Passing the optional `item_feature` enables independent tower export and in-batch negative sampling.

- **`NARM`** concatenates the final GRU hidden state (the global sequence encoder) with an attention-weighted sum of past states conditioned on that final state (the local encoder), and applies a bilinear projection into the item space.
- **`STAMP`** computes the mean session memory $$m_s$$ and uses the **last clicked item $$x_t$$**. Short-term attention prioritizes the latest click to form an enhanced memory $$m_a$$, and a two-branch trilinear interaction captures sudden changes in intent.

```python
from torch_rechub.models.matching import NARM, STAMP

narm_model = NARM(
    item_history_feature=hist_seq_fea,  # SequenceFeature with 0 reserved for padding
    hidden_dim=64,
    emb_dropout_p=0.2,
    session_rep_dropout_p=0.2,
    item_feature=target_item_fea,       # Optional for independent item_tower export or in-batch negative sampling
)

stamp_model = STAMP(
    item_history_feature=hist_seq_fea,
    weight_std=0.05,
    emb_std=0.1,
    item_feature=target_item_fea,
)
```

**Papers**
- Li, Jing, et al. *"Neural Attentive Session-based Recommendation."* CIKM 2017.
- Liu, Qiao, et al. *"STAMP: Short-Term Attention/Memory Priority Model for Session-based Recommendation."* KDD 2018.

---

### 12. SASRec [#_12-sasrec]

**SASRec (Self-Attentive Sequential Recommendation)** models user sequences with stacked unidirectional self-attention, learned position encodings, and a lower-triangular causal mask.
- For per-position training, pass three `SequenceFeature` objects in `features`, in the order history, positive items, negative items. Use `pooling="concat"` for all three. Keep the default `item_feature=None` and use `MatchTrainer(mode=1)` to compute BPR loss on the paired scores.
- For in-batch sampling, supply one history and one positive item per row. The [MovieLens benchmark](/torch-rechub/tools/benchmark) uses `SASRec(features=[seq_feature], item_feature=item_fea)` with `MatchTrainer(mode=2, in_batch_neg=True)`.

```python
from torch_rechub.basic.features import SequenceFeature
from torch_rechub.models.matching import SASRec

seq_feature = SequenceFeature("seq", vocab_size=100000, embed_dim=32, pooling="concat", padding_idx=0)
pos_feature = SequenceFeature("pos", vocab_size=100000, embed_dim=32, pooling="concat", shared_with="seq")
neg_feature = SequenceFeature("neg", vocab_size=100000, embed_dim=32, pooling="concat", shared_with="seq")
model = SASRec(
    features=[seq_feature, pos_feature, neg_feature],
    max_len=50,
    dropout_rate=0.2,
    num_blocks=2,
    num_heads=2,              # Must evenly divide the feature embed_dim
)
```

**Paper:** Kang, Wang-Cheng, and Julian McAuley. *"Self-Attentive Sequential Recommendation."* ICDM 2018.

---

## Building the offline index and evaluating top-K retrieval

1. **Save the mapping from row indices to original item IDs.**
   Row $$i$$ of the matrix returned by `trainer.inference_embedding(..., mode="item")` corresponds to row $$i$$ of the input to `item_dataloader`. When building a Faiss or Annoy index, save the original `item_id` array in that same order. Use it to map retrieved row indices back to business IDs. See [End-to-end inference and retrieval](/torch-rechub/serving/demo) for a complete example.
2. **Aggregate candidates from multiple interests.**
   `MIND`, `ComiRecDR`, and `ComiRecSA` produce $$K$$ interest vectors per user. Retrieve candidates for each interest and keep the **maximum similarity score** for each item found more than once (max pooling over interests). Select the global top K from the merged results.
