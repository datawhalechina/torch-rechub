---
title: "Ranking and CTR Prediction Models"
description: "Architectures, constructor parameters, and input requirements for CTR prediction and ranking models in Torch-RecHub"
seo: {"title": "Ranking Models"}
sidebar: {"label": "Ranking Models"}
---

<a id="ranking-and-ctr-prediction-models"></a>

A ranking model scores each candidate returned by the retrieval stage. Given a batch dictionary `x_dict` containing **user profiles, candidate item attributes, context, and behavior histories**, the model returns click or conversion probabilities of shape `(batch_size,)`. `DIEN` also returns an auxiliary sequence loss. A serving system uses the scores to reorder the candidates.

For a full preprocessing and training example, see [Quick start](/torch-rechub/guide/quick_start) and the [ranking tutorial](/torch-rechub/tutorials/ctr). This page covers each model's **architecture, constructor parameters, and implementation requirements**.

---

## Ranking model comparison

Torch-RecHub includes 19 ranking models in two families: **feature interaction** and **sequential behavior modeling**.

| Model | Family | Main mechanism | Input requirements or configuration | Typical use |
| :--- | :--- | :--- | :--- | :--- |
| `WideDeep` | Feature interaction | First-order linear memorization (LR) and implicit higher-order interactions (MLP) | Wide and Deep flatten and concatenate their respective features | CTR baseline with manually crossed features or high-cardinality IDs |
| `FNN` | Feature interaction | Serial feature embeddings (optionally FM-pretrained) into a `tanh` MLP | Accepts sparse, dense, and `mean`-/`sum`-pooled sequence features | Studying early deep CTR architectures or warm-starting from FM weights |
| `PNN` | Feature interaction | Concatenates flattened embeddings and upper-triangular pairwise inner products into an MLP (IPNN) | At least two equal-dimensional sparse fields; `dense_features` accepts only `DenseFeature` | Highlighting explicit pairwise inner-product signals without manual crosses |
| `DeepFM` | Feature interaction | Second-order FM inner products and an MLP with shared sparse embeddings | All `fm_features` must have the same `embed_dim` | General-purpose baseline without manual feature crosses |
| `NFM` | Feature interaction | First-order linear terms plus Bi-Interaction pooling with BatchNorm and Dropout before an MLP | At least two equal-dimensional sparse fields; `dense_features` accepts only `DenseFeature` | Compressing pairwise crosses into one vector before deep nonlinear layers |
| `xDeepFM` | Feature interaction | First-order linear terms, vector-wise explicit crosses (CIN), and a parallel MLP | Equal-dimensional `sparse_features`; non-final `cin_size` widths `>= 2` when `split_half=True` | Tabular ranking requiring bounded-degree vector-wise explicit crosses |
| `AFM` | Feature interaction | Attention-weighted pairwise elementwise products | `fm_features` must contain only sparse features of the specified `embed_dim` | Moderate field counts where interpretable second-order interactions matter |
| `DeepFFM` / `FatDeepFFM` | Feature interaction | Field-aware second-order interactions (FFM), with CENet field attention in FAT | Set each `cross_features` vocabulary size to `original vocabulary size × number of fields` | Fine-grained interactions among categorical fields, with additional memory cost |
| `FiBiNet` | Feature interaction | Dynamic SENET field weighting and bilinear feature interactions | `features` must be independent `SparseFeature` fields of equal dimension | Noisy fields and asymmetric interactions between fields |
| `DCN` | Feature interaction | Explicit bounded-degree polynomial interactions (vector CrossNet) and an MLP | Flattens and concatenates dense and sparse features of arbitrary widths | Parameter-efficient baseline for explicit higher-order interactions |
| `DCNv2` | Feature interaction | Matrix-based explicit crosses and a low-rank mixture of experts (MoE) | Supports `"parallel"`, `"stacked"`, and `"crossnet_only"` | Large-scale ranking with tabular and sparse features |
| `EDCN` | Feature interaction | Layer-wise bridges between Cross and Deep, with soft field-level gates | Each MLP's width is automatically matched to the total input dimension | Deep crosses where parallel branches need to exchange information |
| `AutoInt` | Feature interaction | Residual multi-head self-attention learns higher-order combinations | At least one sparse feature, and a common `embed_dim` for all sparse features | Learning higher-order combinations and analyzing attention weights |
| `NCF` | Collaborative filtering | Fuses GMF and MLP branches built on separate user and item embedding tables (NeuMF) | Combined `embed_dim` of `user_features` must equal that of `item_features` | Implicit-feedback user–item collaborative filtering baseline |
| `MLR` | Piecewise linear | Softmax region gate mixes the probabilities of independent logistic regression experts (LS-PLM) | Accepts sparse, dense, and pooled sequence features with `region_num >= 1` | High-dimensional sparse CTR prediction without deep MLP towers |
| `DIN` | Sequence modeling | Target attention conditioned on the candidate, with Dice activation | `history_features` and `target_features` must match in order | Users with diverse interests and short- to medium-length click histories |
| `DIEN` | Sequence modeling | GRU interest extraction with positive/negative auxiliary loss, followed by AUGRU interest evolution | Set `loss_mode=False` on `CTRTrainer` and supply a sampled negative history | E-commerce or content recommendations with interests that change over time |
| `BST` | Sequence modeling | Positional encoding and a Transformer encoder over history and target | Total history dimension must equal total target dimension and be divisible by `nhead` | Long-range dependencies and co-occurrence patterns within behavior sequences |

---

## Training and in-batch negatives

All ranking models train with `CTRTrainer`. By default, binary cross-entropy (`BCELoss`) fits the observed `0/1` click labels on real impressions.

If the training set only contains positive interactions, or you want to use other users' positive items in the same batch to diversify the negatives, enable **in-batch negative sampling** in `CTRTrainer`:

```python
from torch_rechub.trainers import CTRTrainer

trainer = CTRTrainer(
    model,
    in_batch_neg=True,
    item_features=["item_id", "cate_id"],  # Fields to replace together when swapping the candidate item
    in_batch_neg_ratio=3,                  # Negatives per positive. None uses all other positives in the same batch.
    sampler_seed=2022,
)
```

**How sampling works**
1. The trainer selects positive rows (`label == 1`) from the batch. It keeps each row's user profile, behavior history, and context, then replaces the `item_features` **as a group** with those of another positive row to create a negative example (`label = 0`).
2. **Keep item fields together.** `item_features` accepts names or `Feature` instances. Include the item ID and every attribute that belongs to it, such as `cate_id` and `brand_id`. Otherwise, a replacement ID may be paired with the original item's category. The sampler does not recompute derived crosses such as the user's clicks in that category in the past seven days.
3. **Evaluation.** Use sampled negatives only during training to improve score separation. Compute validation and test AUC and LogLoss on real impressions.

---

## 1. Feature interaction models [#_1-feature-interaction-models]

The examples below use a list of continuous features, `dense_features`, and a list of equal-dimensional sparse features, `sparse_features`:

```python
from torch_rechub.basic.features import DenseFeature, SparseFeature

dense_features = [DenseFeature("age", embed_dim=1), DenseFeature("income", embed_dim=1)]
sparse_features = [
    SparseFeature("city", vocab_size=100, embed_dim=16),
    SparseFeature("gender", vocab_size=3, embed_dim=16),
]
```

### 1. WideDeep [#_1-widedeep]

**Wide & Deep** runs a single linear layer alongside a feedforward network. The Wide branch **memorizes** frequent co-occurrences. The Deep branch uses low-dimensional dense embeddings to **generalize** to unseen feature combinations. A sigmoid converts the sum of the two logits into a click probability:

$$
\hat{y} = \sigma\left(w_{\text{wide}}^\top x_{\text{wide}} + b + f_{\text{MLP}}(e_{\text{deep}})\right)
$$

Sparse features used by both branches share the same table in the underlying `EmbeddingLayer`.

```python
from torch_rechub.models.ranking import WideDeep

model = WideDeep(
    wide_features=sparse_features,
    deep_features=sparse_features + dense_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `wide_features` | `list[Feature]` | Features passed to the linear (LR) branch | Required |
| `deep_features` | `list[Feature]` | Features passed to the deep (MLP) branch | Required |
| `mlp_params` | `dict` | MLP configuration, including `dims`, `dropout`, and `activation` | Required |

**Paper:** Cheng, Heng-Tze, et al. *"Wide & Deep Learning for Recommender Systems."* DLRS 2016.

---

### 2. DeepFM [#_2-deepfm]

**DeepFM** replaces the linear part of Wide & Deep with a factorization machine (FM). It models first-order linear terms, second-order inner products, and higher-order nonlinear combinations without hand-crafted crosses. The FM uses the following identity to reduce the cost of second-order interactions from `O(kn²)` to `O(kn)`:

$$
y_{\text{FM}} = \langle w, x \rangle + \frac{1}{2} \sum_{f = 1}^{k} \left[ \left( \sum_{i = 1}^{n} v_{i,f} x_i \right)^2 - \sum_{i = 1}^{n} v_{i,f}^2 x_i^2 \right]
$$

:::warning[Embedding dimensions]
The FM operator stacks field vectors along the field axis to form `(batch_size, num_fields, embed_dim)`. All entries in `fm_features` **must have the same `embed_dim`**, typically a list of equal-dimensional `SparseFeature` fields. A feature present in both `deep_features` and `fm_features` automatically shares its embedding table.
:::

```python
from torch_rechub.models.ranking import DeepFM

model = DeepFM(
    deep_features=sparse_features + dense_features,
    fm_features=sparse_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `deep_features` | `list[Feature]` | Inputs to the Deep branch. Dense and sparse inputs can be combined. Sparse fields in the same branch must have the same `embed_dim`. | Required |
| `fm_features` | `list[Feature]` | Features for the FM branch's first-order linear terms and second-order inner products. All must have the same `embed_dim`. | Required |
| `mlp_params` | `dict` | MLP configuration | Required |

**Paper:** Guo, Huifeng, et al. *"DeepFM: A Factorization-Machine based Neural Network for CTR Prediction."* IJCAI 2017.

---

### 3. AFM [#_3-afm]

A standard FM gives all pairwise field interactions equal weight `1`, so irrelevant crosses can introduce noise. **AFM (Attentional Factorization Machine)** adds a single-hidden-layer attention network to the second-order interaction vectors. It learns the contribution of each interaction before adding the first-order linear term.

```python
from torch_rechub.models.ranking import AFM

model = AFM(
    fm_features=sparse_features,
    embed_dim=16,  # Must match the embed_dim of each feature in fm_features
    t=64,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `fm_features` | `list[SparseFeature]` | Sparse fields for first- and second-order interactions. All must have the same `embed_dim`. | Required |
| `embed_dim` | `int` | Sparse feature embedding dimension | Required |
| `t` | `int` | Hidden dimension of the attention network (attention factor) | `64` |

**Paper:** Xiao, Jun, et al. *"Attentional Factorization Machines: Learning the Weight of Feature Interactions via Attention Networks."* IJCAI 2017.

---

### 4. DeepFFM and FatDeepFFM [#_4-deepffm-and-fatdeepffm]

A standard FM reuses one latent vector for a feature in every interaction. A **field-aware FM (FFM)** learns a distinct vector for each field that the feature can interact with.

- **DeepFFM** computes the field-aware Hadamard products for all `F(F - 1) / 2` field pairs, flattens them, and passes them through an MLP. It adds the first-order linear score to the result.
- **FatDeepFFM (FAT-DeepFFM)** adds field attention through **CENet (Compose-Excitation Network)**. CENet rescales each second-order FFM interaction vector before the MLP combines them into higher-order interactions.

:::warning[Vocabulary sizes and field offsets]
To avoid creating `F × F` separate embedding modules, the implementation packs each feature's vectors for `F` target fields into one contiguous table. The forward pass indexes the table with `x[name] * F + field_offset`. When constructing `cross_features`, **set each feature's `vocab_size` to `original vocabulary size × len(cross_features)`**.
:::

```python
from torch_rechub.models.ranking import DeepFFM, FatDeepFFM

num_fields = len(sparse_features)
ffm_linear_features = [
    SparseFeature(f.name, vocab_size=f.vocab_size, embed_dim=1)
    for f in sparse_features
]
ffm_cross_features = [
    SparseFeature(f.name, vocab_size=f.vocab_size * num_fields, embed_dim=10)
    for f in sparse_features
]

model = DeepFFM(
    linear_features=ffm_linear_features,
    cross_features=ffm_cross_features,
    embed_dim=10,
    mlp_params={"dims": [512, 256], "dropout": 0.5, "activation": "relu"},
)

fat_model = FatDeepFFM(
    linear_features=ffm_linear_features,
    cross_features=ffm_cross_features,
    embed_dim=10,
    reduction_ratio=2,
    mlp_params={"dims": [512, 256], "dropout": 0.5, "activation": "relu"},
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `linear_features` | `list[SparseFeature]` | First-order linear features, usually with `embed_dim=1` | Required |
| `cross_features` | `list[SparseFeature]` | FFM cross features. Multiply each `vocab_size` by the total field count. | Required |
| `embed_dim` | `int` | Embedding dimension of the FFM interaction vectors | Required |
| `reduction_ratio` | `int` | Channel reduction ratio of the CENet excitation layer in `FatDeepFFM` | Required (`FatDeepFFM`) |
| `mlp_params` | `dict` | Top prediction MLP configuration | Required |

**Paper:** Zhang, Junlin, et al. *"FAT-DeepFFM: Field Attentive Deep Field-aware Factorization Machine."* arXiv:1905.06336 (2019).

---

### 5. FiBiNet [#_5-fibinet]

**FiBiNet** improves feature interactions with two components:
1. **SENET layer.** Global mean pooling summarizes each field embedding. A two-layer bottleneck network learns importance weights for the fields and suppresses less informative features.
2. **Bilinear interaction layer.** A learned matrix $$W$$ transforms the vectors in pairwise inner or Hadamard products ($$p_{i,j} = v_i W \odot v_j$$). The layer computes interactions for both the original and SENET-weighted embeddings, concatenates them, and passes them to an MLP.

:::warning[Input features]
`FiBiNet` accepts a list of `SparseFeature` fields with independent embedding tables (`shared_with=None`) and identical `embed_dim`. Bucket continuous numeric features first, then pass the bucket IDs as `SparseFeature` fields.
:::

```python
from torch_rechub.models.ranking import FiBiNet

model = FiBiNet(
    features=sparse_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    reduction_ratio=3,
    bilinear_type="field_interaction",
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[SparseFeature]` | Equal-dimensional sparse features used by SENET and the bilinear interaction layer | Required |
| `mlp_params` | `dict` | Top prediction MLP configuration | Required |
| `reduction_ratio` | `int` | Dimension reduction ratio for the SENET squeeze-and-excitation hidden layer (use a value smaller than the number of fields) | `3` |
| `bilinear_type` | `str` | Bilinear matrix sharing: `"field_all"` uses one global $$W$$, `"field_each"` uses one $$W_i$$ per source field, and `"field_interaction"` uses one $$W_{ij}$$ per field pair | `"field_interaction"` |

**Paper:** Huang, Tongwen, Zhiqi Zhang, and Junlin Zhang. *"FiBiNET: Combining Feature Importance and Bilinear Feature Interaction for Click-Through Rate Prediction."* RecSys 2019.

---

### 6. DCN [#_6-dcn]

**DCN (Deep & Cross Network)** uses a lightweight **Cross Network** to construct explicit bounded-degree feature crosses. With concatenated input $$x_0 \in \mathbb{R}^d$$, cross layer $$l$$ computes:

$$
x_{l+1} = x_0 x_l^\top w_l + b_l + x_l
$$

After $$L$$ cross layers, the output includes polynomial crosses of degree up to $$L+1$$, with only $$2d$$ trainable parameters per layer. The Cross and parallel MLP outputs are concatenated and passed through a linear layer to produce the probability prediction.

```python
from torch_rechub.models.ranking import DCN

model = DCN(
    features=sparse_features + dense_features,
    n_cross_layers=3,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Inputs shared by the Cross and Deep branches. Dense features can be combined with sparse features of equal `embed_dim`. | Required |
| `n_cross_layers` | `int` | Number of stacked Cross Network layers | Required |
| `mlp_params` | `dict` | Parallel MLP configuration | Required |

**Paper:** Wang, Ruoxi, et al. *"Deep & Cross Network for Ad Click Predictions."* ADKDD 2017.

---

### 7. DCNv2 [#_7-dcnv2]

The vector weights in the original DCN restrict the cross matrix to rank one. **DCNv2** replaces the vector in each layer with a full-rank weight matrix $$W_l \in \mathbb{R}^{d \times d}$$:

$$
x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l
$$

For efficiency at scale, this implementation enables **CrossNetMix** by default. A gated mixture of experts with rank-`low_rank` factorizations and nonlinear activations approximates the full matrix. The topology can be parallel (`parallel`), stacked (`stacked`), or a cross network alone (`crossnet_only`).

```python
from torch_rechub.models.ranking import DCNv2

model = DCNv2(
    features=sparse_features + dense_features,
    n_cross_layers=3,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    model_structure="parallel",
    use_low_rank_mixture=True,
    low_rank=32,
    num_experts=4,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Model input features | Required |
| `n_cross_layers` | `int` | Number of cross network layers | Required |
| `mlp_params` | `dict` | DNN branch parameters. Unused when `model_structure="crossnet_only"`. | Required |
| `model_structure` | `str` | Topology: `"parallel"`, `"stacked"` (Cross followed by DNN), or `"crossnet_only"` | `"parallel"` |
| `use_low_rank_mixture` | `bool` | Use low-rank mixture-of-experts `CrossNetMix`. `False` selects the full-matrix `CrossNetV2`. | `True` |
| `low_rank` | `int` | Low-rank subspace dimension for one `CrossNetMix` expert | `32` |
| `num_experts` | `int` | Number of experts in `CrossNetMix` | `4` |

**Paper:** Wang, Ruoxi, et al. *"DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems."* WWW 2021.

---

### 8. EDCN [#_8-edcn]

In parallel ranking architectures such as DeepFM and DCN, the explicit cross branch and implicit deep branch meet only at the final concatenation. **EDCN** enables information exchange during training with two components:
- **Bridge module.** After each layer, it combines the Cross and Deep outputs into a common input for the next layer.
- **Regulation module.** For each layer it learns temperature-controlled ($$\tau$$), field-level soft gates, giving the two branches different views of the features.

:::info[Automatic alignment of hidden dimensions]
Each `BridgeModule` requires the Deep output dimension to equal the Cross dimension `D = sum(embed_dim)`. The implementation sets each sub-MLP's `dims` to `[D, D]` automatically. The supplied `mlp_params` chiefly control `activation` and `dropout`.
:::

```python
from torch_rechub.models.ranking import EDCN

model = EDCN(
    features=sparse_features + dense_features,
    n_cross_layers=3,
    mlp_params={"activation": "relu", "dropout": 0.2},
    bridge_type="hadamard_product",
    use_regulation_module=True,
    temperature=1,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Model input features | Required |
| `n_cross_layers` | `int` | Number of stages, each with one Cross layer, MLP block, and bridge layer | Required |
| `mlp_params` | `dict` | Activation and dropout for each MLP. The implementation sets `dims` to match the input width. | Required |
| `bridge_type` | `str` | Layer-wise bridge: `"hadamard_product"`, `"pointwise_addition"`, `"concatenation"`, or `"attention_pooling"` | `"hadamard_product"` |
| `use_regulation_module` | `bool` | Enable the field-level gating module | `True` |
| `temperature` | `float \| int` | Softmax gate temperature $$\tau$$ in the regulation module | `1` |

**Paper:** Chen, Bo, et al. *"Enhancing Explicit and Implicit Feature Interactions via Information Sharing for Parallel Deep CTR Models."* CIKM 2021.

---

### 9. AutoInt [#_9-autoint]

**AutoInt** draws on the Transformer encoder. It projects all features into a common space and stacks **multi-head self-attention interaction layers** with residual connections to learn higher-order feature combinations:
- Each continuous feature uses its own bias-free linear layer to project into the `embed_dim` of the sparse features.
- With `mlp_params=None`, the model runs self-attention interactions with a first-order linear residual. Supplying `mlp_params` adds a parallel feedforward DNN branch, yielding **AutoInt+** from the paper.

```python
from torch_rechub.models.ranking import AutoInt

model = AutoInt(
    sparse_features=sparse_features,
    dense_features=dense_features,
    num_layers=3,
    num_heads=2,
    dropout=0.2,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},  # Set to None for standard AutoInt
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `sparse_features` | `list[SparseFeature]` | At least one sparse feature. All sparse fields must have the same `embed_dim`. | Required |
| `dense_features` | `list[DenseFeature]` | Continuous features, which are projected to `embed_dim` internally. Pass `[]` if there are none. | Required |
| `num_layers` | `int` | Number of stacked multi-head self-attention interaction layers | `3` |
| `num_heads` | `int` | Number of attention heads | `2` |
| `dropout` | `float` | Dropout rate on attention weights | `0.0` |
| `mlp_params` | `dict \| None` | Parallel MLP configuration. With `None`, the DNN branch is disabled. | `None` |

**Paper:** Song, Weiping, et al. *"AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks."* CIKM 2019.

---

### 10. FNN [#_10-fnn]

**FNN (Factorization-machine supported Neural Network)** feeds concatenated field embeddings directly through a feedforward network (`Embedding -> MLP -> Sigmoid`) without a parallel wide shortcut to the output, defaulting to `"tanh"` hidden activations as in the paper. To warm-start from a trained FM, attach `Pretrained(weights, freeze=False)` initializers to the sparse features.

```python
from torch_rechub.models.ranking import FNN

model = FNN(
    features=sparse_features + dense_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2},  # Defaults to "tanh" activation
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Input features fed into the MLP (supports sparse features of any width, dense features, and `mean`-/`sum`-pooled sequences) | Required |
| `mlp_params` | `dict` | MLP configuration; `activation` defaults to `"tanh"` when omitted | Required |

**Paper:** Zhang, Weinan, Tianming Du, and Jun Wang. *"Deep Learning over Multi-field Categorical Data: A Case Study on User Response Prediction."* ECIR 2016.

---

### 11. PNN [#_11-pnn]

**PNN (Product-based Neural Network, inner-product IPNN)** inserts an explicit product layer between the embedding table and the MLP, concatenating the flattened linear signals $$z$$ with the $$F(F-1)/2$$ distinct upper-triangular pairwise inner products $$p_{i,j} = \langle f_i, f_j \rangle$$ (and optional dense values):

$$
\hat{y} = \sigma\left(f_{\text{MLP}}\left([f_1, \dots, f_F,\; \langle f_1, f_2 \rangle, \dots, \langle f_{F-1}, f_F \rangle,\; x_{\text{dense}}]\right)\right)
$$

```python
from torch_rechub.models.ranking import PNN

model = PNN(
    sparse_features=sparse_features,
    dense_features=dense_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `sparse_features` | `list[Feature]` | At least two equal-dimensional sparse or pooled sequence fields for pairwise inner products | Required |
| `dense_features` | `list[DenseFeature]` | Continuous numeric features (pass `[]` when none exist) | Required |
| `mlp_params` | `dict` | MLP configuration | Required |

**Paper:** Qu, Yanru, et al. *"Product-based Neural Networks for User Response Prediction."* ICDM 2016.

---

### 12. NFM [#_12-nfm]

Where a standard FM sums its second-order interactions linearly, **NFM (Neural Factorization Machine)** introduces a **Bi-Interaction pooling layer** that collapses all pairwise Hadamard products into one $$k$$-dimensional vector in $$O(kF)$$ time, applies **BatchNorm** and optional Dropout before feeding an MLP, and adds a first-order `FeatureLinear` term:

$$
f_{\text{BI}}(\mathcal{V}_x) = \frac{1}{2}\left[\left(\sum_{i = 1}^{F} v_i\right)^2 - \sum_{i = 1}^{F} v_i^2\right], \quad \hat{y} = \sigma\left(y_{\text{linear}}(x) + f_{\text{MLP}}\left(\text{Dropout}(\text{BN}(f_{\text{BI}}))\;\|\;x_{\text{dense}}\right)\right)
$$

```python
from torch_rechub.models.ranking import NFM

model = NFM(
    sparse_features=sparse_features,
    dense_features=dense_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    bi_dropout=0.1,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `sparse_features` | `list[Feature]` | At least two equal-dimensional sparse or pooled sequence fields for Bi-Interaction pooling | Required |
| `dense_features` | `list[DenseFeature]` | Continuous numeric fields routed to both `FeatureLinear` and the MLP (pass `[]` if none) | Required |
| `mlp_params` | `dict` | MLP configuration (setting `batchnorm=False` also disables BatchNorm after Bi-Interaction) | Required |
| `bi_dropout` | `float` | Dropout probability applied after Bi-Interaction pooling and BatchNorm | `0.0` |

**Paper:** He, Xiangnan, and Tat-Seng Chua. *"Neural Factorization Machines for Sparse Predictive Analytics."* SIGIR 2017.

---

### 13. xDeepFM [#_13-xdeepfm]

Whereas DCN crosses flattened **bit-wise** coordinates across field boundaries, **xDeepFM** introduces a **Compressed Interaction Network (CIN)** for bounded-degree **vector-wise** crosses: each CIN layer forms the outer product along each embedding coordinate between the previous state $$X^{k-1} \in \mathbb{R}^{H_{k-1} \times D}$$ and input $$X^0 \in \mathbb{R}^{m \times D}$$, compresses it into $$H_k$$ feature maps via $$1 \times 1$$ convolutions, sum-pools across $$D$$, and combines the result with a linear term and a parallel MLP.

```python
from torch_rechub.models.ranking import xDeepFM

model = xDeepFM(
    sparse_features=sparse_features,
    dense_features=dense_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    cin_size=(128, 128),
    split_half=True,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `sparse_features` | `list[Feature]` | Equal-dimensional sparse or pooled sequence fields fed to CIN and the MLP (at least one field) | Required |
| `dense_features` | `list[DenseFeature]` | Continuous numeric features fed to `FeatureLinear` and the MLP (pass `[]` if none) | Required |
| `mlp_params` | `dict` | Parallel MLP configuration | Required |
| `cin_size` | `list \| tuple` | Output channel widths per CIN layer (non-final widths must be `>= 2` when `split_half=True`) | `(16, 16)` |
| `split_half` | `bool` | Split non-final CIN feature maps into a direct output half and a next-layer hidden half | `True` |

**Paper:** Lian, Jianxun, et al. *"xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems."* KDD 2018.

---

### 14. NCF [#_14-ncf]

**NCF (Neural Collaborative Filtering / NeuMF)** scores user–item pairs by fusing two collaborative filtering branches equipped with **independent embedding tables**:
- **GMF (Generalized Matrix Factorization):** computes the elementwise Hadamard product $$p_u^G \odot q_i^G$$;
- **MLP branch:** concatenates separate user and item embeddings and passes them through nonlinear hidden layers before a final linear layer and sigmoid fuse both representations.

```python
from torch_rechub.models.ranking import NCF

user_features = [SparseFeature("user_id", vocab_size=10000, embed_dim=16)]
item_features = [SparseFeature("item_id", vocab_size=50000, embed_dim=16)]

model = NCF(
    user_features=user_features,
    item_features=item_features,
    mlp_params={"dims": [64, 32, 16], "dropout": 0.2, "activation": "relu"},
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `user_features` | `list[Feature]` | User fields (cloned internally for GMF and MLP without mutating caller `Feature` caches) | Required |
| `item_features` | `list[Feature]` | Item fields whose combined `embed_dim` matches `user_features` | Required |
| `mlp_params` | `dict` | Hidden-layer configuration for the MLP branch | Required |

**Paper:** He, Xiangnan, et al. *"Neural Collaborative Filtering."* WWW 2017.

---

### 15. MLR [#_15-mlr]

**MLR (Mixed Logistic Regression, or LS-PLM)** partitions the feature space softly across `region_num` slices with a softmax linear gate $$u_i^\top x$$ and takes the weighted sum of independent logistic regression experts $$\sigma(w_i^\top x)$$:

$$
\hat{y} = \sum_{i = 1}^{m} \frac{\exp(u_i^\top x)}{\sum_{j = 1}^{m} \exp(u_j^\top x)} \cdot \sigma(w_i^\top x)
$$

```python
from torch_rechub.models.ranking import MLR

model = MLR(
    features=sparse_features + dense_features,
    region_num=4,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | Features shared by the region gate and linear experts (sparse, dense, and `mean`-/`sum`-pooled sequences) | Required |
| `region_num` | `int` | Number of piecewise linear regions $$m$$ (`region_num=1` reduces to standard logistic regression) | `4` |

**Paper:** Gai, Kun, et al. *"Learning Piece-wise Linear Models from Large Scale Data for Ad Click Prediction."* arXiv:1704.05194 (2017).

---

## 2. Ranking models for user behavior sequences [#_2-ranking-models-for-user-behavior-sequences]

Mean pooling assigns equal weight to every item in a chronological click or purchase history. Compressing the history into a fixed vector can conceal the interests most relevant to the current impression. The following models learn interactions between **the history and the candidate item**.

### 16. DIN [#_16-din]

**DIN (Deep Interest Network)** introduces a local **activation unit**, also known as **target attention**. For each behavior vector $$h_t$$ and candidate vector $$v_a$$, a small attention network scores $$[v_a, h_t, v_a - h_t, v_a \odot h_t]$$. The weighted sum over history gives a user interest vector specific to the candidate. The top MLP uses the adaptive **Dice** activation.

:::warning[Feature pairing and masks]
1. `history_features` and `target_features` must match one-to-one in **list length, field order, and `embed_dim`**. For example, pair `[hist_item_id, hist_cate_id]` with `[target_item_id, target_cate_id]`.
2. Set `pooling="concat"` on `history_features` to keep the time dimension and use `shared_with` to share the corresponding target feature's table. If `0` is the padding ID, also set `padding_idx=0`.
3. Use `features` for static user profile and context fields only. Keep `target_features` in their own list.
:::

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import DIN

features = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
target_features = [
    SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
    SparseFeature("target_cate_id", vocab_size=n_cates + 1, embed_dim=8, padding_idx=0),
]
history_features = [
    SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
    SequenceFeature("hist_cate_id", vocab_size=n_cates + 1, embed_dim=8,
                    pooling="concat", shared_with="target_cate_id", padding_idx=0),
]

model = DIN(
    features=features,
    history_features=history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    attention_mlp_params={"dims": [64, 32], "activation": "dice", "use_softmax": False},
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | User profile and context features | Required |
| `history_features` | `list[SequenceFeature]` | Behavior history sequences with `pooling="concat"` | Required |
| `target_features` | `list[SparseFeature]` | Candidate item features paired with `history_features` in the same order | Required |
| `mlp_params` | `dict` | Top prediction MLP parameters (defaults to the `"dice"` activation) | Required |
| `attention_mlp_params` | `dict` | Attention network parameters for `ActivationUnit`, including `dims`, `activation`, and `use_softmax`. By default the paper omits softmax normalization to preserve interest intensity. | Required |

**Paper:** Zhou, Guorui, et al. *"Deep Interest Network for Click-Through Rate Prediction."* KDD 2018.

---

### 17. DIEN [#_17-dien]

DIN treats behavior history as an unordered set. **DIEN (Deep Interest Evolution Network)** models the temporal evolution of user interests in two stages.
1. **Interest extractor layer.** A `GRU` encodes the behavior sequence one step at a time. The actual next click $$e^+_{t+1}$$ and a sampled negative item $$e^-_{t+1}$$ supply an **auxiliary loss** that directly supervises the hidden representation $$h_t$$ at each step:
   $$L_{\text{aux}} = -\frac{1}{N}\sum \left[\log \sigma(h_t \cdot e^+_{t+1}) + \log\left(1 - \sigma(h_t \cdot e^-_{t+1})\right)\right]$$
2. **Interest evolving layer.** The model uses softmax to calculate an attention score $$a_t$$ between each hidden state and the target. An **AUGRU (GRU with Attentional Update Gate)** scales its update gate as $$\tilde{u}_t = a_t \cdot u_t$$ to propagate relevant interests and suppress irrelevant ones.

:::warning[Training DIEN]
1. **`loss_mode=False`.** `DIEN.forward` returns a tuple `(y_pred, alpha * aux_loss)`. **Set `loss_mode=False` explicitly when creating `CTRTrainer`** so it handles both outputs; passing the tuple to the default loss raises a type error.
2. **Point to the root embedding table.** `EmbeddingLayer` registers only features with `shared_with=None` as root tables. Both `history_features` and `neg_history_features` must **point directly to the corresponding `target_features` name** through `shared_with`. A `neg_history` → `history` link cannot resolve the root. Set `padding_idx=0` on all three.
:::

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import DIEN
from torch_rechub.trainers import CTRTrainer

features = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
target_features = [
    SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
]
history_features = [
    SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
]
neg_history_features = [
    SequenceFeature("neg_hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
]

model = DIEN(
    features=features,
    history_features=history_features,
    neg_history_features=neg_history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    alpha=0.2,
)

trainer = CTRTrainer(model, loss_mode=False, device="cpu")
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | User profile and context features | Required |
| `history_features` | `list[SequenceFeature]` | Positive history with `pooling="concat"`, `padding_idx=0`, and `shared_with` pointing to the target feature | Required |
| `neg_history_features` | `list[SequenceFeature]` | Sampled negative sequence for the auxiliary loss. Use the same settings as `history_features`. | Required |
| `target_features` | `list[SparseFeature]` | Candidate item features with `padding_idx=0` | Required |
| `mlp_params` | `dict` | Top MLP parameters. The internal activation is fixed to `"dice"`. | Required |
| `alpha` | `float` | Weight on the auxiliary sequence loss | `0.2` |

**Paper:** Zhou, Guorui, et al. *"Deep Interest Evolution Network for Click-Through Rate Prediction."* AAAI 2019.

---

### 18. BST [#_18-bst]

**BST (Behavior Sequence Transformer)** appends the candidate to the history to create a sequence of length `T + 1`. It adds learned positional encodings and applies stacked `TransformerEncoder` layers with `LeakyReLU` in the feedforward layers. It takes the contextual representation at the last (target) position, concatenates it with the original candidate vector and user profile, and passes them to an MLP to predict a probability.

:::info[Sequence dimensions and length]
1. At each step, the history fields are concatenated into one item vector of width `D_item = sum(history_features.embed_dim)`. Target fields are concatenated in the same way. The model requires `sum(history_features.embed_dim) == sum(target_features.embed_dim)`, and **`D_item` must be divisible by the number of attention heads, `nhead`**.
2. The size of the positional embedding table, `max_seq_len`, must be at least **the history length plus one**.
:::

```python
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import BST

features = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
target_features = [
    SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
    SparseFeature("target_cate_id", vocab_size=n_cates + 1, embed_dim=8, padding_idx=0),
]
history_features = [
    SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                    pooling="concat", shared_with="target_item_id", padding_idx=0),
    SequenceFeature("hist_cate_id", vocab_size=n_cates + 1, embed_dim=8,
                    pooling="concat", shared_with="target_cate_id", padding_idx=0),
]

# D_item = 8 + 8 = 16 is divisible by nhead=8. A history of length 50 gives a total length of 51.
model = BST(
    features=features,
    history_features=history_features,
    target_features=target_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    nhead=8,
    dropout=0.2,
    num_layers=1,
    max_seq_len=51,
)
```

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `features` | `list[Feature]` | User profile and context features | Required |
| `history_features` | `list[SequenceFeature]` | Behavior history sequences with `pooling="concat"` | Required |
| `target_features` | `list[SparseFeature]` | Candidate item features. The sum of their `embed_dim` values must match that of `history_features`. | Required |
| `mlp_params` | `dict` | Top prediction MLP parameters | Required |
| `nhead` | `int` | Number of attention heads. Must divide the total concatenated item dimension. | `8` |
| `dropout` | `float` | Dropout rate inside the Transformer encoder | `0.2` |
| `num_layers` | `int` | Number of Transformer encoder layers | `1` |
| `max_seq_len` | `int` | Maximum supported sequence length. Must be at least the maximum history length plus one. | `51` |

**Paper:** Chen, Qiwei, et al. *"Behavior Sequence Transformer for E-commerce Recommendation in Alibaba."* DLP-KDD 2019.

---

## 3. Running baselines and designing experiments [#_3-running-baselines-and-designing-experiments]

### Run the bundled scripts

The `examples/ranking/` directory provides training scripts for standard datasets. For example, compare feature interaction models on the Criteo sample or run sequential models on Amazon Electronics:

```bash
cd examples/ranking

# Feature interaction models: widedeep / fnn / pnn / deepfm / nfm / xdeepfm / mlr / dcn / dcn_v2 / edcn / fibinet / autoint / deepffm / fat_deepffm
uv run python run_criteo.py --model_name deepfm --epoch 2 --device cpu

# Behavior sequence and collaborative filtering models (DIN, NCF, and DIEN)
uv run python run_amazon_electronics.py --epoch 2 --device cpu
uv run python run_amazon_electronics.py --model_name ncf --epoch 2 --device cpu
uv run python run_dien.py --epoch 2 --device cpu
```

### Choosing and tuning a model

1. **Build baselines incrementally.**
   - For tabular or contextual features, begin with **DeepFM**. Then compare **DCNv2** or **FiBiNet** to measure gains from explicit higher-order crosses or field weighting.
   - For user histories, start with **DIN**, whose inference cost is manageable. If changing interests matter and the application can accommodate recurrent computation, compare **DIEN** or **BST**.
2. **Watch for overfitting on high-cardinality IDs (the one-epoch phenomenon).**
   Most parameters in a sparse CTR model sit in high-cardinality embedding tables such as `user_id` and `item_id`. By the second or third epoch, training loss may continue to fall while validation AUC declines.
   - Apply a frequency cutoff to long-tail categories and map infrequent values to OOV index `0`.
   - Set regularization strengths separately for embeddings and the dense network using `CTRTrainer(..., regularization_params={"embedding_l2": 1e-5, "dense_l2": 1e-5})`. Set `earlystop_patience` to retain the best weights on the validation set.
3. **Keep the evaluation protocol consistent.**
   Use the same dataset splits, vocabulary encoding, and numeric normalization parameters across models. Split time-series data by timestamp to avoid future information leakage. Track both **AUC** for ranking discrimination and **LogLoss** for the quality of the predicted probabilities, including calibration. See the [benchmark results](/torch-rechub/tools/benchmark) for full-dataset reproductions.
