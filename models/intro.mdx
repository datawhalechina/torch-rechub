---
title: "Model Library"
description: "A guide to more than 30 Torch-RecHub recommendation models, how to choose among them, and how to train them with a common interface"
sidebar: {"label": "Overview"}
---

<a id="model-library"></a>

Torch-RecHub implements **41** classic and recent recommendation models. All use `torch.nn.Module` and accept inputs as `{feature_name: Tensor}`. The library covers four parts of a production recommender system: **candidate retrieval, CTR prediction and ranking, multi-task learning, and sequential and generative recommendation**.

---

## Models by task

| Task | Model family | Built-in models | Modeling approach | Trainer |
| :--- | :--- | :--- | :--- | :--- |
| **[Candidate retrieval](/torch-rechub/models/matching)** | Two-tower models and sampling-bias correction | `DSSM`, `FM`, `FaceBookDSSM`, `YoutubeDNN`, `YoutubeSBC` | Independent user and item representations, pairwise or listwise training, and popularity correction for in-batch sampling | `MatchTrainer` |
| | Multi-interest retrieval and dynamic routing | `MIND`, `ComiRec-DR`, `ComiRec-SA`, `SINE` | Capsule routing, multi-head self-attention, or sparse concept prototypes to extract multiple interest vectors | `MatchTrainer` |
| | Session-based and sequential retrieval | `GRU4Rec`, `NARM`, `STAMP`, `SASRec` | GRUs, short- and long-term memory prioritization, or causal self-attention to represent the next item in a sequence | `MatchTrainer` |
| **[Ranking / CTR](/torch-rechub/models/ranking)** | Explicit and implicit feature interactions | `WideDeep`, `FNN`, `PNN`, `DeepFM`, `NFM`, `xDeepFM`, `AFM`, `DeepFFM`, `FatDeepFFM`, `FiBiNet`, `DCN`, `DCNv2`, `EDCN`, `AutoInt`, `NCF`, `MLR` | Second-order inner products or bilinear interactions, compressed interaction networks (CIN), piecewise linear experts, polynomial cross networks, and multi-head self-attention | `CTRTrainer` |
| | Ranking with user behavior sequences | `DIN`, `DIEN`, `BST` | Candidate-conditioned target attention, interest evolution with AUGRU, and Transformers | `CTRTrainer` |
| **[Multi-task learning](/torch-rechub/models/mtl)** | Hard sharing and gated experts | `SharedBottom`, `MMOE`, `PLE` | A shared bottom, multi-gate mixtures of experts, or progressive extraction of task-specific and shared representations (CGC) | `MTLTrainer` |
| | Dependencies across conversion stages | `ESMM`, `AITM` | Model CTCVR as a product of probabilities over all impressions to address sample selection bias, or use adaptive attention to transfer information between conversion stages | `MTLTrainer` |
| **[Generative recommendation](/torch-rechub/models/generative)** | Large-scale discriminative sequence models | `HSTUModel`, `HLLMModel` | Hierarchical sequential transduction units with relative position and time biases, or frozen LLM text embeddings and a causal Transformer | `SeqTrainer` |
| | Generating discrete semantic IDs | `RQVAEModel`, `TIGERModel` | Multi-stage residual vector quantization (RQ-VAE) learns discrete semantic codebooks. T5 generates codes using trie-constrained beam search. | `RQVAETrainer` / custom script |

---

## Choosing a model

For production work and recommendation competitions, start with a lightweight baseline you can train and evaluate, then introduce a more complex architecture when your data shows a gain.

1. **Candidate retrieval**
   - Start with **`DSSM`** to train a two-tower model, export item embeddings offline, and query a Faiss or Annoy index.
   - If the order of interactions matters, compare **`SASRec`** and **`GRU4Rec`**. If users have interests across categories, such as electronics and baby products, try **`MIND`**, **`ComiRec`**, or **`SINE`** to capture multiple interests.
2. **Ranking and CTR prediction**
   - For tabular or contextual features, start with **`DeepFM`**. Compare **`DCNv2`** or **`FiBiNet`** to measure the gain from explicit higher-order interactions.
   - When you add click histories, try **`DIN`** first for its low inference latency. Then evaluate **`DIEN`** with auxiliary sequence supervision, or **`BST`**.
3. **Joint prediction of multiple outcomes**
   - Use **`SharedBottom`** and **`MMOE`** as baselines for related objectives such as CTR and CVR. If one task improves at the expense of another, try **`PLE`** with `MTLTrainer`'s `uwl` adaptive task weighting. For a strict impression → click → conversion funnel, compare **`ESMM`** and **`AITM`**.
4. **Sequential and generative recommendation**
   - Train **`HSTUModel`** on timestamped interaction sequences. If you also have descriptive item titles or summaries, try the two-stage **`HLLMModel`**. For generative retrieval, quantize item representations into semantic IDs with **`RQVAEModel`**, then train **`TIGERModel`**.

---

## Common model interface

Torch-RecHub models follow the same three steps across architectures: **declare the features, instantiate the model, and pass it to the corresponding trainer**.

```python
# 1. Ranking model
from torch_rechub.models.ranking import DeepFM
from torch_rechub.trainers import CTRTrainer

rank_model = DeepFM(
    deep_features=deep_features,
    fm_features=fm_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
)
ctr_trainer = CTRTrainer(rank_model, optimizer_params={"lr": 1e-3}, device="cuda:0")
ctr_trainer.fit(train_dl, val_dl)

# 2. Two-tower retrieval model
from torch_rechub.models.matching import DSSM
from torch_rechub.trainers import MatchTrainer

match_model = DSSM(
    user_features=user_features,
    item_features=item_features,
    user_params={"dims": [256, 128, 64]},
    item_params={"dims": [256, 128, 64]},
)
match_trainer = MatchTrainer(match_model, mode=0, device="cuda:0")
match_trainer.fit(train_dl)
```

---

## Original papers

- **Candidate retrieval:** [FM (ICDM'10)](https://ieeexplore.ieee.org/document/5694074) · [DSSM (CIKM'13)](https://posenhuang.github.io/papers/cikm2013_DSSM_fullversion.pdf) · [YouTubeDNN (RecSys'16)](https://dl.acm.org/doi/10.1145/2959100.2959190) · [YouTubeSBC (RecSys'19)](https://doi.org/10.1145/3298689.3346996) · [MIND (CIKM'19)](https://arxiv.org/abs/1904.08030) · [ComiRec (KDD'20)](https://arxiv.org/abs/2005.09347) · [SINE (WSDM'21)](https://arxiv.org/abs/2102.09267) · [GRU4Rec (ICLR'16)](https://arxiv.org/abs/1511.06939) · [NARM (CIKM'17)](https://arxiv.org/abs/1711.04725) · [STAMP (KDD'18)](https://doi.org/10.1145/3219819.3219950) · [SASRec (ICDM'18)](https://arxiv.org/abs/1808.09781)
- **CTR prediction and ranking:** [FNN (ECIR'16)](https://arxiv.org/abs/1601.02376) · [Wide&Deep (DLRS'16)](https://arxiv.org/abs/1606.07792) · [PNN (ICDM'16)](https://arxiv.org/abs/1611.00144) · [DeepFM (IJCAI'17)](https://arxiv.org/abs/1703.04247) · [NFM (SIGIR'17)](https://arxiv.org/abs/1708.05027) · [NCF (WWW'17)](https://arxiv.org/abs/1708.05031) · [MLR (arXiv'17)](https://arxiv.org/abs/1704.05194) · [AFM (IJCAI'17)](https://arxiv.org/abs/1708.04617) · [DCN (ADKDD'17)](https://arxiv.org/abs/1708.05123) · [xDeepFM (KDD'18)](https://arxiv.org/abs/1803.05170) · [DCNv2 (WWW'21)](https://arxiv.org/abs/2008.13535) · [EDCN (CIKM'21)](https://dlp-kdd.github.io/assets/pdf/DLP-KDD_2021_paper_12.pdf) · [FiBiNET (RecSys'19)](https://doi.org/10.1145/3298689.3347043) · [FAT-DeepFFM (arXiv'19)](https://arxiv.org/abs/1905.06336) · [AutoInt (CIKM'19)](https://arxiv.org/abs/1810.11921) · [DIN (KDD'18)](https://arxiv.org/abs/1706.06978) · [DIEN (AAAI'19)](https://arxiv.org/abs/1809.03672) · [BST (DLP-KDD'19)](https://arxiv.org/abs/1905.06874)
- **Multi-task learning:** [ESMM (SIGIR'18)](https://arxiv.org/abs/1804.07931) · [MMoE (KDD'18)](https://dl.acm.org/doi/10.1145/3219819.3220007) · [PLE (RecSys'20)](https://dl.acm.org/doi/10.1145/3383313.3412236) · [AITM (KDD'21)](https://arxiv.org/abs/2105.08489)
- **Generative recommendation:** [TIGER (NeurIPS'23)](https://arxiv.org/abs/2305.05065) · [HSTU (ICML'24)](https://arxiv.org/abs/2402.17152) · [HLLM (arXiv'24)](https://arxiv.org/abs/2409.12740)

To contribute a model, follow the interface conventions and unit test guidelines in the [contribution guide](/torch-rechub/community/contributing).
