---
title: "Core Components"
description: "How tensors move through Torch-RecHub, from feature declarations and batching to embeddings, training, evaluation, and export"
sidebar: {"label": "Overview"}
---

<a id="core-components"></a>

Torch-RecHub uses **explicit feature declarations** and a **shared batch format** to keep data preparation, model computation, and training loops separate. The same four components carry an example from training to inference, whether you use one of the 30-plus built-in recommendation models or write your own `torch.nn.Module`.

---

## How data and tensors move through the framework

```text
1. Declare feature metadata (DenseFeature / SparseFeature / SequenceFeature)
       │
       ▼
2. Batch or stream the data (DataGenerator / MatchDataGenerator / ParquetIterableDataset)
       │  Yield a batch tuple: (x_dict: {feature_name: Tensor}, y)
       ▼
3. Look up embeddings and apply masked pooling (EmbeddingLayer + InputMask)
       │  Return a field tensor (B, F, D) or a concatenated vector (B, D_total)
       ▼
4. Run the model, train, and deploy (Model -> Trainer -> Metric / ONNX / ANN Index)
```

Each stage takes a specific input and produces the form expected by the next stage, from offline examples through deployment.

1. **Declare feature metadata (`Feature`)**
   Before constructing the model, describe each column with a `DenseFeature` for a continuous scalar or precomputed dense vector, a `SparseFeature` for an integer category ID, or a `SequenceFeature` for padded tags or user histories. Specify the name, vocabulary size `vocab_size`, embedding dimension `embed_dim`, padding index `padding_idx`, and any shared weights via `shared_with`. The feature's `name` is its key in the input dictionary. See [Feature definitions](/torch-rechub/core/features).

2. **Batch or stream the data (`Dataset` and `DataGenerator`)**
   - **In-memory data.** `DataGenerator` and `MatchDataGenerator` take encoded categorical features, padded sequences, and labels, and build standard PyTorch `DataLoader` instances. Each training batch is a pair `(x_dict, y)`, where `x_dict` has the form `{"user_id": Tensor(B,), "hist_item_id": Tensor(B, L), "age": Tensor(B,)}`.
   - **Large distributed datasets.** When Spark or another feature pipeline writes multiple Parquet shards, `ParquetIterableDataset` scans the columns in batches with a PyArrow scanner and converts them into a tensor dictionary. The full training table does not have to fit in memory on one machine.
   - **Autoregressive sequences.** For generative sequence models, `SequenceDataGenerator` yields four tensors in positional order: `(seq_tokens, seq_positions, seq_time_diffs, targets)`. See [Data pipeline](/torch-rechub/core/data).

3. **Look up embeddings, mask padding, pool, and concatenate (`EmbeddingLayer` and `InputMask`)**
   The model's `EmbeddingLayer` initializes and manages root embedding tables in an `nn.ModuleDict` based on its list of `Feature` objects.
   - A `SparseFeature` looks up integer indices and returns `(B, 1, embed_dim)`.
   - For a `SequenceFeature`, `InputMask` masks positions equal to `padding_idx`. The configured pooling mode averages valid vectors (`"mean"`), sums them (`"sum"`), or retains all time steps (`"concat"`). Sequence fields with `shared_with` reuse the target feature's root embedding table.
   - Keep the field structure `(B, num_fields, embed_dim)` for FM, self-attention, or bilinear interactions. For an MLP or Cross Network, set `squeeze_dim=True` to flatten the embeddings and concatenate them with `DenseFeature` values into a matrix of shape `(B, total_dim)`.

4. **Train, evaluate offline, and export (`Trainer` and `Metric`)**
   Task-specific trainers manage losses, separate regularization for embeddings and dense network weights (`RegularizationLoss`), early stopping and restoration of the best validation weights (`EarlyStopper`), and experiment tracking. After training, use `torch_rechub.basic.metric` to compute AUC, GAUC, Top-K ranking metrics, diversity, coverage, and novelty. You can also export an ONNX model with a dynamic batch dimension or extract tower embeddings to build an ANN index. See [Training and evaluation](/torch-rechub/core/evaluation) and [Serving overview](/torch-rechub/serving/intro).

### A minimal end-to-end example

The following ranking example connects all four stages:

```python
import os
import torch
from torch_rechub.basic.features import DenseFeature, SparseFeature, SequenceFeature
from torch_rechub.models.ranking import DeepFM
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator

# 1. Declare features. The history and candidate share one item embedding table through shared_with.
dense_feas = [DenseFeature("price", embed_dim=1)]
sparse_feas = [
    SparseFeature("user_id", vocab_size=1000, embed_dim=16, padding_idx=0),
    SparseFeature("item_id", vocab_size=5000, embed_dim=16, padding_idx=0),
]
seq_feas = [
    SequenceFeature(
        "hist_item_id",
        vocab_size=5000,
        embed_dim=16,
        pooling="mean",
        shared_with="item_id",
        padding_idx=0,
    )
]

# 2. Build a batch dictionary keyed by feature name and create the DataLoader.
x_dict = {
    "price": torch.rand(512),
    "user_id": torch.randint(1, 1000, (512,)),
    "item_id": torch.randint(1, 5000, (512,)),
    "hist_item_id": torch.randint(0, 5000, (512, 20)),  # 0 denotes a padding position.
}
y = torch.randint(0, 2, (512,)).float()

dg = DataGenerator(x_dict, y)
train_dl, val_dl, test_dl = dg.generate_dataloader(split_ratio=[0.7, 0.15], batch_size=128)

# 3. Construct the model. Its EmbeddingLayer handles lookup, masked pooling, and feature concatenation.
model = DeepFM(
    deep_features=dense_feas + sparse_feas + seq_feas,
    fm_features=sparse_feas + seq_feas,
    mlp_params={"dims": [128, 64], "dropout": 0.2, "activation": "relu"},
)

# 4. Use the task's trainer for training, early stopping, test evaluation, and ONNX export.
os.makedirs("./saved/demo", exist_ok=True)
trainer = CTRTrainer(model, n_epoch=5, earlystop_patience=3, device="cpu", model_path="./saved/demo")
trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
```

---

## Components by recommendation task

Recommendation stages differ in how they construct samples, supply supervision, and run inference. The following table maps five common tasks to their Torch-RecHub components.

| Task | Training batch | Feature declarations | Data component | Model output | Trainer and task-specific capabilities | Further reading |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CTR prediction / ranking** | `(x_dict, y)`; `y` contains binary labels of shape `(B,)` | `DenseFeature` / `SparseFeature` / `SequenceFeature` | `DataGenerator` or `ParquetIterableDataset` | `(B,)` predicted probabilities, or `(y_pred, aux_loss)` for models such as `DIEN` | `CTRTrainer`: `BCELoss`, auxiliary loss through `loss_mode`, in-batch negative sampling with candidate features, ONNX export | [Ranking models](/torch-rechub/models/ranking) · [Ranking tutorial](/torch-rechub/tutorials/ctr) |
| **Candidate retrieval** | Training: `(x_dict, y)`; inference: user `x_dict` or item `x_dict` | Separate user and item feature lists | `MatchDataGenerator` yields loaders for training examples, test users, and the full item catalog | Matching scores or tower embeddings during training; one tower's `(B, D)` embeddings at inference | `MatchTrainer`: pointwise, pairwise, and listwise training, in-batch and hard negatives, `inference_embedding`, separate tower export | [Retrieval models](/torch-rechub/models/matching) · [Retrieval tutorial](/torch-rechub/tutorials/retrieval) |
| **Multi-task learning** | `(x_dict, ys)`; `ys` contains multiple label columns of shape `(B, T)` | A `Feature` list shared across tasks | `DataGenerator` | `(B, T)` task predictions: sigmoid probabilities for classification, raw values for regression | `MTLTrainer`: combined task losses, entire-space supervision in `ESMM`, UWL loss weighting, early stopping on a chosen task | [Multi-task models](/torch-rechub/models/mtl) · [Multi-task tutorial](/torch-rechub/tutorials/pipeline) |
| **Generative sequential recommendation (HSTU / HLLM)** | `(seq_tokens, seq_positions, seq_time_diffs, targets)` | Model's item vocabulary or pretrained item representations | `SequenceDataGenerator` backed by `SeqDataset` | `(B, L, V)` full-vocabulary logits or encoded sequence states | `SeqTrainer`: shifted full-sequence cross-entropy, sampled softmax, or NCE; FP16 mixed precision, gradient accumulation, chunked full-catalog Top-K | [Generative models](/torch-rechub/models/generative) |
| **Semantic ID generation (RQ-VAE + TIGER)** | Stage 1: dense vectors `(B, D_emb)`; stage 2: sequences of semantic ID tokens | Precomputed multimodal/text vectors and discrete residual quantization codebooks | `EmbDataset`, `TigerSeqDataset`, and a prefix `Trie` | Discrete codebook indices, then the next item's semantic ID from beam search | Two separately trained stages and prefix-constrained decoding; see the generative model guide | [Generative models](/torch-rechub/models/generative) |

---

## Source modules and further reading

Use the table to locate the implementation of each component and its documentation.

| Module | Main classes and functions | Responsibility | Documentation |
| :--- | :--- | :--- | :--- |
| `torch_rechub.basic.features` | `DenseFeature`, `SparseFeature`, `SequenceFeature` | Declare field names, vocabulary sizes, `embed_dim`, pooling, `padding_idx`, and `shared_with` | [Feature definitions](/torch-rechub/core/features) |
| `torch_rechub.basic.initializers` | `RandomNormal`, `RandomUniform`, `XavierNormal`, `XavierUniform`, `Pretrained` | Initialize embedding weights (zeroing the `padding_idx` row) or load a pretrained matrix | [Feature definitions](/torch-rechub/core/features) |
| `torch_rechub.basic.layers` | `EmbeddingLayer`, `InputMask`, `MLP`, `LR`, `FM`, `CrossNetMix`, `ActivationUnit`, and others | Embedding lookup, masked pooling, and reusable neural network layers for ranking, retrieval, and multi-task models | [Feature definitions](/torch-rechub/core/features) · [API reference](/torch-rechub/api/api) |
| `torch_rechub.utils.data` | `TorchDataset`, `PredictDataset`, `DataGenerator`, `MatchDataGenerator`, `SequenceDataGenerator`, `pad_sequences`, `df_to_dict` | Build in-memory datasets, split train/validation/test data, construct sequence windows, and pad sequences | [Data pipeline](/torch-rechub/core/data) |
| `torch_rechub.data` | `ParquetIterableDataset`, `pa_array_to_tensor` | Stream Parquet files across workers with PyArrow and convert columns to tensors | [Data pipeline](/torch-rechub/core/data) |
| `torch_rechub.trainers` | `CTRTrainer`, `MatchTrainer`, `MTLTrainer`, `SeqTrainer` | Training loops for the four model families, checkpointing and early stopping, single-tower inference, model diagrams, and ONNX export | [Training and evaluation](/torch-rechub/core/evaluation) |
| `torch_rechub.basic.loss_func` | `RegularizationLoss`, `BPRLoss`, `HingeLoss`, `NCELoss`, `InBatchNCELoss` | Separate embedding and dense L1/L2 regularization, pairwise ranking losses, and contrastive losses | [Training and evaluation](/torch-rechub/core/evaluation) |
| `torch_rechub.basic.metric` | `auc_score`, `gauc_score`, `log_loss`, `topk_metrics`, `diversity_score`, `coverage_score`, `novelty_score` | Per-example calibration, within-user ranking, Top-K retrieval accuracy, diversity, coverage, and novelty | [Training and evaluation](/torch-rechub/core/evaluation) |
| `torch_rechub.basic.callback` and `tracking` | `EarlyStopper`, `WandbLogger`, `SwanLabLogger`, `TensorBoardXLogger` | Track validation checkpoints for early stopping and log experiment curves to several backends | [Callbacks](/torch-rechub/tools/callbacks) · [Experiment tracking](/torch-rechub/tools/tracking) |
