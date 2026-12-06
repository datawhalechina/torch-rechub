---
title: "Data Pipeline"
description: "In-memory datasets, task-specific data generators, and streaming large Parquet datasets with Torch-RecHub"
sidebar: {"label": "Data Pipeline"}
---

<a id="data-pipeline"></a>

The data layer groups encoded feature columns and labels into batches of tensors for each trainer. Choose a data source based on the size of your dataset and the recommendation task:
- **In-memory datasets and generators** (`torch_rechub.utils.data`) take a DataFrame or a dictionary of NumPy arrays that fits in memory on one machine. They split the data and build the required `DataLoader` instances.
- **Streaming sharded datasets** (`torch_rechub.data.dataset.ParquetIterableDataset`) lazily read batches of Parquet shards produced by Spark or Flink. Memory usage does not grow with the total number of samples.

![Building a training batch from a dictionary of feature columns and their labels](/torch-rechub/img/diagrams/en/data_pipeline.svg)

---

## Base dataset classes

### 1. `TorchDataset` for supervised training and evaluation [#_1-torchdataset-for-supervised-training-and-evaluation]

Wrap a feature dictionary `x` and label array `y`. At index `i` the dataset returns one sample, `({feat_name: val_i}, y_i)`.

```python
from torch_rechub.utils.data import TorchDataset

dataset = TorchDataset(x, y)
```

:::warning[Aligning DataFrame row indices]
`TorchDataset` accesses each column using `v[index]`, with consecutive integer indices starting at `0`. If `x` or `y` is a `pandas.DataFrame` or `Series` produced by filtering, slicing, or `train_test_split`, call `.reset_index(drop=True)` first or convert the DataFrame to a dictionary of NumPy arrays with `df_to_dict(df)`. Retaining nonconsecutive indices can raise a `KeyError`.
:::

### 2. `PredictDataset` for inference without labels [#_2-predictdataset-for-inference-without-labels]

For online prediction, extraction of user or item embeddings, or construction of pairwise samples without explicit labels, pass just the feature dictionary `x`. Each iteration returns `{feat_name: val_i}`:

```python
from torch_rechub.utils.data import PredictDataset

predict_dataset = PredictDataset(x)
```

---

## Task-specific data generators

### 1. `DataGenerator` for ranking and multi-task learning [#_1-datagenerator-for-ranking-and-multi-task-learning]

For single-task ranking (`CTRTrainer`) and multi-task learning (`MTLTrainer`), choose between **randomly splitting the dataset** and **supplying existing splits**:

```python
from torch_rechub.utils.data import DataGenerator

dg = DataGenerator(x_train_or_all, y_train_or_all)

# Option A: split the full dataset at random (70% train, 10% validation, and the remaining 20% test).
# This calls torch.utils.data.random_split. Set torch.manual_seed() first for reproducible splits.
train_dl, val_dl, test_dl = dg.generate_dataloader(
    split_ratio=[0.7, 0.1],
    batch_size=256,
    num_workers=0,
)

# Option B: supply validation and test sets split by time or business rules (recommended for production experiments).
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=x_val,
    y_val=y_val,
    x_test=x_test,
    y_test=y_test,
    batch_size=256,
    num_workers=0,
)
```

Of the three `DataLoader` instances, `train_dl` defaults to `shuffle=True`. Both `val_dl` and `test_dl` use `shuffle=False` to preserve evaluation order. For an example of encoding features and avoiding data leakage, see [Quick start: splitting data and encoding features](/torch-rechub/guide/quick_start#criteo-input).

### 2. `MatchDataGenerator` for two-tower and sequential retrieval [#_2-matchdatagenerator-for-two-tower-and-sequential-retrieval]

Offline retrieval evaluation involves training the model, extracting embeddings for the test users, then extracting embeddings for the entire item catalog. `MatchDataGenerator` builds and returns all three `DataLoader` instances:

```python
from torch_rechub.utils.data import MatchDataGenerator

dg = MatchDataGenerator(x=x_train, y=y_train)
train_dl, test_user_dl, item_dl = dg.generate_dataloader(
    x_test_user=x_test_user,  # Feature dictionary for the test users
    x_all_item=x_all_item,    # Feature dictionary for the entire candidate item catalog
    batch_size=256,
    num_workers=0,
)
```

- `train_dl` (`shuffle=True`) supplies batches to `MatchTrainer.fit` for parameter updates. Pairwise training (`mode=1`) reads positive and negative items from the features. The loader must still return `(x_dict, y)`, so supply an all-zero array with one entry per training example as `y`.
- `test_user_dl` and `item_dl` both use `shuffle=False` to preserve the input row order. Row `k` of the vectors returned by `inference_embedding` corresponds to test user or candidate item `k`. See the [two-tower retrieval tutorial](/torch-rechub/tutorials/retrieval).

### 3. `SequenceDataGenerator` for generative sequential recommendation [#_3-sequencedatagenerator-for-generative-sequential-recommendation]

For autoregressive next-item predictors such as `HSTUModel` and `HLLMModel` trained with `SeqTrainer`, pass four NumPy arrays with the same number of samples along the first dimension. Each batch contains the tuple `(seq_tokens, seq_positions, seq_time_diffs, targets)`:

```python
from torch_rechub.utils.data import SequenceDataGenerator

seq_gen = SequenceDataGenerator(
    seq_tokens=seq_tokens,          # [N, L] item token IDs (0 denotes padding)
    seq_positions=seq_positions,    # [N, L] position indices
    targets=targets,                # [N] held-out next-item IDs
    seq_time_diffs=seq_time_diffs,  # [N, L] relative time differences
)

# Without split_ratio, returns the one-element tuple (dataloader,).
train_dl = seq_gen.generate_dataloader(batch_size=128, shuffle=True, num_workers=0)[0]

# Randomly split the samples by these proportions and return (train_dl, val_dl, test_dl).
train_dl, val_dl, test_dl = seq_gen.generate_dataloader(
    batch_size=128,
    split_ratio=(0.7, 0.1, 0.2),
    num_workers=0,
)
```

For chronological evaluation, split the data by time before creating a separate `SequenceDataGenerator` loader for each split. Use `shuffle=False` for validation and test.

---

## Preprocessing helpers

`torch_rechub.utils.data` and `torch_rechub.utils.match` include the following functions:

| Function | Module | Purpose |
| :--- | :--- | :--- |
| `df_to_dict(df)` | `utils.data` | Convert a `DataFrame` into the `{col_name: np.ndarray}` dictionary expected by the model, stacking columns that contain sequence arrays. |
| `pad_sequences(sequences, maxlen=None, dtype='int32', padding='pre', truncating='pre', value=0.0)` | `utils.data` | Pad or truncate a list of variable-length lists to produce a fixed-width two-dimensional NumPy array, with no Keras dependency. |
| `generate_seq_feature(...)` | `utils.data` | For sequence-aware ranking models such as `DIN`, `DIEN`, and `BST`, sort by timestamp, construct histories, sample negatives, and return `train, val, test`. |
| `generate_seq_feature_match(...)` | `utils.match` | Build retrieval examples for pointwise (`mode=0`), pairwise (`mode=1`), listwise (`mode=2`), or in-batch negative sampling. |
| `get_auto_embedding_dim(num_classes)` | `utils.data` | Compute the recommended sparse feature embedding dimension using `int(np.floor(6 * np.pow(num_classes, 0.25)))`. |
| `get_loss_func(task_type)` | `utils.data` | `"classification"` returns `nn.BCELoss()` and expects sigmoid outputs in `[0, 1]`. `"regression"` returns `nn.MSELoss()`. |

---

## Streaming large Parquet datasets with `ParquetIterableDataset`

When a distributed engine such as Spark writes tens or hundreds of gigabytes of offline features to Parquet shards, calling `toPandas()` on the full dataset can exhaust memory. Install the optional `bigdata` dependency and use `ParquetIterableDataset` to stream batches from disk:

```bash
# From a source checkout: uv sync --extra bigdata
python -m pip install "torch-rechub[bigdata]"
```

### Streaming reads with multiple workers

`ParquetIterableDataset` uses a PyArrow `Scanner` to yield a dictionary of column tensors containing up to `batch_size` rows at a time. Because each iteration **already produces a batch**, set **`batch_size=None`** on the outer PyTorch `DataLoader`. Define a module-level `collate_fn` to separate the feature dictionary from the label column:

```python
import glob
from torch.utils.data import DataLoader
from torch_rechub.data.dataset import ParquetIterableDataset

def split_label(batch: dict):
    """Define at module level so Windows multiprocessing can pickle it with spawn."""
    x = {name: tensor for name, tensor in batch.items() if name != "label"}
    return x, batch["label"]

file_paths = sorted(glob.glob("/data/train_parquet/part-*.parquet"))
dataset = ParquetIterableDataset(
    file_paths,
    columns=["user_id", "item_id", "hist_item_id", "age", "label"],  # None reads every column
    batch_size=2048,
)

train_loader = DataLoader(
    dataset,
    batch_size=None,
    num_workers=4,
    collate_fn=split_label,
)
```

**How files are assigned to workers**
When `num_workers > 0`, the dataset divides the `file_paths` list into nonoverlapping contiguous groups, one per worker. Each process creates its own PyArrow scanner. When writing files offline, create **at least as many `part-*.parquet` files as `num_workers`**. Increasing `num_workers` does not split the rows of a single large file between processes.

### Arrow-to-PyTorch type mapping and precision

The conversion function `pa_array_to_tensor` handles the following types:

| Parquet / Arrow column | PyTorch tensor | Behavior |
| :--- | :--- | :--- |
| `int8` / `int16` / `int32` / `int64` | `torch.float32`, shape `(B,)` | `EmbeddingLayer` calls `.long()` to obtain embedding lookup indices. |
| `float32` / `float64` | `torch.float32`, shape `(B,)` | Continuous numerical features are read directly. |
| `bool` | `torch.float32`, shape `(B,)` | `True` and `False` become `1.0` and `0.0`, respectively. |
| Fixed-length nested array `list<scalar>` | `torch.float32`, shape `(B, L)` | For padded sequences or multidimensional dense features. |

:::warning[Three constraints on Parquet streaming]
1. **Encode raw strings before writing Parquet.** Convert categorical strings into nonnegative integer IDs in Spark or your ETL pipeline.
2. **Remap very large integer IDs.** Scalar columns pass through `torch.float32`. The largest integer up to which IEEE 754 single precision can represent every integer exactly is $$2^{24} = 16,777,216$$. Remap 64-bit Snowflake IDs or large hash values to **compact consecutive integer indices starting at `0` or `1`** during ETL. Above $$2^{24}$$, adjacent integers can round to the same value.
3. **Keep nested lists the same length.** Every row in a batch must have the same length for a `list` column. Pad sequences before conversion or it will raise a `ValueError`.
:::
