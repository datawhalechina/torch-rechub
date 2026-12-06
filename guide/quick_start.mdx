---
title: "Quick Start"
description: "Train DeepFM for click prediction and extract two-tower DSSM embeddings using the repository's sample datasets"
sidebar: {"label": "Quick Start"}
---

<a id="quick-start"></a>

These two small, runnable examples demonstrate the two main Torch-RecHub workflows:
1. **Click-through rate prediction (ranking).** Train **DeepFM** on sample Criteo ad impressions and evaluate ROC-AUC on the test set.
2. **Two-tower candidate retrieval.** Train **DSSM** on sample MovieLens-1M interactions and export dense user and item embeddings separately.

## Before You Start

Clone the source repository and sync the dependencies from the **repository root**. All example data paths are relative to that directory.

```bash
uv sync
```

The examples run on CPU by default and take only seconds on the sample data. Run them with `uv run python` or in a Jupyter notebook using the `.venv` kernel. To switch to a GPU or NPU, see the [installation guide](/torch-rechub/guide/install#install-pytorch-for-your-device).

---

## Example 1: Predict Click-Through Rate with DeepFM

Each row of the Criteo dataset represents an ad impression. The binary `label` records whether it was clicked (`1` for a click, `0` otherwise). The dataset contains 13 numerical features (`I1` through `I13`) and 26 anonymized categorical features (`C1` through `C26`).

### 1.1 Split the Data and Encode the Features [#criteo-input]

To prevent feature statistics from leaking across splits, **split the data into training, validation, and test sets first, then fit the numerical scaler and categorical vocabularies on the training set alone**. Map missing values and out-of-vocabulary (OOV) categories to the reserved index `0` during validation, testing, and online inference.

```python
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.ranking import DeepFM
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator

# 1. Load the bundled Criteo sample
data_path = "examples/ranking/data/criteo/criteo_sample.csv"
data = pd.read_csv(data_path)
print(f"Total examples: {len(data)}")

dense_features = [f"I{i}" for i in range(1, 14)]
sparse_features = [f"C{i}" for i in range(1, 27)]

# 2. Make a stratified 7:1:2 split so each subset of the small sample contains positive and negative examples
train, holdout = train_test_split(data, test_size=0.3, stratify=data["label"], random_state=2022)
val, test = train_test_split(holdout, test_size=2 / 3, stratify=holdout["label"], random_state=2022)

# 3. Fit the scaler and vocabularies on training data only. Known categories start at 1; 0 represents missing or unknown values.
scaler = MinMaxScaler().fit(train[dense_features].fillna(0))
vocabs = {
    name: {key: i for i, key in enumerate(train[name].dropna().astype(str).unique(), start=1)}
    for name in sparse_features
}

def encode_features(frame: pd.DataFrame) -> dict:
    dense = scaler.transform(frame[dense_features].fillna(0)).astype("float32")
    x = {name: dense[:, i] for i, name in enumerate(dense_features)}
    for name in sparse_features:
        x[name] = frame[name].astype("string").map(vocabs[name]).fillna(0).to_numpy(dtype="int64")
    return x

# 4. Declare the features. Set vocab_size to the vocabulary length plus one to include index 0.
dense_feas = [DenseFeature(name) for name in dense_features]
sparse_feas = [
    SparseFeature(name, vocab_size=len(vocabs[name]) + 1, embed_dim=16, padding_idx=0)
    for name in sparse_features
]

# 5. Build the training, validation, and test DataLoaders
dg = DataGenerator(encode_features(train), train["label"].to_numpy())
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=encode_features(val),
    y_val=val["label"].to_numpy(),
    x_test=encode_features(test),
    y_test=test["label"].to_numpy(),
    batch_size=256,
)
```

### 1.2 Build, Train, and Evaluate DeepFM [#_1-2-build-train-and-evaluate-deepfm]

In the same Python session, construct `DeepFM` and pass it to `CTRTrainer`. After each epoch, the trainer evaluates validation AUC and saves the best weights. When `fit()` ends, `trainer.model` contains the weights from the best epoch.

```python
model = DeepFM(
    deep_features=dense_feas + sparse_feas,
    fm_features=sparse_feas,
    mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
)

save_dir = "./saved/quick_start_deepfm"
os.makedirs(save_dir, exist_ok=True)

trainer = CTRTrainer(
    model,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
    n_epoch=2,
    device="cpu",  # Use "cuda:0" for a GPU or "npu:0" for an Ascend NPU
    model_path=save_dir,
)

trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
print(f"Test ROC-AUC: {test_auc:.4f}")
```

:::tip[Production data splits and the command-line example]
For production logs with actual impression timestamps, split the training, validation, and test data into consecutive time windows. Save `vocabs` and `scaler` alongside the model. See [End-to-End Inference and Retrieval](/torch-rechub/serving/demo). To verify the example from the command line, run:
```bash
cd examples/ranking
uv run python run_criteo.py --model_name deepfm --epoch 2 --device cpu
```
:::

---

## Example 2: Two-Tower Retrieval with DSSM

DSSM maps user features (static profile and viewing history) and item features (movie ID and category) into the same low-dimensional space using two independent MLP towers. After training, run the towers separately: compute item embeddings in batches offline and build an ANN index, then compute user embeddings online to retrieve approximate nearest neighbors.

```python
import os
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.matching import DSSM
from torch_rechub.trainers import MatchTrainer
from torch_rechub.utils.data import MatchDataGenerator, df_to_dict
from torch_rechub.utils.match import gen_model_input, generate_seq_feature_match

torch.manual_seed(2022)

# 1. Load the MovieLens-1M sample and select the primary genre
data_path = "examples/matching/data/ml-1m/ml-1m_sample.csv"
data = pd.read_csv(data_path)
data["cate_id"] = data["genres"].apply(lambda x: x.split("|")[0])

# 2. Encode categories. Shift valid IDs to 1..N and reserve 0 for sequence padding.
user_col, item_col = "user_id", "movie_id"
sparse_features = ["user_id", "movie_id", "gender", "age", "occupation", "zip", "cate_id"]

feature_max_idx = {}
for feat in sparse_features:
    encoder = LabelEncoder()
    data[feat] = encoder.fit_transform(data[feat]) + 1
    if feat == item_col:
        raw_movie_ids = encoder.classes_  # Encoded value i maps back to the original movie ID raw_movie_ids[i - 1]
    feature_max_idx[feat] = data[feat].max() + 1

user_cols = ["user_id", "gender", "age", "occupation", "zip"]
item_cols = ["movie_id", "cate_id"]
user_profile = data[user_cols].drop_duplicates("user_id")
item_profile = data[item_cols].drop_duplicates("movie_id")

# 3. Build sliding-window examples in time order. In pointwise mode (mode=0), sample three negatives per positive.
df_train, df_test = generate_seq_feature_match(
    data,
    user_col=user_col,
    item_col=item_col,
    time_col="timestamp",
    item_attribute_cols=[],
    sample_method=1,
    mode=0,
    neg_ratio=3,
    min_item=0,
)

x_train = gen_model_input(df_train, user_profile, user_col, item_profile, item_col, seq_max_len=50)
y_train = x_train.pop("label")
x_test = gen_model_input(df_test, user_profile, user_col, item_profile, item_col, seq_max_len=50)

# 4. Declare tower inputs. shared_with makes the viewing history reuse the item tower's movie_id embedding table.
user_features = [
    SparseFeature(name, vocab_size=feature_max_idx[name], embed_dim=16)
    for name in user_cols
] + [
    SequenceFeature(
        "hist_movie_id",
        vocab_size=feature_max_idx["movie_id"],
        embed_dim=16,
        pooling="mean",
        shared_with="movie_id",
        padding_idx=0,
    )
]
item_features = [
    SparseFeature(name, vocab_size=feature_max_idx[name], embed_dim=16, padding_idx=0)
    for name in item_cols
]

# 5. Build three DataLoaders for training, test users, and the full item catalog
all_item = df_to_dict(item_profile)
dg = MatchDataGenerator(x=x_train, y=y_train)
train_dl, test_user_dl, item_dl = dg.generate_dataloader(
    x_test, all_item, batch_size=256, num_workers=0
)

# 6. Build and train the two-tower DSSM
model = DSSM(
    user_features,
    item_features,
    temperature=0.02,
    user_params={"dims": [256, 128, 64], "activation": "prelu"},
    item_params={"dims": [256, 128, 64], "activation": "prelu"},
)

save_dir = "./saved/quick_start_dssm"
os.makedirs(save_dir, exist_ok=True)

trainer = MatchTrainer(
    model,
    mode=0,
    optimizer_params={"lr": 1e-4, "weight_decay": 1e-6},
    n_epoch=2,
    device="cpu",
    model_path=save_dir,
)
trainer.fit(train_dl)

# 7. Run each tower to export test user embeddings and full-catalog item embeddings
user_embedding = trainer.inference_embedding(
    model=model, mode="user", data_loader=test_user_dl, model_path=save_dir
)
item_embedding = trainer.inference_embedding(
    model=model, mode="item", data_loader=item_dl, model_path=save_dir
)
print(f"User embedding shape: {user_embedding.shape}, item embedding shape: {item_embedding.shape}")
```

The resulting `user_embedding` and `item_embedding` are two-dimensional tensors with 64 columns each. Their rows follow `x_test` and `item_profile`, respectively. To run the full script with Annoy search and Top-K retrieval evaluation, use:

```bash
cd examples/matching
uv run --extra annoy python run_ml_dssm.py --epoch 1 --device cpu
```

---

## Common Questions

- **Where are the model weights, and how do I reload them?**
  `fit()` saves the best weights to `model.pth` in the specified `model_path` directory. To restore them offline, instantiate the model with the same features and network hyperparameters, then call `model.load_state_dict(torch.load(".../model.pth", map_location=device))`. Also load the categorical encoding mappings created during training.
- **Why does the DataLoader hang or fail on Windows or in Jupyter?**
  Windows starts worker processes with `spawn`. In an interactive environment, set `num_workers=0` in `generate_dataloader` to load data in the main process.
- **How do I use the trained model in a service?**
  Export ranking and multi-task models with `trainer.export_onnx("model.onnx")`. For two-tower models, export the user and item graphs separately using `mode="user"` and `mode="item"`, then connect them to a vector search engine. See [ONNX Export and Quantization](/torch-rechub/serving/onnx) and [Vector Indexing](/torch-rechub/serving/vector_index).

## Further Reading

- [Core Components](/torch-rechub/core/intro) explains how `Feature`, `EmbeddingLayer`, streaming datasets, and trainers work together.
- [Click Prediction and Ranking](/torch-rechub/tutorials/ctr) compares `WideDeep`, `DeepFM`, `DCN`, and behavior sequence models on a common dataset.
- [Two-Tower Candidate Retrieval](/torch-rechub/tutorials/retrieval) compares negative sampling strategies, builds a vector index, and evaluates `Recall@K` and `NDCG@K`.
- [Multi-Task Learning](/torch-rechub/tutorials/pipeline) uses Ali-CCP to model clicks (CTR) and conversions (CVR) jointly.
