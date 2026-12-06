---
title: "Verify inference and retrieval end to end"
description: "Standalone examples for comparing DeepFM predictions in PyTorch and ONNX Runtime and mapping DSSM retrieval results back to item IDs"
sidebar: {"label": "Verify inference and retrieval end to end"}
---

<a id="verify-inference-and-retrieval-end-to-end"></a>

Before serving a model trained offline, verify two things:
1. **Ranking scores in ONNX.** For the same preprocessed example, PyTorch in evaluation mode and ONNX Runtime should predict the same click probability within floating-point tolerance.
2. **Row IDs in the retrieval index.** An ANN index returns **zero-based row numbers** in the candidate matrix. Each row must map back to the correct original `item_id`.

Both scripts below are **self-contained and can be run independently** with the samples in the repository. Install the optional dependencies from the repository root first:

```bash
uv sync --extra onnx --extra faiss
```

---

## 1. Compare ranking scores in PyTorch and ONNX Runtime [#_1-compare-ranking-scores-in-pytorch-and-onnx-runtime]

This script trains `DeepFM` for one epoch on the Criteo sample. It uses the saved `vocabs`, `scaler`, and exported `deepfm.onnx` to score one held-out example and checks the results with `np.testing.assert_allclose`.

```python
import os
import pickle
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.ranking import DeepFM
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)
artifact_dir = "./saved/serving_verify_ctr"
os.makedirs(artifact_dir, exist_ok=True)

# 1. Split the data and fit preprocessing on the training set only
data = pd.read_csv("examples/ranking/data/criteo/criteo_sample.csv")
dense_cols = [f"I{i}" for i in range(1, 14)]
sparse_cols = [f"C{i}" for i in range(1, 27)]

train_df, test_df = train_test_split(data, test_size=0.2, stratify=data["label"], random_state=2022)

scaler = MinMaxScaler().fit(train_df[dense_cols].fillna(0))
vocabs = {
    col: {val: idx for idx, val in enumerate(train_df[col].dropna().astype(str).unique(), start=1)}
    for col in sparse_cols
}

def encode_records(df: pd.DataFrame) -> dict[str, np.ndarray]:
    dense_mat = scaler.transform(df[dense_cols].fillna(0)).astype("float32")
    x = {col: dense_mat[:, i] for i, col in enumerate(dense_cols)}
    for col in sparse_cols:
        x[col] = df[col].astype("string").map(vocabs[col]).fillna(0).to_numpy(dtype="int64")
    return x

# 2. Train DeepFM and save the preprocessing artifacts and ONNX graph
dense_feas = [DenseFeature(col) for col in dense_cols]
sparse_feas = [SparseFeature(col, vocab_size=len(vocabs[col]) + 1, embed_dim=16, padding_idx=0) for col in sparse_cols]

dg = DataGenerator(encode_records(train_df), train_df["label"].to_numpy())
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=encode_records(test_df), y_val=test_df["label"].to_numpy(),
    x_test=encode_records(test_df), y_test=test_df["label"].to_numpy(),
    batch_size=64,
)

model = DeepFM(
    deep_features=dense_feas + sparse_feas,
    fm_features=sparse_feas,
    mlp_params={"dims": [128, 64], "dropout": 0.2, "activation": "relu"},
)
trainer = CTRTrainer(model, n_epoch=1, device="cpu", model_path=artifact_dir)
trainer.fit(train_dl, val_dl)

onnx_path = os.path.join(artifact_dir, "deepfm.onnx")
example_batch, _ = next(iter(test_dl))
trainer.export_onnx(onnx_path, dummy_input=example_batch, dynamic_batch=True)

with open(os.path.join(artifact_dir, "preprocess.pkl"), "wb") as f:
    pickle.dump({"dense_cols": dense_cols, "sparse_cols": sparse_cols, "scaler": scaler, "vocabs": vocabs}, f)

# 3. Compare scores end to end for the same raw impression
single_exposure = encode_records(test_df.iloc[:1])

trainer.model.eval()
with torch.no_grad():
    pt_inputs = {k: torch.from_numpy(v) for k, v in single_exposure.items()}
    pt_score = trainer.model(pt_inputs).cpu().numpy()

session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
ort_inputs = {inp.name: single_exposure[inp.name] for inp in session.get_inputs()}
ort_score = session.run(None, ort_inputs)[0]

np.testing.assert_allclose(ort_score, pt_score, rtol=1e-4, atol=1e-6)
print(f"Scores agree. PyTorch: {pt_score.tolist()}, ONNX: {ort_score.tolist()}")
```

:::tip[If the scores do not match]
1. **Evaluation mode.** Call `trainer.model.eval()` before comparing outputs so Dropout and BatchNorm use their inference behavior.
2. **Input dtypes.** ONNX Runtime checks input types. Use `int64` for categorical features and `float32` for continuous values.
:::

---

## 2. Retrieve candidates with two towers and recover the original item IDs [#_2-retrieve-candidates-with-two-towers-and-recover-the-original-item-ids]

This script trains `DSSM` on the MovieLens-1M sample, extracts embeddings from both towers, and builds a Faiss inner-product index. It maps the returned row numbers back to the original `movie_id` values using `movie_ids.npy`.

```python
import os
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.matching import DSSM
from torch_rechub.serving import builder_factory
from torch_rechub.trainers import MatchTrainer
from torch_rechub.utils.data import MatchDataGenerator, df_to_dict
from torch_rechub.utils.match import gen_model_input, generate_seq_feature_match

torch.manual_seed(2022)
artifact_dir = "./saved/serving_verify_dssm"
os.makedirs(artifact_dir, exist_ok=True)

# 1. Load the data and encode IDs, reserving 0 for sequence padding
data = pd.read_csv("examples/matching/data/ml-1m/ml-1m_sample.csv")
data["cate_id"] = data["genres"].apply(lambda s: s.split("|")[0])

user_col, item_col = "user_id", "movie_id"
sparse_cols = ["user_id", "movie_id", "gender", "age", "occupation", "zip", "cate_id"]

feature_max_idx = {}
for col in sparse_cols:
    lbe = LabelEncoder()
    data[col] = lbe.fit_transform(data[col]) + 1
    if col == item_col:
        raw_movie_classes = lbe.classes_  # Encoded ID i (i >= 1) corresponds to raw_movie_classes[i - 1]
    feature_max_idx[col] = data[col].max() + 1

user_cols = ["user_id", "gender", "age", "occupation", "zip"]
item_cols = ["movie_id", "cate_id"]
user_profile = data[user_cols].drop_duplicates("user_id")
item_profile = data[item_cols].drop_duplicates("movie_id").reset_index(drop=True)

# 2. Build training samples and train the DSSM towers
df_train, df_test = generate_seq_feature_match(
    data, user_col=user_col, item_col=item_col, time_col="timestamp",
    item_attribute_cols=[], sample_method=1, mode=0, neg_ratio=3, min_item=0,
)
x_train = gen_model_input(df_train, user_profile, user_col, item_profile, item_col, seq_max_len=50)
y_train = x_train.pop("label")
x_test = gen_model_input(df_test, user_profile, user_col, item_profile, item_col, seq_max_len=50)
all_item = df_to_dict(item_profile)

user_features = [SparseFeature(c, vocab_size=feature_max_idx[c], embed_dim=16) for c in user_cols] + [
    SequenceFeature("hist_movie_id", vocab_size=feature_max_idx["movie_id"], embed_dim=16,
                    pooling="mean", shared_with="movie_id", padding_idx=0)
]
item_features = [SparseFeature(c, vocab_size=feature_max_idx[c], embed_dim=16, padding_idx=0) for c in item_cols]

dg = MatchDataGenerator(x=x_train, y=y_train)
train_dl, test_user_dl, item_dl = dg.generate_dataloader(x_test, all_item, batch_size=256, num_workers=0)

model = DSSM(
    user_features, item_features,
    user_params={"dims": [128, 64], "activation": "prelu"},
    item_params={"dims": [128, 64], "activation": "prelu"},
)
trainer = MatchTrainer(model, mode=0, n_epoch=1, device="cpu", model_path=artifact_dir)
trainer.fit(train_dl)

# 3. Extract embeddings and save the Faiss index and original movie IDs in matching order
user_emb = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path=artifact_dir)
item_emb = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path=artifact_dir)

index_path = os.path.join(artifact_dir, "movies_ip.index")
id_map_path = os.path.join(artifact_dir, "movie_ids.npy")

# The encoded ID at row r of all_item["movie_id"] corresponds to item_emb[r]. Recover the original ID before saving.
row_to_raw_movie_id = raw_movie_classes[all_item["movie_id"] - 1]
np.save(id_map_path, row_to_raw_movie_id)

builder = builder_factory("faiss", index_type="Flat", metric="IP")
with builder.from_embeddings(item_emb.cpu()) as indexer:
    indexer.save(index_path)

# 4. Load the index as a service would and retrieve the top 10 movies for the first test user
loaded_movie_ids = np.load(id_map_path, allow_pickle=True)
with builder.from_index_file(index_path) as indexer:
    top_k = min(10, len(loaded_movie_ids))
    row_indices, sim_scores = indexer.query(user_emb[:1].cpu(), top_k=top_k)

recalled_movies = loaded_movie_ids[row_indices[0].numpy()].tolist()
print(f"Top-{top_k} original movie IDs: {recalled_movies}")
print(f"Cosine similarity scores: {np.round(sim_scores[0].numpy(), 4).tolist()}")
```

:::warning[Update the index and ID map atomically]
Whenever you retrain the item tower or change the row order in `item_profile` by adding or removing candidates, **regenerate and atomically replace both the index (`movies_ip.index`) and the row-to-ID map (`movie_ids.npy`)**. The index and map must come from the same build.
:::
