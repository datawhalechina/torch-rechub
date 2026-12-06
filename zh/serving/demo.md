---
title: "端到端推理与检索校验"
description: "独立可运行的 DeepFM ONNX 精度对齐校验与 DSSM 双塔向量检索及原始 ID 映射实战脚本"
sidebar: {"label": "端到端推理与检索校验"}
---

<a id="端到端推理与检索校验"></a>

将离线训练好的推荐模型交付给线上推理服务之前，必须验证两个关键环节无误：
1. **精排 ONNX 数值对齐**：同一条原始业务样本经过预处理编码后，在 `PyTorch eval()` 与 `ONNX Runtime` 中输出的点击概率应在浮点误差范围内完全一致；
2. **召回索引行号对齐**：ANN 向量索引返回的是候选矩阵的 **0-based 行号**，必须能够准确映射回原始业务 `item_id`。

以下两段校验脚本均基于仓库自带样本编写，**完全自包含、可直接独立运行**。请先在仓库根目录下安装所需可选依赖：

```bash
uv sync --extra onnx --extra faiss
```

---

## 一、排序模型：PyTorch 与 ONNX Runtime 精度对齐校验 [#一、排序模型-pytorch-与-onnx-runtime-精度对齐校验]

下面的完整脚本读取 Criteo 样本训练 1 轮 `DeepFM`，将训练态固化的 `vocabs`、`scaler` 与导出的 `deepfm.onnx` 用于单条测试样本推理，并通过 `np.testing.assert_allclose` 执行严格精度断言：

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

# 1. 切分数据并仅在训练集上拟合预处理状态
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

# 2. 训练 DeepFM 并同时持久化预处理构件与 ONNX 计算图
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

# 3. 对同一条原始曝光执行端到端数值对齐校验
single_exposure = encode_records(test_df.iloc[:1])

trainer.model.eval()
with torch.no_grad():
    pt_inputs = {k: torch.from_numpy(v) for k, v in single_exposure.items()}
    pt_score = trainer.model(pt_inputs).cpu().numpy()

session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
ort_inputs = {inp.name: single_exposure[inp.name] for inp in session.get_inputs()}
ort_score = session.run(None, ort_inputs)[0]

np.testing.assert_allclose(ort_score, pt_score, rtol=1e-4, atol=1e-6)
print(f"数值对齐校验通过！PyTorch 预估分: {pt_score.tolist()}, ONNX 预估分: {ort_score.tolist()}")
```

:::tip[常见对齐失败排查]
1. **未切入评估模式**：对比前必须调用 `trainer.model.eval()` 关闭 Dropout 与 BatchNorm 的随机行为。
2. **输入 dtype 不匹配**：ONNX Runtime 对输入张量类型校验严格，离散类别特征需转为 `int64`，连续数值特征需转为 `float32`。
:::

---

## 二、双塔召回：向量检索与原始物品 ID 映射闭环 [#二、双塔召回-向量检索与原始物品-id-映射闭环]

下面的脚本演示在 MovieLens-1M 样本上训练 `DSSM`、导出双塔向量、使用 Faiss 构建内积索引，并将查询返回的矩阵行号通过 `movie_ids.npy` 准确还原为原始电影编号 `movie_id`：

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

# 1. 加载数据并编码离散 ID（0 预留给序列 Padding 位）
data = pd.read_csv("examples/matching/data/ml-1m/ml-1m_sample.csv")
data["cate_id"] = data["genres"].apply(lambda s: s.split("|")[0])

user_col, item_col = "user_id", "movie_id"
sparse_cols = ["user_id", "movie_id", "gender", "age", "occupation", "zip", "cate_id"]

feature_max_idx = {}
for col in sparse_cols:
    lbe = LabelEncoder()
    data[col] = lbe.fit_transform(data[col]) + 1
    if col == item_col:
        raw_movie_classes = lbe.classes_  # 编码 i (i>=1) 对应 raw_movie_classes[i - 1]
    feature_max_idx[col] = data[col].max() + 1

user_cols = ["user_id", "gender", "age", "occupation", "zip"]
item_cols = ["movie_id", "cate_id"]
user_profile = data[user_cols].drop_duplicates("user_id")
item_profile = data[item_cols].drop_duplicates("movie_id").reset_index(drop=True)

# 2. 构造训练样本并训练 DSSM 双塔模型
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

# 3. 提取双塔向量，持久化 Faiss 索引与同序的原始电影 ID 表
user_emb = trainer.inference_embedding(model, mode="user", data_loader=test_user_dl, model_path=artifact_dir)
item_emb = trainer.inference_embedding(model, mode="item", data_loader=item_dl, model_path=artifact_dir)

index_path = os.path.join(artifact_dir, "movies_ip.index")
id_map_path = os.path.join(artifact_dir, "movie_ids.npy")

# all_item["movie_id"] 中的第 r 个编码值对应 item_emb[r]，还原出原始业务电影 ID 并落盘
row_to_raw_movie_id = raw_movie_classes[all_item["movie_id"] - 1]
np.save(id_map_path, row_to_raw_movie_id)

builder = builder_factory("faiss", index_type="Flat", metric="IP")
with builder.from_embeddings(item_emb.cpu()) as indexer:
    indexer.save(index_path)

# 4. 模拟线上加载本地索引，为首位测试用户召回 Top-10 原始电影 ID
loaded_movie_ids = np.load(id_map_path, allow_pickle=True)
with builder.from_index_file(index_path) as indexer:
    top_k = min(10, len(loaded_movie_ids))
    row_indices, sim_scores = indexer.query(user_emb[:1].cpu(), top_k=top_k)

recalled_movies = loaded_movie_ids[row_indices[0].numpy()].tolist()
print(f"召回 Top-{top_k} 原始电影 ID: {recalled_movies}")
print(f"对应余弦相似度分数: {np.round(sim_scores[0].numpy(), 4).tolist()}")
```

:::warning[索引与映射表原子更新]
每当重新训练物品塔权重或向候选池增删物品导致 `item_profile` 行顺序变化时，**必须同时重新生成并原子替换索引文件（`movies_ip.index`）与行号映射文件（`movie_ids.npy`）**，切勿混用不同批次生成的索引与 ID 表。
:::
