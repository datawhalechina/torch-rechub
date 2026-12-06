---
title: "快速上手"
description: "基于仓库内置样本快速完成 DeepFM 点击率预估训练与 DSSM 双塔召回向量提取"
sidebar: {"label": "快速上手"}
---

<a id="快速上手"></a>

本指南通过两个端到端最小可运行示例，演示 Torch-RecHub 最核心的两类工作流：
1. **点击率预估（精排）**：使用 Criteo 广告曝光样本训练 **DeepFM**，在测试集上评估 ROC-AUC；
2. **双塔候选召回**：使用 MovieLens-1M 观影交互样本训练 **DSSM**，分别导出用户与物品的稠密表征向量。

## 运行准备

请先克隆源码仓库并在**仓库根目录**下完成依赖同步（所有示例的数据文件路径均相对于仓库根目录解析）：

```bash
uv sync
```

下文代码默认在 CPU 上运行，数秒即可跑完；可通过 `uv run python` 或挂载了 `.venv` 内核的 Jupyter Notebook 执行。如需切换至 GPU / NPU，请参考[安装指南](/torch-rechub/zh/guide/install#按设备安装-pytorch)。

---

## 示例一：点击率预估（DeepFM） [#示例一-点击率预估-deepfm]

Criteo 数据集的每一行对应一次广告曝光记录，`label` 为二值点击标签（`1` 点击，`0` 未点击），包含 13 列连续数值特征（`I1`～`I13`）和 26 列匿名离散类别特征（`C1`～`C26`）。

### 1.1 数据切分与特征编码 [#criteo-input]

为避免特征统计量泄露，工程实践中应**先切分训练/验证/测试集，再仅用训练集拟合数值归一化器与离散特征词表**。验证集、测试集及线上推理阶段出现的未知类别（OOV）和缺失值统一映射至预留索引 `0`：

```python
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.ranking import DeepFM
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator

# 1. 加载仓库内置的 Criteo 采样数据
data_path = "examples/ranking/data/criteo/criteo_sample.csv"
data = pd.read_csv(data_path)
print(f"样本总数: {len(data)}")

dense_features = [f"I{i}" for i in range(1, 14)]
sparse_features = [f"C{i}" for i in range(1, 27)]

# 2. 按 7:1:2 比例分层切分数据集（小样本下使用 stratify 保证各切分均含正负样本）
train, holdout = train_test_split(data, test_size=0.3, stratify=data["label"], random_state=2022)
val, test = train_test_split(holdout, test_size=2 / 3, stratify=holdout["label"], random_state=2022)

# 3. 仅在训练集上拟合归一化参数与类别词表（有效类别从 1 开始编号，0 预留给缺失值与未知类别）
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

# 4. 声明特征元信息（vocab_size 需为词表长度 + 1 以容纳索引 0）
dense_feas = [DenseFeature(name) for name in dense_features]
sparse_feas = [
    SparseFeature(name, vocab_size=len(vocabs[name]) + 1, embed_dim=16, padding_idx=0)
    for name in sparse_features
]

# 5. 构建训练、验证与测试 DataLoader
dg = DataGenerator(encode_features(train), train["label"].to_numpy())
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=encode_features(val),
    y_val=val["label"].to_numpy(),
    x_test=encode_features(test),
    y_test=test["label"].to_numpy(),
    batch_size=256,
)
```

### 1.2 构建、训练与评估 DeepFM [#_1-2-构建、训练与评估-deepfm]

在同一 Python 会话中构建 `DeepFM` 模型并交由 `CTRTrainer` 管理训练流程。训练器会在每轮结束后评估验证集 AUC，自动保存最优模型权重并在 `fit()` 结束时加载回 `trainer.model`：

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
    device="cpu",  # GPU 环境可改为 "cuda:0"，昇腾 NPU 可改为 "npu:0"
    model_path=save_dir,
)

trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
print(f"测试集 ROC-AUC: {test_auc:.4f}")
```

:::tip[生产数据切分与命令行脚本]
处理带真实曝光时间戳的线上日志时，建议按时间窗口顺序切分训练、验证与测试集，并在导出模型时一并持久化 `vocabs` 与 `scaler`（详见[端到端推理与检索校验](/torch-rechub/zh/serving/demo)）。若只想通过命令行一键验证脚本，也可直接运行：
```bash
cd examples/ranking
uv run python run_criteo.py --model_name deepfm --epoch 2 --device cpu
```
:::

---

## 示例二：双塔候选召回（DSSM） [#示例二-双塔候选召回-dssm]

DSSM 将用户侧特征（静态画像 + 历史观影序列）与物品侧特征（电影 ID + 类目）通过两座独立的 MLP 塔映射至同一低维向量空间。训练完成后，两侧塔可解耦运行：离线批量生成全库物品向量并建立 ANN 索引，在线实时计算用户向量完成近似最近邻检索。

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

# 1. 加载 MovieLens-1M 采样数据并提取主类目
data_path = "examples/matching/data/ml-1m/ml-1m_sample.csv"
data = pd.read_csv(data_path)
data["cate_id"] = data["genres"].apply(lambda x: x.split("|")[0])

# 2. 离散特征编码（+1 将有效 ID 平移至 1..N，把 0 预留给序列 Padding 位）
user_col, item_col = "user_id", "movie_id"
sparse_features = ["user_id", "movie_id", "gender", "age", "occupation", "zip", "cate_id"]

feature_max_idx = {}
for feat in sparse_features:
    encoder = LabelEncoder()
    data[feat] = encoder.fit_transform(data[feat]) + 1
    if feat == item_col:
        raw_movie_ids = encoder.classes_  # 编码值 i 对应原始电影 ID raw_movie_ids[i - 1]
    feature_max_idx[feat] = data[feat].max() + 1

user_cols = ["user_id", "gender", "age", "occupation", "zip"]
item_cols = ["movie_id", "cate_id"]
user_profile = data[user_cols].drop_duplicates("user_id")
item_profile = data[item_cols].drop_duplicates("movie_id")

# 3. 按时间序列构造滑窗正负样本（mode=0 为 Point-wise，每条正样本采样 3 条负样本）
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

# 4. 声明双塔输入特征（历史观影序列通过 shared_with 复用物品侧 movie_id 的 Embedding 表）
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

# 5. 生成训练、测试用户与全量物品三路 DataLoader
all_item = df_to_dict(item_profile)
dg = MatchDataGenerator(x=x_train, y=y_train)
train_dl, test_user_dl, item_dl = dg.generate_dataloader(
    x_test, all_item, batch_size=256, num_workers=0
)

# 6. 构建并训练 DSSM 双塔模型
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

# 7. 分别推理导出测试用户表征与全库物品表征
user_embedding = trainer.inference_embedding(
    model=model, mode="user", data_loader=test_user_dl, model_path=save_dir
)
item_embedding = trainer.inference_embedding(
    model=model, mode="item", data_loader=item_dl, model_path=save_dir
)
print(f"用户表征维度: {user_embedding.shape}, 物品表征维度: {item_embedding.shape}")
```

输出的 `user_embedding` 与 `item_embedding` 均为宽度 64 的二维张量，行顺序分别严格对齐 `x_test` 与 `item_profile`。若要直接运行串联了 Annoy 向量检索与 Top-K 召回率评估的完整脚本，可执行：

```bash
cd examples/matching
uv run --extra annoy python run_ml_dssm.py --epoch 1 --device cpu
```

---

## 常见问题速查

- **模型权重保存在哪里、如何重新加载？**
  `fit()` 会在指定的 `model_path` 目录下保存最优权重文件 `model.pth`。离线恢复时，使用完全一致的特征声明与网络超参实例化模型，调用 `model.load_state_dict(torch.load(".../model.pth", map_location=device))` 即可；切记同步加载训练阶段生成的类别编码映射字典。
- **在 Windows 或 Jupyter Notebook 下 DataLoader 卡住或报错？**
  Windows 采用 `spawn` 方式启动子进程，交互式环境中建议在 `generate_dataloader` 中显式指定 `num_workers=0` 在主进程加载数据。
- **如何将训练好的模型用于线上服务？**
  排序与多任务模型可通过 `trainer.export_onnx("model.onnx")` 一键导出；双塔模型可通过 `mode="user"` 与 `mode="item"` 分别导出两侧计算图并接入向量检索引擎，详见[ONNX 导出与量化](/torch-rechub/zh/serving/onnx)及[向量检索封装](/torch-rechub/zh/serving/vector_index)。

## 延伸阅读

- [核心组件导览](/torch-rechub/zh/core/intro)：深入理解 `Feature`、`EmbeddingLayer`、流式数据集与 `Trainer` 的内部协作机制。
- [点击率预估与排序教程](/torch-rechub/zh/tutorials/ctr)：在同一数据集上对比 `WideDeep`、`DeepFM`、`DCN` 与行为序列模型。
- [双塔候选召回教程](/torch-rechub/zh/tutorials/retrieval)：对比负采样策略并走通向量索引构建与 `Recall@K` / `NDCG@K` 评估。
- [多任务联合学习教程](/torch-rechub/zh/tutorials/pipeline)：基于 Ali-CCP 同时建模点击率（CTR）与转化率（CVR）。
