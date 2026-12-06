---
title: "点击率预估与排序教程"
description: "基于 Criteo 与 Amazon Electronics 样本完成表格特征交叉与用户行为序列排序全流程实战"
sidebar: {"label": "点击率预估与排序"}
---

<a id="点击率预估与排序教程"></a>

本教程分两部分演示精排（CTR 预估）任务的完整工程闭环：
1. **静态表格特征交叉排序**：基于 Criteo 广告点击样本，在严格防泄露的同一份数据切分下横向对比 `DeepFM`、`WideDeep` 与 `DCN`；
2. **动态用户行为序列排序**：基于带时间戳的 Amazon Electronics 交互样本构造历史行为序列，训练 `DIN` 与 `BST`。

请在**仓库根目录**下启动 Python 或 Jupyter 运行以下代码。

---

## 一、表格特征排序：对比 DeepFM / WideDeep / DCN [#一、表格特征排序-对比-deepfm-widedeep-dcn]

### 1. 数据切分与防穿越特征编码 [#_1-数据切分与防穿越特征编码]

工程实践中必须**先划分训练/验证/测试集，再仅使用训练集统计归一化边界与类别词表**，将验证集和测试集中的未知长尾类别（OOV）及缺失值统一映射至索引 `0`：

```python
import os
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.ranking import DCN, DeepFM, WideDeep
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator

torch.manual_seed(2022)

# 1. 读取内置 Criteo 样本并划分数据集（70% 训练 / 10% 验证 / 20% 测试）
data = pd.read_csv("examples/ranking/data/criteo/criteo_sample.csv")
dense_cols = [f"I{i}" for i in range(1, 14)]
sparse_cols = [f"C{i}" for i in range(1, 27)]

train_df, holdout_df = train_test_split(data, test_size=0.3, stratify=data["label"], random_state=2022)
val_df, test_df = train_test_split(holdout_df, test_size=2 / 3, stratify=holdout_df["label"], random_state=2022)

# 2. 仅在训练集上拟合 MinMaxScaler 与类别编码词表（0 预留给 OOV 与缺失值）
scaler = MinMaxScaler().fit(train_df[dense_cols].fillna(0))
vocabs = {
    col: {val: i for i, val in enumerate(train_df[col].dropna().astype(str).unique(), start=1)}
    for col in sparse_cols
}

def encode_criteo(df: pd.DataFrame) -> dict:
    dense_arr = scaler.transform(df[dense_cols].fillna(0)).astype("float32")
    x = {col: dense_arr[:, i] for i, col in enumerate(dense_cols)}
    for col in sparse_cols:
        x[col] = df[col].astype("string").map(vocabs[col]).fillna(0).to_numpy(dtype="int64")
    return x

dg = DataGenerator(encode_criteo(train_df), train_df["label"].to_numpy())
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=encode_criteo(val_df), y_val=val_df["label"].to_numpy(),
    x_test=encode_criteo(test_df), y_test=test_df["label"].to_numpy(),
    batch_size=256,
)
```

### 2. 使用特征工厂函数横向对比三种架构 [#_2-使用特征工厂函数横向对比三种架构]

:::warning[为什么要用工厂函数重建 Feature？]
`SparseFeature` 在首次构建模型时会缓存内部的 `nn.Embedding` 参数表。使用下方 `build_criteo_features()` 为每个待对比模型创建全新的特征实例，可确保各模型均从随机初始化状态公平起跑，互不污染权重。
:::

```python
def build_criteo_features():
    dense_feas = [DenseFeature(col) for col in dense_cols]
    sparse_feas = [
        SparseFeature(col, vocab_size=len(vocabs[col]) + 1, embed_dim=16, padding_idx=0)
        for col in sparse_cols
    ]
    return dense_feas, sparse_feas

def run_experiment(name: str, model_fn):
    dense_feas, sparse_feas = build_criteo_features()
    model = model_fn(dense_feas, sparse_feas)
    save_dir = f"./saved/ctr_compare/{name}"
    os.makedirs(save_dir, exist_ok=True)

    trainer = CTRTrainer(
        model,
        optimizer_params={"lr": 1e-3, "weight_decay": 1e-5},
        n_epoch=3,
        earlystop_patience=2,
        device="cpu",  # GPU 环境可改为 "cuda:0"
        model_path=save_dir,
    )
    trainer.fit(train_dl, val_dl)
    auc = trainer.evaluate(trainer.model, test_dl)
    print(f"[{name}] Test ROC-AUC: {auc:.4f}")

# 依次对比 WideDeep、DeepFM 与 DCN
run_experiment(
    "WideDeep",
    lambda d_feas, s_feas: WideDeep(
        wide_features=s_feas,
        deep_features=d_feas + s_feas,
        mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    ),
)
run_experiment(
    "DeepFM",
    lambda d_feas, s_feas: DeepFM(
        deep_features=d_feas + s_feas,
        fm_features=s_feas,
        mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    ),
)
run_experiment(
    "DCN",
    lambda d_feas, s_feas: DCN(
        features=d_feas + s_feas,
        n_cross_layers=3,
        mlp_params={"dims": [256, 128], "dropout": 0.2, "activation": "relu"},
    ),
)
```

更多特征交叉模型（如 `DCNv2`、`EDCN`、`FiBiNet`、`AutoInt`、`FatDeepFFM`）的参数细节可查阅[排序模型库](/torch-rechub/zh/models/ranking)。

---

## 二、用户行为序列排序：构建时序特征训练 DIN / BST [#二、用户行为序列排序-构建时序特征训练-din-bst]

当拥有按时间戳记录的用户点击流水时，预测时刻 `t` 的候选商品点击率**只能使用发生在 `t` 之前的历史记录**。`generate_seq_feature` 会自动按用户分组、依时间戳升序排列并生成定长填充（`0` 为 Padding）的正负样本历史序列。

### 1. 构建 Amazon Electronics 序列数据集 [#_1-构建-amazon-electronics-序列数据集]

```python
import pandas as pd
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.ranking import BST, DIN
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator, df_to_dict, generate_seq_feature

seq_data = pd.read_csv("examples/ranking/data/amazon-electronics/amazon_electronics_sample.csv")

# 按时间戳生成 target_item_id / target_cate_id 及对应的历史序列 hist_item_id / hist_cate_id
train_seq, val_seq, test_seq = generate_seq_feature(
    data=seq_data,
    user_col="user_id",
    item_col="item_id",
    time_col="time",
    item_attribute_cols=["cate_id"],
)

n_users = int(seq_data["user_id"].max())
n_items = int(seq_data["item_id"].max())
n_cates = int(seq_data["cate_id"].max())

def build_seq_features():
    context_feas = [SparseFeature("user_id", vocab_size=n_users + 1, embed_dim=8)]
    target_feas = [
        SparseFeature("target_item_id", vocab_size=n_items + 1, embed_dim=8, padding_idx=0),
        SparseFeature("target_cate_id", vocab_size=n_cates + 1, embed_dim=8, padding_idx=0),
    ]
    # 序列模型需逐时间步计算注意力或自注意力，pooling 必须设为 "concat"
    history_feas = [
        SequenceFeature("hist_item_id", vocab_size=n_items + 1, embed_dim=8,
                        pooling="concat", shared_with="target_item_id", padding_idx=0),
        SequenceFeature("hist_cate_id", vocab_size=n_cates + 1, embed_dim=8,
                        pooling="concat", shared_with="target_cate_id", padding_idx=0),
    ]
    return context_feas, target_feas, history_feas

train_dict, val_dict, test_dict = df_to_dict(train_seq), df_to_dict(val_seq), df_to_dict(test_seq)
y_train, y_val, y_test = train_dict.pop("label"), val_dict.pop("label"), test_dict.pop("label")

seq_dg = DataGenerator(train_dict, y_train)
seq_train_dl, seq_val_dl, seq_test_dl = seq_dg.generate_dataloader(
    x_val=val_dict, y_val=y_val, x_test=test_dict, y_test=y_test, batch_size=512,
)
```

### 2. 训练 DIN（目标注意力）与 BST（Transformer） [#_2-训练-din-目标注意力-与-bst-transformer]

```python
import os

# 1. 训练 DIN
os.makedirs("./saved/seq_din", exist_ok=True)
ctx_feas, tgt_feas, hist_feas = build_seq_features()
din_model = DIN(
    features=ctx_feas,
    history_features=hist_feas,
    target_features=tgt_feas,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    attention_mlp_params={"dims": [64, 32], "activation": "dice", "use_softmax": False},
)
din_trainer = CTRTrainer(din_model, n_epoch=2, device="cpu", model_path="./saved/seq_din")
din_trainer.fit(seq_train_dl, seq_val_dl)
print(f"[DIN] Test ROC-AUC: {din_trainer.evaluate(din_trainer.model, seq_test_dl):.4f}")

# 2. 训练 BST（拼接物品维度 D_item = 8 + 8 = 16，可被 nhead=4 整除；默认历史上限 50 + 1 个目标 = 51）
os.makedirs("./saved/seq_bst", exist_ok=True)
ctx_feas, tgt_feas, hist_feas = build_seq_features()
bst_model = BST(
    features=ctx_feas,
    history_features=hist_feas,
    target_features=tgt_feas,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
    nhead=4,
    num_layers=1,
    max_seq_len=51,
)
bst_trainer = CTRTrainer(bst_model, n_epoch=2, device="cpu", model_path="./saved/seq_bst")
bst_trainer.fit(seq_train_dl, seq_val_dl)
print(f"[BST] Test ROC-AUC: {bst_trainer.evaluate(bst_trainer.model, seq_test_dl):.4f}")
```

## 深入进阶专题

- [DIN 目标注意力排序实战](/torch-rechub/zh/tutorials/models/ranking/din)：详解局部激活单元原理与注意力参数调优。
- [DIEN 兴趣演化排序实战](/torch-rechub/zh/tutorials/models/ranking/dien)：构造逐时间步负采样序列并配置 `loss_mode=False` 训练 AUGRU。
- [BST Transformer 排序实战](/torch-rechub/zh/tutorials/models/ranking/bst)：深入多字段拼接维度对齐与序列长度上限配置。
- [排序模型训练、评估与调优指南](/torch-rechub/zh/blog/rank)：掌握 GAUC、LogLoss 概率校准与 One-Epoch 过拟合治理方案。
