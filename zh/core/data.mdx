---
title: "数据流水线"
description: "Torch-RecHub 内存数据集、任务专用 DataGenerator 与大规模 Parquet 流式加载详解"
sidebar: {"label": "数据流水线"}
---

<a id="数据流水线"></a>

Torch-RecHub 的数据层负责将完成编码的特征列与标签组织成批次张量送入各任务训练器。针对不同数据体量与推荐范式，框架提供了两套互补的数据接入路径：
- **内存级数据集与生成器**（`torch_rechub.utils.data`）：适用于单机内存可容纳的 DataFrame 或 NumPy 字典，提供一键划分与多路 `DataLoader` 构建；
- **流式分片数据集**（`torch_rechub.data.dataset.ParquetIterableDataset`）：适用于 Spark / Flink 产出的海量 Parquet 分片文件，基于 PyArrow 按批懒加载，内存占用与总样本量解耦。

![训练批次构建流程：各特征列组织为特征字典，与监督标签组成训练批次](/torch-rechub/img/diagrams/zh/data_pipeline.svg)

---

## 基础 Dataset 类

### 1. `TorchDataset`（有监督训练/评估集） [#_1-torchdataset-有监督训练-评估集]

封装特征字典 `x` 与标签数组 `y`，按索引 `i` 返回单条样本 `({feat_name: val_i}, y_i)`。

```python
from torch_rechub.utils.data import TorchDataset

dataset = TorchDataset(x, y)
```

:::warning[DataFrame 行索引对齐]
`TorchDataset` 内部通过 `v[index]`（从 `0` 开始的连续整数下标）索引每一列。若 `x` 或 `y` 是经过过滤、切片或 `train_test_split` 后的 `pandas.DataFrame` / `Series`，请先调用 `.reset_index(drop=True)` 或使用 `df_to_dict(df)` 转换为 NumPy 数组字典，避免因保留原始非连续索引引发 `KeyError`。
:::

### 2. `PredictDataset`（无标签推理集） [#_2-predictdataset-无标签推理集]

在线预测、提取双塔用户/物品表征或构造无显式标签的 Pair-wise 样本时，仅需输入特征字典 `x`，每次迭代返回 `{feat_name: val_i}`：

```python
from torch_rechub.utils.data import PredictDataset

predict_dataset = PredictDataset(x)
```

---

## 任务专用数据生成器（DataGenerator） [#任务专用数据生成器-datagenerator]

### 1. `DataGenerator`（排序与多任务学习） [#_1-datagenerator-排序与多任务学习]

面向单任务排序（`CTRTrainer`）与多任务联合学习（`MTLTrainer`），支持**自动随机切分**与**传入预切分数据集**两种模式：

```python
from torch_rechub.utils.data import DataGenerator

dg = DataGenerator(x_train_or_all, y_train_or_all)

# 模式 A：按比例随机切分全量数据（例如 70% 训练、10% 验证、剩余 20% 测试）
# 底层调用 torch.utils.data.random_split，如需可复现切分请提前设置 torch.manual_seed()
train_dl, val_dl, test_dl = dg.generate_dataloader(
    split_ratio=[0.7, 0.1],
    batch_size=256,
    num_workers=0,
)

# 模式 B：使用按时间戳或业务规则预先切分好的验证集与测试集（推荐生产实验使用）
train_dl, val_dl, test_dl = dg.generate_dataloader(
    x_val=x_val,
    y_val=y_val,
    x_test=x_test,
    y_test=y_test,
    batch_size=256,
    num_workers=0,
)
```

返回的三个 `DataLoader` 中，`train_dl` 默认开启 `shuffle=True`，而 `val_dl` 与 `test_dl` 固定为 `shuffle=False` 以保证评估顺序确定。完整的特征编码与防穿越切分示例见[快速上手：数据切分与特征编码](/torch-rechub/zh/guide/quick_start#criteo-input)。

### 2. `MatchDataGenerator`（双塔与序列召回） [#_2-matchdatagenerator-双塔与序列召回]

召回任务的离线评估需要先后完成模型训练、测试用户向量提取和全量物品库向量提取。`MatchDataGenerator` 一次性构建并返回三路 `DataLoader`：

```python
from torch_rechub.utils.data import MatchDataGenerator

dg = MatchDataGenerator(x=x_train, y=y_train)
train_dl, test_user_dl, item_dl = dg.generate_dataloader(
    x_test_user=x_test_user,  # 测试集用户侧特征字典
    x_all_item=x_all_item,    # 候选物品库全量物品侧特征字典
    batch_size=256,
    num_workers=0,
)
```

- `train_dl`（`shuffle=True`）：用于 `MatchTrainer.fit` 更新模型参数。成对训练（`mode=1`）从特征中读取正负物品，加载器仍需返回 `(x_dict, y)`。可用与训练样本等长的全零数组作为 `y`。
- `test_user_dl` 与 `item_dl`（均固定 `shuffle=False`）：严格保持传入字典的原始行顺序，确保 `inference_embedding` 输出的第 `k` 行向量能准确映射回第 `k` 个测试用户或候选物品（详见[双塔候选召回教程](/torch-rechub/zh/tutorials/retrieval)）。

### 3. `SequenceDataGenerator`（生成式序列推荐） [#_3-sequencedatagenerator-生成式序列推荐]

面向 `HSTUModel`、`HLLMModel` 等基于 `SeqTrainer` 训练的自回归下一物品预测模型，接收四个第一维样本数对齐的 NumPy 数组，每个批次产出 `(seq_tokens, seq_positions, seq_time_diffs, targets)` 四元组：

```python
from torch_rechub.utils.data import SequenceDataGenerator

seq_gen = SequenceDataGenerator(
    seq_tokens=seq_tokens,          # [N, L] 物品 Token ID 序列（0 为 Padding）
    seq_positions=seq_positions,    # [N, L] 位置索引数组
    targets=targets,                # [N] 留出的下一时刻目标物品 ID
    seq_time_diffs=seq_time_diffs,  # [N, L] 相对时间差数组
)

# 不传 split_ratio 时返回单元素元组 (dataloader,)
train_dl = seq_gen.generate_dataloader(batch_size=128, shuffle=True, num_workers=0)[0]

# 按比例随机划分样本，返回 (train_dl, val_dl, test_dl)
train_dl, val_dl, test_dl = seq_gen.generate_dataloader(
    batch_size=128,
    split_ratio=(0.7, 0.1, 0.2),
    num_workers=0,
)
```

如需按时间评估，先按时间划分三份数据，再分别用 `SequenceDataGenerator` 创建加载器。验证集和测试集使用 `shuffle=False`。

---

## 常用数据预处理辅助函数

`torch_rechub.utils.data` 与 `torch_rechub.utils.match` 内置了若干高频工具函数：

| 函数名 | 所在模块 | 功能说明 |
| :--- | :--- | :--- |
| `df_to_dict(df)` | `utils.data` | 将 `DataFrame` 转换为模型所需的 `{col_name: np.ndarray}` 字典（自动堆叠序列数组列） |
| `pad_sequences(sequences, maxlen=None, dtype='int32', padding='pre', truncating='pre', value=0.0)` | `utils.data` | 将变长二维列表填充或截断为统一长度的二维 NumPy 数组（无 Keras 依赖） |
| `generate_seq_feature(...)` | `utils.data` | 面向排序序列模型（如 `DIN`/`DIEN`/`BST`），按时间戳排序构造历史序列并采样负例，返回 `train, val, test` |
| `generate_seq_feature_match(...)` | `utils.match` | 面向召回模型，支持 Point-wise（`mode=0`）、Pair-wise（`mode=1`）、List-wise（`mode=2`）及批内负采样样本构建 |
| `get_auto_embedding_dim(num_classes)` | `utils.data` | 按公式 `int(np.floor(6 * np.pow(num_classes, 0.25)))` 自动计算稀疏特征的推荐 Embedding 维度 |
| `get_loss_func(task_type)` | `utils.data` | `"classification"` 返回 `nn.BCELoss()`（输入需经 Sigmoid 归一化至 `[0, 1]`），`"regression"` 返回 `nn.MSELoss()` |

---

## 大规模 Parquet 流式加载（`ParquetIterableDataset`） [#大规模-parquet-流式加载-parquetiterabledataset]

当离线特征工程由 Spark 等分布式引擎产出数十上百 GB 的 Parquet 分片文件时，使用 `toPandas()` 全量拉回内存会导致 OOM。安装 `bigdata` 可选依赖后，即可通过 `ParquetIterableDataset` 按批次流式读取磁盘分片：

```bash
# 源码环境：uv sync --extra bigdata
python -m pip install "torch-rechub[bigdata]"
```

### 流式读取与多进程分片用法

`ParquetIterableDataset` 内部通过 PyArrow `Scanner` 每次生成包含 `batch_size` 行的列张量字典。由于数据集迭代产出的**已经是一个完整批次**，外层封装 PyTorch `DataLoader` 时**必须设置 `batch_size=None`**，并通过顶层 `collate_fn` 拆分特征字典与标签列：

```python
import glob
from torch.utils.data import DataLoader
from torch_rechub.data.dataset import ParquetIterableDataset

def split_label(batch: dict):
    """在模块顶层定义，兼容 Windows 多进程 spawn 序列化。"""
    x = {name: tensor for name, tensor in batch.items() if name != "label"}
    return x, batch["label"]

file_paths = sorted(glob.glob("/data/train_parquet/part-*.parquet"))
dataset = ParquetIterableDataset(
    file_paths,
    columns=["user_id", "item_id", "hist_item_id", "age", "label"],  # None 表示读取全部列
    batch_size=2048,
)

train_loader = DataLoader(
    dataset,
    batch_size=None,
    num_workers=4,
    collate_fn=split_label,
)
```

**多 Worker 并行分片规则：**
当 `num_workers > 0` 时，数据集会将传入的 `file_paths` 文件列表按 Worker 数量切分为互不重叠的连续文件子集，每个子进程独立创建 PyArrow Scanner 并行扫描。因此**建议在离线落盘时将数据拆分为不少于 `num_workers` 数量的多个 `part-*.parquet` 文件**（若只传入单个大文件，增加 `num_workers` 不会对该文件做内部行拆分）。

### Arrow 到 PyTorch 张量的类型映射与精度约束

底层转换函数 `pa_array_to_tensor` 支持的数据类型如下：

| Parquet / Arrow 列类型 | 转换后的 PyTorch 张量 | 说明 |
| :--- | :--- | :--- |
| `int8` / `int16` / `int32` / `int64` | `torch.float32`，形状 `(B,)` | 进入 `EmbeddingLayer` 时自动执行 `.long()` 转为查表索引 |
| `float32` / `float64` | `torch.float32`，形状 `(B,)` | 连续数值特征直接读取 |
| `bool` | `torch.float32`，形状 `(B,)` | `True` / `False` 转为 `1.0` / `0.0` |
| 定长嵌套数组 `list<scalar>` | `torch.float32`，形状 `(B, L)` | 适用于已定长填充的序列特征或多维稠密向量 |

:::warning[Parquet 流式加载的三项工程约束]
1. **不支持原始字符串列**：请在 Spark / ETL 预处理阶段先将字符串类别编码为非负整数 ID 再写出 Parquet。
2. **超大整数 ID 需提前重映射**：当前标量列统一中转为 `torch.float32`，而 IEEE 754 单精度浮点数的精确整数表示上限为 $$2^{24} = 16,777,216$$。若原始业务日志中包含 64 位雪花 ID 或超大哈希值，**必须在 ETL 阶段重映射为从 `0` 或 `1` 开始的连续紧凑整数索引**，否则超过 $$2^{24}$$ 的相邻整数会发生精度坍缩碰撞。
3. **嵌套列表列要求等长**：`list` 类型列在同一批次内每行长度必须一致（即提前完成序列定长 Padding），否则转换时会抛出 `ValueError`。
:::
