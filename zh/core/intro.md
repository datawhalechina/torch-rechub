---
title: "核心组件导览"
description: "Torch-RecHub 从特征声明、数据组批、Embedding 表征到模型训练评估与导出的端到端张量契约"
sidebar: {"label": "概览"}
---

<a id="核心组件导览"></a>

Torch-RecHub 的底层架构围绕**显式的特征元信息声明**与**统一的批次张量契约**设计，避免将数据处理、网络前向与训练循环耦合进不可拆解的黑盒类中。无论使用内置的 30 余种推荐模型还是编写自定义 `torch.nn.Module`，整个训练与推理链路均由四个职责正交的核心环节串联而成。

---

## 端到端数据与张量流转契约

```text
1. 特征元信息声明 (DenseFeature / SparseFeature / SequenceFeature)
       │
       ▼
2. 数据组批与流式加载 (DataGenerator / MatchDataGenerator / ParquetIterableDataset)
       │  产出批次元组: (x_dict: {feature_name: Tensor}, y)
       ▼
3. 统一表征与掩码池化 (EmbeddingLayer + InputMask)
       │  输出三维字段张量 (B, F, D) 或拼接宽向量 (B, D_total)
       ▼
4. 模型前向与训练部署闭环 (Model -> Trainer -> Metric / ONNX / ANN Index)
```

从原始离线样本进入模型直至导出部署，各核心组件的协作边界与张量形态约定如下：

1. **特征元信息声明（`Feature`）**
   在构建模型前，通过 `DenseFeature`（连续标量或预提取稠密向量）、`SparseFeature`（离散类别整数 ID）与 `SequenceFeature`（定长填充的多值标签或用户历史行为序列）描述每一列输入的名称、词表容量 `vocab_size`、Embedding 维度 `embed_dim`、Padding 索引 `padding_idx` 以及跨字段权重共享关系 `shared_with`。特征对象的 `name` 属性即为后续模型读取输入字典时的键名（详见[特征定义](/torch-rechub/zh/core/features)）。

2. **数据组批与流式加载（`Dataset` & `DataGenerator`）**
   - **常规内存数据**：`DataGenerator` 与 `MatchDataGenerator` 将完成类别编码与序列定长填充的特征字典与标签组装为标准 PyTorch `DataLoader`，每个训练批次产出 `(x_dict, y)` 二元组，其中 `x_dict` 形如 `{"user_id": Tensor(B,), "hist_item_id": Tensor(B, L), "age": Tensor(B,)}`。
   - **大规模分布式数据**：当特征工程由 Spark 等引擎写出为多份 Parquet 分片文件时，`ParquetIterableDataset` 基于 PyArrow Scanner 按批流式扫描列数据并转换为张量字典，无需将全量训练表装入单机内存。
   - **序列自回归数据**：面向生成式序列模型的 `SequenceDataGenerator` 则按位置参数返回 `(seq_tokens, seq_positions, seq_time_diffs, targets)` 四元组（详见[数据流水线](/torch-rechub/zh/core/data)）。

3. **查表、Padding 掩码与池化拼接（`EmbeddingLayer` & `InputMask`）**
   模型内部的 `EmbeddingLayer` 根据传入的 `Feature` 列表自动初始化并管理 `nn.ModuleDict` 根表：
   - 对 `SparseFeature` 执行整数索引查表，输出 `(B, 1, embed_dim)`；
   - 对 `SequenceFeature` 先调用 `InputMask` 生成非 `padding_idx` 位置的有效掩码，再按配置执行均值池化（`"mean"`）、求和池化（`"sum"`）或保留完整时间步维度的序列拼接（`"concat"`）；设置 `shared_with` 的序列字段直接复用目标特征的根表参数；
   - 根据下游算子需求，既可保留三维字段结构 `(B, num_fields, embed_dim)` 输入 FM、自注意力或双线性交互层，也可开启 `squeeze_dim=True` 展平并与 `DenseFeature` 拼接为二维宽向量 `(B, total_dim)` 输入 MLP 或 Cross Network。

4. **训练闭环、离线评估与部署导出（`Trainer` & `Metric`）**
   专用训练器按学习范式统一管理损失函数、Embedding 与稠密网络独立正则化（`RegularizationLoss`）、验证集监控早停与最优权重回滚（`EarlyStopper`）以及实验指标追踪。训练完成后，既可调用 `torch_rechub.basic.metric` 计算 AUC、GAUC、Top-K 排序准确性及多样性/覆盖率/新颖度指标，也可一键导出动态批次 ONNX 模型或提取双塔向量构建 ANN 检索索引（详见[训练与评估](/torch-rechub/zh/core/evaluation)与[生产部署导览](/torch-rechub/zh/serving/intro)）。

### 最小端到端契约示例

以下代码展示了上述四个环节在排序任务中的完整衔接关系：

```python
import os
import torch
from torch_rechub.basic.features import DenseFeature, SparseFeature, SequenceFeature
from torch_rechub.models.ranking import DeepFM
from torch_rechub.trainers import CTRTrainer
from torch_rechub.utils.data import DataGenerator

# 1. 声明特征元信息（历史序列与候选物品通过 shared_with 共用同一张物品 Embedding 表）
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

# 2. 构造与特征 name 一一对应的批次输入字典并生成 DataLoader
x_dict = {
    "price": torch.rand(512),
    "user_id": torch.randint(1, 1000, (512,)),
    "item_id": torch.randint(1, 5000, (512,)),
    "hist_item_id": torch.randint(0, 5000, (512, 20)),  # 0 表示 Padding 填充位
}
y = torch.randint(0, 2, (512,)).float()

dg = DataGenerator(x_dict, y)
train_dl, val_dl, test_dl = dg.generate_dataloader(split_ratio=[0.7, 0.15], batch_size=128)

# 3. 实例化模型（内部由 EmbeddingLayer 完成查表、Padding 掩码池化与特征拼接）
model = DeepFM(
    deep_features=dense_feas + sparse_feas + seq_feas,
    fm_features=sparse_feas + seq_feas,
    mlp_params={"dims": [128, 64], "dropout": 0.2, "activation": "relu"},
)

# 4. 交由专用 Trainer 完成训练、早停选优、测试集评估与 ONNX 导出
os.makedirs("./saved/demo", exist_ok=True)
trainer = CTRTrainer(model, n_epoch=5, earlystop_patience=3, device="cpu", model_path="./saved/demo")
trainer.fit(train_dl, val_dl)
test_auc = trainer.evaluate(trainer.model, test_dl)
```

---

## 推荐范式与核心组件对照速查

不同推荐阶段在样本构造、监督信号与推理方式上存在本质差异。下表给出了五大主流任务范式在 Torch-RecHub 中对应的组件组合：

| 任务范式 | 训练批次输入契约 | 特征声明方式 | 数据构建组件 | 模型前向输出 | 配套训练器与专有能力 | 延伸文档 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **点击率预估 / 精排** | `(x_dict, y)`，`y` 为 `(B,)` 二值标签 | `DenseFeature` / `SparseFeature` / `SequenceFeature` | `DataGenerator` 或 `ParquetIterableDataset` | `(B,)` 预测概率；或 `(y_pred, aux_loss)`（如 `DIEN`） | `CTRTrainer`：`BCELoss`、`loss_mode` 辅助损失累加、候选特征批内负采样、ONNX 导出 | [排序模型](/torch-rechub/zh/models/ranking) · [排序实战教程](/torch-rechub/zh/tutorials/ctr) |
| **候选召回** | 训练：`(x_dict, y)`；推理：用户侧 `x_dict` 与物品侧 `x_dict` | 用户侧特征列表 + 物品侧特征列表 | `MatchDataGenerator`（输出训练、测试用户、全量物品三路加载器） | 训练期输出匹配分或双塔向量；推理期单塔输出 `(B, D)` 表征 | `MatchTrainer`：Point / Pair / List-wise 三种模式、批内负采样与困难负例挖掘、`inference_embedding`、双塔分拆导出 | [召回模型](/torch-rechub/zh/models/matching) · [召回实战教程](/torch-rechub/zh/tutorials/retrieval) |
| **多任务联合学习** | `(x_dict, ys)`，`ys` 为 `(B, T)` 多列标签 | 多任务共享的 `Feature` 列表 | `DataGenerator` | `(B, T)` 各任务预测值（分类经 Sigmoid，回归输出原值） | `MTLTrainer`：多任务混合损失、`ESMM` 全空间监督、UWL 任务损失加权、按指定子任务早停 | [多任务模型](/torch-rechub/zh/models/mtl) · [多任务实战教程](/torch-rechub/zh/tutorials/pipeline) |
| **序列生成推荐（HSTU / HLLM）** | `(seq_tokens, seq_positions, seq_time_diffs, targets)` | 模型内置物品词表或预训练物品表征 | `SequenceDataGenerator`（底层 `SeqDataset`） | `(B, L, V)` 全词表 Logits 或序列编码隐状态 | `SeqTrainer`：全序列移位交叉熵 / Sampled Softmax / NCE、FP16 混合精度、梯度累积、分块全库 Top-K 预测 | [生成式模型](/torch-rechub/zh/models/generative) |
| **语义 ID 生成推荐（RQ-VAE + TIGER）** | 阶段一：`(B, D_emb)` 稠密向量；阶段二：语义 ID Token 序列 | 预提取多模态/文本向量与残差量化离散码本 | `EmbDataset`、`TigerSeqDataset` 与前缀树 `Trie` | 离散语义码本索引 / 束搜索生成下一物品语义 ID | 两阶段独立训练与前缀约束解码（详见生成式模型文档） | [生成式模型](/torch-rechub/zh/models/generative) |

---

## 核心模块目录与阅读导航

你可以按以下模块职责快速定位源码路径与对应专题文档：

| 模块路径 | 核心类与函数 | 职责说明 | 对应文档 |
| :--- | :--- | :--- | :--- |
| `torch_rechub.basic.features` | `DenseFeature`、`SparseFeature`、`SequenceFeature` | 声明特征名称、词表大小、`embed_dim`、池化模式、`padding_idx` 与 `shared_with` | [特征定义](/torch-rechub/zh/core/features) |
| `torch_rechub.basic.initializers` | `RandomNormal`、`RandomUniform`、`XavierNormal`、`XavierUniform`、`Pretrained` | 初始化随机 Embedding 权重（自动将 `padding_idx` 行置零）或加载外部预训练向量矩阵 | [特征定义](/torch-rechub/zh/core/features) |
| `torch_rechub.basic.layers` | `EmbeddingLayer`、`InputMask`、`MLP`、`LR`、`FM`、`CrossNetMix`、`ActivationUnit` 等 | 统一查表与掩码池化，以及排序、召回、多任务模型复用的基础神经网络算子 | [特征定义](/torch-rechub/zh/core/features) · [API 参考](/torch-rechub/zh/api/api) |
| `torch_rechub.utils.data` | `TorchDataset`、`PredictDataset`、`DataGenerator`、`MatchDataGenerator`、`SequenceDataGenerator`、`pad_sequences`、`df_to_dict` | 内存数据集构建、训练/验证/测试划分、序列滑窗与定长填充等预处理工具 | [数据流水线](/torch-rechub/zh/core/data) |
| `torch_rechub.data` | `ParquetIterableDataset`、`pa_array_to_tensor` | 基于 PyArrow 的多进程文件分片流式读取与列式张量转换 | [数据流水线](/torch-rechub/zh/core/data) |
| `torch_rechub.trainers` | `CTRTrainer`、`MatchTrainer`、`MTLTrainer`、`SeqTrainer` | 四大推荐范式的训练循环、早停持久化、单塔推理、结构图绘制与 ONNX 导出 | [训练与评估](/torch-rechub/zh/core/evaluation) |
| `torch_rechub.basic.loss_func` | `RegularizationLoss`、`BPRLoss`、`HingeLoss`、`NCELoss`、`InBatchNCELoss` | Embedding/Dense 分离式 L1/L2 正则化、成对排序损失与对比学习损失 | [训练与评估](/torch-rechub/zh/core/evaluation) |
| `torch_rechub.basic.metric` | `auc_score`、`gauc_score`、`log_loss`、`topk_metrics`、`diversity_score`、`coverage_score`、`novelty_score` | 逐样本校准度、用户分组排序、Top-K 召回准确性及多样性/覆盖率/新颖度评估 | [训练与评估](/torch-rechub/zh/core/evaluation) |
| `torch_rechub.basic.callback` & `tracking` | `EarlyStopper`、`WandbLogger`、`SwanLabLogger`、`TensorBoardXLogger` | 验证指标早停快照管理与多后端实验曲线记录 | [回调函数](/torch-rechub/zh/tools/callbacks) · [实验追踪](/torch-rechub/zh/tools/tracking) |
