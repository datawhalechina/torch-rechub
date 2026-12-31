---
title: "项目概览"
description: "Torch-RecHub 的设计定位、分层架构与推荐任务选型导览"
sidebar: {"label": "概览"}
---

<a id="项目概览"></a>

![Torch-RecHub 横幅](/torch-rechub/img/banner.png "Torch-RecHub 横幅")

**Torch-RecHub** 是基于 PyTorch 构建的轻量级、模块化推荐系统框架，在统一的接口约定下实现了 30 余种经典与前沿推荐模型，涵盖**候选召回（Matching）、点击率预估与精排（Ranking）、多任务学习（MTL）以及序列与生成式推荐（Generative Recommendation）**四大核心方向。

框架在设计上兼顾**源码可读性**与**工程闭环能力**，主要面向三类使用场景：

- **算法学习与论文精读**：每个模型均基于标准 `torch.nn.Module` 编写，避免过度黑盒封装，方便对照原论文逐层走读特征交叉、注意力机制与双塔训练逻辑。
- **算法竞赛与实验对比**：提供统一的数据划分、评估指标（AUC、GAUC、LogLoss、Recall@K、NDCG@K 等）与全量数据集基准套件，便于在相同实验设定下快速建立并横向对比多种基线。
- **中小团队研发与落地**：支持单机多卡训练、大规模 Parquet 分片流式读取、实验指标追踪（W&B / SwanLab / TensorBoardX），并内置双塔向量检索（Faiss / Annoy / Milvus）以及 ONNX 导出与 INT8/FP16 量化工具。

---

## 框架分层架构

![Torch-RecHub 框架架构图](/torch-rechub/img/project_framework_zh.png)

Torch-RecHub 以 **`{feature_name: Tensor}` 字典输入** 作为贯穿数据处理、模型前向计算与导出部署的统一契约，自底向上分为四层：

1. **数据流水线（Data Pipeline）**
   将编码后的特征列与监督标签封装为标准 PyTorch `DataLoader`。针对常规规模数据提供 `DataGenerator`、`MatchDataGenerator` 与 `SequenceDataGenerator`；针对无法一次性装入内存的海量日志，提供基于 PyArrow 按批流式扫描的 `ParquetIterableDataset`（详见[数据流水线](/torch-rechub/zh/core/data)）。
2. **特征声明与表征层（Features & Embedding）**
   通过 `DenseFeature`（连续数值/稠密向量）、`SparseFeature`（离散类别 ID）和 `SequenceFeature`（定长 Padding 行为序列或多值特征）声明输入字段的元信息，支持通过 `shared_with` 实现跨字段共享同一张 Embedding 表（如历史行为序列与候选物品共用物品表）。底层的 `EmbeddingLayer` 自动根据特征声明完成查表、Padding 掩码（Mask）过滤、序列池化与张量拼接（详见[特征定义](/torch-rechub/zh/core/features)）。
3. **公共算子与模型层（Layers & Models）**
   在 `torch_rechub.basic.layers` 中沉淀了 `FeatureLinear`、`FM`、`CrossNetwork`、`CIN`、`SENET`、`BiLinearInteraction`、`ActivationUnit`（Target Attention）、`AUGRU`、`HSTULayer` 等核心推荐算子，并在此之上组合出各领域的完整模型，二次开发或魔改结构只需关注对应模型的 `forward` 逻辑。
4. **训练器与部署组件（Trainers & Serving）**
   按学习范式解耦出专用训练器，统一接管混合损失计算、Embedding/Dense 独立正则化、验证集早停（Early Stopping）与最优权重持久化（详见[训练与评估](/torch-rechub/zh/core/evaluation)）。训练完成后，排序与多任务模型可直接导出为 ONNX 接入推理服务，召回双塔模型支持分拆导出用户塔与物品塔并构建近似最近邻（ANN）向量索引（详见[生产部署导览](/torch-rechub/zh/serving/intro)）。

---

## 按推荐任务选型

你可以根据业务链路所处阶段与手头的数据形态，直接切入对应的模型模块与实战教程：

| 任务方向 | 核心问题与输入形态 | 代表模型 | 配套训练器 | 推荐阅读入口 |
| :--- | :--- | :--- | :--- | :--- |
| **候选召回** | 从海量物品库中为每个用户快速筛选百/千级候选集；输入为用户画像、历史交互序列与全量物品表 | `DSSM`、`FM`、`YouTubeDNN`、`MIND`、`ComiRec`、`SASRec`、`SINE` | `MatchTrainer`（支持 Point / Pair / List-wise 及批内负采样） | [召回模型库](/torch-rechub/zh/models/matching) · [召回实战教程](/torch-rechub/zh/tutorials/retrieval) |
| **排序 / CTR 预估** | 对曝光候选精准预估点击率或转化分数并重排；输入为用户、候选物品、上下文及行为序列特征 | `WideDeep`、`DeepFM`、`xDeepFM`、`NFM`、`PNN`、`DCNv2`、`FiBiNet`、`AutoInt`、`NCF`、`MLR`、`DIN`、`DIEN`、`BST` | `CTRTrainer` | [排序模型库](/torch-rechub/zh/models/ranking) · [排序实战教程](/torch-rechub/zh/tutorials/ctr) |
| **多任务学习** | 在单次前向推理中联合预估点击、加购、购买或时长等多个关联目标，缓解样本选择偏差与任务冲突 | `SharedBottom`、`ESMM`、`MMoE`、`PLE`、`AITM` | `MTLTrainer`（可选 UWL 任务损失加权） | [多任务模型库](/torch-rechub/zh/models/mtl) · [多任务实战教程](/torch-rechub/zh/tutorials/pipeline) |
| **序列与生成式推荐** | 基于时序交互序列直接自回归预测下一物品，或通过残差量化语义 ID（Semantic ID）生成推荐结果 | `HSTU`、`HLLM`、`RQ-VAE`、`TIGER` | `SeqTrainer` / `RQVAETrainer` | [生成式模型库](/torch-rechub/zh/models/generative) |

---

## 硬件与运行环境支持

仓库内置了开箱即用的小规模采样数据集（Criteo、MovieLens-1M、Ali-CCP、Amazon Electronics 等），默认在 **CPU** 上即可数秒内跑通完整训练与评估闭环。在生产或大规模基准实验中，框架同时支持：

- **NVIDIA GPU**（CUDA）与 **AMD GPU**（ROCm）加速训练；
- **华为昇腾 NPU**（CANN + `torch-npu`）训练适配。

## 下一步

1. 前往 **[安装指南](/torch-rechub/zh/guide/install)** 配置 Python 环境、安装各硬件后端对应的 PyTorch 及按需可选依赖（如 `onnx`、`faiss`、`generative`）。
2. 跟随 **[快速上手](/torch-rechub/zh/guide/quick_start)** 在本地用数行命令跑通第一个 DeepFM 排序模型与 DSSM 双塔召回模型。
3. 浏览 **[模型库导览](/torch-rechub/zh/models/intro)** 或 **[Benchmark 基准评测](/torch-rechub/zh/tools/benchmark)** 查看各模型在公开数据集上的复现指标与超参配置。
