---
title: "生产部署导览"
description: "Torch-RecHub 离线索引构建、在线双塔 ANN 召回与 ONNX 精排推理架构导览"
sidebar: {"label": "概览"}
---

<a id="生产部署导览"></a>

在工业级推荐服务中，模型训练完成后的上线形态因所处链路阶段而异：
- **候选召回阶段（Matching）**：采用“**离线构建物品索引 + 在线单塔查询**”的两步解耦模式。定时离线任务运行物品塔计算全库物品表征，写出向量索引与同序的业务物品 ID 映射表；在线服务收到请求后，仅执行一次用户塔得到查询向量，通过 ANN 索引毫秒级取回候选 ID。
- **点击率与精排阶段（Ranking / MTL）**：采用“**在线特征组装 + ONNX Runtime 批量打分**”模式。在线服务复用离线训练固化的类别词表与数值归一化参数，将用户特征与候选物品特征组装成输入批次，交由导出（及量化）后的 ONNX 模型一次性输出排序分数。

![离线为物品构建向量索引、在线按用户向量召回候选并交由精排模型打分的完整部署流程](/torch-rechub/img/diagrams/zh/serving_pipeline.svg)

---

## 核心部署产物清单

上线前需按版本成套归档模型文件与预处理元数据，确保训练与线上推理的特征编码严格一致：

| 推荐阶段 | 必须成套保存的部署产物 | 用途说明 |
| :--- | :--- | :--- |
| **精排 / 多任务** | `model.onnx`（FP32 / INT8 / FP16）+ 类别词表 `vocabs` + 数值缩放器 `scaler` | 在线编码请求特征并交由 ONNX Runtime 计算点击/转化概率 |
| **双塔候选召回** | `user_tower.onnx` + 离线向量索引文件（如 `item.index`）+ 同序物品 ID 映射表 `item_ids.npy`（及用户侧词表） | 在线运行 `user_tower.onnx` 产出用户向量，查询索引并将返回的矩阵行号还原为业务 `item_id` |

---

## 三步快速接入

### 1. 导出标准 ONNX 计算图 {#_1-导出标准-onnx-计算图}

各内置训练器均提供无侵入的 `.export_onnx()` 接口，底层自动利用反射解析特征签名并将 `{feature_name: Tensor}` 字典输入包装为 ONNX 标准位置张量输入（完整配置见[ONNX 导出与量化](/torch-rechub/zh/serving/onnx)）：

```python
# 1. 排序或多任务模型整体导出（支持动态 Batch Size）
ctr_trainer.export_onnx("deepfm_fp32.onnx")

# 2. 双塔召回模型拆分为独立的用户塔与物品塔分别导出
match_trainer.export_onnx("user_tower.onnx", mode="user")
match_trainer.export_onnx("item_tower.onnx", mode="item")
```

### 2. 按目标推理硬件执行模型量化 {#_2-按目标推理硬件执行模型量化}

在保留原始 `FP32` 基准模型的前提下，可根据线上推理实例的硬件形态选择动态 `INT8`（CPU）或 `FP16`（GPU）压缩体积与延迟：

```python
from torch_rechub.utils.quantization import quantize_model

# 面向 CPU 推理服务的动态 INT8 权重量化
quantize_model("deepfm_fp32.onnx", "deepfm_int8.onnx", mode="int8")

# 面向支持半精度加速的 GPU 推理服务的 FP16 转换
quantize_model("deepfm_fp32.onnx", "deepfm_fp16.onnx", mode="fp16")
```

### 3. 构建并查询 ANN 向量索引 {#_3-构建并查询-ann-向量索引}

通过 `torch_rechub.serving.builder_factory` 统一封装的上下文管理器接口，可在不改动业务检索逻辑的前提下无缝切换 **Faiss**、**Annoy** 或 **Milvus** 三种向量检索后端（详见[向量检索封装](/torch-rechub/zh/serving/vector_index)）：

```python
from torch_rechub.serving import builder_factory

builder = builder_factory("faiss", index_type="HNSW", metric="IP", m=32, efSearch=64)

with builder.from_embeddings(item_embeddings) as indexer:
    row_ids, scores = indexer.query(user_embeddings, top_k=20)
    indexer.save("item_hnsw.index")
```

---

## 上线前数值与检索校验

将模型推入生产网关之前，建议先在本地执行两项端到端回归检查：
1. 取同一条留出测试样本，断言 `PyTorch eval()` 与 `ONNX Runtime` 的输出分数在浮点容差（如 `rtol=1e-4`）内一致；若启用了 INT8/FP16 量化，进一步在完整验证集上核对 AUC 与 LogLoss 无显著退化。
2. 对双塔召回索引执行一次单用户查询，核对返回的矩阵行号经 `item_ids.npy` 转换后指向正确的业务物品。

可直接复制运行的完整校验代码请查看[端到端推理与检索校验](/torch-rechub/zh/serving/demo)。
