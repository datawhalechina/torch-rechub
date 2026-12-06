---
title: "向量检索封装"
description: "Torch-RecHub 统一 ANN 向量索引接口（Faiss / Annoy / Milvus）选型对比、度量约定与召回评估实践"
sidebar: {"label": "向量索引"}
---

<a id="向量检索封装"></a>

在双塔或多兴趣召回链路中，模型训练结束后需要为海量候选物品构建**近似最近邻（Approximate Nearest Neighbor, ANN）**向量索引。`torch_rechub.serving` 通过统一的 **Builder-Indexer 上下文管理器协议**封装了 **Faiss**、**Annoy** 与 **Milvus** 三大主流检索后端，使离线召回评估与线上检索原型可以在不修改查询代码的前提下自由切换底层引擎。

![用物品塔导出的向量矩阵构建索引，再将查询返回的行号映射回原始业务物品 ID](/torch-rechub/img/diagrams/zh/vector_index_builder_indexer.svg)

---

## 三大检索后端选型对比

| 检索后端 | 可选依赖组 | 存储与运行形态 | 支持的索引结构 | 支持的距离度量 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Faiss** | `faiss` | 进程内内存索引，支持 `.save()` 序列化至单文件 | `"Flat"`、`"HNSW"`、`"IVF"` | `"IP"`（内积）、`"L2"` | 算法实验精确基准（`Flat`）、单机百万/千万级高吞吐召回 |
| **Annoy** | `annoy` | 基于随机投影森林的静态文件索引，支持 `mmap` 多进程共享内存映射 | 随机投影树森林（`n_trees`） | `"angular"`、`"dot"`、`"euclidean"` | 词表相对静态、多 Worker 进程共享只读本地索引文件的轻量服务 |
| **Milvus** | `milvus` | 独立分布式向量数据库服务（Client-Server 架构） | `"FLAT"`、`"HNSW"`、`"IVF_FLAT"` | `"COSINE"`、`"IP"`、`"L2"` | 需要实时增删改查、分布式水平扩展的企业级向量数据库集成验证 |

:::warning[距离度量与分数排序方向]
不同度量标准下，`indexer.query(user_embeddings, top_k)` 返回的第二个张量含义与单调方向不同（但无论哪种度量，返回结果中的第 0 列始终是最相似的 Top-1 候选）：
- **相似度指标（数值越大越相似）**：Faiss 的 `"IP"`、Annoy 的 `"dot"`、Milvus 的 `"IP"` 与 `"COSINE"`。对于已做 L2 归一化的双塔向量（如 `DSSM`、`YoutubeDNN`、`MIND`），内积 `"IP"` 在数学上严格等于余弦相似度。
- **距离指标（数值越小越相近）**：Faiss 与 Milvus 的 `"L2"`（平方欧氏距离）、Annoy 的 `"angular"` 与 `"euclidean"`。在多路召回融合重排时，切勿将距离值直接当作正相似度分数相加。
:::

---

## 统一编程模型（Builder-Indexer 模式） [#统一编程模型-builder-indexer-模式]

所有后端均通过工厂函数 `builder_factory(backend, **config)` 实例化：
1. `builder` 持有索引结构参数与距离度量配置；
2. 通过 `with builder.from_embeddings(item_embeddings) as indexer:`（或从本地磁盘文件 `builder.from_index_file(path)`）进入上下文，获取就绪的 `BaseIndexer` 实例；
3. 调用 `ids, scores = indexer.query(user_embeddings, top_k=K)` 执行批量检索。

```python
import torch
from torch_rechub.serving import builder_factory

# 模拟 1000 个候选物品与 10 个查询用户的 64 维表征向量
item_embeddings = torch.nn.functional.normalize(torch.randn(1000, 64), p=2, dim=1)
user_embeddings = torch.nn.functional.normalize(torch.randn(10, 64), p=2, dim=1)

builder = builder_factory("faiss", index_type="Flat", metric="IP")

# 构建索引、批量查询 Top-10 并持久化至本地文件
with builder.from_embeddings(item_embeddings) as indexer:
    row_ids, scores = indexer.query(user_embeddings, top_k=10)
    indexer.save("item_flat.index")

# 从磁盘重新加载索引直接查询
with builder.from_index_file("item_flat.index") as indexer:
    row_ids, scores = indexer.query(user_embeddings, top_k=10)
```

:::info[索引行号与原始业务 ID 映射]
`indexer.query` 返回的 `row_ids`（形状 `(n_users, top_k)`，类型 `int64`）中的有效值是候选向量在传入 `item_embeddings` 时的 **0-based 矩阵行号**（例如 `7` 代表 `item_embeddings[7]`）。保存索引时同步保存一份等长同序的原始物品 ID 数组。Faiss 找到的候选不足 `top_k` 时会用 `-1` 补位，过滤这些行号后再还原业务物品 ID（详见[端到端推理与检索校验](/torch-rechub/zh/serving/demo)）。
:::

---

## 各后端详细参数与示例

### 1. Faiss [#_1-faiss]

安装依赖：`pip install "torch-rechub[faiss]"`（或 `uv sync --extra faiss`）。

| 参数 | 类型 | 默认值 | 适用索引 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `index_type` | `str` | `"Flat"` | 全部 | `"Flat"`（精确暴力搜索）、`"HNSW"`（分层导航小世界图）、`"IVF"`（倒排聚类索引） |
| `metric` | `str` | `"L2"` | 全部 | `"L2"`（平方欧氏距离）或 `"IP"`（内积，推荐用于 L2 归一化向量） |
| `m` | `int` | `32` | 仅 `"HNSW"` | 图中每个节点的最大邻居连接数，越大召回精度越高、内存开销越大 |
| `efSearch` | `int \| None` | `None` | 仅 `"HNSW"` | 查询阶段遍历的候选节点队列深度，越大精度越高、耗时越长 |
| `nlists` | `int` | `100` | 仅 `"IVF"` | 倒排聚类中心簇数（通常设为 $$\sqrt{N} \sim 4\sqrt{N}$$，训练样本数需不少于聚类数） |
| `nprobe` | `int \| None` | `None` | 仅 `"IVF"` | 查询阶段扫描的邻近聚类簇数，用于调节召回率与延迟的折中 |

```python
from torch_rechub.serving import builder_factory

# HNSW 图索引配置示例
hnsw_builder = builder_factory(
    "faiss",
    index_type="HNSW",
    metric="IP",
    m=32,
    efSearch=64,
)

# IVF 倒排索引配置示例
ivf_builder = builder_factory(
    "faiss",
    index_type="IVF",
    metric="IP",
    nlists=100,
    nprobe=10,
)
```

---

### 2. Annoy [#_2-annoy]

安装依赖：`pip install "torch-rechub[annoy]"`（Windows 环境若缺少预编译包触发 C++ 源码编译报错，请参考[常见问题解答](/torch-rechub/zh/community/faq)安装 Visual C++ Build Tools）。

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `d` | `int` | 必填 | 向量维度（必须与 `embeddings.shape[1]` 一致） |
| `metric` | `str` | `"angular"` | `"angular"`（角距离）、`"euclidean"`（欧氏距离）或 `"dot"`（内积） |
| `n_trees` | `int` | `10` | 构建的随机投影树数量；树越多召回率越高，索引体积与构建耗时相应增加 |
| `threads` | `int` | `-1` | 构建索引时的并行线程数，`-1` 表示自动使用全部可用 CPU 核心 |
| `searchk` | `int` | `-1` | 查询时最多检查的树节点数，`-1` 表示采用默认值 `n_trees * top_k` |

```python
from torch_rechub.serving import builder_factory

annoy_builder = builder_factory(
    "annoy",
    d=64,
    metric="angular",
    n_trees=50,
    searchk=200,
)

with annoy_builder.from_embeddings(item_embeddings) as indexer:
    row_ids, distances = indexer.query(user_embeddings, top_k=10)
    indexer.save("movies.ann")
```

---

### 3. Milvus [#_3-milvus]

安装客户端依赖：`pip install "torch-rechub[milvus]"`。运行前需确保本地或远端已启动可连接的 Milvus Standalone / Cluster 实例（默认连接 `localhost:19530`，部署方式参见 [Milvus 官方文档](https://milvus.io/docs/install_standalone-docker.md)）。

:::info[临时集合生命周期说明]
`MilvusBuilder.from_embeddings` 面向离线召回评测与快速联调设计：进入 `with` 块时会在 Milvus 服务端自动创建带随机 UUID 后缀的临时 Collection、写入向量并构建索引，**退出 `with` 块时会自动执行 `collection.drop()` 清理集合并断开连接**（因此 Milvus 后端不提供本地文件形式的 `.save()` 与 `.from_index_file()`）。长期驻留线上生产集合建议通过 `pymilvus` 客户端独立纳管。
:::

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `d` | `int` | 必填 | 向量维度 |
| `index_type` | `str` | `"FLAT"` | `"FLAT"`、`"HNSW"` 或 `"IVF_FLAT"` |
| `metric` | `str` | `"COSINE"` | `"COSINE"`、`"IP"` 或 `"L2"` |
| `m` / `ef` | `int` / `int \| None` | `30` / `None` | `"HNSW"` 索引的最大邻居连接数 / 搜索候选深度 |
| `nlist` / `nprobe` | `int` / `int \| None` | `128` / `None` | `"IVF_FLAT"` 索引的聚类簇数 / 搜索探测簇数 |
| `host` / `port` / `name` | `str` / `int` / `str` | `"localhost"` / `19530` / `"rechub"` | Milvus 服务地址、端口与连接别名 |

```python
from torch_rechub.serving import builder_factory

milvus_builder = builder_factory(
    "milvus",
    d=64,
    index_type="HNSW",
    metric="COSINE",
    m=32,
    ef=64,
    host="localhost",
    port=19530,
)

with milvus_builder.from_embeddings(item_embeddings) as indexer:
    row_ids, scores = indexer.query(user_embeddings, top_k=10)
```

---

## 离线全库召回评估封装示例

下面展示了将双塔模型提取的用户/物品向量接入任意 ANN 检索后端、还原原始业务 ID 并调用 `topk_metrics` 计算 `Recall@K` / `NDCG@K` 的通用评估函数（若使用 `MIND`、`ComiRec` 等多兴趣模型，先对每位用户的 $$K$$ 个兴趣向量分别检索再归并去重即可，详见[MIND 多兴趣召回实战](/torch-rechub/zh/tutorials/models/matching/mind)）：

```python
import collections
import numpy as np
import pandas as pd
import torch
from torch_rechub.basic.metric import topk_metrics
from torch_rechub.serving import builder_factory

def evaluate_ann_retrieval(
    user_embedding: torch.Tensor,
    item_embedding: torch.Tensor,
    test_user: dict,
    all_item: dict,
    user_col: str = "user_id",
    item_col: str = "movie_id",
    raw_id_maps_path: str = "./raw_id_maps.npy",
    topk: int = 10,
    backend: str = "faiss",
    **backend_kwargs,
) -> dict:
    dim = item_embedding.shape[1]
    defaults = {
        "faiss": {"index_type": "Flat", "metric": "IP"},
        "annoy": {"d": dim, "metric": "angular", "n_trees": 20},
        "milvus": {"d": dim, "index_type": "FLAT", "metric": "IP"},
    }
    if backend not in defaults:
        raise ValueError(f"Unsupported backend: {backend}")

    config = {**defaults[backend], **backend_kwargs}
    builder = builder_factory(backend, **config)

    user_emb_cpu = user_embedding.detach().cpu().float()
    item_emb_cpu = item_embedding.detach().cpu().float()
    user_map, item_map = np.load(raw_id_maps_path, allow_pickle=True)

    # 1. 构建索引并将返回的矩阵行号还原为原始业务 item_id
    pred_dict = {}
    with builder.from_embeddings(item_emb_cpu) as indexer:
        row_ids, _ = indexer.query(user_emb_cpu, top_k=topk)
        for i, enc_uid in enumerate(test_user[user_col]):
            rows = row_ids[i].numpy()
            enc_item_ids = all_item[item_col][rows[rows >= 0]]
            pred_dict[user_map[enc_uid]] = [item_map[iid] for iid in enc_item_ids]

    # 2. 整理测试集真实交互字典并计算 Top-K 指标
    gt_df = pd.DataFrame({
        user_col: pd.Series(test_user[user_col]).map(user_map),
        item_col: pd.Series(test_user[item_col]).map(item_map),
    })
    ground_truth = gt_df.groupby(user_col)[item_col].apply(list).to_dict()
    return topk_metrics(y_true=ground_truth, y_pred=pred_dict, topKs=[topk])
```
