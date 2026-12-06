---
title: "Benchmark 基准评测"
description: "Torch-RecHub 在五大公开全量数据集上的标准化评测协议、对比结果与一键复现指南"
sidebar: {"label": "Benchmark"}
---

<a id="benchmark-基准评测"></a>

为验证框架内置模型在真实工业规模数据上的收敛精度与实现正确性，Torch-RecHub 提供了声明式基准评测套件（`benchmarks/`）。本页汇报的所有全量实验均在单张 **NVIDIA RTX 5080（16 GB）** 上使用统一随机种子（`seed=2022`）完成训练，同一数据集下的参评模型严格共享一致的数据划分与训练轮数，表格汇报的均为验证集选优权重在独立测试集上的最终指标。

---

## 公开数据集全量评测结果

### 1. MovieLens-1M（全库候选召回） [#_1-movielens-1m-全库候选召回]

**评测协议**：将全部 `1,000,209` 条交互记录按用户时间戳升序排列，采用留一法（Leave-One-Out）将每位用户最后一次交互作为测试集、倒数第二次交互作为验证集，其余前置记录构成训练集（截断保留最近 20 次交互，启用批内负采样训练 10 轮）。以验证集 `NDCG@10` 选取最优检查点后，针对 `6,040` 位用户在全部 `3,706` 部电影上执行全库精确检索（过滤训练历史中已交互物品）。

| 模型 | GAUC ↑ | Recall@5 ↑ | Recall@10 ↑ | Hit@5 ↑ | Hit@10 ↑ | NDCG@5 ↑ | NDCG@10 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SINE** | 0.837437 | **0.106623** | **0.168212** | **0.106623** | **0.168212** | **0.068642** | **0.088378** |
| **STAMP** | 0.839963 | 0.095199 | 0.149834 | 0.095199 | 0.149834 | 0.059889 | 0.077447 |
| **GRU4Rec** | **0.858918** | 0.090563 | 0.147351 | 0.090563 | 0.147351 | 0.056654 | 0.074937 |
| **ComirecDR** | 0.854196 | 0.082781 | 0.131126 | 0.082781 | 0.131126 | 0.052228 | 0.067701 |
| **SASRec** | 0.832628 | 0.080629 | 0.126159 | 0.080629 | 0.126159 | 0.051157 | 0.065777 |
| **YoutubeDNN** | 0.818883 | 0.058609 | 0.103477 | 0.058609 | 0.103477 | 0.035582 | 0.049994 |
| **MIND** | 0.827980 | 0.048510 | 0.084272 | 0.048510 | 0.084272 | 0.029637 | 0.041174 |
| **DSSM** | 0.805208 | 0.046854 | 0.083444 | 0.046854 | 0.083444 | 0.029233 | 0.040895 |
| **ComirecSA** | 0.834305 | 0.045861 | 0.081291 | 0.045861 | 0.081291 | 0.027935 | 0.039161 |
| **NARM** | 0.806611 | 0.039073 | 0.074503 | 0.039073 | 0.074503 | 0.023360 | 0.034827 |

:::info[实验细节说明]
- 在留一法单目标设定下，每位测试用户仅含 1 个正例物品，故相同截断 $$K$$ 下的 `Recall@K` 与 `Hit@K` 数值相等；`GAUC` 对各用户独立计算全库排序 AUC 后取等权均值（同分正负样本对记 `0.5`，对齐 [RecBole 评估定义](https://github.com/RUCAIBox/RecBole/blob/master/recbole/evaluator/metrics.py)）。
- 特征与多兴趣口径：`NARM`、`STAMP`、`SASRec` 与 `SINE` 仅输入物品 ID 序列，其余模型同时输入 `user_id`；`MIND` 与 `ComirecDR` / `ComirecSA` 检索时对同一候选物品取 4 个兴趣胶囊得分的最大值；`STAMP` 在批内采样与权重衰减配置下采用 `emb_std=0.1` 以避免表征坍缩。
:::

---

### 2. Avazu_x1（点击率预估） [#_2-avazu-x1-点击率预估]

**评测协议**：采用公开基准 [BARS Avazu_x1](https://openbenchmark.github.io/BARS/CTR/leaderboard/avazu_x1.html) 的标准训练/验证/测试划分，各模型训练 2 轮，按验证集 AUC 选取最优检查点后对全部 `8,085,794` 条测试曝光评估（指标计算对齐 [FuxiCTR 实现](https://github.com/reczoo/FuxiCTR/blob/main/fuxictr/metrics.py)）。

| 模型 | Torch-RecHub AUC ↑ | Torch-RecHub LogLoss ↓ | BARS 榜单 AUC ↑ | BARS 榜单 LogLoss ↓ |
| :--- | ---: | ---: | ---: | ---: |
| **WideDeep** | 0.758915 | 0.369409 | 0.7649 | 0.3665 |
| **DeepFM** | 0.758300 | **0.369325** | 0.7648 | 0.3667 |
| **DCN** | **0.759873** | 0.369670 | 0.7652 | 0.3665 |

> **跨框架超参口径说明**：[BARS Avazu_x1](https://openbenchmark.github.io/BARS/CTR/leaderboard/avazu_x1.html) 固定最低类别频次为 1，使用 10 维 Embedding。本套件使用相同的数据划分和 16 维 Embedding，合并训练、验证与测试三个切分的字段取值建立词表，并据此对前三个字段做 Min–Max 归一化。表中 [BARS 榜单结果](https://raw.githubusercontent.com/reczoo/RecBench/main/docs/CTR/leaderboard/avazu_x1.csv)供横向参考。

---

### 3. Criteo（点击率预估） [#_3-criteo-点击率预估]

**评测协议**：固定随机种子 `2022` 将全量数据按 `70% : 10% : 20%` 划分为训练、验证与测试集（测试集含 `9,168,125` 条曝光），数值特征归一化与类别词表仅在训练集上拟合；`DeepFM` 对训练集中频次低于 10 的长尾类别归入 OOV 索引 `0`，并在 FM 与 Deep 分支间共享 26 列类别 Embedding，各训练 2 轮：

| 模型 | AUC ↑ | LogLoss ↓ |
| :--- | ---: | ---: |
| **WideDeep** | 0.790378 | 0.459636 |
| **DeepFM** | **0.804685** | **0.446696** |

---

### 4. Census-Income（多任务联合学习） [#_4-census-income-多任务联合学习]

**评测协议**：基于标准三切分数据集训练 10 轮，在 `49,881` 条测试样本上联合预测收入是否超过 `$50K`（任务 1）及婚姻状态是否为“未婚”（任务 2），统一按任务 1 验证集 AUC 保存检查点；`ESMM` 额外建模两条件同时成立的联合概率列：

| 模型 | 收入预测 AUC ↑ | 婚姻状态 AUC ↑ | 联合标签 AUC ↑ |
| :--- | ---: | ---: | ---: |
| **SharedBottom** | **0.951358** | 0.994704 | — |
| **MMOE** | 0.951119 | **0.994779** | — |
| **PLE（2 层）** | 0.950635 | 0.994746 | — |
| **AITM** | 0.949838 | 0.994583 | — |
| **PLE（1 层）** | 0.948204 | 0.994738 | — |
| **ESMM** | 0.841657 | 0.991467 | 0.970112 |

---

### 5. AliExpress-US（多步转化多任务学习） [#_5-aliexpress-us-多步转化多任务学习]

**评测协议**：采用公开的 [AliExpress 美国站点数据集镜像](https://drive.google.com/file/d/1oM9IcBYsaI7xJ2i6l-BnjUadU2YKquk0/view)，从训练集按 `search_id` 留出约 `10%` 搜索会话作为验证集，各模型训练 2 轮并以转化率（CVR）验证 AUC 选取权重，在全部 `7,460,564` 条测试曝光上评估点击与转化双指标：

| 模型 | 点击率（CTR）AUC ↑ | 转化率（CVR）AUC ↑ |
| :--- | ---: | ---: |
| **SharedBottom** | **0.698530** | **0.795083** |
| **AITM** | 0.692870 | 0.770054 |

---

## 全量基准复现与自定义数据集评测

### 1. 安装依赖 [#_1-安装依赖]

在配置好硬件加速版 PyTorch 的仓库根目录下安装 `benchmark` 与流式读取依赖 `bigdata`（Criteo 与 AliExpress 采用 PyArrow 分块流式扫描，详见[安装指南](/torch-rechub/zh/guide/install)）：

```bash
uv sync --extra benchmark --extra bigdata
```

### 2. 配置数据集路径并启动评测 [#_2-配置数据集路径并启动评测]

全量套件配置位于 `benchmarks/configs/full.yaml`（如使用自有 Criteo 格式 CSV，表头需包含二值 `label`、`I1`～`I13` 数值列与 `C1`～`C26` 类别列）：

```yaml
criteo:
  path: data/criteo/criteo.csv
  models: [WideDeep, DeepFM]
  epochs: 2
```

执行以下命令启动评测（可通过命令行参数临时覆盖数据集路径、参评模型列表、训练轮数及报告输出目录；运行千万级全量数据时建议将 `--output` 指向剩余空间充足的数据盘）：

```bash
# 按 YAML 默认配置复现 Criteo
uv run python -m benchmarks.full criteo --device cuda:0

# 命令行显式覆盖参数复现 Census-Income 多任务基准
uv run python -m benchmarks.full census \
    --data data/census-income \
    --models MMOE PLE \
    --epochs 10 \
    --output benchmark_results/census_10
```

运行完成后，输出目录下将自动生成 Markdown 汇总表 `suite.md` 与记录完整软硬件环境、Git 版本及原始分数的结构化归档文件 `suite.yaml`。

### 3. 全量数据集准备速查表 [#_3-全量数据集准备速查表]

| 套件标识 | 数据集路径格式要求与获取地址 | 支持切换的内置模型 |
| :--- | :--- | :--- |
| `movielens` | 已有 `ml-1m.csv` 可直接使用。使用 [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) 原始数据时，将三份 `.dat` 文件放在 `examples/matching/data/ml-1m/` 下。从仓库根目录先执行 `cd examples/matching`，再执行 `python data/ml-1m/preprocess_ml.py`，CSV 会生成在这三份文件所在的目录。 | `YoutubeDNN`、`MIND`、`ComirecDR`、`ComirecSA`、`DSSM`、`GRU4Rec`、`NARM`、`STAMP`、`SASRec`、`SINE` |
| `criteo` | 下载 [Criteo 7 分卷压缩包](https://aistudio.baidu.com/dataset/detail/389642) 解压合并后的 `criteo.csv` | `WideDeep`、`DeepFM`、`DCN` |
| `avazu` | 包含 `train.csv`、`valid.csv`、`test.csv` 的原始压缩包 [Avazu_x1.zip](https://zenodo.org/records/5700987) | `WideDeep`、`DeepFM`、`DCN` |
| `amazon` | 包含 `user_id`、`item_id`、`cate_id`、`time` 四列的完整 CSV（[Amazon Electronics](https://aistudio.baidu.com/dataset/detail/355993)） | `DIN` |
| `census` | 存放 `census_income_{train,val,test}.csv` 的目录（[Census-Income](https://aistudio.baidu.com/dataset/detail/390912)） | `SharedBottom`、`ESMM`、`MMOE`、`PLE`、`PLE-2`、`AITM` |
| `ali_ccp` | 存放 `ali_ccp_{train,val,test}.csv` 的目录（[Ali-CCP](https://aistudio.baidu.com/datasetdetail/281072)） | `DeepFM`、`MMOE` |
| `aliexpress` | 包含 `train.csv` 与 `test.csv` 的 [AliExpress_US.zip](https://drive.google.com/file/d/1oM9IcBYsaI7xJ2i6l-BnjUadU2YKquk0/view) | `SharedBottom`、`AITM` |

---

## 基于内置小样本的快速验证与回归守卫

若希望在 CPU 上数秒内跑通基准工作流，或在修改核心算子/训练器代码后执行**精度防退化校验（Regression Check）**，可直接运行 `benchmarks/configs/` 下的三组小样本配置：

```bash
uv sync --extra benchmark --extra annoy

# 运行单个模型配置，在对应 output_dir 生成 summary.md 与 result.yaml
uv run python -m benchmarks.runner --config benchmarks/configs/matching/ml_1m_mind.yaml

# 批量运行整个任务目录下的配置并输出汇总对比表
uv run python -m benchmarks.suite \
    --configs "benchmarks/configs/matching/*.yaml" \
    --output benchmark_results/suites/matching

# 开启回归基线守卫：对照 benchmarks/baselines/<task>.yaml 校验指标波动是否在容差范围内
uv run python -m benchmarks.runner \
    --config benchmarks/configs/ranking/criteo_deepfm.yaml \
    --check-baseline
```
