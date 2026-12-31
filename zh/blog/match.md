---
title: "召回模型训练与检索度量指南"
description: "召回三大训练范式（Point/Pair/List-wise）、向量距离度量数学等价性与 Softmax 温度缩放机制详解"
sidebar: {"label": "召回模型训练指南"}
---

<a id="召回模型训练与检索度量指南"></a>

双塔与序列召回模型的研发横跨**离线表征学习**与**在线近似最近邻（ANN）检索**两个环节。实际落地中常见的效果异常——例如离线训练 Loss 收敛良好但线上召回率极低，或多路召回归并时把最不相关的物品排到了前列——往往源于训练目标、向量归一化方式与检索距离度量三者之间的错配。本文系统梳理 Torch-RecHub 召回链路的数学约定与调参准则。

---

## 一、三大训练监督范式与 `MatchTrainer` 模式映射 [#一、三大训练监督范式与-matchtrainer-模式映射]

同一份用户交互日志可以构造出三种粒度的监督信号，在 `MatchTrainer` 中通过 `mode` 参数切换：

| `mode` | 训练范式 | 单条样本输入结构 | 损失函数 | 代表模型 |
| :---: | :--- | :--- | :--- | :--- |
| `0` | **Point-wise**（逐点二分类） | `(user, item, label ∈ {0, 1})` | 二元交叉熵 `BCELoss`（开启 `in_batch_neg=True` 时转为全批交叉熵） | `DSSM`、`FM` |
| `1` | **Pair-wise**（成对排序） | `(user, pos_item, neg_item)` | 贝叶斯个性化排序损失 `BPRLoss` | `FaceBookDSSM`、`SASRec`（正负序列） |
| `2` | **List-wise**（列表多分类） | `(user, pos_item, [neg_1, ..., neg_K])`，目标下标固定为 `0` | 多分类交叉熵 `CrossEntropyLoss` | `YoutubeDNN`、`MIND`、`ComiRec`、`GRU4Rec`、`SINE` |

### 1. Point-wise（`mode = 0`） [#_1-point-wise-mode-0]

将正交互标为 `1`，采样得到的负例标为 `0`，拟合单点匹配概率 $$\hat{y} = \sigma(\langle u, v \rangle)$$。该范式实现简单，支持灵活控制正负样本比例，但在默认不带温度缩放时对尾部细粒度序关系的推拉力度弱于对比学习损失。

### 2. Pair-wise（`mode = 1`） [#_2-pair-wise-mode-1]

不对单个分数的绝对值设限，而是直接最大化同一用户下正样本得分 $$s_i^+$$ 相对于负样本得分 $$s_i^-$$ 的差值（BPR 损失）：

$$
\mathcal{L}_{\text{BPR}} = -\frac{1}{N} \sum_{i = 1}^{N} \ln \sigma\left(s_i^+ - s_i^-\right)
$$

### 3. List-wise 与批内负采样（`mode = 2` / `in_batch_neg = True`） [#_3-list-wise-与批内负采样-mode-2-in-batch-neg-true]

将召回视为从候选集合 $$\{v^+, v_1^-, \dots, v_K^-\}$$ 中命中唯一正例的多分类任务，优化带温度缩放的 Softmax 交叉熵：

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{N} \sum_{i = 1}^{N} \ln \frac{\exp\left(\langle u_i, v_i^+ \rangle / \tau\right)}{\exp\left(\langle u_i, v_i^+ \rangle / \tau\right) + \sum_{k = 1}^{K} \exp\left(\langle u_i, v_{i,k}^- \rangle / \tau\right)}
$$

当在 `MatchTrainer` 中开启 `in_batch_neg=True` 时，无需离线预先生成 `neg_items` 列，训练器直接复用当前 Batch 内其余正样本的物品向量作为负候选集合，大幅提升 GPU 样本利用率。

:::warning[批内负采样的流行度偏差]
随机批内采样中，物品被抽作负样本的概率正比于其曝光/交互频次，热门物品会承受更频繁的负梯度打压。若热门头部物品召回率异常偏低，可尝试切换至显式幂次平滑采样（如 `sample_method=1`，即 $$p(i) \propto f(i)^{0.75}$$）或使用内置对数先验纠偏的 `YoutubeSBC` 模型。
:::

---

## 二、内积、余弦相似度与欧氏距离的等价条件 [#二、内积、余弦相似度与欧氏距离的等价条件]

在 Torch-RecHub 的主流双塔实现（如 `DSSM`、`YoutubeDNN`、`MIND`、`ComiRec`）中，`user_tower` 与 `item_tower` 的最后一步均调用了 `F.normalize(emb, p=2, dim=-1)`，即导出向量的 L2 范数恒为 `1`（$$\lVert u \rVert_2 = \lVert v \rVert_2 = 1$$）。

在此**单位超球面约束**下，三种常见检索度量在排序次序上严格等价：

1. **余弦相似度与内积恒等**：
   $$\cos(u, v) = \frac{u^\top v}{\lVert u \rVert_2 \cdot \lVert v \rVert_2} = u^\top v$$
   因此使用 Faiss 的内积索引（`metric="IP"`）等价于精确余弦相似度检索，且省去了查询时的范数除法。

2. **平方欧氏距离与余弦相似度单调反序**：
   展开单位向量间的平方欧氏距离：
   $$\lVert u - v \rVert_2^2 = \lVert u \rVert_2^2 + \lVert v \rVert_2^2 - 2 u^\top v = 2 - 2 \cos(u, v)$$
   可见**最大化内积/余弦相似度**与**最小化欧氏距离（`L2`）或角距离（Annoy `"angular"`）**给出的候选排列顺序完全一致。

:::tip[工程核对清单]
1. **非归一化模型切勿混用度量**：对于未在塔顶执行 L2 归一化的会话模型（如 `NARM`、`STAMP`），训练目标为原始向量内积 $$u^\top v$$（物品向量模长本身编码了物品偏置热度），在线建库时**必须选用内积度量（Faiss `"IP"` / Annoy `"dot"`）**，不可改用 `"COSINE"` 或 `"L2"`。
2. **多路归并注意分数符号**：合并多路召回结果时，若某一路使用 `L2` 或 `angular` 距离，数值**越小**代表越相似，归并前需先转换为相似度（如 $$\cos = 1 - d_{\text{L2}}^2 / 2$$）再做截断。
:::

---

## 三、Softmax 温度系数 $$\tau$$ 的梯度机制与调参区间 [#三、softmax-温度系数-tau-的梯度机制与调参区间]

经 L2 归一化后，任意用户与物品向量的内积严格有界于 $$[-1, 1]$$。若直接将原始余弦值输入交叉熵损失（即 $$\tau = 1.0$$），即使正样本得分为极理想的 `1.0`、3 个负样本得分均为 `-1.0`，正样本分得的 Softmax 概率也仅为 $$\frac{e^1}{e^1 + 3e^{-1}} \approx 0.711$$，残余损失高达 `0.341`，导致模型无法在收敛后期聚焦区分高相似度的**困难负样本（Hard Negatives）**。

引入温度系数 $$\tau \in (0, 1)$$ 对 logits 进行放大 $$z_k = \langle u, v_k \rangle / \tau$$ 后，对负样本 $$k$$ 的梯度幅值正比于其 Softmax 分配概率：

$$
\frac{\partial \mathcal{L}_{\text{CE}}}{\partial \langle u, v_k^- \rangle} = \frac{1}{\tau} \cdot \frac{\exp(\langle u, v_k^- \rangle / \tau)}{\sum_{j} \exp(\langle u, v_j \rangle / \tau)}
$$

- **$$\tau$$ 过大（如 `>= 0.5`）**：概率分布趋于均匀，所有简单负样本平摊梯度，Top-K 头部排序精度不足；
- **$$\tau$$ 过小（如 `< 0.005`）**：梯度几乎完全集中在得分最高的单一最难负样本上，若数据存在假负例（未曝光但用户实际喜欢的物品）易引发训练震荡甚至数值溢出；
- **推荐调参区间**：在归一化双塔的 List-wise 或批内负采样训练中，优先在 **`[0.02, 0.05, 0.07, 0.1]`** 范围内结合验证集 `Recall@10` / `NDCG@10` 网格搜索。
