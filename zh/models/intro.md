---
title: "模型库导览"
description: "Torch-RecHub 30+ 推荐模型分类全景矩阵、选型路线与统一调用范式"
sidebar: {"label": "概览"}
---

<a id="模型库导览"></a>

Torch-RecHub 在统一的 `torch.nn.Module` 与 `{feature_name: Tensor}` 输入契约下实现了 **41 种**经典与前沿推荐模型，按工业界推荐系统链路划分为**候选召回、点击率预估/精排、多任务联合学习、序列与生成式推荐**四大板块。

---

## 全库模型分类矩阵

| 领域板块 | 技术子方向 | 内置模型类 | 核心建模机制 | 配套训练器 |
| :--- | :--- | :--- | :--- | :--- |
| **[候选召回](/torch-rechub/zh/models/matching)** | 双塔与采样纠偏 | `DSSM`、`FM`、`FaceBookDSSM`、`YoutubeDNN`、`YoutubeSBC` | 用户塔与物品塔解耦表征、Pair/List-wise 训练与批内流行度采样纠偏 | `MatchTrainer` |
| | 多兴趣动态路由 | `MIND`、`ComiRec-DR`、`ComiRec-SA`、`SINE` | 胶囊网络动态路由、多头自注意力或稀疏概念原型提取多路兴趣向量 | `MatchTrainer` |
| | 会话与序列召回 | `GRU4Rec`、`NARM`、`STAMP`、`SASRec` | 基于 GRU、长短期记忆优先级或因果自注意力建模时序下一物品表征 | `MatchTrainer` |
| **[排序 / CTR](/torch-rechub/zh/models/ranking)** | 显式与隐式特征交叉 | `WideDeep`、`FNN`、`PNN`、`DeepFM`、`NFM`、`xDeepFM`、`AFM`、`DeepFFM`、`FatDeepFFM`、`FiBiNet`、`DCN`、`DCNv2`、`EDCN`、`AutoInt`、`NCF`、`MLR` | 二阶内积/双线性交互、压缩交互网络（CIN）、分片线性专家、多项式交叉网络与多头自注意力 | `CTRTrainer` |
| | 用户行为序列精排 | `DIN`、`DIEN`、`BST` | 基于候选物品的目标注意力（Target Attention）、AUGRU 兴趣演化与 Transformer | `CTRTrainer` |
| **[多任务学习](/torch-rechub/zh/models/mtl)** | 硬共享与门控专家 | `SharedBottom`、`MMOE`、`PLE` | 底层硬共享、多门控专家混合与任务专属/共享渐进分层提取（CGC） | `MTLTrainer` |
| | 转化链路时序依赖 | `ESMM`、`AITM` | 全样本空间 CTCVR 概率乘积消偏、多步转化自适应注意力信息传递 | `MTLTrainer` |
| **[生成式推荐](/torch-rechub/zh/models/generative)** | 判别式大规模序列 | `HSTUModel`、`HLLMModel` | 层次化顺序转导单元（含相对时空偏置）、冻结 LLM 文本向量与因果 Transformer | `SeqTrainer` |
| | 离散语义 ID 生成 | `RQVAEModel`、`TIGERModel` | 多级残差向量量化（RQ-VAE）构建离散语义码本 + T5 前缀树受限束搜索生成 | `RQVAETrainer` / 自定义脚本 |

---

## 选型演进路线建议

在实际业务落地或算法竞赛中，建议遵循“**先跑通轻量强基线，再按数据增益逐步引入复杂结构**”的迭代路径：

1. **候选召回阶段**：
   - 先使用 **`DSSM`** 跑通双塔训练、离线物品向量导出与 Faiss / Annoy 索引检索的工程闭环；
   - 若用户交互具有明显时序性，对比 **`SASRec`** 或 **`GRU4Rec`**；若单个用户同时存在多个跨类目兴趣（如兼看数码与母婴），进一步尝试 **`MIND`**、**`ComiRec`** 或 **`SINE`** 提取多兴趣表征。
2. **精排 / 点击率预估阶段**：
   - 纯表格与上下文特征下，以 **`DeepFM`** 建立基线，再对比 **`DCNv2`** 或 **`FiBiNet`** 检验显式高阶交叉收益；
   - 引入用户历史点击序列后，优先验证推理延迟友好的 **`DIN`**，随后再评估 **`DIEN`**（带序列辅助监督）或 **`BST`**。
3. **多目标联合预估阶段**：
   - 同时优化点击率（CTR）与转化率（CVR）等关联指标时，以 **`SharedBottom`** 和 **`MMOE`** 为基准；若观察到某任务提升伴随另一任务退化（跷跷板效应），切换至 **`PLE`** 并配合 `MTLTrainer` 的 `uwl` 自适应任务加权；针对“曝光 → 点击 → 转化”严格漏斗关系，对比 **`ESMM`** 或 **`AITM`**。
4. **前沿序列与生成式推荐阶段**：
   - 具备带时间戳的交互序列时可直接训练 **`HSTUModel`**；同时拥有富文本物品标题/简介时可尝试两阶段 **`HLLMModel`**；希望探索端到端生成式检索范式时，先通过 **`RQVAEModel`** 量化物品表征生成语义 ID，再训练 **`TIGERModel`**。

---

## 统一调用范式

尽管底层网络结构各异，Torch-RecHub 所有模型均保持一致的“**声明特征 → 实例化模型 → 绑定专用 Trainer**”三步调用约定：

```python
# 1. 排序模型标准调用范式
from torch_rechub.models.ranking import DeepFM
from torch_rechub.trainers import CTRTrainer

rank_model = DeepFM(
    deep_features=deep_features,
    fm_features=fm_features,
    mlp_params={"dims": [256, 128], "dropout": 0.2},
)
ctr_trainer = CTRTrainer(rank_model, optimizer_params={"lr": 1e-3}, device="cuda:0")
ctr_trainer.fit(train_dl, val_dl)

# 2. 双塔召回模型标准调用范式
from torch_rechub.models.matching import DSSM
from torch_rechub.trainers import MatchTrainer

match_model = DSSM(
    user_features=user_features,
    item_features=item_features,
    user_params={"dims": [256, 128, 64]},
    item_params={"dims": [256, 128, 64]},
)
match_trainer = MatchTrainer(match_model, mode=0, device="cuda:0")
match_trainer.fit(train_dl)
```

---

## 原论文索引

- **候选召回**：[FM (ICDM'10)](https://ieeexplore.ieee.org/document/5694074) · [DSSM (CIKM'13)](https://posenhuang.github.io/papers/cikm2013_DSSM_fullversion.pdf) · [YouTubeDNN (RecSys'16)](https://dl.acm.org/doi/10.1145/2959100.2959190) · [YouTubeSBC (RecSys'19)](https://doi.org/10.1145/3298689.3346996) · [MIND (CIKM'19)](https://arxiv.org/abs/1904.08030) · [ComiRec (KDD'20)](https://arxiv.org/abs/2005.09347) · [SINE (WSDM'21)](https://arxiv.org/abs/2102.09267) · [GRU4Rec (ICLR'16)](https://arxiv.org/abs/1511.06939) · [NARM (CIKM'17)](https://arxiv.org/abs/1711.04725) · [STAMP (KDD'18)](https://doi.org/10.1145/3219819.3219950) · [SASRec (ICDM'18)](https://arxiv.org/abs/1808.09781)
- **点击率与精排**：[FNN (ECIR'16)](https://arxiv.org/abs/1601.02376) · [Wide&Deep (DLRS'16)](https://arxiv.org/abs/1606.07792) · [PNN (ICDM'16)](https://arxiv.org/abs/1611.00144) · [DeepFM (IJCAI'17)](https://arxiv.org/abs/1703.04247) · [NFM (SIGIR'17)](https://arxiv.org/abs/1708.05027) · [NCF (WWW'17)](https://arxiv.org/abs/1708.05031) · [MLR (arXiv'17)](https://arxiv.org/abs/1704.05194) · [AFM (IJCAI'17)](https://arxiv.org/abs/1708.04617) · [DCN (ADKDD'17)](https://arxiv.org/abs/1708.05123) · [xDeepFM (KDD'18)](https://arxiv.org/abs/1803.05170) · [DCNv2 (WWW'21)](https://arxiv.org/abs/2008.13535) · [EDCN (CIKM'21)](https://dlp-kdd.github.io/assets/pdf/DLP-KDD_2021_paper_12.pdf) · [FiBiNET (RecSys'19)](https://doi.org/10.1145/3298689.3347043) · [FAT-DeepFFM (arXiv'19)](https://arxiv.org/abs/1905.06336) · [AutoInt (CIKM'19)](https://arxiv.org/abs/1810.11921) · [DIN (KDD'18)](https://arxiv.org/abs/1706.06978) · [DIEN (AAAI'19)](https://arxiv.org/abs/1809.03672) · [BST (DLP-KDD'19)](https://arxiv.org/abs/1905.06874)
- **多任务学习**：[ESMM (SIGIR'18)](https://arxiv.org/abs/1804.07931) · [MMoE (KDD'18)](https://dl.acm.org/doi/10.1145/3219819.3220007) · [PLE (RecSys'20)](https://dl.acm.org/doi/10.1145/3383313.3412236) · [AITM (KDD'21)](https://arxiv.org/abs/2105.08489)
- **生成式推荐**：[TIGER (NeurIPS'23)](https://arxiv.org/abs/2305.05065) · [HSTU (ICML'24)](https://arxiv.org/abs/2402.17152) · [HLLM (arXiv'24)](https://arxiv.org/abs/2409.12740)

如需为项目贡献新模型，请遵循[贡献指南](/torch-rechub/zh/community/contributing)中的接口约定与单元测试规范。
