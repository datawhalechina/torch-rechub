---
title: "Torch-RecHub"
description: "在统一的特征与训练接口下复现 30+ 经典与前沿推荐模型，打通从双塔召回、特征交叉精排、多任务联合学习到生成式推荐与 ONNX 部署的完整链路。"
mode: "custom"
sidebar: {"hidden": true}
---

<div className="rechub-home">
<section className="rechub-hero" aria-labelledby="torch-rechub">
  <h1 id="torch-rechub" className="rechub-brand">
    <img src="/torch-rechub/img/home-banner.webp" alt="Torch-RecHub" width="1440" height="686" fetchpriority="high" data-no-zoom />
  </h1>
  <div className="rechub-hero-copy">
    <h2 id="基于-pytorch-的模块化推荐系统框架">基于 PyTorch 的<span>模块化推荐系统框架</span></h2>
    <p>用统一的 PyTorch 接口复现 30+ 推荐模型。从双塔召回、点击率排序和多任务训练，一路到生成式推荐与 ONNX 部署。</p>
    <div className="rechub-actions">
      <a href="/torch-rechub/zh/guide/quick_start">快速上手</a>
      <a href="/torch-rechub/zh/models/intro">模型库总览</a>
    </div>
    <div className="rechub-serving"><a href="/torch-rechub/zh/serving/intro">生产部署与量化</a></div>
  </div>
</section>

<section className="rechub-section">
## 实战教程

**[5 分钟跑通首个模型](/torch-rechub/zh/guide/quick_start)**

基于仓库内置的 Criteo 与 MovieLens 样本，在本地快速完成 DeepFM 精排评估与 DSSM 双塔向量提取。

**[按业务场景选型](/torch-rechub/zh/models/intro)**

对照召回、排序、多任务与生成式推荐的全景模型矩阵，结合数据形态选择最匹配的基线架构。

**[端到端推理与检索校验](/torch-rechub/zh/serving/demo)**

使用真实测试样本核对 PyTorch 与 ONNX Runtime 的预测精度，并走通从用户向量检索到原始物品 ID 映射的闭环。

</section>

<section className="rechub-section">
## 模型库与工具

**[点击率预估与精排](/torch-rechub/zh/models/ranking)**

内置 Wide&Deep、DeepFM、DCNv2、FiBiNet、AutoInt 及 DIN/DIEN/BST 行为序列模型，统一支持显式高阶交叉与动态兴趣建模。

浏览排序模型

**[双塔与多兴趣召回](/torch-rechub/zh/models/matching)**

覆盖 DSSM、YouTubeDNN、MIND、ComiRec、SASRec 等模型，支持 Point/Pair/List-wise 与批内负采样训练及双塔独立导出。

浏览召回模型

**[多任务联合学习](/torch-rechub/zh/models/mtl)**

实现 SharedBottom、ESMM、MMoE、PLE 与 AITM，可用 UWL 在训练中学习各任务的损失权重。

浏览多任务模型

**[序列与生成式推荐](/torch-rechub/zh/models/generative)**

提供 HSTU、HLLM 大规模序列推荐实现，以及基于 RQ-VAE 残差量化语义 ID 与前缀树受限解码的 TIGER 生成式检索流水线。

浏览生成式模型

**[ONNX 导出与推理量化](/torch-rechub/zh/serving/onnx)**

无侵入包装字典输入模型并导出支持动态 Batch 的 ONNX 计算图，配套 CPU 动态 INT8 量化与 GPU FP16 半精度转换工具。

查看 ONNX 部署

**[统一 ANN 向量检索](/torch-rechub/zh/serving/vector_index)**

通过标准化 Builder-Indexer 接口无缝对接 Faiss、Annoy 与 Milvus，高效支撑海量物品向量索引构建与在线 Top-K 召回。

查看向量索引

**[可视化与基准评测](/torch-rechub/zh/tools/benchmark)**

支持 torchview 前向计算图绘制，原生集成 TensorBoardX、W&B 与 SwanLab 实验追踪，并提供公开数据集全量复现套件。

查看基准评测

**[灵活特征与流式数据](/torch-rechub/zh/core/data)**

声明式管理稠密、稀疏与定长序列特征及跨字段 Embedding 共享，支持基于 PyArrow 的大规模 Parquet 分片流式训练。

查看数据流水线

</section>
</div>
