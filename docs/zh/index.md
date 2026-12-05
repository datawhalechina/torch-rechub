---
layout: home

hero:
  name: "Torch-RecHub"
  text: "基于 PyTorch 的模块化推荐系统框架"
  tagline: "在统一的特征与训练接口下复现 30+ 经典与前沿推荐模型，打通从双塔召回、特征交叉精排、多任务联合学习到生成式推荐与 ONNX 部署的完整链路。"
  image:
    src: /img/logo.png
    alt: Torch-RecHub
  actions:
    - theme: brand
      text: 快速上手
      link: /zh/guide/quick_start
    - theme: alt
      text: 模型库总览
      link: /zh/models/intro
    - theme: alt
      text: 生产部署与量化
      link: /zh/serving/intro

features:
  - icon: 排序
    title: 点击率预估与精排
    details: 内置 Wide&Deep、DeepFM、DCNv2、FiBiNet、AutoInt 及 DIN/DIEN/BST 行为序列模型，统一支持显式高阶交叉与动态兴趣建模。
    link: /zh/models/ranking
    linkText: 浏览排序模型

  - icon: 召回
    title: 双塔与多兴趣召回
    details: 覆盖 DSSM、YouTubeDNN、MIND、ComiRec、SASRec 等模型，支持 Point/Pair/List-wise 与批内负采样训练及双塔独立导出。
    link: /zh/models/matching
    linkText: 浏览召回模型

  - icon: 多任务
    title: 多任务联合学习
    details: 实现 SharedBottom、ESMM、MMoE、PLE 与 AITM，可用 UWL 在训练中学习各任务的损失权重。
    link: /zh/models/mtl
    linkText: 浏览多任务模型

  - icon: 生成式
    title: 序列与生成式推荐
    details: 提供 HSTU、HLLM 大规模序列推荐实现，以及基于 RQ-VAE 残差量化语义 ID 与前缀树受限解码的 TIGER 生成式检索流水线。
    link: /zh/models/generative
    linkText: 浏览生成式模型

  - icon: ONNX
    title: ONNX 导出与推理量化
    details: 无侵入包装字典输入模型并导出支持动态 Batch 的 ONNX 计算图，配套 CPU 动态 INT8 量化与 GPU FP16 半精度转换工具。
    link: /zh/serving/onnx
    linkText: 查看 ONNX 部署

  - icon: 向量
    title: 统一 ANN 向量检索
    details: 通过标准化 Builder-Indexer 接口无缝对接 Faiss、Annoy 与 Milvus，高效支撑海量物品向量索引构建与在线 Top-K 召回。
    link: /zh/serving/vector_index
    linkText: 查看向量索引

  - icon: 实验
    title: 可视化与基准评测
    details: 支持 torchview 前向计算图绘制，原生集成 TensorBoardX、W&B 与 SwanLab 实验追踪，并提供公开数据集全量复现套件。
    link: /zh/tools/benchmark
    linkText: 查看基准评测

  - icon: 数据
    title: 灵活特征与流式数据
    details: 声明式管理稠密、稀疏与定长序列特征及跨字段 Embedding 共享，支持基于 PyArrow 的大规模 Parquet 分片流式训练。
    link: /zh/core/data
    linkText: 查看数据流水线
---

<div class="home-badges">
  <span>候选召回</span>
  <span>CTR 精排</span>
  <span>多任务学习</span>
  <span>生成式推荐</span>
  <span>ONNX 量化</span>
  <span>ANN 向量检索</span>
  <span>实验追踪</span>
  <span>全量 Benchmark</span>
</div>

<div class="home-quick-grid">
  <a class="home-quick-card" href="./guide/quick_start">
    <strong>5 分钟跑通首个模型</strong>
    <span>基于仓库内置的 Criteo 与 MovieLens 样本，在本地快速完成 DeepFM 精排评估与 DSSM 双塔向量提取。</span>
  </a>
  <a class="home-quick-card" href="./models/intro">
    <strong>按业务场景选型</strong>
    <span>对照召回、排序、多任务与生成式推荐的全景模型矩阵，结合数据形态选择最匹配的基线架构。</span>
  </a>
  <a class="home-quick-card" href="./serving/demo">
    <strong>端到端推理与检索校验</strong>
    <span>使用真实测试样本核对 PyTorch 与 ONNX Runtime 的预测精度，并走通从用户向量检索到原始物品 ID 映射的闭环。</span>
  </a>
</div>
