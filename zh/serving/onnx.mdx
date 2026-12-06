---
title: "ONNX 导出与量化"
description: "Torch-RecHub 字典输入模型的无侵入 ONNX 导出机制、双塔分拆导出与 INT8/FP16 量化基准测速"
sidebar: {"label": "ONNX 与量化"}
---

<a id="onnx-导出与量化"></a>

Torch-RecHub 模型在 PyTorch 训练阶段接收 `{feature_name: Tensor}` 字典输入，而标准 ONNX 计算图要求扁平的位置张量参数。为此，框架在 `torch_rechub.utils.onnx_export` 中内置了反射提取器与 `ONNXWrapper` 适配层，无需修改原模型 `forward` 代码即可自动提取特征顺序、配置动态 Batch / 序列长度轴并导出 `.onnx` 文件，同时提供面向 CPU 的动态 `INT8` 量化与面向 GPU 的 `FP16` 转换工具。

![先以相同测试样本核对 PyTorch 与 FP32 ONNX 预测一致性，再按目标硬件验证 INT8 或 FP16 量化模型](/torch-rechub/img/diagrams/zh/onnx_quantization_flow.svg)

---

## 安装可选依赖

```bash
# 源码环境：uv sync --extra onnx
python -m pip install "torch-rechub[onnx]"
```

`onnx` 依赖组包含 `onnx`、`onnxscript`、CPU 版 `onnxruntime` 以及半精度转换库 `onnxconverter-common`。若需在 NVIDIA GPU 上执行线上推理或测速，请按宿主机 CUDA 与 cuDNN 版本安装匹配的 `onnxruntime-gpu`，并通过 `onnxruntime.get_available_providers()` 确认已包含 `"CUDAExecutionProvider"`。

---

## 导出 ONNX 模型

`CTRTrainer`、`MatchTrainer`、`MTLTrainer` 与 `SeqTrainer` 均内置了 `.export_onnx()` 方法。若未显式提供 `dummy_input`，导出器会自动扫描模型的 `Feature` 定义构造合法的示例输入张量；已有真实测试批次时，也可传入 `dummy_input=example_batch` 固定字段形状。

### 1. 排序与多任务模型导出 [#_1-排序与多任务模型导出]

```python
# 导出单任务排序模型（如 DeepFM、DCNv2、DIN）
ctr_trainer.export_onnx("deepfm_fp32.onnx", dynamic_batch=True)

# 导出多任务联合模型（如 MMOE、PLE、ESMM）
mtl_trainer.export_onnx("mmoe_fp32.onnx", dynamic_batch=True)
```

### 2. 召回模型双塔分拆导出 [#_2-召回模型双塔分拆导出]

在生产召回链路中，物品向量由离线批处理周期性全量计算，用户向量则随线上请求实时推理，因此推荐通过 `mode` 参数将用户塔和物品塔导出为两个独立的 ONNX 文件（若省略 `mode` 则导出联合打分图）：

```python
# 仅导出用户塔计算图（输入仅包含 user_features 相关字段，输出归一化用户向量）
match_trainer.export_onnx("user_tower.onnx", mode="user", dynamic_batch=True)

# 仅导出物品塔计算图（输入仅包含 item_features 相关字段，输出归一化物品向量）
match_trainer.export_onnx("item_tower.onnx", mode="item", dynamic_batch=True)
```

### 3. 导出引擎回退机制与高级参数（`onnx_export_kwargs`） [#_3-导出引擎回退机制与高级参数-onnx-export-kwargs]

- **导出后端策略**：`CTRTrainer`、`MatchTrainer` 和 `MTLTrainer` 默认优先尝试 PyTorch 2.x 的 `torch.onnx.export(..., dynamo=True)`（使用 `dynamic_shapes` 描述动态批大小）；若遇到尚不支持 Dynamo 追踪的自定义算子或旧版环境，框架会自动无缝回退至 TorchScript 旧版导出器（使用 `dynamic_axes`）。对于需要动态批大小或动态序列长度的自回归模型，`SeqTrainer` 默认优先使用 TorchScript 导出器以保证最佳兼容性。
- **透传原生参数**：如需显式控制导出后端（例如强制指定 `"dynamo": False`），可通过 `onnx_export_kwargs` 字典透传：

```python
ctr_trainer.export_onnx(
    "model_fp32.onnx",
    dynamic_batch=True,
    onnx_export_kwargs={"dynamo": False},  # 显式指定使用 TorchScript 旧版导出器
)
```

:::warning[托管参数不可重复传入]
文件路径 `f`、`input_names`、`output_names`、`opset_version`、`do_constant_folding`、`verbose` 以及自动推导的 `dynamic_axes` 已由 `ONNXExporter` 内部统一托管，切勿在 `onnx_export_kwargs` 中重复指定，否则会触发 `ValueError`。导出后可将 `.onnx` 文件拖入 [Netron](https://netron.app/) 直观核对输入张量名称、数据类型（离散索引为 `int64`，连续特征为 `float32`）与动态轴标识。
:::

---

## 模型量化（INT8 / FP16） [#模型量化-int8-fp16]

完成 `FP32` 模型导出并通过单样本数值对齐校验后（详见[端到端推理与检索校验](/torch-rechub/zh/serving/demo)），可根据目标部署硬件通过 `torch_rechub.utils.quantization.quantize_model` 进一步压缩模型体积并提升吞吐：

| 量化模式 | 推荐目标硬件 | 底层实现机制 | 适用边界 |
| :--- | :--- | :--- | :--- |
| `mode="int8"` | **CPU 推理节点** | 基于 ONNX Runtime `quantize_dynamic` 对线性层（`Gemm` / `MatMul`）等算子执行动态权重量化 | 无需校准数据集；面向常规单文件 `< 2 GB` 模型 |
| `mode="fp16"` | **支持半精度的 GPU** | 基于 `onnxconverter-common` 将模型内部浮点权重与计算转换为 IEEE FP16 | 默认保留输入/输出端口为 `FP32`，上游调用代码无需改动 |

### 1. CPU 动态 INT8 量化 [#_1-cpu-动态-int8-量化]

```python
from torch_rechub.utils.quantization import quantize_model

quantize_model(
    "deepfm_fp32.onnx",
    "deepfm_int8.onnx",
    mode="int8",
    per_channel=False,     # 是否按输出通道独立计算量化比例因子
    reduce_range=False,    # 在无 VNNI 指令集的老旧 CPU 上可设为 True 采用 7-bit 范围避免溢出
    weight_type="qint8",   # 可选 "qint8"（有符号）或 "quint8"（无符号）
)
```

:::info[ONNX Runtime 版本兼容说明]
- ONNX Runtime `>= 1.16` 已移除旧版 `optimize_model` 参数；如需在量化前执行图融合预处理，请先单独调用 `onnxruntime.quantization.shape_inference.quant_pre_process`。
- 若在旧版 ONNX Runtime（`< 1.18`）中量化由 Dynamo 导出的模型时遇到 `Gemm` 节点形状推断冲突，可在导出阶段传入 `onnx_export_kwargs={"dynamo": False}` 重新导出后再执行 INT8 量化（ORT `>= 1.18` 会由框架在内存中自动清理冲突形状元数据）。
:::

### 2. GPU FP16 半精度转换 [#_2-gpu-fp16-半精度转换]

```python
from torch_rechub.utils.quantization import quantize_model

quantize_model(
    "deepfm_fp32.onnx",
    "deepfm_fp16.onnx",
    mode="fp16",
    keep_io_types=True,  # 默认 True：保持浮点输入/输出张量为 float32，离散 ID 保持 int64
)
```

若上游推理网关本身已构造 `float16` 输入以进一步省去首尾 Cast 算子开销，可将 `keep_io_types` 设为 `False`（对应命令行 `--no-keep-io-types`）。

---

## 命令行转换与性能基准测试

仓库在 `examples/serving/` 下提供了开箱即用的量化转换脚本与延迟基准对比工具：

### 1. 命令行一键量化 [#_1-命令行一键量化]

```bash
# 生成 CPU INT8 动态量化模型
uv run --extra onnx python examples/serving/quantize_onnx.py \
    --input deepfm_fp32.onnx --output deepfm_int8.onnx --mode int8

# 生成 GPU FP16 半精度模型
uv run --extra onnx python examples/serving/quantize_onnx.py \
    --input deepfm_fp32.onnx --output deepfm_fp16.onnx --mode fp16
```

### 2. 对比模型体积与推理延迟 [#_2-对比模型体积与推理延迟]

先将一批经过真实预处理的测试特征保存为 `.npz` 文件（键名与 ONNX 输入字段名一致，如 `np.savez("batch.npz", **x_batch)`），确保类别索引落在合法词表范围内，再运行基准对比脚本：

```bash
# 在 CPU（单线程）上对比 FP32 与 INT8 的文件体积与端到端推理耗时
uv run --extra onnx python examples/serving/benchmark_onnx_quantization.py \
    --fp32 deepfm_fp32.onnx --int8 deepfm_int8.onnx --inputs batch.npz

# 在 GPU 上对比 FP32 与 FP16 的推理延迟（需安装 onnxruntime-gpu）
python examples/serving/benchmark_onnx_quantization.py \
    --fp32 deepfm_fp32.onnx --fp16 deepfm_fp16.onnx \
    --inputs batch.npz --provider CUDAExecutionProvider
```

完成推理吞吐测速后，务必在留出的完整验证集或测试集上核算量化前后的业务指标（如排序任务的 **ROC-AUC** 与 **LogLoss**），确认精度损失在业务可接受阈值之内再行上线。
