---
title: "ONNX export and quantization"
description: "Export dictionary-input models and individual towers to ONNX, then benchmark INT8 and FP16 inference"
sidebar: {"label": "ONNX and Quantization"}
---

<a id="onnx-export-and-quantization"></a>

Torch-RecHub models accept a `{feature_name: Tensor}` dictionary during PyTorch training. ONNX graphs take a flat list of positional tensors. The exporter in `torch_rechub.utils.onnx_export` inspects the model and uses `ONNXWrapper` to determine feature order, configure dynamic batch or sequence axes, and write the `.onnx` file without changing the model's `forward` method. The package also provides dynamic `INT8` quantization for CPUs and `FP16` conversion for GPUs.

![Compare PyTorch and FP32 ONNX predictions on the same sample before verifying INT8 or FP16 on the target hardware](/torch-rechub/img/diagrams/en/onnx_quantization_flow.svg)

---

## Install optional dependencies

```bash
# From a source checkout: uv sync --extra onnx
python -m pip install "torch-rechub[onnx]"
```

The `onnx` extra includes `onnx`, `onnxscript`, the CPU version of `onnxruntime`, and `onnxconverter-common` for half-precision conversion. For inference or benchmarking on an NVIDIA GPU, install `onnxruntime-gpu` for your CUDA and cuDNN versions. Check that `onnxruntime.get_available_providers()` includes `"CUDAExecutionProvider"`.

---

## Export an ONNX model

`CTRTrainer`, `MatchTrainer`, `MTLTrainer`, and `SeqTrainer` provide `.export_onnx()`. If you omit `dummy_input`, the exporter can inspect the model's `Feature` definitions to construct example tensors. You can also pass a real test batch as `dummy_input=example_batch` to specify the field shapes.

### 1. Export ranking and multi-task models [#_1-export-ranking-and-multi-task-models]

```python
# Export a single-task ranking model such as DeepFM, DCNv2, or DIN
ctr_trainer.export_onnx("deepfm_fp32.onnx", dynamic_batch=True)

# Export a multi-task model such as MMOE, PLE, or ESMM
mtl_trainer.export_onnx("mmoe_fp32.onnx", dynamic_batch=True)
```

### 2. Export retrieval towers separately [#_2-export-retrieval-towers-separately]

In production retrieval, the item tower periodically computes embeddings for the whole catalog offline. The user tower runs on each incoming request. Use `mode` to export the towers to separate ONNX files. Omitting `mode` exports a joint scoring graph.

```python
# Export the user tower: user feature fields in, normalized user embedding out
match_trainer.export_onnx("user_tower.onnx", mode="user", dynamic_batch=True)

# Export the item tower: item feature fields in, normalized item embedding out
match_trainer.export_onnx("item_tower.onnx", mode="item", dynamic_batch=True)
```

### 3. Exporter fallback and advanced options (`onnx_export_kwargs`) [#_3-exporter-fallback-and-advanced-options-onnx-export-kwargs]

- **Exporter selection.** `CTRTrainer`, `MatchTrainer`, and `MTLTrainer` first try PyTorch 2.x `torch.onnx.export(..., dynamo=True)`, using `dynamic_shapes` for dynamic batch sizes. For environments or custom operators that Dynamo cannot trace, the framework falls back to the legacy TorchScript exporter with `dynamic_axes`. For autoregressive models that need dynamic batch sizes or sequence lengths, `SeqTrainer` tries TorchScript first for compatibility.
- **Native exporter options.** Pass options through `onnx_export_kwargs` to select the backend explicitly, for example with `"dynamo": False`.

```python
ctr_trainer.export_onnx(
    "model_fp32.onnx",
    dynamic_batch=True,
    onnx_export_kwargs={"dynamo": False},  # Select the legacy TorchScript exporter explicitly
)
```

:::warning[Exporter-managed options]
`ONNXExporter` supplies the output path `f`, `input_names`, `output_names`, `opset_version`, `do_constant_folding`, `verbose`, and the inferred `dynamic_axes`. Specifying them again in `onnx_export_kwargs` raises a `ValueError`. Open the exported `.onnx` file in [Netron](https://netron.app/) to inspect input names, dtypes (`int64` for categorical indices, `float32` for continuous fields), and dynamic axes.
:::

---

## Quantize a model (INT8 / FP16) [#quantize-a-model-int8-fp16]

After exporting the `FP32` model and [checking predictions on one example](/torch-rechub/serving/demo), use `torch_rechub.utils.quantization.quantize_model` to reduce model size and improve throughput on the target hardware.

| Mode | Target hardware | Implementation | When to use it |
| :--- | :--- | :--- | :--- |
| `mode="int8"` | **CPU inference** | ONNX Runtime's `quantize_dynamic` applies dynamic weight quantization to linear operators such as `Gemm` and `MatMul`. | Requires no calibration data. Intended for standard single-file models `< 2 GB`. |
| `mode="fp16"` | **GPUs with half-precision support** | `onnxconverter-common` converts internal floating-point weights and operations to IEEE FP16. | Input and output ports stay `FP32` by default, so callers can use the same inputs. |

### 1. Dynamic INT8 quantization for CPUs [#_1-dynamic-int8-quantization-for-cpus]

```python
from torch_rechub.utils.quantization import quantize_model

quantize_model(
    "deepfm_fp32.onnx",
    "deepfm_int8.onnx",
    mode="int8",
    per_channel=False,     # Whether to compute a separate quantization scale for each output channel
    reduce_range=False,    # On older CPUs without VNNI, set True to use a 7-bit range and avoid overflow
    weight_type="qint8",   # Choose "qint8" (signed) or "quint8" (unsigned)
)
```

:::info[ONNX Runtime compatibility]
- ONNX Runtime `>= 1.16` removed the legacy `optimize_model` argument. To preprocess and fuse the graph before quantization, call `onnxruntime.quantization.shape_inference.quant_pre_process` separately.
- If ONNX Runtime `< 1.18` reports conflicting shapes for a `Gemm` node in a Dynamo-exported model, export again with `onnx_export_kwargs={"dynamo": False}` before applying INT8 quantization. For ORT `>= 1.18`, the framework removes conflicting shape metadata in memory.
:::

### 2. Convert to FP16 for GPUs [#_2-convert-to-fp16-for-gpus]

```python
from torch_rechub.utils.quantization import quantize_model

quantize_model(
    "deepfm_fp32.onnx",
    "deepfm_fp16.onnx",
    mode="fp16",
    keep_io_types=True,  # True by default: keep floating-point inputs and outputs as float32 and categorical IDs as int64
)
```

If your inference service already supplies `float16` inputs, set `keep_io_types=False` (CLI: `--no-keep-io-types`) to avoid casts at the input and output.

---

## Command-line conversion and performance benchmarks

The repository includes conversion and latency benchmarking scripts under `examples/serving/`.

### 1. Quantize from the command line [#_1-quantize-from-the-command-line]

```bash
# Generate a dynamic INT8 model for CPU inference
uv run --extra onnx python examples/serving/quantize_onnx.py \
    --input deepfm_fp32.onnx --output deepfm_int8.onnx --mode int8

# Generate a half-precision FP16 model for GPU inference
uv run --extra onnx python examples/serving/quantize_onnx.py \
    --input deepfm_fp32.onnx --output deepfm_fp16.onnx --mode fp16
```

### 2. Compare model size and inference latency [#_2-compare-model-size-and-inference-latency]

Save a batch of real, preprocessed test features to an `.npz` file, using the ONNX input names as keys (for example, `np.savez("batch.npz", **x_batch)`). Check that categorical indices fall within the vocabulary before running the benchmark:

```bash
# Compare FP32 and INT8 file sizes and end-to-end latency on a single CPU thread
uv run --extra onnx python examples/serving/benchmark_onnx_quantization.py \
    --fp32 deepfm_fp32.onnx --int8 deepfm_int8.onnx --inputs batch.npz

# Compare FP32 and FP16 inference latency on a GPU (requires onnxruntime-gpu)
python examples/serving/benchmark_onnx_quantization.py \
    --fp32 deepfm_fp32.onnx --fp16 deepfm_fp16.onnx \
    --inputs batch.npz --provider CUDAExecutionProvider
```

After benchmarking inference throughput, compare task metrics before and after quantization on the full held-out validation or test set. For ranking, check **ROC-AUC** and **LogLoss** and confirm that any loss of accuracy is acceptable for the application before deployment.
