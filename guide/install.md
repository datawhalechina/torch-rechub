---
title: "Installation Guide"
description: "Requirements, installation from PyPI or source, optional components, and PyTorch builds for different hardware"
sidebar: {"label": "Installation"}
---

<a id="installation-guide"></a>

Choose an installation method based on how you plan to use Torch-RecHub:
- **Use the models and trainers in your own project.** Install the stable release from PyPI to import `torch_rechub`.
- **Run the repository's tutorials and sample datasets, or develop the framework.** Clone the repository and install it from source in editable mode.

---

## Requirements

- **Python**: `>= 3.10` (3.10, 3.11, and 3.12 are supported)
- **PyTorch**: `>= 2.6.0, < 3.0`

Installation resolves the core dependencies `numpy>=1.26.4`, `pandas>=2.1.0`, `scikit-learn>=1.4.0`, and `tqdm>=4.66.0`. Install extras as needed for features such as vector search, ONNX quantization, and generative recommendation.

---

## Installation Methods

On CPU, run one of the installation commands below. For NVIDIA GPUs, AMD GPUs, or Huawei Ascend NPUs, first [install PyTorch for your device](#install-pytorch-for-your-device), then install Torch-RecHub in the same virtual environment.

### Option 1: Install the PyPI Release

```bash
python -m pip install torch-rechub
```

### Option 2: Install from Source (Recommended for the Examples)

The PyPI wheel excludes the repository's end-to-end scripts (`examples/`) and small sample datasets. To set up the development environment, use `uv`:

```bash
# 1. Install uv with pip if you do not already have it
python -m pip install uv

# 2. Clone the repository
git clone https://github.com/datawhalechina/torch-rechub.git
cd torch-rechub

# 3. Create .venv, install the locked dependencies, and install torch-rechub in editable mode
uv sync
```

:::tip[Editable installation in an existing virtual environment]
If a Conda or custom virtual environment already has the PyTorch build you need for CUDA, ROCm, or CANN, activate it and run `uv pip install -e .` (or `python -m pip install -e .`) to keep that accelerator build. For code or documentation pull requests, see [Contributing](/torch-rechub/community/contributing).
:::

---

## Optional Dependencies (Extras)

The base installation supports training all retrieval, ranking, and multi-task models. Install the relevant extras for streaming large datasets, generative models, ONNX export and quantization, or vector search.

| Feature | Install from PyPI | Sync from source with `uv` | Main third-party packages |
| :--- | :--- | :--- | :--- |
| **Generative recommendation** (TIGER, HLLM, etc.) | `python -m pip install "torch-rechub[generative]"` | `uv sync --extra generative` | `transformers`, `accelerate` |
| **Streaming Parquet data** | `python -m pip install "torch-rechub[bigdata]"` | `uv sync --extra bigdata` | `pyarrow` |
| **ONNX export and quantization** | `python -m pip install "torch-rechub[onnx]"` | `uv sync --extra onnx` | `onnx`, `onnxscript`, `onnxruntime`, `onnxconverter-common` |
| **Model graph visualization** | `python -m pip install "torch-rechub[visualization]"` | `uv sync --extra visualization` | `torchview`, `graphviz` |
| **Experiment tracking** | `python -m pip install "torch-rechub[tracking]"` | `uv sync --extra tracking` | `wandb`, `swanlab`, `tensorboardX` |
| **Vector search (Annoy / Faiss / Milvus)** | `python -m pip install "torch-rechub[faiss]"` (or use `annoy` / `milvus`) | `uv sync --extra faiss` | `faiss-cpu` / `annoy` / `pymilvus` |
| **Benchmark suite** | `python -m pip install "torch-rechub[benchmark]"` | `uv sync --extra benchmark` | `pyyaml` |
| **All optional runtime components** | `python -m pip install "torch-rechub[all]"` | `uv sync --extra all` | All runtime dependencies listed above |
| **Unit tests and code checks** | `python -m pip install "torch-rechub[dev]"` | `uv sync --group dev` | `pytest`, `flake8`, `yapf`, `isort`, `mypy` |

:::info[System dependencies]
- To render model diagrams with `visualization`, also install [Graphviz](https://graphviz.org/download/) on your operating system and ensure the `dot` command is available in your terminal.
- To run a script that needs additional packages from the source tree, combine `--extra` flags, for example: `uv run --extra benchmark --extra annoy python -m benchmarks.runner ...`.
:::

---

## Install PyTorch for Your Device [#install-pytorch-for-your-device]

Choose your training device. With `uv`, replace `python -m pip` with `uv pip`.

**CPU**

Linux or Windows.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Pass `device="cpu"` to the trainer.

**NVIDIA**

This example uses CUDA 12.6. Check driver compatibility in the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Pass `device="cuda:0"` to the trainer.

**AMD**

This example targets `gfx1151`. For other architectures such as `gfx1100`, select the matching wheel index from the [AMD ROCm installation guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/).

```bash
python -m pip install --index-url https://repo.amd.com/rocm/whl/gfx1151/ "rocm[libraries,devel]" torch torchvision torchaudio
```

Pass `device="cuda:0"` to the trainer.

**Ascend**

Install CANN and source its environment script first. Choose `torch` and `torch-npu` versions that match CANN using the [Ascend compatibility matrix](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md).

```bash
python -m pip install torch torch-npu
```

Add `import torch_npu` at the start of your training script, then pass `device="npu:0"` to the trainer.

---

## Verify the Installation

Check the Torch-RecHub version in the current environment.

```bash
python -c "import torch_rechub; print(torch_rechub.__version__)"
```

Allocate a tensor on the selected device. The output should match the device name.

**CPU**

```bash
python -c "import torch; print(torch.zeros(1, device='cpu').device)"
```

Expected output `cpu`.

**NVIDIA**

```bash
python -c "import torch; print(torch.zeros(1, device='cuda:0').device)"
```

Expected output `cuda:0`.

**AMD**

```bash
python -c "import torch; print(torch.zeros(1, device='cuda:0').device)"
```

Expected output `cuda:0`.

**Ascend**

```bash
python -c "import torch, torch_npu; print(torch.zeros(1, device='npu:0').device)"
```

Expected output `npu:0`.

:::tip[Troubleshooting]
- If a source installation gives `ModuleNotFoundError: No module named 'torch_rechub'`, check that the repository's `.venv` is active, or start the script with `uv run python ...`.
- For common environment issues, such as a missing C++ toolchain when building `annoy` on Windows, see the [FAQ](/torch-rechub/community/faq) or open a [GitHub issue](https://github.com/datawhalechina/torch-rechub/issues).
:::
