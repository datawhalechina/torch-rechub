---
title: "安装指南"
description: "Torch-RecHub 环境依赖要求、PyPI 与源码安装方式、可选功能组件及多硬件后端配置说明"
sidebar: {"label": "安装指南"}
---

<a id="安装指南"></a>

根据你的使用目标，可以选择以下两种安装方式：
- **在自有项目中调用模型与训练器**：直接从 PyPI 安装稳定发布包即可导入 `torch_rechub`。
- **运行仓库内置的教程脚本、样本数据或参与二次开发**：建议克隆仓库并以可编辑模式从源码安装。

---

## 环境要求

- **Python**：`>= 3.10`（支持 3.10 / 3.11 / 3.12）
- **PyTorch**：`>= 2.6.0, < 3.0`

核心依赖 `numpy>=1.26.4`、`pandas>=2.1.0`、`scikit-learn>=1.4.0` 与 `tqdm>=4.66.0` 会在安装时自动解析；向量检索、ONNX 量化、生成式推荐等能力按需通过可选依赖（Extras）安装。

---

## 安装方式

CPU 环境可直接执行下述安装命令；若在 NVIDIA GPU、AMD GPU 或华为昇腾 NPU 上训练，请先参照下文[按设备安装 PyTorch](#按设备安装-pytorch) 配置对应硬件版本的 PyTorch，再在同一虚拟环境中安装 Torch-RecHub。

### 方式一：通过 PyPI 安装发布版 [#方式一-通过-pypi-安装发布版]

```bash
python -m pip install torch-rechub
```

### 方式二：从源码安装（推荐运行示例时使用） [#方式二-从源码安装-推荐运行示例时使用]

仓库自带的端到端运行脚本（`examples/`）与小规模测试数据集不打包进 PyPI Wheel，推荐通过 `uv` 同步开发环境：

```bash
# 1. 如尚未安装 uv，可先通过 pip 安装
python -m pip install uv

# 2. 克隆源码仓库
git clone https://github.com/datawhalechina/torch-rechub.git
cd torch-rechub

# 3. 自动创建 .venv、安装锁定依赖并以可编辑模式安装 torch-rechub
uv sync
```

:::tip[在已有虚拟环境中以可编辑模式安装]
如果你已经在 Conda 或自定义虚拟环境中预先装好了特定 CUDA / ROCm / CANN 版本的 PyTorch，可在激活该环境后执行 `uv pip install -e .`（或 `python -m pip install -e .`），避免覆盖已有的加速卡 PyTorch 包。若计划向仓库提交代码或文档 PR，请进一步参考[贡献指南](/torch-rechub/zh/community/contributing)。
:::

---

## 可选功能依赖（Extras） [#可选功能依赖-extras]

基础安装已包含全部召回、排序与多任务模型的训练能力。如需启用流式大数据读取、生成式模型、ONNX 导出量化或向量检索，可按需加装对应的可选依赖组：

| 功能模块 | PyPI 安装命令 | 源码 `uv` 同步命令 | 包含的核心第三方包 |
| :--- | :--- | :--- | :--- |
| **生成式推荐**（TIGER / HLLM 等） | `python -m pip install "torch-rechub[generative]"` | `uv sync --extra generative` | `transformers`, `accelerate` |
| **Parquet 流式数据加载** | `python -m pip install "torch-rechub[bigdata]"` | `uv sync --extra bigdata` | `pyarrow` |
| **ONNX 导出与量化** | `python -m pip install "torch-rechub[onnx]"` | `uv sync --extra onnx` | `onnx`, `onnxscript`, `onnxruntime`, `onnxconverter-common` |
| **模型计算图可视化** | `python -m pip install "torch-rechub[visualization]"` | `uv sync --extra visualization` | `torchview`, `graphviz` |
| **实验指标追踪** | `python -m pip install "torch-rechub[tracking]"` | `uv sync --extra tracking` | `wandb`, `swanlab`, `tensorboardX` |
| **向量检索（Annoy / Faiss / Milvus）** | `python -m pip install "torch-rechub[faiss]"`（或 `annoy` / `milvus`） | `uv sync --extra faiss` | `faiss-cpu` / `annoy` / `pymilvus` |
| **基准评测套件** | `python -m pip install "torch-rechub[benchmark]"` | `uv sync --extra benchmark` | `pyyaml` |
| **全部可选运行时组件** | `python -m pip install "torch-rechub[all]"` | `uv sync --extra all` | 上述全部运行时依赖 |
| **单元测试与代码检查** | `python -m pip install "torch-rechub[dev]"` | `uv sync --group dev` | `pytest`, `flake8`, `yapf`, `isort`, `mypy` |

:::info[系统级依赖提示]
- 使用 `visualization` 渲染模型结构图时，除安装 Python 包外，还需在操作系统层面安装 [Graphviz](https://graphviz.org/download/) 并确保终端可调用 `dot` 命令。
- 在源码目录下临时运行某个需要额外依赖的脚本时，可直接串联 `--extra`，例如：`uv run --extra benchmark --extra annoy python -m benchmarks.runner ...`。
:::

---

## 按设备安装 PyTorch [#按设备安装-pytorch]

选择运行训练的设备。若使用 `uv`，可将 `python -m pip` 换成 `uv pip`。

**CPU**

Linux / Windows。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

给训练器传入 `device="cpu"`。

**NVIDIA**

以下以 CUDA 12.6 为例。请先用 [PyTorch 安装向导](https://pytorch.org/get-started/locally/) 确认驱动支持的版本。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

给训练器传入 `device="cuda:0"`。

**AMD**

以下以 `gfx1151` 为例。其他架构（如 `gfx1100`）请从 [AMD ROCm 安装文档](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/) 选择对应的 wheel 源。

```bash
python -m pip install --index-url https://repo.amd.com/rocm/whl/gfx1151/ "rocm[libraries,devel]" torch torchvision torchaudio
```

给训练器传入 `device="cuda:0"`。

**昇腾**

先安装 CANN 并加载其环境脚本。请按 [昇腾版本配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md) 选择与当前 CANN 匹配的 `torch` 和 `torch-npu` 版本。

```bash
python -m pip install torch torch-npu
```

在训练脚本开头执行 `import torch_npu`，然后给训练器传入 `device="npu:0"`。

---

## 验证安装

检查当前环境中的 Torch-RecHub 版本。

```bash
python -c "import torch_rechub; print(torch_rechub.__version__)"
```

在所选设备上创建一个张量，输出应与设备名一致。

**CPU**

```bash
python -c "import torch; print(torch.zeros(1, device='cpu').device)"
```

预期输出 `cpu`。

**NVIDIA**

```bash
python -c "import torch; print(torch.zeros(1, device='cuda:0').device)"
```

预期输出 `cuda:0`。

**AMD**

```bash
python -c "import torch; print(torch.zeros(1, device='cuda:0').device)"
```

预期输出 `cuda:0`。

**昇腾**

```bash
python -c "import torch, torch_npu; print(torch.zeros(1, device='npu:0').device)"
```

预期输出 `npu:0`。

:::tip[故障排查]
- 源码安装后若报 `ModuleNotFoundError: No module named 'torch_rechub'`，请检查终端是否激活了项目根目录下的 `.venv`，或直接使用 `uv run python ...` 启动脚本。
- Windows 编译安装 `annoy` 报 C++ 工具链缺失等常见环境问题，请查阅[常见问题解答（FAQ）](/torch-rechub/zh/community/faq)或提交 [GitHub Issue](https://github.com/datawhalechina/torch-rechub/issues)。
:::
