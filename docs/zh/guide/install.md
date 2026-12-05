---
title: 安装指南
description: Torch-RecHub 环境依赖要求、PyPI 与源码安装方式、可选功能组件及多硬件后端配置说明
---

# 安装指南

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

### 方式一：通过 PyPI 安装发布版

```bash
python -m pip install torch-rechub
```

### 方式二：从源码安装（推荐运行示例时使用）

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

::: tip 在已有虚拟环境中以可编辑模式安装
如果你已经在 Conda 或自定义虚拟环境中预先装好了特定 CUDA / ROCm / CANN 版本的 PyTorch，可在激活该环境后执行 `uv pip install -e .`（或 `python -m pip install -e .`），避免覆盖已有的加速卡 PyTorch 包。若计划向仓库提交代码或文档 PR，请进一步参考[贡献指南](/zh/community/contributing)。
:::

---

## 可选功能依赖（Extras）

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

::: info 系统级依赖提示
- 使用 `visualization` 渲染模型结构图时，除安装 Python 包外，还需在操作系统层面安装 [Graphviz](https://graphviz.org/download/) 并确保终端可调用 `dot` 命令。
- 在源码目录下临时运行某个需要额外依赖的脚本时，可直接串联 `--extra`，例如：`uv run --extra benchmark --extra annoy python -m benchmarks.runner ...`。
:::

---

## 按设备安装 PyTorch {#按设备安装-pytorch}

请根据宿主机加速卡类型安装匹配的 PyTorch 发行包：

- **NVIDIA GPU**：需与本机显卡驱动支持的最高 CUDA 版本兼容，详见 [PyTorch 官方安装向导](https://pytorch.org/get-started/locally/)。
- **AMD GPU**：需根据显卡架构（如 `gfx1100`、`gfx1151` 等）选择对应的 ROCm Wheel 源，详见 [AMD ROCm 安装文档](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/)。
- **华为昇腾 NPU**：需预先安装并 source 加载本机 CANN 工具链环境，再按版本矩阵安装匹配的 `torch` 与 `torch-npu` 插件，详见 [Ascend PyTorch 版本配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)。

常见硬件环境安装参考命令如下（使用 `uv` 时可将 `python -m pip` 替换为 `uv pip`）：

```bash
# 纯 CPU 版本（Linux / Windows）
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU（以 CUDA 12.6 为例）
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126

# AMD GPU（以 ROCm gfx1151 架构为例）
python -m pip install --index-url https://repo.amd.com/rocm/whl/gfx1151/ "rocm[libraries,devel]" torch torchvision torchaudio

# 华为昇腾 NPU（需与已激活的 CANN 版本对齐）
python -m pip install torch torch-npu
```

在 Torch-RecHub 的各 `Trainer` 中指定计算设备时：
- **NVIDIA CUDA 与 AMD ROCm** 均使用 `device="cuda:0"`；
- **华为昇腾 NPU** 在脚本入口导入 `import torch_npu` 后传入 `device="npu:0"`。

---

## 验证安装

执行以下命令检查 `torch_rechub` 版本号：

```bash
python -c "import torch_rechub; print(torch_rechub.__version__)"
```

如配置了 GPU 或 NPU，可进一步验证张量能否正常分配至目标加速设备：

```bash
# 验证 NVIDIA CUDA 或 AMD ROCm
python -c "import torch; print(torch.zeros(1, device='cuda:0').device)"

# 验证华为昇腾 NPU（需先加载 CANN 环境变量）
python -c "import torch, torch_npu; print(torch.zeros(1, device='npu:0').device)"
```

::: tip 故障排查
- 源码安装后若报 `ModuleNotFoundError: No module named 'torch_rechub'`，请检查终端是否激活了项目根目录下的 `.venv`，或直接使用 `uv run python ...` 启动脚本。
- Windows 编译安装 `annoy` 报 C++ 工具链缺失等常见环境问题，请查阅[常见问题解答（FAQ）](/zh/community/faq)或提交 [GitHub Issue](https://github.com/datawhalechina/torch-rechub/issues)。
:::
