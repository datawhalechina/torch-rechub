---
title: "模型结构图"
description: "基于 torchview 与 Graphviz 追踪模型前向计算图，在 Jupyter 查看或导出各层张量形状与拓扑结构"
sidebar: {"label": "模型结构图"}
---

<a id="模型结构图"></a>

在组合多路特征交叉分支（如 `DeepFM`、`EDCN`）、校验双塔召回模型两侧输出向量维度是否对齐（如 `DSSM`、`MIND`），或排查序列注意力掩码与拼接逻辑时，仅凭打印 `print(model)` 只能看到静态注册的子模块列表，无法获知张量在 `forward` 中的真实流向与形状变化。

Torch-RecHub 在 `torch_rechub.utils.visualization` 中封装了基于 **torchview** 与 **Graphviz** 的动态计算图可视化工具，无需准备真实数据集即可在训练前一键生成带维度标注的网络结构图。

---

## 动态前向追踪原理

调用 `visualize_model`（或各训练器的 `trainer.visualization()`）时，底层按以下流程构建计算图：

1. **自动合成虚拟输入**：若未显式传入 `input_data`，工具会自动扫描模型内部的 `DenseFeature`、`SparseFeature` 与 `SequenceFeature` 定义，按指定的 `batch_size` 和 `seq_length` 生成合法的 `{feature_name: Tensor}` 虚拟输入字典（多卡 `nn.DataParallel` 包装层也会被自动解包）。
2. **单次前向追踪**：借助 `torchview.draw_graph` 执行一次前向传播，捕获数据流经的算子、嵌套 `nn.Module` 层级以及每条边上的输入/输出张量形状，再交由系统 Graphviz 的 `dot` 引擎完成排版渲染。
3. **跨设备隔离与状态无损还原**：
   - **安全设备拷贝**：默认在 `device="cpu"` 上追踪计算图。若模型参数已位于 GPU（如 `cuda:0`），函数会先对模型执行深拷贝（`deepcopy`）并在副本上移至 CPU 绘图，原模型与优化器绑定的参数仍安全保留在原 GPU 上；若模型参数量极大、希望省去拷贝开销，可显式传入模型所在设备（如 `device="cuda:0"`）。
   - **训练状态保护**：绘图前后会逐一记录并精确恢复每一个子模块（包括局部冻结层）的 `training` / `eval` 状态，不会影响后续正常训练。

:::info[动态计算图特性]
计算图中仅展示**当前这批输入实际经过的计算分支**。如果你的自定义模型在 `forward` 中包含依赖输入内容的条件分支，可通过 `input_data` 传入特定样本以观察对应路径。
:::

---

## 安装依赖

模型可视化同时依赖 Python 端的追踪封装包与操作系统级的 Graphviz 渲染程序。

### 1. 安装 Python 可选依赖 [#_1-安装-python-可选依赖]

在源码仓库根目录下使用 `uv` 同步依赖：

```bash
uv sync --extra visualization
```

若通过 PyPI 安装 `torch-rechub`，请执行：

```bash
pip install "torch-rechub[visualization]"
```

### 2. 安装系统级 Graphviz（`dot` 引擎） [#_2-安装系统级-graphviz-dot-引擎]

根据当前操作系统选择对应包管理器安装 Graphviz，确保终端能够调用 `dot` 命令：

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y graphviz

# macOS (Homebrew)
brew install graphviz

# Windows (winget 或 Chocolatey)
winget install Graphviz.Graphviz
# 或：choco install graphviz
```

---

## 快速开始

下面以包含连续特征与等维稀疏特征的 `DeepFM` 排序模型为例，演示如何在不加载真实数据的情况下绘制前向结构图：

```python
from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.ranking import DeepFM
from torch_rechub.utils.visualization import visualize_model

# 1. 声明特征（FM 分支要求参与二阶内积的稀疏特征具有相同的 embed_dim）
dense_features = [DenseFeature("age"), DenseFeature("income")]
sparse_features = [
    SparseFeature("city", vocab_size=100, embed_dim=16),
    SparseFeature("gender", vocab_size=3, embed_dim=16),
]

# 2. 实例化模型
model = DeepFM(
    deep_features=sparse_features + dense_features,
    fm_features=sparse_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2},
)
```

- **在 Jupyter Notebook / JupyterLab 中内联展示**：不传 `save_path` 时，函数会自动检测交互式内核并在当前单元格直接渲染结构图：

  ```python
  graph = visualize_model(model, depth=4)
  ```

- **在脚本或终端中导出文件**：指定 `save_path` 后，函数会自动创建父目录并按文件后缀渲染输出（若在普通终端运行且未传 `save_path`，则会调用系统默认看图工具打开预览）：

  ```python
  graph = visualize_model(model, depth=4, save_path="outputs/deepfm_arch.pdf")
  ```

---

## API 与参数说明

### `visualize_model` [#visualize-model]

```python
from torch_rechub.utils.visualization import visualize_model

graph = visualize_model(
    model,
    input_data=None,
    batch_size=2,
    seq_length=10,
    depth=3,
    show_shapes=True,
    expand_nested=True,
    save_path=None,
    graph_name="model",
    device="cpu",
    dpi=300,
    **kwargs,
)
```

| 参数 | 类型 | 说明 | 默认值 |
| :--- | :--- | :--- | :--- |
| `model` | `nn.Module` | 待可视化的 PyTorch 模型（若由 `nn.DataParallel` 包装会自动解包） | 必填 |
| `input_data` | `dict \| Tensor \| tuple \| list \| None` | 前向输入数据：`dict` 或单个 `Tensor` 作为单参数传入模型；`tuple` / `list` 按位置参数展开传入；`None` 时根据模型特征定义自动合成虚拟字典 | `None` |
| `batch_size` | `int` | 自动生成虚拟输入时的样本批大小 | `2` |
| `seq_length` | `int` | 自动生成 `SequenceFeature` 虚拟输入时的序列长度 | `10` |
| `depth` | `int` | 嵌套子模块的最大展开深度；传入 `-1` 表示展开全部底层算子 | `3` |
| `show_shapes` | `bool` | 是否在计算图节点与连线上标注输入/输出张量形状 | `True` |
| `expand_nested` | `bool` | 是否将嵌套的 `nn.Module` 展开为分组子图框 | `True` |
| `save_path` | `str \| Path \| None` | 导出文件路径，按扩展名自动识别 `.pdf`、`.svg`、`.png`（无扩展名时默认输出 PDF）；传 `None` 时在 Jupyter 内联显示或调用系统查看器 | `None` |
| `graph_name` | `str` | Graphviz 计算图的内部名称标识 | `"model"` |
| `device` | `str \| torch.device` | 执行前向追踪的设备；若与模型当前所在设备不一致，内部会自动拷贝模型副本以保护原设备状态 | `"cpu"` |
| `dpi` | `int` | 渲染输出图像的分辨率（主要影响 PNG 等位图清晰度） | `300` |
| `**kwargs` | `Any` | 透传给底层 `torchview.draw_graph` 的其他高级参数 | — |

**返回值**：返回 `torchview.ComputationGraph` 对象（可通过 `graph.visual_graph` 访问底层 `graphviz.Digraph` 实例）。

---

### `display_graph`（在 Jupyter 中切换矢量预览格式） [#display-graph-在-jupyter-中切换矢量预览格式]

Jupyter 内联默认以 `"png"` 格式渲染计算图。当网络层数较深、希望在浏览器中无损放大查看局部细节时，可将 `visualize_model` 返回的 `graph` 传给 `display_graph` 切换为 `"svg"` 矢量渲染（调用结束后会自动恢复全局默认格式）：

```python
from torch_rechub.utils.visualization import display_graph

display_graph(graph, format="svg")
```

---

## 通过内置训练器绘图

`CTRTrainer`、`MatchTrainer`、`MTLTrainer` 与 `SeqTrainer` 均内置了 `.visualization()` 快捷方法，完成训练器初始化后即可直接调用，无需等到 `fit()` 训练结束。

### 排序、召回与多任务训练器 [#排序、召回与多任务训练器]

以双塔召回模型为例（完整建模流程见[双塔候选召回教程](/torch-rechub/zh/tutorials/retrieval)），实例化 `MatchTrainer` 后直接导出结构图，参数与 `visualize_model` 完全一致：

```python
trainer = MatchTrainer(dssm_model, mode=0, device="cpu")
trainer.visualization(depth=3, save_path="dssm_arch.png")
```

`CTRTrainer` 与 `MTLTrainer` 的调用方式完全相同。

### 序列生成训练器（`SeqTrainer`） [#序列生成训练器-seqtrainer]

序列生成模型（如 `HSTU`）的 `forward` 接收 `(seq_tokens, seq_time_diffs)` 位置张量而非特征字典。`SeqTrainer.visualization()` 会自动读取模型的 `vocab_size`（或 `item_num`），生成排除 Padding 位（索引 `0`）的有效序列 ID 与时间差张量完成追踪：

```python
seq_trainer.visualization(seq_length=20, depth=3, save_path="hstu_sequence.svg")
```

### 自定义位置参数模型

对于未使用内置 `Feature` 声明、或 `forward` 接收多个独立张量参数的自定义模型，可直接将示例张量打包为元组传给 `input_data`：

```python
visualize_model(custom_model, input_data=(tokens, time_diffs), save_path="custom_arch.png")
```

---

## 导出格式选型建议

| 格式 | 文件后缀 | 渲染特性 | 推荐适用场景 |
| :--- | :--- | :--- | :--- |
| **PDF** | `.pdf` | 矢量图形，任意倍率缩放不失真，适合跨页排版 | 学术论文插图、LaTeX 排版与正式技术报告 |
| **SVG** | `.svg` | 轻量级 Web 矢量图，支持浏览器内无损缩放与文本检索 | 在线技术文档、Wiki 嵌入、超宽/超深网络细节排查 |
| **PNG** | `.png` | 光栅位图（可通过 `dpi=300` 或更高值控制清晰度） | 即时通讯分享、幻灯片（PPT）粘贴与 GitHub Issue 贴图 |

---

## 常见问题排查

### 1. 已安装 `torch-rechub[visualization]`，运行仍报 `ExecutableNotFound: failed to execute ... 'dot'`？ [#_1-已安装-torch-rechub-visualization-运行仍报-executablenotfound-failed-to-execute-dot]

Python 端的 `torchview` 和 `graphviz` 库仅负责生成 DOT 图描述文本，最终将文本渲染为图像必须调用操作系统安装的 Graphviz `dot` 可执行文件。请按以下步骤排查：

1. 在启动 Python 或 Jupyter 的**同一个终端窗口**执行 `dot -V`；
2. 若提示找不到命令，请先按上文安装系统级 Graphviz，并将包含 `dot`（Windows 下为 `dot.exe`，通常位于 `C:\Program Files\Graphviz\bin`）的目录加入系统环境变量 `PATH`；
3. **彻底重启终端与 Jupyter Kernel** 使新的 `PATH` 生效后再重新运行。

### 2. 生成的结构图节点过多、连线过于密集怎么办？ [#_2-生成的结构图节点过多、连线过于密集怎么办]

- **调小 `depth` 参数**：例如设 `depth=2` 先观察顶层特征嵌入与双塔/主干分支的宏观交互，确认大模块连接无误后再逐步增大 `depth`（或设 `depth=-1`）深入子层。
- **优先导出 `.svg` 或 `.pdf`**：复杂模型的位图即使提高 `dpi` 也会占用大量内存，导出为 `.svg` 后直接用浏览器打开，即可平滑缩放并按层名搜索定位。
