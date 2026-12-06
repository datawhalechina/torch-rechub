---
title: "Model diagrams"
description: "Trace the forward graph with torchview and Graphviz to inspect layer connections and tensor shapes in Jupyter or export them to a file"
sidebar: {"label": "Model diagrams"}
---

<a id="model-diagrams"></a>

Printing `print(model)` lists registered submodules, but does not show the path tensors take through `forward` or how their shapes change. Those details matter when combining interaction branches in `DeepFM` or `EDCN`, checking output dimensions in two-tower models such as `DSSM` and `MIND`, or debugging a sequence attention mask or concatenation.

`torch_rechub.utils.visualization` uses **torchview** and **Graphviz** to draw the forward graph with tensor shapes before training, without requiring a real dataset.

---

## How forward tracing works

Calling `visualize_model` or a trainer's `trainer.visualization()` builds the graph as follows:

1. **Generate dummy inputs.** If you omit `input_data`, the utility inspects the model's `DenseFeature`, `SparseFeature`, and `SequenceFeature` definitions. It creates a valid `{feature_name: Tensor}` dictionary using `batch_size` and `seq_length` and unwraps an `nn.DataParallel` model if needed.
2. **Trace one forward pass.** `torchview.draw_graph` records the operations, nested `nn.Module` hierarchy, and input/output shapes along each edge. Graphviz then lays out and renders the graph with the system's `dot` executable.
3. **Device and training state**
   - **Tracing on another device.** Tracing defaults to `device="cpu"`. If the model is on a GPU such as `cuda:0`, the utility makes a deep copy (`deepcopy`) and moves the copy to the CPU. The original model and the parameters bound to its optimizer stay on the GPU. For a large model, trace on its current device (e.g., `device="cuda:0"`) to avoid the copy.
   - **Training state.** The utility records and restores each submodule's training or evaluation state, including individually frozen layers, so training can resume normally.

:::info[Which paths appear in the graph?]
The diagram includes **only the branches traversed by the supplied batch**. If a custom `forward` branches on input values, pass a suitable example via `input_data` to inspect that path.
:::

---

## Install dependencies

Visualization requires both the Python tracing packages and a system installation of the Graphviz renderer.

### 1. Install the optional Python packages [#_1-install-the-optional-python-packages]

From the repository root, sync dependencies with `uv`:

```bash
uv sync --extra visualization
```

For a PyPI installation of `torch-rechub`, run:

```bash
pip install "torch-rechub[visualization]"
```

### 2. Install Graphviz (the `dot` executable) [#_2-install-graphviz-the-dot-executable]

Install Graphviz with the package manager for your operating system. Check that `dot` is available in the terminal.

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y graphviz

# macOS (Homebrew)
brew install graphviz

# Windows (winget or Chocolatey)
winget install Graphviz.Graphviz
# Alternatively: choco install graphviz
```

---

## Quick start

This example draws the forward graph of a `DeepFM` ranking model with continuous fields and equal-width sparse fields, without loading training data.

```python
from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.ranking import DeepFM
from torch_rechub.utils.visualization import visualize_model

# 1. Declare features. Sparse fields in FM's second-order dot products must have the same embed_dim.
dense_features = [DenseFeature("age"), DenseFeature("income")]
sparse_features = [
    SparseFeature("city", vocab_size=100, embed_dim=16),
    SparseFeature("gender", vocab_size=3, embed_dim=16),
]

# 2. Construct the model
model = DeepFM(
    deep_features=sparse_features + dense_features,
    fm_features=sparse_features,
    mlp_params={"dims": [256, 128, 64], "dropout": 0.2},
)
```

- **Display inline in Jupyter Notebook or JupyterLab.** Omit `save_path` to let the utility detect the interactive kernel and display the graph in the current cell:

  ```python
  graph = visualize_model(model, depth=4)
  ```

- **Export from a script or terminal.** Set `save_path` to create the parent directory and render to the format specified by the suffix. In a regular terminal, omitting `save_path` opens the preview in the default system viewer.

  ```python
  graph = visualize_model(model, depth=4, save_path="outputs/deepfm_arch.pdf")
  ```

---

## API and parameters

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

| Parameter | Type | Description | Default |
| :--- | :--- | :--- | :--- |
| `model` | `nn.Module` | PyTorch model to visualize. An `nn.DataParallel` wrapper is automatically removed for tracing. | Required |
| `input_data` | `dict \| Tensor \| tuple \| list \| None` | Forward inputs. A dictionary or single `Tensor` is passed as one argument. A `tuple` or `list` is unpacked as positional arguments. With `None`, dummy inputs are generated from the feature definitions. | `None` |
| `batch_size` | `int` | Batch size for generated dummy inputs | `2` |
| `seq_length` | `int` | Length of generated `SequenceFeature` inputs | `10` |
| `depth` | `int` | Maximum depth of nested submodules to expand. Set to `-1` to show all underlying operations. | `3` |
| `show_shapes` | `bool` | Label nodes and edges with input/output tensor shapes | `True` |
| `expand_nested` | `bool` | Expand nested `nn.Module` instances into grouped subgraphs | `True` |
| `save_path` | `str \| Path \| None` | Output path. The extension selects `.pdf`, `.svg`, or `.png` (defaults to PDF without an extension). With `None`, display inline in Jupyter or open the system viewer. | `None` |
| `graph_name` | `str` | Internal Graphviz graph name | `"model"` |
| `device` | `str \| torch.device` | Device for the forward trace. Tracing on another device makes a copy and preserves the original model's device. | `"cpu"` |
| `dpi` | `int` | Output resolution, primarily affecting raster formats such as PNG | `300` |
| `**kwargs` | `Any` | Additional options forwarded to `torchview.draw_graph` | — |

**Return value.** A `torchview.ComputationGraph`. Access the underlying `graphviz.Digraph` through `graph.visual_graph`.

---

### `display_graph`: use a vector preview in Jupyter [#display-graph-use-a-vector-preview-in-jupyter]

Inline display defaults to `"png"`. For a deep network, pass the `graph` returned by `visualize_model` to `display_graph` with `"svg"` to zoom in without pixelation. The global default format is restored after the call.

```python
from torch_rechub.utils.visualization import display_graph

display_graph(graph, format="svg")
```

---

## Draw a graph using a built-in trainer

`CTRTrainer`, `MatchTrainer`, `MTLTrainer`, and `SeqTrainer` provide a `.visualization()` shortcut. You can call it immediately after initializing the trainer, before `fit()`.

### Ranking, retrieval, and multi-task trainers

For two-tower retrieval, create a `MatchTrainer` and export the graph as below. Its parameters match `visualize_model`. For the full model setup, see the [two-tower retrieval tutorial](/torch-rechub/tutorials/retrieval).

```python
trainer = MatchTrainer(dssm_model, mode=0, device="cpu")
trainer.visualization(depth=3, save_path="dssm_arch.png")
```

The same call works with `CTRTrainer` and `MTLTrainer`.

### Sequential recommendation trainer (`SeqTrainer`)

A sequential model such as `HSTU` takes positional tensors `(seq_tokens, seq_time_diffs)` in `forward`. `SeqTrainer.visualization()` reads the model's `vocab_size` (or `item_num`) and generates valid sequence IDs excluding the padding index `0`, along with time differences for tracing.

```python
seq_trainer.visualization(seq_length=20, depth=3, save_path="hstu_sequence.svg")
```

### Custom models with positional inputs

If the model does not use built-in `Feature` definitions or its `forward` accepts several tensors, pass the sample tensors to `input_data` as a tuple.

```python
visualize_model(custom_model, input_data=(tokens, time_diffs), save_path="custom_arch.png")
```

---

## Choose an export format

| Format | Extension | Rendering | Typical use |
| :--- | :--- | :--- | :--- |
| **PDF** | `.pdf` | Scalable vector graphics suitable for paginated layouts | Academic figures, LaTeX documents, and technical reports |
| **SVG** | `.svg` | Lightweight web vector graphics with lossless browser zoom and searchable text | Online docs, wikis, and inspection of very wide or deep networks |
| **PNG** | `.png` | Raster image. Set `dpi=300` or higher for more detail. | Chat messages, presentation slides, and GitHub issue attachments |

---

## Troubleshooting

### 1. Why do I get `ExecutableNotFound: failed to execute ... 'dot'` after installing `torch-rechub[visualization]`? [#_1-why-do-i-get-executablenotfound-failed-to-execute-dot-after-installing-torch-rechub-visualization]

The Python packages `torchview` and `graphviz` produce a DOT description. Rendering requires the Graphviz `dot` executable installed on the operating system. Check the following:

1. Run `dot -V` in the **same terminal** that starts Python or Jupyter.
2. If the command is missing, install system Graphviz as described above. Add the directory containing `dot` to `PATH` (on Windows, `dot.exe` is usually in `C:\Program Files\Graphviz\bin`).
3. **Restart the terminal and Jupyter kernel** so they pick up the new `PATH`, then try again.

### 2. How do I read a diagram with too many nodes and edges? [#_2-how-do-i-read-a-diagram-with-too-many-nodes-and-edges]

- **Reduce `depth`.** Start with `depth=2` to see how embeddings and tower or backbone branches connect. Once the main connections look right, increase `depth` or set `depth=-1` to inspect nested layers.
- **Export to `.svg` or `.pdf`.** Large raster diagrams consume considerable memory at higher `dpi`. Open an SVG in a browser to zoom and search for a layer by name.
