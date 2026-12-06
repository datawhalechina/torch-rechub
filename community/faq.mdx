---
title: "Frequently Asked Questions"
description: "Troubleshoot Torch-RecHub installation, working directories, sample metrics, and shared feature embeddings"
sidebar: {"label": "FAQ"}
---

<a id="frequently-asked-questions"></a>

## 1. Installation and Compiled Dependencies {#_1-installation-and-compiled-dependencies}

### 1. How do I fix `Microsoft Visual C++ 14.0 or greater is required` when installing `annoy` on Windows? {#_1-how-do-i-fix-microsoft-visual-c-14-0-or-greater-is-required-when-installing-annoy-on-windows}

`annoy` includes a C++ extension. When PyPI does not have a prebuilt wheel for your Python minor version, `pip` falls back to building from source.

```bash
python -m pip install "torch-rechub[annoy]"
```

![Annoy installation on Windows fails when the C++ toolchain is missing](/torch-rechub/img/win_install_annoy_error.png "Annoy build environment error")

**Two options:**
1. Download [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/), select the **Desktop development with C++** workload, then restart your terminal and try again.
2. Alternatively, use the **Faiss** backend, which provides prebuilt binaries for multiple platforms. Install it with `pip install "torch-rechub[faiss]"` and use the same interface through `builder_factory("faiss", ...)`.

### 2. Do I need an external database for local vector search? {#_2-do-i-need-an-external-database-for-local-vector-search}

No. `Annoy` and `Faiss` run locally in the process and can store indexes as files. Install the corresponding Python package to use them. Only `builder_factory("milvus", ...)` needs a connection to a running Milvus server.

### 3. Is there a TensorFlow version? {#_3-is-there-a-tensorflow-version}

Torch-RecHub focuses on PyTorch (currently `PyTorch >= 2.6` with CUDA, ROCm, or Ascend NPU backends). There are no plans for a TensorFlow version.

---

## 2. Running Scripts and Training {#_2-running-scripts-and-training}

### 4. Why does `trainer.fit()` report that the `model_path` directory does not exist? {#_4-why-does-trainer-fit-report-that-the-model-path-directory-does-not-exist}

When the validation metric reaches a new best, `CTRTrainer` and `MatchTrainer` save weights as `model.pth`. `MTLTrainer` saves `model_{mode}_{seed}.pth`, which defaults to `model_base_0.pth`. These files go under `model_path`, which defaults to `./`. Create a custom directory before training:

```python
import os
from torch_rechub.trainers import CTRTrainer

save_dir = "./saved/deepfm"
os.makedirs(save_dir, exist_ok=True)
trainer = CTRTrainer(model, model_path=save_dir)
trainer.fit(train_dl, val_dl)
```

### 5. Why does a script under `examples/` fail to find its CSV file? {#_5-why-does-a-script-under-examples-fail-to-find-its-csv-file}

Some standalone command-line scripts use paths relative to their example subdirectory, such as `./data/criteo/criteo_sample.csv`. Start them from that directory, or set the data location explicitly with `--dataset_path`:

```bash
cd examples/ranking
uv run python run_criteo.py --model_name deepfm --device cpu
```

The code blocks in the documentation use paths relative to the **repository root**. Start Python or Jupyter there when running a tutorial.

---

## 3. Model Performance and Feature Configuration {#_3-model-performance-and-feature-configuration}

### 6. Why is test AUC low or sensitive to the random seed on the bundled examples? {#_6-why-is-test-auc-low-or-sensitive-to-the-random-seed-on-the-bundled-examples}

The bundled `*_sample.csv` files, such as `criteo_sample.csv` with just over a hundred rows, let you **verify the pipeline and tensor shapes in seconds**. The validation and test sets are very small. A difference of a few positive or negative examples can produce a large change in AUC. To estimate model performance or compare models, use the full public dataset with a fixed splitting protocol. See [Benchmarks](/torch-rechub/tools/benchmark).

### 7. Can I reuse the same `Feature` objects when comparing models? {#_7-can-i-reuse-the-same-feature-objects-when-comparing-models}

**No.** `SparseFeature` and `SequenceFeature` cache the `nn.Embedding` layer on the instance when the model is first built. If you pass the same list to model A and then model B, model B reuses the embedding table updated by A's training. This compromises the comparison.

Use a factory function that returns new `Feature` instances for each model. To share an embedding table between the history and candidate fields **within one model**, declare `shared_with`. See [Feature Definitions: Feature Instances and Embedding Ownership](/torch-rechub/core/features#feature-instances-and-embedding-ownership).
