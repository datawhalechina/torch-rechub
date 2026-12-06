---
title: "常见问题解答（FAQ）"
description: "Torch-RecHub 环境编译、工作目录路径、样本指标波动与特征表共享常见问题排查指南"
sidebar: {"label": "常见问题"}
---

<a id="常见问题解答-faq"></a>

## 一、环境安装与依赖编译 {#一、环境安装与依赖编译}

### 1. Windows 环境下安装 `annoy` 报 `Microsoft Visual C++ 14.0 or greater is required` 怎么办？ {#_1-windows-环境下安装-annoy-报-microsoft-visual-c-14-0-or-greater-is-required-怎么办}

`annoy` 包含 C++ 底层扩展。当 PyPI 上尚未提供当前 Python 次版本的预编译 Wheel 包时，`pip` 会回退到本地源码编译：

```bash
python -m pip install "torch-rechub[annoy]"
```

![Windows 编译安装 Annoy 缺少 C++ 工具链报错示例](/torch-rechub/img/win_install_annoy_error.png "Annoy 编译环境报错")

**解决方案：**
1. 前往微软官方下载安装 [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)，安装工作负载时勾选 **“使用 C++ 的桌面开发（Desktop development with C++）”**，重启终端后重试；
2. 或者改用提供纯二进制跨平台预编译包的 **Faiss** 后端（`pip install "torch-rechub[faiss]"`，`builder_factory("faiss", ...)` 接口完全兼容）。

### 2. 使用本地向量检索时必须部署外部数据库服务吗？ {#_2-使用本地向量检索时必须部署外部数据库服务吗}

不需要。`Annoy` 与 `Faiss` 均为纯本地进程内/文件级向量索引库，安装对应 Python 包即可直接运行；仅当选用 `builder_factory("milvus", ...)` 时才需要连接运行中的 Milvus 服务端实例。

### 3. 项目是否提供 TensorFlow 版本？ {#_3-项目是否提供-tensorflow-版本}

Torch-RecHub 专注于 PyTorch 生态（当前支持 `PyTorch >= 2.6` 及 CUDA / ROCm / 昇腾 NPU 后端），无 TensorFlow 版本计划。

---

## 二、运行脚本与训练报错 {#二、运行脚本与训练报错}

### 4. 调用 `trainer.fit()` 时为什么提示 `model_path` 保存路径不存在？ {#_4-调用-trainer-fit-时为什么提示-model-path-保存路径不存在}

验证指标达到新的最佳值时，`CTRTrainer` 和 `MatchTrainer` 把权重保存为 `model.pth`；`MTLTrainer` 保存为 `model_{mode}_{seed}.pth`，默认是 `model_base_0.pth`。这些文件都位于 `model_path` 下，默认目录为 `./`。使用自定义目录时，请先创建目录：

```python
import os
from torch_rechub.trainers import CTRTrainer

save_dir = "./saved/deepfm"
os.makedirs(save_dir, exist_ok=True)
trainer = CTRTrainer(model, model_path=save_dir)
trainer.fit(train_dl, val_dl)
```

### 5. 运行 `examples/` 下的脚本提示找不到 CSV 数据文件？ {#_5-运行-examples-下的脚本提示找不到-csv-数据文件}

`examples/` 目录下的部分独立命令行脚本默认使用相对于脚本所在子目录的相对路径（如 `./data/criteo/criteo_sample.csv`）。建议先切换进对应示例目录再启动，或通过 `--dataset_path` 显式指定数据路径：

```bash
cd examples/ranking
uv run python run_criteo.py --model_name deepfm --device cpu
```

（注：文档教程代码块中的路径则统一相对于**仓库根目录**编写，在仓库根目录下启动 Python 或 Notebook 即可直接读取。）

---

## 三、模型效果与特征配置 {#三、模型效果与特征配置}

### 6. 为什么跑通内置示例后，测试集 AUC 偏低或随随机种子波动较大？ {#_6-为什么跑通内置示例后-测试集-auc-偏低或随随机种子波动较大}

仓库随附的 `*_sample.csv`（如仅百余行的 `criteo_sample.csv`）仅用于**数秒内验证代码通路与张量维度正确性**，切分到验证集和测试集的样本极少，几个正负样本的变动就会引起 AUC 大幅波动。评估算法真实水位或对比模型优劣时，请下载完整公开数据集并使用固定切分协议运行（参见 [Benchmark 基准评测](/torch-rechub/zh/tools/benchmark)）。

### 7. 横向对比多个模型时，可以复用同一组 `Feature` 列表吗？ {#_7-横向对比多个模型时-可以复用同一组-feature-列表吗}

**不可以。** `SparseFeature` 与 `SequenceFeature` 在首次构建模型时会将生成的 `nn.Embedding` 层缓存在实例对象内部。若将同一个列表实例先后传给模型 A 和模型 B，模型 B 会直接复用模型 A 已训练更新过的 Embedding 表，造成实验数据污染。

对比多个模型时，请编写工厂函数每次返回新创建的 `Feature` 实例；而在**同一个模型内部**希望历史序列与候选物品共享 Embedding 表时，则通过 `shared_with` 参数声明（详细示例见[特征定义：多模型对比时的实例隔离](/torch-rechub/zh/core/features#feature-实例与-embedding-所有权)）。
