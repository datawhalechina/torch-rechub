---
title: "贡献指南"
description: "Torch-RecHub Issue 反馈规范、开发环境搭建、单元测试、代码格式化与新增推荐模型指南"
sidebar: {"label": "贡献指南"}
---

<a id="贡献指南"></a>

感谢你对 Torch-RecHub 的关注与贡献！无论是修复文档错漏、报告 Bug、优化底层算子性能，还是复现并贡献新的推荐系统论文模型，我们都非常欢迎提交 Issue 或 Pull Request。

---

## 一、报告问题与功能建议（Issues） {#一、报告问题与功能建议-issues}

提交 [GitHub Issue](https://github.com/datawhalechina/torch-rechub/issues) 时，请尽量提供以下信息以便快速定位复现：
- **运行环境**：操作系统、Python 版本、`torch` 版本、加速设备类型（CPU / CUDA / ROCm / 昇腾 NPU）；
- **最小复现步骤**：执行的脚本命令、传入参数或最小代码片段；
- **完整报错堆栈**：终端输出的完整 Traceback 与预期行为对比。

---

## 二、准备本地开发环境 {#二、准备本地开发环境}

1. 在 GitHub 页面右上角 **Fork** 本仓库至个人账号，克隆到本地并基于 `main` 创建特性分支：

```bash
git clone https://github.com/YOUR_USERNAME/torch-rechub.git
cd torch-rechub
git switch -c feat/your-feature-name
```

2. 根据本次改动范围配置对应的开发工具链：
   - **修改 Python 核心库、示例或测试**：使用 `uv` 同步开发组依赖（如需测试可选模块，附加对应的 `--extra`，如 `--extra onnx` 或 `--extra all`）：
     ```bash
     uv sync --group dev
     ```
   - **修改中英文文档站（`docs/`）**：安装 Node.js 依赖并启动本地热更新预览：
     ```bash
     npm ci
     npm run docs:dev
     ```

---

## 三、代码开发与质量检查规范 {#三、代码开发与质量检查规范}

### 1. 新增推荐模型的标准清单 {#_1-新增推荐模型的标准清单}

在 `torch_rechub/models/<task>/` 下贡献新模型时，建议对齐同目录现有模型的工程结构：
- 继承 `torch.nn.Module`，文件头部注明原论文标题、会议/年份及论文链接；
- 类与构造函数的 Docstring 清晰说明每个参数的类型、含义及输入张量约束，并在对应子包的 `__init__.py` 中导出类名；
- 在 `examples/` 对应目录下提供基于仓库内置样本即可跑通的最小示例脚本；
- 在 `tests/` 下补充覆盖前向输出形状、Trainer 训练一步收敛性及（如适用）ONNX 导出兼容性的单元测试。

### 2. 运行单元测试 {#_2-运行单元测试}

提交代码前请在本地执行 `pytest` 确保测试通过：

```bash
# 运行常规单元测试与端到端测试（排除外部服务集成测试）
uv run pytest -m "not integration"

# 针对特定模块运行测试并生成覆盖率报告
uv run pytest tests/test_e2e_ranking.py --cov=torch_rechub
```

如需验证 Milvus 向量检索集成测试，可在本地启动 Milvus 服务后开启环境变量运行：

```powershell
# PowerShell
$env:RUN_MILVUS_TESTS = "1"
uv run --extra milvus pytest tests/test_serving.py -m integration
```

### 3. 代码格式化与静态检查 {#_3-代码格式化与静态检查}

项目使用 `isort`、`yapf` 与 `flake8` 维护统一代码风格（单行上限 248 字符，Google 风格缩进）。提交前请执行内置格式化脚本一键规整代码：

```bash
uv run python config/format_code.py
```

---

## 四、文档修改与双语同步规范 {#四、文档修改与双语同步规范}

英文页面位于 `docs/content/`，简体中文页面位于 `docs/content/zh/`。导航标签在 `docs/blume.config.ts` 中配置，各栏目的侧边栏顺序由对应目录中的 `meta.ts` 控制。
- 若改动涉及 API 参数、操作步骤或新增页面，请同步更新中英文两侧对应文档；
- 提交文档改动前，请在本地构建站点，并检查链接和标题锚点：

```bash
npm run docs:build
npm run docs:validate
```

---

## 五、提交 Pull Request {#五、提交-pull-request}

1. 使用清晰的语义化提交信息（例如 `feat(ranking): add FinalMLP model`、`fix(din): mask padded history positions` 或 `docs: refine matching model guide`）；
2. 将分支推送至个人 Fork 仓库：`git push -u origin feat/your-feature-name`；
3. 向主仓库 `datawhalechina/torch-rechub` 的 `main` 分支发起 Pull Request，按 PR 模板填写改动背景、核心变更点与本地验证命令，并关联相关 Issue 编号。

参与社区协作请遵守项目[行为准则（Code of Conduct）](https://github.com/datawhalechina/torch-rechub/blob/main/CODE_OF_CONDUCT.md)。
