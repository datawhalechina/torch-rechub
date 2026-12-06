---
title: "Contributing"
description: "Report issues, set up a Torch-RecHub development environment, run tests, format code, and contribute recommendation models"
sidebar: {"label": "Contributing"}
---

<a id="contributing"></a>

Thank you for contributing to Torch-RecHub. Issues and pull requests are welcome, whether you are fixing documentation, reporting a bug, improving a low-level operation, or contributing a model from a recommendation paper.

---

## 1. Report an Issue or Request a Feature {#_1-report-an-issue-or-request-a-feature}

When opening a [GitHub issue](https://github.com/datawhalechina/torch-rechub/issues), include the following so others can reproduce the problem:
- **Environment.** Operating system, Python version, `torch` version, and device type (CPU, CUDA, ROCm, or Ascend NPU).
- **Minimal reproduction.** The command and arguments you ran, or a short code snippet.
- **Full traceback.** Paste the complete traceback from the terminal and describe what you expected to happen.

---

## 2. Set Up a Local Development Environment {#_2-set-up-a-local-development-environment}

1. Use **Fork** at the upper right of the repository's GitHub page to make a copy in your account. Clone it and create a feature branch from `main`:

```bash
git clone https://github.com/YOUR_USERNAME/torch-rechub.git
cd torch-rechub
git switch -c feat/your-feature-name
```

2. Install the tools for the part of the project you are changing:
   - **Python library, examples, or tests.** Use `uv` to sync the development dependency group. Add the appropriate `--extra` when testing optional modules, such as `--extra onnx` or `--extra all`.
     ```bash
     uv sync --group dev
     ```
   - **English or Chinese documentation (`docs/`).** Install the Node.js dependencies and start the local preview with live reload:
     ```bash
     npm ci
     npm run docs:dev
     ```

---

## 3. Develop and Check Your Code {#_3-develop-and-check-your-code}

### 1. Checklist for a New Recommendation Model {#_1-checklist-for-a-new-recommendation-model}

When adding a model under `torch_rechub/models/<task>/`, follow the structure of the existing models in that directory:
- Inherit from `torch.nn.Module`. Include the paper's title, venue, year, and link at the top of the file.
- Document each parameter's type and meaning, plus input tensor constraints, in the class and constructor docstrings. Export the class from the subpackage's `__init__.py`.
- Provide a minimal working script under the corresponding `examples/` directory using the bundled sample data.
- Add unit tests under `tests/` for the forward output shape, one training step with the trainer, and ONNX export compatibility where applicable.

### 2. Run the Unit Tests {#_2-run-the-unit-tests}

Before submitting code, run `pytest` locally and check that the tests pass.

```bash
# Run standard unit and end-to-end tests, excluding integrations that require external services
uv run pytest -m "not integration"

# Test a particular module and generate a coverage report
uv run pytest tests/test_e2e_ranking.py --cov=torch_rechub
```

To run the Milvus vector search integration tests, start a local Milvus service first, then set the environment variable as shown:

```powershell
# PowerShell
$env:RUN_MILVUS_TESTS = "1"
uv run --extra milvus pytest tests/test_serving.py -m integration
```

### 3. Format and Lint the Code {#_3-format-and-lint-the-code}

The project uses `isort`, `yapf`, and `flake8`, with a 248-character line limit and Google-style indentation. Run the bundled formatting script before submitting:

```bash
uv run python config/format_code.py
```

---

## 4. Update Both Language Editions of the Documentation {#_4-update-both-language-editions-of-the-documentation}

English pages live in `docs/content/` and Simplified Chinese pages in `docs/content/zh/`. Edit the tabs in `docs/blume.config.ts` and each section’s sidebar order in its `meta.ts`.
- If a change affects API parameters or instructions, or adds a page, update the corresponding Chinese and English pages.
- Before submitting documentation, build the site and validate its links and heading anchors:

```bash
npm run docs:build
npm run docs:validate
```

---

## 5. Submit a Pull Request {#_5-submit-a-pull-request}

1. Use clear, descriptive commit messages such as `feat(ranking): add FinalMLP model`, `fix(din): mask padded history positions`, or `docs: refine matching model guide`.
2. Push the branch to your fork: `git push -u origin feat/your-feature-name`.
3. Open a pull request against `main` in `datawhalechina/torch-rechub`. Use the PR template to explain the context, describe the main changes, list the local verification commands, and reference any related issues.

When contributing, follow the project's [Code of Conduct](https://github.com/datawhalechina/torch-rechub/blob/main/CODE_OF_CONDUCT.md).
