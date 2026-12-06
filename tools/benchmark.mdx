---
title: "Benchmarks"
description: "Evaluation protocols, results, and reproduction commands for Torch-RecHub on five full public datasets"
sidebar: {"label": "Benchmark"}
---

<a id="benchmarks"></a>

Torch-RecHub provides a configurable benchmark suite (`benchmarks/`) for checking model implementations and the accuracy they reach on industry-scale data. The full runs on this page used one **NVIDIA RTX 5080 (16 GB)** and the same random seed (`seed=2022`). Models within each dataset use the same split and number of training epochs. The tables report final metrics on a held-out test set, using the checkpoint selected on the validation set.

---

## Full-dataset results

### 1. MovieLens-1M (full-catalog retrieval) [#_1-movielens-1m-full-catalog-retrieval]

**Protocol.** Sort all `1,000,209` interactions chronologically for each user. Hold out the last interaction for testing and the second-to-last for validation. Train on earlier interactions for 10 epochs, retaining the 20 most recent events as history and using in-batch negatives. Select the checkpoint by validation `NDCG@10`, then perform exact retrieval for `6,040` users over all `3,706` movies, filtering items seen in the training history.

| Model | GAUC ↑ | Recall@5 ↑ | Recall@10 ↑ | Hit@5 ↑ | Hit@10 ↑ | NDCG@5 ↑ | NDCG@10 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SINE** | 0.837437 | **0.106623** | **0.168212** | **0.106623** | **0.168212** | **0.068642** | **0.088378** |
| **STAMP** | 0.839963 | 0.095199 | 0.149834 | 0.095199 | 0.149834 | 0.059889 | 0.077447 |
| **GRU4Rec** | **0.858918** | 0.090563 | 0.147351 | 0.090563 | 0.147351 | 0.056654 | 0.074937 |
| **ComirecDR** | 0.854196 | 0.082781 | 0.131126 | 0.082781 | 0.131126 | 0.052228 | 0.067701 |
| **SASRec** | 0.832628 | 0.080629 | 0.126159 | 0.080629 | 0.126159 | 0.051157 | 0.065777 |
| **YoutubeDNN** | 0.818883 | 0.058609 | 0.103477 | 0.058609 | 0.103477 | 0.035582 | 0.049994 |
| **MIND** | 0.827980 | 0.048510 | 0.084272 | 0.048510 | 0.084272 | 0.029637 | 0.041174 |
| **DSSM** | 0.805208 | 0.046854 | 0.083444 | 0.046854 | 0.083444 | 0.029233 | 0.040895 |
| **ComirecSA** | 0.834305 | 0.045861 | 0.081291 | 0.045861 | 0.081291 | 0.027935 | 0.039161 |
| **NARM** | 0.806611 | 0.039073 | 0.074503 | 0.039073 | 0.074503 | 0.023360 | 0.034827 |

:::info[Evaluation details]
- Leave-one-out evaluation gives each test user one positive item, so `Recall@K` and `Hit@K` are equal at the same cutoff $$K$$. `GAUC` is the unweighted mean of per-user full-catalog ranking AUCs. A tied positive–negative pair counts as `0.5`, following the [RecBole definition](https://github.com/RUCAIBox/RecBole/blob/master/recbole/evaluator/metrics.py).
- `NARM`, `STAMP`, `SASRec`, and `SINE` receive only item ID sequences. The other models also use `user_id`. For `MIND`, `ComirecDR`, and `ComirecSA`, the score for each candidate is the maximum over four interest vectors. `STAMP` uses `emb_std=0.1` to avoid representation collapse with in-batch sampling and weight decay.
:::

---

### 2. Avazu_x1 (click-through rate prediction) [#_2-avazu-x1-click-through-rate-prediction]

**Protocol.** Use the standard training, validation, and test splits from [BARS Avazu_x1](https://openbenchmark.github.io/BARS/CTR/leaderboard/avazu_x1.html). Train each model for 2 epochs, select the checkpoint by validation AUC, and evaluate on all `8,085,794` test impressions. The metrics follow the [FuxiCTR implementation](https://github.com/reczoo/FuxiCTR/blob/main/fuxictr/metrics.py).

| Model | Torch-RecHub AUC ↑ | Torch-RecHub LogLoss ↓ | BARS leaderboard AUC ↑ | BARS leaderboard LogLoss ↓ |
| :--- | ---: | ---: | ---: | ---: |
| **WideDeep** | 0.758915 | 0.369409 | 0.7649 | 0.3665 |
| **DeepFM** | 0.758300 | **0.369325** | 0.7648 | 0.3667 |
| **DCN** | **0.759873** | 0.369670 | 0.7652 | 0.3665 |

> **Cross-framework comparison.** [BARS Avazu_x1](https://openbenchmark.github.io/BARS/CTR/leaderboard/avazu_x1.html) uses a minimum category frequency of 1 and 10-dimensional embeddings. This suite uses the same split and 16-dimensional embeddings. It fits the vocabulary on field values from the training, validation, and test splits combined, and uses those values for min–max scaling of the first three fields. The [BARS leaderboard results](https://raw.githubusercontent.com/reczoo/RecBench/main/docs/CTR/leaderboard/avazu_x1.csv) are included for reference.

---

### 3. Criteo (click-through rate prediction) [#_3-criteo-click-through-rate-prediction]

**Protocol.** Split the full dataset `70% : 10% : 20%` with seed `2022`. The test set contains `9,168,125` impressions. Fit numeric scaling and categorical vocabularies on the training set only. `DeepFM` maps categories seen fewer than 10 times in training to OOV index `0` and shares the 26 categorical embeddings between its FM and deep branches. Train each model for 2 epochs.

| Model | AUC ↑ | LogLoss ↓ |
| :--- | ---: | ---: |
| **WideDeep** | 0.790378 | 0.459636 |
| **DeepFM** | **0.804685** | **0.446696** |

---

### 4. Census-Income (multi-task learning) [#_4-census-income-multi-task-learning]

**Protocol.** Train for 10 epochs using the standard three-way split. Predict whether income exceeds `$50K` (task 1) and whether marital status is “never married” (task 2) on `49,881` test samples. Select all checkpoints by validation AUC for task 1. `ESMM` also models the joint probability that both conditions hold.

| Model | Income AUC ↑ | Marital status AUC ↑ | Joint-label AUC ↑ |
| :--- | ---: | ---: | ---: |
| **SharedBottom** | **0.951358** | 0.994704 | — |
| **MMOE** | 0.951119 | **0.994779** | — |
| **PLE (2 levels)** | 0.950635 | 0.994746 | — |
| **AITM** | 0.949838 | 0.994583 | — |
| **PLE (1 level)** | 0.948204 | 0.994738 | — |
| **ESMM** | 0.841657 | 0.991467 | 0.970112 |

---

### 5. AliExpress-US (multi-step conversion prediction) [#_5-aliexpress-us-multi-step-conversion-prediction]

**Protocol.** Use the public [AliExpress-US dataset mirror](https://drive.google.com/file/d/1oM9IcBYsaI7xJ2i6l-BnjUadU2YKquk0/view). Hold out about `10%` of training search sessions by `search_id` for validation. Train for 2 epochs, select the checkpoint by validation conversion AUC, and evaluate clicks and conversions on all `7,460,564` test impressions.

| Model | Click-through rate (CTR) AUC ↑ | Conversion rate (CVR) AUC ↑ |
| :--- | ---: | ---: |
| **SharedBottom** | **0.698530** | **0.795083** |
| **AITM** | 0.692870 | 0.770054 |

---

## Reproduce full runs and evaluate custom datasets

### 1. Install dependencies [#_1-install-dependencies]

From a checkout with hardware-accelerated PyTorch installed, add the `benchmark` and `bigdata` extras. Criteo and AliExpress use PyArrow to stream data in chunks. See the [installation guide](/torch-rechub/guide/install).

```bash
uv sync --extra benchmark --extra bigdata
```

### 2. Configure dataset paths and run the suite [#_2-configure-dataset-paths-and-run-the-suite]

The full-run configuration is in `benchmarks/configs/full.yaml`. A custom Criteo-format CSV must include a binary `label`, numeric columns `I1` through `I13`, and categorical columns `C1` through `C26`.

```yaml
criteo:
  path: data/criteo/criteo.csv
  models: [WideDeep, DeepFM]
  epochs: 2
```

The commands below run the suite. Command-line arguments override the dataset path, model list, epochs, and report directory. For runs with tens of millions of examples, set `--output` to a drive with enough free space.

```bash
# Reproduce Criteo with the YAML defaults
uv run python -m benchmarks.full criteo --device cuda:0

# Override the configuration for the Census-Income multi-task benchmark
uv run python -m benchmarks.full census \
    --data data/census-income \
    --models MMOE PLE \
    --epochs 10 \
    --output benchmark_results/census_10
```

The output directory contains `suite.md`, a Markdown summary, and `suite.yaml`, a structured record of the software and hardware environment, Git revision, and raw scores.

### 3. Dataset preparation [#_3-dataset-preparation]

| Suite name | Expected input and download | Available models |
| :--- | :--- | :--- |
| `movielens` | Use an existing `ml-1m.csv` directly. For raw [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) data, put the three `.dat` files in `examples/matching/data/ml-1m/`. From the repository root run `cd examples/matching`, then `python data/ml-1m/preprocess_ml.py`. The CSV is written next to the input files. | `YoutubeDNN`, `MIND`, `ComirecDR`, `ComirecSA`, `DSSM`, `GRU4Rec`, `NARM`, `STAMP`, `SASRec`, `SINE` |
| `criteo` | `criteo.csv` extracted and merged from the [seven-part Criteo archive](https://aistudio.baidu.com/dataset/detail/389642) | `WideDeep`, `DeepFM`, `DCN` |
| `avazu` | The original [Avazu_x1.zip](https://zenodo.org/records/5700987) containing `train.csv`, `valid.csv`, and `test.csv` | `WideDeep`, `DeepFM`, `DCN` |
| `amazon` | A complete CSV with `user_id`, `item_id`, `cate_id`, and `time` ([Amazon Electronics](https://aistudio.baidu.com/dataset/detail/355993)) | `DIN` |
| `census` | Directory containing `census_income_{train,val,test}.csv` ([Census-Income](https://aistudio.baidu.com/dataset/detail/390912)) | `SharedBottom`, `ESMM`, `MMOE`, `PLE`, `PLE-2`, `AITM` |
| `ali_ccp` | Directory containing `ali_ccp_{train,val,test}.csv` ([Ali-CCP](https://aistudio.baidu.com/datasetdetail/281072)) | `DeepFM`, `MMOE` |
| `aliexpress` | [AliExpress_US.zip](https://drive.google.com/file/d/1oM9IcBYsaI7xJ2i6l-BnjUadU2YKquk0/view) containing `train.csv` and `test.csv` | `SharedBottom`, `AITM` |

---

## Quick checks and regression tests with bundled samples

The three sample configurations under `benchmarks/configs/` exercise the benchmark workflow on a CPU in seconds. Use them to check for metric regressions after changing an operator or trainer.

```bash
uv sync --extra benchmark --extra annoy

# Run one model config and write summary.md and result.yaml to its output_dir
uv run python -m benchmarks.runner --config benchmarks/configs/matching/ml_1m_mind.yaml

# Run all configs in a task directory and write a comparison table
uv run python -m benchmarks.suite \
    --configs "benchmarks/configs/matching/*.yaml" \
    --output benchmark_results/suites/matching

# Check metrics against the tolerances in benchmarks/baselines/<task>.yaml
uv run python -m benchmarks.runner \
    --config benchmarks/configs/ranking/criteo_deepfm.yaml \
    --check-baseline
```
