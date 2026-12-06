---
title: "Training, Evaluating, and Tuning Ranking Models"
description: "CTR and ranking metrics (AUC, GAUC, and LogLoss), calibration after negative sampling, feature preprocessing, and one-epoch overfitting"
sidebar: {"label": "Ranking Models Guide"}
---

<a id="training-evaluating-and-tuning-ranking-models"></a>

Recommenders and advertising systems need a ranker that puts candidates in the right order. Auction-based advertising (for example, eCPM = pCTR × bid) and formulas that combine several objectives also need **unbiased, well-calibrated probabilities**. Four practical questions come up frequently when developing ranking models in Torch-RecHub.

---

## 1. What AUC, GAUC, and LogLoss measure [#_1-what-auc-gauc-and-logloss-measure]

Each metric covers a different aspect of ranking quality. Monitor all three from `torch_rechub.basic.metric` on your validation data:

| Metric | Measures | Direction | Interpretation and limitations |
| :--- | :--- | :---: | :--- |
| **ROC-AUC** | Probability of ranking a positive ahead of a negative across the full test set | Higher is better | Unchanged by strictly increasing linear or nonlinear transformations of scores. Includes differences in exposure across users. |
| **GAUC** | Weighted average of per-user AUC | Higher is better | Removes apparent global ranking gains that arise simply because active users click more often than infrequent users. |
| **LogLoss** | Cross-entropy between predicted probabilities and the observed Bernoulli outcomes | Lower is better | Sensitive to systematic probability shifts. Confident mistakes incur a large penalty. |

### 1. Why might a higher global AUC fail to improve online ranking? [#_1-why-might-a-higher-global-auc-fail-to-improve-online-ranking]

Global AUC pools impressions across users and compares positive–negative pairs. Suppose the model learns only that active user A has a higher average CTR (`0.3`) than infrequent user B (`0.02`). Assigning `0.3` to every candidate for A and `0.02` to every candidate for B can still produce a high global AUC, even though the model has learned nothing about which items to rank first for either user.

Use **group AUC (GAUC), a weighted average of per-user AUC**, to evaluate within-user ranking:

$$
\text{GAUC} = \frac{\sum_{u \in \mathcal{U}^*} w_u \cdot \text{AUC}_u}{\sum_{u \in \mathcal{U}^*} w_u}
$$

Here $$\mathcal{U}^*$$ is the set of test users with both positive and negative examples. By default, $$w_u$$ is the number of impressions for that user. Compute the metric using `gauc_score(y_true, y_pred, user_ids)`.

### 2. Why can LogLoss increase sharply when the ranking is unchanged? [#_2-why-can-logloss-increase-sharply-when-the-ranking-is-unchanged]

Consider a clicked impression (`y=1`) followed by an unclicked one (`y=0`):
- Predictions `[0.6, 0.4]` get the order right and give a mean LogLoss of `0.5108`.
- Predictions `[0.9, 0.1]` have the same order and AUC but reduce mean LogLoss to `0.1054`.
- An overfit model or one trained with uncorrected negative sampling might predict `[0.99, 0.90]`. The positive still ranks higher (perfect AUC), yet mean LogLoss increases to `1.1563`. Also monitor test `log_loss(y_true, y_pred)` when probabilities enter bids, charges, or products of multiple objective scores.

---

## 2. Downsampling negatives and correcting probabilities at serving time [#_2-downsampling-negatives-and-correcting-probabilities-at-serving-time]

Display-ad and feed logs can have a CTR of only a few clicks per thousand impressions. To reduce training time, it is common to retain every click and randomly keep unclicked impressions with probability $$w \in (0, 1)$$.

Let $$p$$ be the true CTR in the original population. After negatives are downsampled at rate $$w$$, the posterior probability $$q$$ learned on the sample systematically overestimates the population CTR. At serving time, apply **prior correction** to convert the model output $$q$$ back to the population probability $$p$$:

$$
p = \frac{q}{q + \frac{1 - q}{w}}
$$

:::warning[Calibration with in-batch negatives]
When `CTRTrainer` uses `in_batch_neg=True`, it creates synthetic negatives by permuting positives within a batch at a fixed ratio of `1 : in_batch_neg_ratio`. These negatives do not follow the real impression distribution. Use the scores to order candidates; to obtain CTR estimates, fit isotonic regression or Platt scaling on a held-out set of real impressions.
:::

---

## 3. Preprocessing tabular and sequence features [#_3-preprocessing-tabular-and-sequence-features]

1. **Split by time to prevent leakage.**
   A global random shuffle of evolving interaction logs can use a user's future purchase profile to predict a past click. Split into train, validation, and test windows by impression timestamp, and **`fit` the vocabularies (`vocabs`) and numerical scalers (`scaler`) on the training window only**.
2. **Transform heavy-tailed continuous features.**
   Transaction amounts and historical click counts often have power-law tails. Applying `MinMaxScaler` directly can squeeze 99% of ordinary examples into `[0, 0.001]`. First compress the range with $$\tilde{x} = \ln(1 + \max(0, x))$$, or use the log-squared bucketing common in the Criteo competition. You can feed the same field to the model as both a normalized `DenseFeature` and a bucketed `SparseFeature`.
3. **Filter rare IDs and map out-of-vocabulary values to zero.**
   An `item_id` or `user_id` seen only once or twice receives few gradient updates and can easily memorize label noise. Set a minimum training frequency, for example `min_freq = 5` or `10`, and map rarer IDs and unseen test IDs to `0`. Use `padding_idx=0` or a separate learned OOV bucket for cold-start representations.

---

## 4. Managing one-epoch overfitting [#_4-managing-one-epoch-overfitting]

Deep CTR models can exhibit a distinctive pattern: **validation AUC peaks in the first epoch. At the start of the second epoch, training loss drops abruptly, validation AUC falls, and LogLoss rises sharply.**

### Why it happens
Most parameters are in high-cardinality `SparseFeature` embedding tables with millions of rows. The MLP above them is much smaller and gets updates from every example. By the second pass, rare ID embeddings already carry positive or negative signals from their few observations in the first pass. The MLP can amplify these memorized signals more easily than it can learn feature interactions that generalize.

### Tuning options

1. **Regularize embeddings and dense layers separately.**
   Increasing the optimizer's global `weight_decay` indiscriminately can decay sparse rows absent from the current batch in standard `Adam` or slow learning in the MLP. Use the separate regularization settings in `CTRTrainer` to constrain embedding norms:
   ```python
   trainer = CTRTrainer(
       model,
       optimizer_params={"lr": 1e-3, "weight_decay": 0.0},
       regularization_params={
           "embedding_l2": 1e-5,  # Regularize high-cardinality embeddings; try values from 1e-6 to 1e-4.
           "dense_l2": 1e-6,
       },
       earlystop_patience=2,
       device="cuda:0",
   )
   ```
2. **Set `embed_dim` and the minimum category frequency.**
   On small and medium-sized datasets, use `embed_dim` values around `8 ~ 16` for high-cardinality IDs (or call `get_auto_embedding_dim`). Raise the minimum frequency to map more rare categories to OOV.
3. **Try a larger batch with learning-rate warmup or decay.**
   Ranking tasks often use a larger `batch_size`, for example `1024 ~ 4096`, to stabilize sparse gradient estimates. Use `StepLR` or `CosineAnnealingLR` to lower the learning rate after the first epoch.
