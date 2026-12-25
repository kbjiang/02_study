# Downsampling and Upweighting the Majority Class

*Source: Google ML Crash Course — [Class-imbalanced datasets](https://developers.google.com/machine-learning/crash-course/overfitting/imbalanced-datasets)*

## The problem

- **Class-imbalanced dataset**: one label (majority class) is far more common than the other (minority class). Real-world default: fraud < 0.1% of transactions, rare-disease positives < 0.01%.
- The difficulty is batch composition: with 99% majority / 1% minority, a batch of 20 usually contains **zero** minority examples; a batch of 100 contains ~1 on average. Gradients carry almost no signal about the minority class.

## The framing (the part worth stealing)

Training must learn two things:

1. **What each class looks like** — which feature values correspond to which class.
2. **How common each class is** — the true class distribution (prior).

Standard training conflates the two goals. This technique separates them.

## The technique

1. **Downsample the majority class** by factor $k$: train on a disproportionately low percentage of majority examples, artificially rebalancing the dataset.
   - Example: 99%/1% downsampled by $k = 25$ becomes 80% majority / 20% minority. Every batch now contains enough minority examples to train properly.
2. **Upweight the downsampled class** by the same factor $k$: multiply the loss on each surviving majority example by $k$.
   - Downsampling alone introduces **prediction bias** — the model sees an artificial world where classes are more balanced than reality. Upweighting corrects it: a majority-class error counts as $k$ errors.

## Why it works

- In expectation, downsample-by-$k$ + upweight-by-$k$ yields the **same loss** as training on the full data — each kept majority example stands in for $k$ examples. It is a variance/compute trick, not a different objective.
- Same family as **importance sampling**: sample from a convenient distribution, correct with weights.
- Benefits: model learns both the feature→label connection *and* the true class distribution; faster convergence (minority seen more often); less disk/compute — decisive at Google scale, where the majority class may be billions of examples you cannot train on anyway.

## Contrast with the common recipes

- **Upweight the minority class** (e.g. `class_weight='balanced'`): simpler, but batches still rarely contain minority examples, and it can increase prediction bias.
- **Oversampling / SMOTE**: fabricates minority examples by interpolating between real ones in feature space. Assumes the segment between two minority points stays in minority territory — often false in high dimensions, so synthesized points may lie in majority regions and teach a boundary that doesn't exist. Also badly distorts predicted probabilities unless recalibrated afterward.
- Downsample-and-upweight invents nothing: every training point is real, expected loss is exactly the full-data loss, calibration is preserved. The only cost is discarding majority information that is redundant almost by definition.

## Why it isn't better known

- It *is* standard practice inside industry (ads, T&S, fraud — anywhere negatives are effectively infinite), but as an unnamed implementation detail, not a named method with a canonical paper.
- The academic imbalanced-learning literature centres on small datasets where discarding majority examples feels wasteful, so it optimizes for keeping everything (SMOTE, ADASYN, cost-sensitive learning). Downsampling appears there as the naive baseline, usually *without* the upweighting correction — and plain downsampling does bias predictions, hence its mediocre reputation. The correction is what makes it principled, and it's the part that got dropped in transmission.
- In the abundant-majority regime, downsample-and-upweight should be the default: unbiased, no fabricated data, calibration preserved.

## Tuning

- The downsampling/upweighting factor $k$ is a hyperparameter: experiment with rebalancing ratios; ensure batches contain enough minority examples.

## Evaluation: do not downsample the test set

- The test set must reflect the **real distribution**, untouched:
  - **Threshold choice** depends on real prevalence. Precision at a given threshold is meaningless if positives are artificially 20% of the test set instead of 0.1% — the chosen operating point would be far too aggressive in production.
  - **Calibration** can only be checked against reality: if the model says 0.01, roughly 1% of those should be positive in the real stream.
  - **Metric honesty**: accuracy, precision, and PR-AUC all shift with prevalence. A downsampled test set reports numbers from a world that doesn't exist.
- Nuance: if the real test set contains too few positives to measure anything, evaluate on an enriched set for statistical power — but **reweight metrics back to real prevalence** before reporting or choosing a threshold. Same importance-weighting principle as training, in reverse: sample conveniently, correct with weights, report in the real distribution.
- One-liner: *engineer the training distribution; never engineer the evaluation distribution — or if you do, weight it back.*

## Interview hook (Google T&S, Dec 28)

- Jailbreak/abuse classifiers live in exactly this regime: rare positives, huge negative stream (Rui's round-1 script had imbalanced data).
- House answer for training under extreme imbalance: *downsample and upweight the majority, then choose the operating threshold on a representative held-out set* — training distribution is engineered, evaluation distribution stays real.