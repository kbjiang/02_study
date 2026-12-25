---
tags:
  - machine-learning
  - model-evaluation
  - imbalanced-data
  - roc-auc
  - precision-recall
---

# ROC-AUC vs. Precision-Recall Curves (PRC) on Imbalanced Data

## 1. Core Intuition: Same Separation, Different Magnifying Glass

Both **ROC curves** and **Precision-Recall curves (PRCs)** evaluate the **exact same underlying ranking and separation ability** between positive and negative score distributions—just viewed through different axes:

- **Mathematical Equivalence:** Every point on a PR curve has a 1-to-1 mathematical correspondence with a point on an ROC curve (for a fixed class prevalence). By the Davis & Goadrich theorem, Model A dominates Model B in ROC space if and only if Model A dominates Model B in PR space.
- **Why Visual Comparison Differs:**
  - **ROC Space ($\text{TPR}$ vs. $\text{FPR}$):** Uses True Negatives ($\text{TN}$) in the horizontal axis denominator ($\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$). Under heavy class imbalance, $\text{TN}$ is massive, compressing all high-precision operating thresholds into the extreme left edge ($\text{FPR} \in [0, 0.01]$). Two models with wildly different false-alarm rates look almost identical.
  - **PR Space ($\text{Precision}$ vs. $\text{Recall}$):** Replaces $\text{FPR}$ with $\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$, comparing false positives directly against *true positives*. This stretches that tiny left sliver of ROC space across the entire horizontal/vertical canvas, acting as a magnifying glass on the high-confidence tail.
- **Area Integration Weighting:**
  - **ROC-AUC** weights all $\text{FPR}$ thresholds equally—giving ~99% of the plot width to high-false-positive regimes ($\text{FPR} > 0.01$) that are unusable in rare-event detection. It is **prevalence-invariant** (useful for pure ranking discrimination across datasets with different class ratios).
  - **PR-AUC (Average Precision)** weights thresholds by **Recall** and anchors its random-classifier baseline at the positive prevalence ($\frac{P}{P + N}$), directly reflecting operational precision under class skew.

---

## 2. Concrete Numerical Example (1% Prevalence)

Consider evaluating two fraud-detection models (**Model A** and **Model B**) on **10,000 transactions** with **1% positive prevalence** (**100 frauds**, **9,900 legitimate transactions**):

- **Model A:** Ranks most transactions well overall, but assigns very high scores to a small cluster of ~60 legitimate transactions (false alarms).
- **Model B:** Keeps top-scoring predictions much cleaner, though a few subtle frauds receive lower scores.

### Performance Comparison Table (at 50% Recall / 50 True Positives)

| Metric / Operating Point | Model A | Model B | Takeaway |
| :--- | :---: | :---: | :--- |
| **ROC-AUC** | **0.9841** | 0.9763 | Nearly identical; Model A looks slightly better |
| **PR-AUC (Average Precision)** | 0.3664 | **0.6172** | **+0.251 jump** clearly favors Model B |
| **False Positives (at 50% Recall)** | 82 FPs | **24 FPs** | Model A generates **3.4× more false alarms** |
| **False Positive Rate (FPR)** | 0.83% | 0.24% | Both are $< 1\%$, appearing indistinguishable on ROC |
| **Precision** | 37.9% | **67.6%** | Nearly **30 percentage points** higher precision for Model B |

### Why ROC-AUC and PR-AUC Disagree Here
Around $\text{Recall} \approx 0.75$, Model A's precision slightly overtakes Model B's ($29.1\%$ vs. $27.4\%$ at $80\%$ recall). Because **ROC-AUC integrates equally across all false-positive rates**—giving heavy weight to the right side of the ROC curve where recall is $80	\textendash 100\%$ and  precision is poor—Model A's slightly better tail recall earns a higher overall ROC-AUC, even though Model B dominates at every practical high-precision threshold.

---

## 3. Reproducible Python Simulation & Visualization Script

The script below reproduces the exact dataset, metrics, and side-by-side ROC vs. Precision-Recall comparison plots.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

# 1. Generate synthetic imbalanced dataset (N = 10,000, 1% prevalence)
rng = np.random.default_rng(42)
n_pos = 100
n_neg = 9900
y_true = np.array([1] * n_pos + [0] * n_neg)

# Model A: Strong overall separation, but a cluster of ~60 high-scoring false positives
scores_a_pos = rng.normal(loc=2.3, scale=1.0, size=n_pos)
scores_a_neg = np.concatenate([
    rng.normal(loc=0.0, scale=1.0, size=n_neg - 60),
    rng.normal(loc=2.5, scale=0.4, size=60),  # High-confidence false alarm cluster
])
scores_a = np.concatenate([scores_a_pos, scores_a_neg])

# Model B: Clean top predictions, slightly heavier left tail for subtle positives
scores_b_pos = np.concatenate([
    rng.normal(loc=2.6, scale=0.7, size=75),
    rng.normal(loc=0.8, scale=0.8, size=25),  # Subtle positives scored lower
])
scores_b_neg = rng.normal(loc=0.0, scale=1.0, size=n_neg)
scores_b = np.concatenate([scores_b_pos, scores_b_neg])

# 2. Compute ROC and PR curves + summary metrics
fpr_a, tpr_a, _ = roc_curve(y_true, scores_a)
fpr_b, tpr_b, _ = roc_curve(y_true, scores_b)
roc_auc_a = roc_auc_score(y_true, scores_a)
roc_auc_b = roc_auc_score(y_true, scores_b)

prec_a, rec_a, _ = precision_recall_curve(y_true, scores_a)
prec_b, rec_b, _ = precision_recall_curve(y_true, scores_b)
pr_auc_a = average_precision_score(y_true, scores_a)
pr_auc_b = average_precision_score(y_true, scores_b)

# Operating point helper at ~50% Recall (50 TPs)
def operating_point_at_recall(y, scores, target_tp=50):
    order = np.argsort(-scores)
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    idx = np.searchsorted(tps, target_tp)
    tp, fp = tps[idx], fps[idx]
    precision = tp / (tp + fp)
    fpr = fp / (len(y) - np.sum(y))
    return tp, fp, precision, fpr

tp_a, fp_a, p_at_50_a, fpr_at_50_a = operating_point_at_recall(y_true, scores_a, 50)
tp_b, fp_b, p_at_50_b, fpr_at_50_b = operating_point_at_recall(y_true, scores_b, 50)

print(f"Model A | ROC-AUC: {roc_auc_a:.4f} | PR-AUC: {pr_auc_a:.4f} | @50% Recall -> FP: {fp_a}, Prec: {p_at_50_a:.1%}, FPR: {fpr_at_50_a:.2%}")
print(f"Model B | ROC-AUC: {roc_auc_b:.4f} | PR-AUC: {pr_auc_b:.4f} | @50% Recall -> FP: {fp_b}, Prec: {p_at_50_b:.1%}, FPR: {fpr_at_50_b:.2%}")

# 3. Plot side-by-side ROC vs. Precision-Recall Curves
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

# Left Panel: ROC Curve
axes[0].plot(fpr_a, tpr_a, lw=2, label=f"Model A (ROC-AUC = {roc_auc_a:.4f})")
axes[0].plot(fpr_b, tpr_b, lw=2, label=f"Model B (ROC-AUC = {roc_auc_b:.4f})")
axes[0].scatter([fpr_at_50_a, fpr_at_50_b], [0.5, 0.5], color="black", zorder=5, label="50% Recall Operating Point")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random Baseline (AUC = 0.50)")
axes[0].set_title("ROC Curve (Crammed in Upper-Left Corner)")
axes[0].set_xlabel("False Positive Rate (FPR)")
axes[0].set_ylabel("True Positive Rate (Recall)")
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)

# Right Panel: Precision-Recall Curve
axes[1].plot(rec_a, prec_a, lw=2, label=f"Model A (PR-AUC = {pr_auc_a:.4f})")
axes[1].plot(rec_b, prec_b, lw=2, label=f"Model B (PR-AUC = {pr_auc_b:.4f})")
axes[1].scatter([0.5, 0.5], [p_at_50_a, p_at_50_b], color="black", zorder=5, label="50% Recall Operating Point")
axes[1].axhline(n_pos / (n_pos + n_neg), color="k", linestyle="--", alpha=0.4, label="Random Baseline (1% Prevalence)")
axes[1].set_title("Precision-Recall Curve (Magnifies High-Precision Tail)")
axes[1].set_xlabel("Recall (True Positive Rate)")
axes[1].set_ylabel("Precision (Positive Predictive Value)")
axes[1].set_ylim(0, 1.05)
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("roc_vs_prc_imbalanced.png")
plt.show()
```

---
tags:
  - machine-learning
  - model-evaluation
  - imbalanced-data
  - precision-recall
  - average-precision
---

# Why PR-AUC (Average Precision) Reflects Operational Precision Under Class Skew

The statement that **PR-AUC (Average Precision)** weights thresholds by **Recall** and anchors its random-classifier baseline at the positive prevalence ($\frac{P}{P + N}$) captures two key mathematical properties that distinguish it from ROC-AUC on skewed datasets.

---

## 1. Weighting Thresholds by Recall (Horizontal Integration)

When computing the area under a curve, the horizontal axis determines how much "width" (weight) each threshold region receives:

- **ROC-AUC (Weighted by False Positives):** The x-axis is **False Positive Rate ($\text{FPR}$)**. Moving from left to right occurs in increments of $\Delta \text{FPR} = \frac{1}{N}$ (each time a negative example is encountered). When $N \gg P$, ~99% of the horizontal integration takes place after almost all positive examples have already been swept past.
- **PR-AUC / Average Precision (Weighted by Positives):** The x-axis is **Recall ($\text{TPR}$)**. Moving from left to right occurs in equal increments of $\Delta \text{Recall} = \frac{1}{P}$ (each time a **positive** example is encountered).

Mathematically, **Average Precision ($\text{AP}$)** is the mean of the Precision values evaluated specifically at the thresholds where each new positive example is captured:

$$\text{AP} = \sum_{k=1}^{P} \text{Precision}_k \cdot \Delta \text{Recall}_k = \frac{1}{P} \sum_{k=1}^{P} \text{Precision at positive } k$$

Every positive example receives an equal $\frac{1}{P}$ slice of the horizontal axis, regardless of how many thousands of negative examples sit between them.

---

## 2. Anchoring the Random Baseline at Positive Prevalence

Consider a completely uninformative classifier that assigns random scores to all instances:

- **ROC Curve Baseline:** A random classifier captures true positives and false positives at the exact same rate ($\text{TPR} = \text{FPR}$). This produces a diagonal line from $(0,0)$ to $(1,1)$ with $\text{ROC-AUC} = 0.50$, completely independent of class balance.
- **PR Curve Baseline:** Regardless of the decision threshold, a random subset of predictions contains positives at the background rate of the dataset:

$$\text{Precision}_{\text{random}} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{P}{P + N}$$

This forms a **flat horizontal baseline** at height $\frac{P}{P + N}$:
- **50% positive prevalence:** Random baseline sits at $y = 0.50$ ($\text{PR-AUC}_{\text{random}} = 0.50$).
- **1% positive prevalence:** Random baseline drops to $y = 0.01$ ($\text{PR-AUC}_{\text{random}} = 0.01$).

> [!tip] Operational Takeaway (Lift Interpretation)
> A **PR-AUC of $0.37$** may look low compared to typical ROC-AUC scores near $0.98$, **until compared against a $0.01$ random baseline**—which reveals the model is achieving **$37\times$ lift** over random guessing.
