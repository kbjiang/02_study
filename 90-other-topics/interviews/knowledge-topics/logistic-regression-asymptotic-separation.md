---
tags:
  - machine-learning
  - statistics
  - logistic-regression
  - optimization
  - regularization
---

# Asymptotic Boundary Behavior & Complete Separation in Logistic Regression

## 1. Asymptotic Efficiency (Sample Size $n \to \infty$)

Logistic regression's Maximum Likelihood Estimator (MLE) achieves the **Cramér-Rao Lower Bound (CRLB)** as $n \to \infty$. Among all consistent, asymptotically normal estimators, $\hat{\beta}$ has the smallest possible asymptotic variance, meaning no other asymptotically unbiased estimator can extract greater precision under the logistic model assumptions.

---

## 2. Asymptotic Distribution of Test Statistics

When comparing nested logistic regression models via the **Likelihood Ratio Test (LRT)**, the test statistic converges in distribution to a chi-squared random variable as $n \to \infty$:

$$-2 \ln(\Lambda) \xrightarrow{d} \chi^2_k$$

where $k$ is the difference in degrees of freedom between the full and reduced models.

---

## 3. Asymptotic Behavior of the Sigmoid Function

Separately from sample-size asymptotics, the logistic (sigmoid) function exhibits asymptotic boundary behavior as the linear predictor $z = x^T\beta$ approaches $\pm\infty$:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

- As $z \to +\infty$, $\sigma(z) \to 1$ asymptotically without ever reaching $1$.
- As $z \to -\infty$, $\sigma(z) \to 0$ asymptotically without ever reaching $0$.

---

## 4. Complete Separation & MLE Divergence

When a dataset is **linearly separable**, there exists a hyperplane $w^T x + b = 0$ that cleanly divides all positive examples ($y_i = 1$) from all negative examples ($y_i = 0$) with zero classification errors. In unregularized logistic regression, this triggers **complete separation**, causing the MLE $\hat{\beta}$ to diverge to $\pm\infty$.

### Mathematical Mechanism
Logistic regression estimates $\beta$ by maximizing the log-likelihood (equivalently minimizing binary cross-entropy):

$$\ell(\beta) = \sum_{i=1}^n \left[ y_i \ln(\sigma(\beta^T x_i)) + (1 - y_i) \ln(1 - \sigma(\beta^T x_i)) \right]$$

Suppose $\beta^*$ is a separating direction vector such that:
- $\beta^{*T} x_i > 0$ for all $y_i = 1$
- $\beta^{*T} x_i < 0$ for all $y_i = 0$

Scaling this vector by a positive constant $c > 0$ gives weights $c\beta^*$:
1. **Positive class ($y_i = 1$):** As $c \to \infty$, $c(\beta^{*T} x_i) \to +\infty$, so $\sigma(c\beta^{*T} x_i) \to 1$ and $\ln(\sigma(\cdot)) \to 0$.
2. **Negative class ($y_i = 0$):** As $c \to \infty$, $c(\beta^{*T} x_i) \to -\infty$, so $1 - \sigma(c\beta^{*T} x_i) \to 1$ and $\ln(1 - \sigma(\cdot)) \to 0$.

Because every term in $\ell(c\beta^*)$ approaches its theoretical upper bound of $0$ as $c \to \infty$, **no finite maximum exists**. Iterative solvers (e.g., Newton-Raphson, gradient descent) continually increase $\|\hat{\beta}\|$ until hitting numerical overflow or machine precision stopping criteria.

### Geometric Intuition
- **Boundary vs. Confidence:** The orientation of the hyperplane ($\beta^T x = 0$) sets the decision boundary. Scaling $\|\beta\|$ upward does not shift the boundary; it increases the steepness of the sigmoid transition across it.
- **Step-Function Limit:** Reaching exact probabilities ($p = 1$ and $p = 0$) requires morphing the smooth S-curve into a discontinuous step function, which only occurs in the limit $\|\beta\| \to \infty$.

### Practical Consequences Without Regularization
- **Exploding Standard Errors (Hauck-Donner Effect):** The asymptotic covariance matrix of $\hat{\beta}$ is $(X^T W X)^{-1}$, where $W = \operatorname{diag}(p_i(1 - p_i))$. As $p_i \to 0$ or $1$, $W \to 0$, making $X^T W X$ singular and causing standard errors to blow up to infinity.
- **Arbitrary Hyperplane Orientation:** Infinitely many separating hyperplanes can divide two linearly separable clusters. Unregularized MLE has no preference among them—any separating direction scaled to infinity achieves the same limiting log-likelihood of $0$.

---

## 5. How Regularization Resolves Divergence

Adding an $L_2$ (Ridge) or $L_1$ (LASSO) penalty introduces a strictly convex bowl around the origin that penalizes large parameter magnitudes:

$$\mathcal{L}_{\text{reg}}(\beta) = -\ell(\beta) + \lambda \|\beta\|_2^2$$

- **Trade-off Equilibrium:** While scaling $c \to \infty$ yields diminishing gains in log-likelihood (as $\ln(\sigma(c))$ flattens near $0$), the penalty term $\lambda c^2 \|\beta^*\|_2^2$ grows quadratically without bound.
- **Unique Finite Minimum:** Strict convexity guarantees a unique, finite global minimum $\hat{\beta}$, keeping predicted probabilities calibrated away from exact $0$s and $1$s.
- **Max-Margin Selection:** Under $L_2$ regularization, the optimizer naturally selects a separating hyperplane that maximizes the margin between classes (analogous to a Support Vector Machine).
