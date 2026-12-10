## Why $n-1$: Bessel's correction
**Claim.** For i.i.d. draws $x_1, \dots, x_n$ from a population with mean $\mu$ and variance $\sigma^2$:
$$E[s^2]=E\left[\sum_{i=1}^{n} (x_i - \bar{x})^2\right] = (n-1)\sigma^2.$$
1. Namely, $s^2/(n-1)$ is *an unbiased estimator* of $\sigma^2$.
2. *Follow the random variables!*

> [! ]- proof
> **Step 1 — split each deviation at $\mu$.** Write $x_i - \bar{x} = (x_i - \mu) - (\bar{x} - \mu)$. Expanding the squared sum, the cross-term collapses because $\sum (x_i - \mu) = n(\bar{x} - \mu)$, leaving:
> $$\sum_{i=1}^{n} (x_i - \bar{x})^2 = \sum_{i=1}^{n} (x_i - \mu)^2 - n(\bar{x} - \mu)^2$$
> **Step 2 — take expectations.**
> - $E\left[\sum (x_i - \mu)^2\right] = n\sigma^2$, since each draw deviates from $\mu$ by $\sigma^2$ on average.
> - $\bar{x}$ fluctuates around $\mu$ with variance $\sigma^2 / n$ (averaging $n$ independent draws shrinks variance by $n$), so $E\left[n(\bar{x} - \mu)^2\right] = n \cdot \dfrac{\sigma^2}{n} = \sigma^2$.
> Subtracting: $n\sigma^2 - \sigma^2 = (n-1)\sigma^2$. $\blacksquare$
**Conclusion.** The unbiased estimator of the population variance is
$$s^2 = \frac{1}{n-1}\sum_{i=1}^{n} (x_i - \bar{x})^2, \qquad E[s^2] = \sigma^2$$
Dividing by $n$ underestimates $\sigma^2$ by a factor of $(n-1)/n$: using $\bar{x}$ in place of $\mu$ costs exactly one $\sigma^2$ — one degree of freedom spent estimating the mean.

**Notes.**
- Unbiased $\neq$ exact: $s^2$ from any single sample still misses $\sigma^2$; the misses average to zero over repeated sampling.
- $s = \sqrt{s^2}$ is *not* unbiased for $\sigma$ (square root does not preserve expectation).
	- Namely, $E[\sqrt{X}]\le\sqrt{E[X]}.$
- Dividing by $n$ gives the Gaussian maximum-likelihood estimator: biased, slightly lower MSE.
- Library defaults differ: pandas `.var()` / `.std()` use `ddof=1`; NumPy uses `ddof=0`. Denominator is $N - \text{ddof}$.
- At large $n$ the factor $(n-1)/n \approx 1$ and the choice stops mattering numerically; the framing (describe this data vs estimate a population) is what decides at small $n$.