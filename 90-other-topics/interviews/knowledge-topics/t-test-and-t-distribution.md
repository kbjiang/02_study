# The t-test and the t-distribution — why not just plug s into the z-test?

Discussion worked through 2026-11-29. Question: for a t-test we assume the data (and hence the sample mean) are normal. So why not compute the sample variance and run the same old z-test with it?

Short answer: we *do* plug in the sample variance — but once we do, the reference distribution changes from normal to t. The t is the price of not knowing σ, itemised as heavier tails.
## 1. The z-statistic needs the true σ
With $X_i \sim N(\mu,\sigma^2)$:
$$
\bar X \sim N\left(\mu,\tfrac{\sigma^2}{n}\right), \qquad
Z=\frac{\bar X-\mu_0}{\sigma/\sqrt n}\sim N(0,1).
$$
Exact — but uncomputable when σ is unknown. Replacing σ by the sample standard deviation s gives
$$
T=\frac{\bar X-\mu_0}{s/\sqrt n},
$$
which is *not* standard normal in finite samples: the denominator is now random, and whenever a sample happens to underestimate σ, |T| is inflated. Using z cutoffs with s → p-values too small, intervals too narrow (two-sided 5%: n = 5 needs 2.776, not 1.96; n = 30 needs 2.045; large n, no practical difference).

## 2. Step by step: T ~ t_{n-1} is an identity, not an approximation

1. **Z** (above): the sample mean, standardised with the true σ. ~ N(0, 1).
2. **V**: the scaled sample variance has a known distribution: $V=(n-1)s^2/\sigma^2\sim \chi^2_{\,n-1}$. Degrees of freedom are n−1 because s² is built from deviations $X_i-\bar X$ that sum to zero — only n−1 are free.
3. **Independence**: for normal samples, $\bar X$ and s² are independent (special to the Gaussian: where the sample is centered says nothing about its spread). So Z ⊥ V.
4. **Define** Student's t with ν degrees of freedom as the ratio $T = Z\,/\sqrt{V/\nu}$ of an independent N(0,1) and
   $\sqrt{\chi^2_\nu/\nu}$. Substitute ν = n−1 and watch σ cancel:
$$
T=\frac{(\bar X-\mu)/(\sigma/\sqrt n)}{\sqrt{\dfrac{(n-1)s^2/\sigma^2}{n-1}}}
=\frac{(\bar X-\mu)/(\sigma/\sqrt n)}{s/\sigma}
=\frac{\bar X-\mu}{s/\sqrt n}.
$$
   The plug-in statistic *is* the ratio, by construction.
5. **Heavier tails**: condition on V and $T\mid V \sim N(0,\,(n-1)/V)$ — the t is a *mixture of normals with random variance*. Most samples give variance ≈ 1 (the usual bell); occasional small-s samples contribute a much wider normal, and those contributions pile up in the tails. s random in both directions, but the *underestimates* produce the extreme T values, so the damage is specifically in the tails.
6. **Healing**: by the LLN, V/(n−1) → 1 as n → ∞; s stops wobbling, the denominator freezes at 1, and t_{n−1} → N(0, 1).

## 3. Why define T as a ratio at all? The pivot requirement

The definition is reverse-engineered from a requirement: inference
needs a **pivot** — a statistic whose distribution is completely
known, depending on no unknown parameters, so cutoffs can be looked
up.

- Z is a perfect pivot but uncomputable (contains σ).
- The ratio is the algebraic device that gets σ out: σ appears in
  both Z and V in the same way and **cancels exactly**, leaving only
  computable quantities, while the distribution stays parameter-free
  (depends only on n−1). That distribution is named t_{n−1}.
- So: **the ratio trades an unknown constant (σ) for a known,
  heavier-tailed distribution.** Independence of $\bar X$ and s² is
  what makes the price knowable — which is why the construction is
  clean only under normality.
- With the pivot, everything else is inversion:
  $P(-t_{\alpha/2} \le T \le t_{\alpha/2}) = 1-\alpha$ for all μ, σ
  rearranges into the CI $\bar X \pm t_{\alpha/2}\, s/\sqrt n$ —
  the z-interval with s for σ and the t-cutoff for 1.96; both
  substitutions are the same payment.
- History: Gosset ("Student", 1908), working with tiny samples at
  Guinness, where z-cutoffs with estimated σ were overconfident.

## 4. The two pieces, and the 1/(n−1)

Mental picture: **standardised sample mean ÷ standardised sample
spread** — two independent, parameter-free pieces of the same sample;
computable as a ratio precisely because σ appears in both and
cancels.

- Denominator is $\sqrt{V/(n-1)}$, not V: V lives in variance units
  ($s^2/\sigma^2$); the square root puts it in SD units, and indeed
  $\sqrt{V/(n-1)} = s/\sigma$ exactly.
- The $1/(n-1)$: a chi-square's mean equals its df, E[V] = n−1, so
  dividing by n−1 normalises E[V/(n−1)] = 1 — the denominator stands
  in for "1, plus noise", centred at the true ratio instead of
  growing with n.
- Same n−1 twice, same cause: one degree of freedom spent estimating
  μ from the sample leaves n−1 for the spread — in s² itself
  (Bessel's correction, making E[s²] = σ²) and as the chi-square's
  degrees of freedom in the t-ratio.

## References
1. [Understanding the chi-squared distribution](https://www.youtube.com/@EquitableEquations)
	1. **Significance testing for variance**. When drawing samples of size $n$ from a normal distribution with hypothesized variances $\sigma^2$, the sampling distribution of $(n-1)S^2/\sigma^2$ is $\chi^2(n-1)$, where $S^2$ is the sample variance.