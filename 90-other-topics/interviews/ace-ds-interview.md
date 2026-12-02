# Probability, Chap 5
### Redo exercises

| problem  | takeaway                                                  |
| -------- | --------------------------------------------------------- |
| 5.3      | hint: two step                                            |
| 5.8/5.16 | After two points, either game over or back to square one. |
| 5.9      | Bayes' Law                                                |
| 5.11     | Law of total probability                                  |
| 5.14     | Conditional space                                         |
| 5.17     | Be careful                                                |
| 5.18     | D.O.F.                                                    |
### Tricky exercises -- try before looking at hint
1. 5.10
> [! ]- hint
> find combinations of four endpoints.
2. 5.15
> [! ]- hint
> 1. The conditional space of `7 empty draws` is biased towards `not placed`. Namely, find $P(\text{placed}|\text{7 empty draws})$.
> 2. $EL=\text{8th draw has letter}, E7=\text{first seven draws empty}, L=\text{letter places}$. We are NOT asking for $P(EL|E7, L)$ coz $L$ is *not a known condition*. Instead, $$P(EL|E7)=P(EL, L|E7)=P(EL|L, E7)*P(L|E7).$$ First equal sign is obvious, second is definition of conditional prob.
3. 5.16 $\textemdash$ Markov chain solution
	1. states
		- $D$: deuce (tied)
		- $A$: player 1 has advantage (up by 1)
		- $B$: player 2 has advantage (down by 1)
		- $W$: player 1 wins the match (absorbing, $x_W=1$)
		- $L$: player 1 loses the match (absorbing, $x_L=0$)
	```mermaid
	flowchart LR
		B -->|q = .4| L["L — P1 loses"]
		B -->|p = .6| D["D — deuce"]
		D -->|q = .4| B["B — adv P2"]
		D -->|p = .6| A["A — adv P1"]
		A -->|q = .4| D
		A -->|p = .6| W["W — P1 wins"]
	```
	2. Let $x_D, x_A, x_B$ be the probability that player 1 eventually wins the match starting from each state. Conditioning on the next point: $$\begin{align*} x_A &= p \cdot 1 + q \cdot x_D \qquad \text{(win point → match won; lose it → deuce)} \\ x_B &= p \cdot x_D + q \cdot 0 \qquad \text{(win point → deuce; lose it → match lost)} \\ x_D &= p \cdot x_A + q \cdot x_B \qquad \text{(win point → } A\text{; lose it → } B\text{)} \end{align*}$$Then solve for $x_D$.
	3. Alternative: a two-step chain. Group the points into pairs. From deuce, one pair (block) has four equally-structured outcomes — row = winner of the 1st point, column = winner of the 2nd: $$
\begin{array}{c|cc}
 & \text{P1 wins 2nd} & \text{P2 wins 2nd} \\ \hline
\text{P1 wins 1st} & p^2 & pq \\
\text{P2 wins 1st} & pq & q^2
\end{array}$$ From the graph below, we have $x_D = 2pq*x_D + p^2*1$. 
```mermaid
flowchart LR
	D["D — deuce"] -->|"2pq = .48 — split, replay"| D
	D -->|"p² = .36"| W["W — P1 wins"]
	D -->|"q² = .16"| L["L — P1 loses"]
```
---
# Statistics, Chap 6
1. NHST (MIT 18.05, Lecture 17)
	1. $\text{Type I Error}$: reject $H_0$ when $H_0$ is true; i.e., false positive
	2. $\text{Type II Error}$: fail to reject $H_0$ when $H_A$ is true; i.e., false negative
	3. Significance level ($\alpha)$: probability of $\text{Type I Error}$, i.e., $P(\text{reject }H_0|H_0)$.
	4. Power: probability of rejecting $H_0$ due to real effect; i.e., true positive. 
		1. $P(\text{reject }H_0|H_A)=1-P(\text{fail to reject }H_0|H_A) = 1- P(\text{Type II error}) = 1-\beta$ . 
	5. Typical values: $1-\alpha=0.95$ and $1-\beta=0.8$.
	6. p-value: the likelihood of observed statistic $\bar{x}$ under $H_0\, \textemdash$ calculated, not predefined!
	7. ![[Pasted image 20261128114056.png|600]]
> [! ]- quiz: $p$ assumed in $H_0$ or observed $\hat{p}$ for $\sigma^2$?
> - *Depends on current distribution*: is it for rejection $H_0$ or power $H_A$? See Ace the DS interview, problems 6.15/6.19
2. $t$ test
	1. See and clean up [[t-test-and-t-distribution]]  #TODO 
3. multiple tests
	1. Discuss with Muse about [Class 20 in-class problems](https://openlearninglibrary.mit.edu/assets/courseware/v1/e423717919be9d4e6f00a1bf46a3604a/asset-v1:MITx+18.05r_10+2022_Summer+type@asset+block/pdf_mit18_05_s22_class20-problems-qa.pdf) => Board questions => Problem 1. Stop! #TODO 
### Revisit exercises

| problem     | takeaway                              |
| ----------- | ------------------------------------- |
| 6.3/6.7/6.8 | conceptual                            |
| 6.12/6.14   | sum of conditional expectations       |
| 6.15/6.19   | $p_{H_0}$ or $\hat{p}$ for $\sigma^2$ |
| 6.18        | $Z=\min(X, Y)$ and find $P(Z<z)$      |
| 6.24        | cute trick                            |
| 5.17        | Be careful                            |
| 5.18        | D.O.F.                                |
### Important exercises
- 6.9. when to use $z$-test or $t$-test
- 6.10. multiple tests

# Machine Learning
- When debugging model, always start with bias/variance analysis
	- 7.4. make model robust to outliers $\textemdash$ this is high variance, therefore regularization and robust model such as tree-based
	- 7.8. Logistic regression unsatisfactory $\textemdash$ LR is usually high bias, therefore add features or more powerful model such as SVM with kernel
- What is bias-variance trade-off?
	- bias is how well... associates with underfitting
	- variance is ... associates with overfitting
	- ideally we'd like both low, meaning correct inductive bias, proper model size...
- MSE is minimized by the conditional mean because squared error penalizes residuals linearly with distance when differentiated, whereas MAE is minimized by the conditional median because absolute error weights every point equally by sign (+1 or −1) regardless of distance.
	- Proof. $L(\hat{y})=\mathbf{E}[(Y-\hat{y})^2|X=x]$ then MLE on $\hat{y}$... #TODO 

| problem | about                                                    |
| ------- | -------------------------------------------------------- |
| 7.4     | Make model robust to outlier                             |
| 7.5     | Linear model: correlated predictors                      |
| 7.7     | Missing data. *baseline*                                 |
| 7.8     | Underperforming logistic regression                      |
| 7.11    | Gradient Boosting vs Random forest                       |
| 7.18    | Algorithm, loss func, model func, which convexity? #TODO |
| 7.19    | Gini impurity calculation                                |

