# Lecture 1 Post-Training and RLHF Overview
## Notes
1. He's arguing that the focus is shifting from RLHF and human preference to comprehensive post-training.
2. RLHF, as opposed to classical RL ([timestamp](https://youtu.be/o6l6tJQgUg4?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y&t=1374))
	1. No environment -- prompts sampled from a dataset
		1. Therefore no transition dynamics--the change of state is deterministic, i.e., next token is guaranteed once chosen.
	2. Reward is **learned** from human preferences (a proxy)
		1. **Response-level** reward (bandit-style, not per-token)
3. Elicitation theory: base model defines the ceiling of capability, post-training tries to reach it. 

## References
1. 
## Miscs
#### Bandit-style reward
1. How It Compares Across Learning Paradigms

| **Paradigm**            | **Feedback Scope**                                              | **Horizon / State Transitions**                              | **Example**                                                               |
| :---------------------- | :-------------------------------------------------------------- | :----------------------------------------------------------- | :------------------------------------------------------------------------ |
| **Supervised Learning** | **Full feedback** (ground truth known for all classes/options)  | Single-step (static dataset)                                 | Image classification with labeled classes                                 |
| **Bandit-Style Reward** | **Partial feedback** (scalar reward only for the chosen action) | Single-step (immediate reward, no state transition)          | A/B testing headlines, contextual ad placement, outcome-based LLM RL      |
| **Full Multi-Step RL**  | **Partial + delayed feedback** (rewards tied to trajectories)   | Multi-step (actions alter future states and long-term value) | Robotics, board games, multi-turn tool-use agents with step-level critics |
2. Usage in LLM Post-Training & Agents
In modern LLM post-training (such as RLHF or RL with Verifiable Rewards), framing generation as a **contextual bandit** is a standard design choice:
* **Sequence-level attribution.** Rather than training a token-level value network (critic) to estimate intermediate advantages at every token step (as in standard PPO), a bandit formulation treats the prompt as the *context* and the entire generated completion as a single *action*.
* **Outcome-only scoring.** A reward model or verifier assigns one scalar score to the completed response, and that same advantage is broadcast across all tokens in the trajectory (used in algorithms like **RLOO** and **GRPO**).
* **Trade-off.** It eliminates the memory and instability of training a separate value/critic model, at the cost of coarser credit assignment—if a 500-token reasoning trace fails on token 490, the bandit-style reward penalizes the entire generation equally rather than isolating the specific mistake.

---
# Lecture 2 RLHF Foundations, IFT, Reward Modeling, Rejection Sampling 
## Notes
### IFT
1. Best practices
	1. Smaller batch sizes (comparing to pre-training)
	2. Prompt masking: system and user tokens are masked from the loss
		1. For multi-turn conversations, two strategies
			1. Final-turn only: mask everything except the last assistant response
			2. All assistant turns: mask only user/system tokens, train on every assistant response
	3. Learning rate: SFT typically uses a learning rate one to two orders of magnitude smaller than pretraining.
		1. Larger batches produce lower-variance gradient estimates, which in turn supports a higher learning rate without destabilizing training
### Reward model
1. The Bradley-Terry (BT) model 
	1. is a useful approximation, not a law of nature, i.e., other models work too.
	2. *It models the likelihood that a judge prefers $i$ over $j$ as* $$P(i>j)=\frac{p_i}{p_i+p_j}=p_{ij}.$$ Note that $p_i$ is an unbounded latent variable, not probability. Equivalently, the difference in scores $\beta_i - \beta_j$ is modeled as the log-odds of $i$ being 'better' than $j$. $$\log \dfrac{p_{ij}}{1-p_{ij}}=\beta_i - \beta_j \quad \rightarrow \quad  p_{ij}=\dfrac{e^{\beta_i}}{e^{\beta_i}+e^{\beta_j}}=\sigma(\beta_i - \beta_j).$$
	3. The loss function is just binary cross-entropy without the $(1-y)$ term--the labels are pre-sort into $(y_w, y_l)$.
	4. At inference time, a BT reward model outputs a single unbounded scalar $r(x,y)$ per completion. Consequently, two legitimate completions can receive very different scores — from genuine preference strength, spurious correlates the model absorbed (e.g. length or formatting bias), or out-of-distribution extrapolation — and a large score gap is not by itself evidence that one completion is much better; it is a prompt to inspect what the reward model is actually rewarding.	
		1. This is the opening for reward hacking: optimizing against the reward model (PPO, Best-of-N with large $N$) searches precisely for inputs where the model is confidently wrong, so proxy reward rises while true quality stalls or falls — which is why KL penalties, reward normalization, and held-out human evaluation are not optional extras but part of the method.
		2. Come back to this once RL is covered. `reward hacking is where reward modeling and RL actually meet, and it'll click properly once you've seen PPO optimize against a fixed RM and watched the KL term fight the reward term. The Gao et al. overoptimization curve is the picture to come back to.` #TODO 
	5. Training and code #TODO 
		1. `loss = -F.logsigmoid(rewards_chosen - rewards_rejected).mean()`
2. Output Reward model (ORM)
	1. Per-token correctness. Similar to value functions in RL.
3. Process reward model (PRM)
	1. Reasoning step correctness
4. Comparison
	- **RM:** “How good is this whole answer?” — scalar value
	- **ORM:** “Is this response on track to be correct?” — outcome signal trained across completion tokens
		- **Value Function:** “How much reward remains from here?” — baseline for RL advantages
		- 'correct' means '*verifiable*', which is required by ORM/PRM, but not RM.
	- **PRM:** “Are the reasoning steps sound?” — per-step scores
5. Generative reward modeling: LLM-as-a-judge (skipped)
### Rejection sampling
1. Algorithm
	1. Sample $k$ responses $y_1, \dots, y_k \sim \pi_{\text{SFT}}(\cdot \mid x)$
	2. Score each with reward model $r(x, y_i)$
	3. Keep the best (or those above a threshold); fine-tune on them
	4. Optionally iterate: new model becomes the sampler
2. Why it works
	- Implicitly optimizes the KL-regularized RLHF objective $\max_\pi \mathbb{E}[r(x,y)] - \beta \, \text{KL}(\pi \,\|\, \pi_{\text{ref}})$ without policy gradients — selecting high-reward samples and imitating them sharpens $\pi$ toward high-reward regions
	- Larger $k$ ≈ smaller effective $\beta$ (stronger optimization, more compute)
3. Trade-offs
	- ✅ Simple, stable, no RL infrastructure; uses RM directly
	- ❌ Mode-seeking: bounded by SFT model's support, loses diversity
	- ❌ Compute scales with $k$; RM errors get amplified (reward hacking)
	- ❌ No exploration beyond what SFT already produces
4. When to use vs PPO/GRPO
	- First thing to try; strong baseline, cheap to run
	- Move to PPO/GRPO when you need exploration beyond SFT support or finer-grained (token/step-level) credit assignment
5. **Same objective:** BoN and PPO both maximize reward under a KL budget from πref\pi_{\text{ref}}πref​ — BoN by selection at inference, PPO by training.
- **BoN frontier:** as NNN grows, BoN traces the best reward-vs-KL curve pure sampling can reach; it's the null hypothesis.
- **PPO must beat it:** training only adds value if the PPO policy reaches reward/KL points above the BoN frontier — generalizing to good responses it would rarely sample.
- **Matched compute:** BoN pays NNN samples per query forever; PPO pays upfront. If PPO doesn't beat BoN at equal total compute, the RL bought nothing.
## References
1. The Bradley-Terry model. [Lecture 24 of stats200](https://web.stanford.edu/class/stats200/Lecture24.pdf)

---
# Lecture 3 Understanding Policy Gradient Algorithms for RL on LLMs
## Notes
### RLHF vs Classical RL
1. RLHF is way more controlled than classical RL--the reward from an "environment" is designed instead of acting in it.
2. sequence-level reward vs every step
3. LM as episodic MDPs table #TODO 
### Policy gradient
1. Desired update: direction × verdict
	1. $\nabla_\theta \log \pi_\theta(a_t|s_t)$ is a direction in parameter space: "the way to make this action more likely." It has no opinion about whether that's good. 
	2. $\Psi_t$​ is the signed weight: positive → move along that direction (reinforce), negative → move opposite (suppress), and $∣\Psi_t|​$ says how hard to push.
	3. High level summary on slide 90
2. noisy gradient from batch of rollouts
3. The policy gradient theorem slide 34. Every algo is an instantiation with a specific choice of psi and regularization.
	1. The Schulman table.
4. The baseline problem
	1. The gradient is high variance because the raw return mixes the quality of the action with the qualit of the state. A good action in a bad state and a bad action in a good state can produce similar returns. 
	2. A good baseline reduces gradient variance and makes the signal more useful.

### KL 
1. KL divergence is not required for RLVR? #TODO 
2. $\pi_{\theta_{\text{old}}}$ vs $\pi_{ref}$: at the beginning of a batch vs a run.

> All algorithms in this lecture are **on-policy**.
### REINFORCE and RLOO
1. vanilla policy gradient
	1. sensitive to step size.
2. state average as baseline
3. per sequence?

### PPO
1. per token, how? GAE?
2. PPO is full of places where it deliberately accepts some bias to cut variance:
	- **Baseline/value function:** using learned V(s)V(s)V(s) instead of true expected return introduces bias (V is wrong), but massively reduces gradient variance.
	- **GAE's λ\lambdaλ:** λ<1\lambda < 1λ<1 biases the advantage estimate toward the value function's opinion in exchange for lower variance than Monte Carlo.
	- **Clipping:** biases the objective (it's no longer the true policy gradient once clipped) in exchange for bounded, stable updates.
	- **Per-token importance ratios:** approximate the trajectory-level ratio — biased, but variance stays manageable.
#### Importance sampling in PPO #importance-sampling
- $\pi_{\text{old}}$ generates all trajectories in the batch; after the first gradient step $\theta$ has moved, so the batch no longer comes from the current $\pi_\theta$, i.e., off-policy.
	- The *same* sampled token $a_t$ in the *same* context $s_t$  are used throughout current batch.
- Two options to stay on-policy: 
	- resample after every step (pure on-policy, wasteful — rollouts are the expensive part), 
	- or reuse the batch for several epochs with a correction. Importance sampling is that correction: $$\mathbb{E}_{a \sim \pi_\theta}[f(a)] = \mathbb{E}_{a \sim \pi_{\text{old}}}[\rho(a) f(a)], \qquad \rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$$
- Relation to speculative decoding, see [[02_study/01-Course-study/stanford-cs336/notes#Lecture 10 inference|notes]]: 
	- same family — sample from a tractable distribution, correct toward the target. Speculative decoding corrects the samples (accept/reject, output distribution exactly $p$); importance sampling corrects their weights (exact in expectation, approximate in any finite batch).
- *Why the approximation degrades even though ratios are exact:* the estimate $\frac{1}{N}\sum_i \rho_i f_i$ concentrates as $\pi_\theta$ drifts from $\pi_{\text{old}}$ — most samples get $\rho \approx 0$ and contribute nothing, a few carry huge $\rho$ and dominate. Unbiased in expectation, but variance explodes; effective batch size collapses. 
	- *Example:* $\pi_\theta$ puts 99.99% on token C, which $\pi_{\text{old}}$ samples 0.01% of the time. C likely never appears in the batch — no ratio fixes missing support. If it appears once, $\rho = 10{,}000$ and it single-handedly determines the gradient.
- Clipping $\rho$ trades a little bias for bounded variance — the same bias–variance bargain as the rest of PPO.
### PPO Clipping
- Importance ratio between new and data-collecting policy:
  $$\rho(\theta) = \frac{\pi_\theta(a \mid s)}{\pi_{\text{old}}(a \mid s)}$$
- Clipped surrogate objective (*not the gradient!*):
  $$L^{\text{CLIP}} = \min\big(\rho(\theta) A,\ \text{clip}(\rho(\theta), 1-\epsilon, 1+\epsilon) A\big)$$
- Clipping only stops moving *too far in the direction the advantage wants*; moving the wrong way is never clipped, so the corrective gradient always flows at full strength.

|                       | $\rho > 1+\epsilon$                            | $\rho < 1-\epsilon$                    |
| --------------------- | ---------------------------------------------- | -------------------------------------- |
| $A > 0$ (good action) | Capped — already boosted enough                | No cap — gradient pulls $\rho$ back up |
| $A < 0$ (bad action)  | No cap — gradient punishes, pushes $\rho$ down | Capped — already suppressed enough     |
- *Example:* $A > 0$ but $\rho < 1-\epsilon$ (good action became less likely). Then $\rho A < (1-\epsilon)A$, so the $\min$ picks the unclipped term, and gradient flows normally: $$\nabla_\theta (\rho A) = A \rho \nabla_\theta \log \pi_\theta(a \mid s)$$ pushing $\pi_\theta(a \mid s)$ back up.
- *Example:* $A > 0$ and $\rho > 1+\epsilon$: the $\min$ picks the clipped constant $(1+\epsilon)A$, gradient vanishes — no further reward for making the good action more likely on this batch.
- *Intuition:* PPO is conservative — it trusts the advantage estimate only near the policy that collected the data. Inside $[1-\epsilon, 1+\epsilon]$ it is ordinary policy gradient; outside, in the pushed direction, the objective goes flat. A cheap approximation to TRPO's KL trust region.
- *One-sided conservatism:* correction of undesired movement is uncapped and can be huge — $A < 0$ with $\rho \gg 1$ (bad action became much more likely) gives term $\rho A$ very negative with gradient magnitude $|A|\rho\,\|\nabla_\theta \log \pi_\theta\|$, unbounded by the objective. (The symmetric case $A > 0$, $\rho \to 0$ is self-limiting since $\rho$ multiplies the gradient.) In practice bounded by gradient-norm clipping and learning rate, not by PPO itself. Arguably the right asymmetry: reversing movement toward bad actions is the failure mode to fix fastest.
- *Bias–variance:* clipping biases the objective (no longer the true policy gradient once clipped) in exchange for bounded, stable updates — same bargain as the learned baseline $V(s)$, GAE's $\lambda < 1$, and per-token importance ratios. PPO consistently chooses the biased-but-stable estimator over the unbiased-but-noisy one.
- *Terminology:* gradients are vectors and don't have signs; say "the surrogate is increasing in $\rho$, so its gradient pushes $\log \pi_\theta(a \mid s)$ up," with the advantage weighting the score-function direction $\nabla_\theta \log \pi_\theta(a \mid s)$.
  - "Increasing in $\rho$" means treating $L$ as a function of the single number $\rho$ (holding $A$ fixed), larger $\rho$ gives larger $L$, i.e. $\partial L / \partial \rho > 0$.
  - *Example:* unclipped region, $L = \rho A$ with $A > 0$, so $\partial L / \partial \rho = A > 0$ — gradient ascent moves $\theta$ to increase $\rho$, i.e. increase $\log \pi_\theta(a \mid s)$.
  - *Example:* clipped region, $A > 0$, $\rho > 1+\epsilon$, where $L = (1+\epsilon)A$ is constant in $\rho$, so $\partial L / \partial \rho = 0$ — no incentive to push $\rho$ further.

### GRPO
1. drops the value function (critic) from PPO
2. similarity to RLOO?
	1. table on slide 85
3. why natural fit for RLVR with clear verification signals and higher variance rewards (e.g. 0 or 1 for correctness) ?
4. per token, how?
5. table on slide 84
6. The complete GRPO algorithm
> [! ]- reveal
> ```text
> Algorithm: GRPO
> 
> Input: initial model π_θ, reward function R, questions D
> 
> 1:  π_θ ← π_θ_init                        # Start with base model
> 
> 2:  for step = 1 to n_grpo_steps:          # Main training loop
> 3:      Sample batch of questions D_b
> 4:      π_θ_old ← π_θ                      # Snapshot current model
> 5:      
> 6:      # Sample G outputs per question
> 7:      for each question q in D_b:
> 8:          Sample {o^(1), ..., o^(G)} from π_θ_old
> 9:          Compute rewards {r^(1), ..., r^(G)}
> 10:         Compute advantages A^(i) via group normalization
> 11:     
> 12:     # Take multiple gradient steps on same rollouts (off-policy)
> 13:     for train_step = 1 to n_train_steps_per_rollout_batch:
> 14:         Update π_θ by maximizing GRPO-Clip objective
> 15:     
> 16: Output: trained π_θ
> ```
## MISC
### Baseline and Variance in Policy Gradients
- Policy gradient estimator, where $\Psi_t$ scores how good the outcome following $a_t$ was (return, advantage, etc.):
  $$\hat{g} = \Psi_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$
- Subtracting a baseline $b(s_t)$ does not bias the gradient:
  $$\mathbb{E}_{a \sim \pi}[b(s) \nabla_\theta \log \pi_\theta(a \mid s)] = b(s) \nabla_\theta \sum_a \pi_\theta(a \mid s) = b(s) \nabla_\theta 1 = 0$$
- It reduces $\text{Var}(\hat{g})$ — variance of the single-sample gradient estimate, not of the reward. A large constant offset in $\Psi_t$ carries no signal about which action is better, but multiplied by the random direction $\nabla \log \pi(a_t)$ it becomes large noise. Centering $\Psi_t$ removes this common mode.
- *Example:* actions A, B sampled 50/50, rewards 101 and 99, $\nabla \log \pi(A) = +u$, $\nabla \log \pi(B) = -u$. 
	- No baseline: samples give $+101u$ or $-99u$; expectation $+1u$ (correct, toward A) but swings of ~100 — noise ≈ signal only after ~10,000 samples.
	- Baseline $b = 100$: samples give $(101-100)u = +1u$ and $(99-100)(-u) = +1u$; same expectation, no common-mode swing.
- Practical baseline: $V(s) = \mathbb{E}[\Psi \mid s]$, giving the advantage:
  $$A(s,a) = Q(s,a) - V(s)$$
- RLOO/GRPO use group means as the baseline instead of a learned $V$.
- *Connection to Bradley–Terry:* only score differences matter there, $\sigma(r_c - r_r)$ being invariant to adding a constant; only deviations from baseline matter here. In both, the absolute level is irrelevant and removing the common mode is free signal-to-noise.
## References
1. GRPO post from [Han's Generative AI Quest](https://bearbearyu1223.github.io/posts/cs336-reinforcement-learning-for-language-model/#the-objective-maximize-expected-return)--very accessible, good compliment to Lambert.