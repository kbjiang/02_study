# The Position-Wise Feed-Forward Network (FFN) in Transformers

The Position-Wise Feed-Forward Network (FFN) is a core component of the Transformer block, processing and transforming the features extracted by the multi-head attention layer. 

While the attention layer handles context-gathering (moving information *across* tokens), the feed-forward layer handles feature extraction and abstraction (deepening representations *within* each token).

---

## Core Functions of the FFN

### 1. Adding Non-Linearity and Capacity
The multi-head attention mechanism consists entirely of linear operations and weighted averages. The FFN introduces **non-linear activation functions (such as ReLU, GELU, or SwiGLU)** within each token's vector, giving the network the expressive power needed to learn highly complex relationships.

### 2. The "Key-Value" Memory Analogy
The FFN traditionally projects tokens from a lower dimension to a higher dimension before shrinking them back:
$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
* **The First Linear Layer ($W_1$):** Acts as a pattern detector. The expanded hidden dimension (typically $4 \times d_{\text{model}}$) represents thousands of distinct semantic concepts that fire when triggered by specific textual patterns.
* **The Second Linear Layer ($W_2$):** Acts as a value retriever. It synthesizes those activations back into the standard $d_{\text{model}}$ space, updating the token vector with new semantic meaning.

### 3. Separation of Concerns: Space vs. Time
* **Attention Layer (Inter-token):** Handles the sequence axis. It determines *where* to look by routing information between different positions in the sentence. *Global information aggregation*.
* **Feed-Forward Layer (Intra-token):** Handles the feature axis. It processes each token position completely independently and ==identically, translating context into abstract features==. *each token's representation*

---

## Comparison: Attention vs. Feed-Forward

| Feature | Multi-Head Attention Layer | Feed-Forward Layer |
| :--- | :--- | :--- |
| **Primary Role** | Context Aggregation | Feature Transformation & Abstraction |
| **Operation Axis** | Across tokens (Horizontal / Sequence) | Within a single token (Vertical / Channel) |
| **Token Interaction** | Dependent (Tokens look at each other) | Independent (Each token is processed in isolation) |
| **Dimensionality** | Keeps feature size at $d_{\text{model}}$ | Expands feature size (usually $4 \times d_{\text{model}}$) then shrinks it back |

---
## Softmax in Attention vs. Non-Linear Activations in FFNs #TODO 

Softmax isn't an element-wise activation that transforms feature representations like `ReLU` or `SwiGLU` in an FFN—it's a coupled, row-wise normalization that acts as a competitive routing gate.

Treating them as the same kind of "non-linearity" blurs two very different roles in a transformer block:

## 1. Element-Wise Activation (FFN) vs. Row-Wise Normalization (Attention)

* **FFN (`ReLU`, `GELU`, `SwiGLU`):** Applies a non-linear function independently to each coordinate $x_i$. This bends the feature space itself—creating piecewise linear regions or smooth gating along individual dimensions so the network can approximate arbitrary functions of a single token's representation.
* **Attention (`Softmax`):** Couples all tokens along the sequence axis via $\frac{e^{z_i}}{\sum_j e^{z_j}}$. It does **not** apply a non-linear transform to the value vectors $V$—the output is still a purely linear combination $\sum_j \alpha_j v_j$ of the values.

## 2. What Softmax Actually Contributes

* **Competitive selection (simplex projection):** Softmax maps raw similarity scores onto the probability simplex ($\alpha_j \ge 0$, $\sum \alpha_j = 1$). Instead of transforming features, it enforces a zero-sum competition across sequence positions so tokens fight for routing weight.
* **Input-dependent routing vs. basic non-linearity:** Even without softmax, $(QK^T)V$ isn't strictly a linear map in $X$—it's cubic (trilinear) in $X$ because $Q$, $K$, and $V$ all depend on $X$. What softmax adds isn't basic non-linearity from scratch, but **bounded, winner-take-most sparsity** across arbitrary sequence lengths.

## Summary

Transformers split labor across two distinct mechanisms:
1. **Attention routes** information across positions via normalized, competitive weights.
2. **The FFN transforms** that routed information element-wise at each position.
---
## Why FFN is Chosen for Mixture of Experts (MoE)

In modern MoE architectures (like Mixtral or DeepSeek), the standard dense FFN layer is replaced by a sparse MoE layer for several architectural reasons:

* **Token Independence:** Because the FFN processes every token completely in isolation, routing individual tokens to different experts is straightforward and highly parallelizable. Attention requires collective interaction across the entire sequence, making an "Attention-MoE" computationally expensive with severe communication bottlenecks.
* **Factual Knowledge Storage:** The FFN acts as the model's implicit memory lookup table where facts and world knowledge are stored. Implementing MoE allows the network to scale this knowledge base by creating specialized topic experts (e.g., math, coding, grammar) without changing the core mechanics of language processing, which reside in the attention layer.
* **Parameter Density:** FFN layers contain roughly **two-thirds (66%) of a dense Transformer's total parameters**. Converting the FFN into an MoE layer offers the highest return on investment, scaling total parameter capacity by 10x or 100x while keeping the active compute footprint per token small.
---
### 阿栗学长's [video](https://www.bilibili.com/video/BV1CaxX6HELW?t=231.4) 
1. FFN stores the facts in weights
	1. The inner product between $w_1, x$ and $w_2, h$.![[Pasted image 20261221210350.png|800]]
	2. similar concepts of Key and Value, except that they are trained/fixed in FFN, but they are context dependent in attention layers. In attention layers, $w_1$ is all keys and $w_2$ is all values, single $q$ in, single weighted $x$ out.![[Pasted image 20261221210531.png]]