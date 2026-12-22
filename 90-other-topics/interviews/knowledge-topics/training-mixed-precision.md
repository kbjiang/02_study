## Mixed Precision (FP32 weights + BF16 autocast)

- **FP32:** 4 bytes/param (1 sign, 8 exponent, 23 mantissa bits).
- **BF16:** 2 bytes/param (1 sign, 8 exponent, 7 mantissa bits) — same range as FP32, coarser precision, no loss scaling needed (unlike FP16).
- **Setup:** master weights stored FP32; forward/backward compute in BF16 via CUDA autocast. Matmul accumulation, softmax, layernorm, and loss stay FP32.
- **Why:** weight updates are ~$10^{-4}$ of weight magnitude and would round to zero in BF16, stalling learning; activation/gradient errors are transient and dwarfed by minibatch noise.
- **"Activations"** = all intermediates saved for the backward pass (linear outputs, attention, residuals, nonlinear outputs), scaling with batch × sequence × hidden × layers. BF16 halves this memory and roughly doubles tensor-core matmul throughput.
- *Example:* a 1B model has 4 GB of FP32 weights; its activations for a given batch halve when stored in BF16 instead of FP32.

## Training VRAM (AdamW, mixed precision)

- **Rule: ~16 bytes/parameter before activations**
  - FP32 master weights: 4 B
  - FP32 gradients: 4 B
  - AdamW moments $m$, $v$ (FP32 each): 4 + 4 B
- *Example:* 1B params → 16 GB model + optimizer, plus activations.
- *Example:* 7B params → ~112 GB before activations, so full fine-tuning does not fit on one 80 GB H100 without sharding, offloading, or adapters (LoRA).
- **Activations** are the variable part: batch × sequence × hidden × layers, BF16 under autocast; reduced by activation checkpointing (recompute in backward) and FlashAttention (no materialized attention matrix).
- **Inference contrast:** weights only — 1B in BF16 = 2 GB, 7B = 14 GB. Training/inference gap ≈ 8×, mostly optimizer state.
- *Variants:* 8-bit Adam ≈ 10 B/param; pure BF16 training (no FP32 master) ≈ 12 B/param.

## `torch.amp.autocast`

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
    logits = model(input_ids)       # matmuls in BF16
    loss = loss_fn(logits, labels)  # loss in FP32
loss.backward()                     # outside the block
```

- Enables automatic mixed precision for ops inside the `with` block: matmuls/convolutions cast to BF16; softmax, layernorm, and loss kept in FP32.
- Backward goes **outside** the block: autocast records forward casts and applies the corresponding ones in backward automatically.