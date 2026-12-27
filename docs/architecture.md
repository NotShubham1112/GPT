# GPT Architecture

This document describes the decoder-only GPT model implemented in `src/gpt/model/`.
It covers the tensor shapes, equations, and design decisions for Milestone 2.

## Overview

The model maps a batch of token IDs to next-token logits over the vocabulary. It is a
GPT-2-inspired decoder-only Transformer using pre-LayerNorm blocks with causal
multi-head self-attention and position-wise feed-forward networks.

```text
token_ids (B, T)
  -> token embedding + learned position embedding + dropout
  -> N x Transformer block (pre-LayerNorm attention, pre-LayerNorm MLP)
  -> final LayerNorm
  -> linear language-model head
  -> logits (B, T, V)
```

`B` is batch size, `T` is sequence length, `C` is embedding dimension, `H` is the number
of attention heads, `D = C / H` is head dimension, `N` is the number of layers, and `V`
is vocabulary size.

## Configuration

`GPTConfig` in `src/gpt/config.py` validates all architecture hyperparameters before any
tensors are allocated:

| Field | Meaning | Constraint |
| --- | --- | --- |
| `vocab_size` | Number of token IDs | Positive integer |
| `context_length` | Maximum sequence length | Positive integer |
| `embedding_dim` | Hidden width `C` | Positive integer |
| `num_heads` | Attention heads `H` | Positive integer dividing `embedding_dim` |
| `num_layers` | Number of Transformer blocks `N` | Positive integer |
| `dropout` | Dropout probability | Number in `[0, 1)` |

Validation rejects booleans, non-integer dimensions, non-positive values, indivisible
embedding dimensions, and out-of-range dropout.

## Tensor shapes

| Tensor | Shape |
| --- | --- |
| Token IDs | `(B, T)` |
| Token embeddings | `(B, T, C)` |
| Position embeddings | `(T, C)` broadcast over the batch |
| Hidden states | `(B, T, C)` |
| Per-head queries, keys, values | `(B, H, T, D)` |
| Attention scores / weights | `(B, H, T, T)` |
| Feed-forward hidden states | `(B, T, 4C)` |
| Logits | `(B, T, V)` |
| Loss | scalar `()` |

## Token and position embeddings

`TokenPositionEmbeddings` learns a lookup table for both tokens and absolute positions.
For token ID `x_t` at position `t`:

```text
h_t = E_token[x_t] + E_position[t]
```

A shared dropout layer is applied to the sum. Inputs are validated to be two-dimensional
`torch.long` tensors, non-empty, within the context window, and within the vocabulary.

## Masked scaled dot-product attention

`scaled_dot_product_attention` implements attention explicitly:

```text
Scores = Q K^T / sqrt(D)
MaskedScores[i, j] = Scores[i, j] if j <= i else -inf
Attention = softmax(MaskedScores, dim=-1)
Output = Attention V
```

The causal mask is the lower-triangular part of a `(T, T)` matrix. Because future
positions receive `-inf` before the softmax, their attention weight is zero, so token
`i` can never attend to token `j > i`. This is the property that makes the model usable
for autoregressive next-token prediction.

## Multi-head causal self-attention

`MultiHeadAttention` projects hidden states into queries, keys, and values with three
separate learned linear layers of width `C`. Each projection is reshaped into
`(B, T, H, D)`, transposed to `(B, H, T, D)`, and passed through causal scaled
dot-product attention per head. Attention outputs are dropped out, concatenated back to
`(B, T, C)`, and projected by a final output linear layer:

```text
Q = X W_Q,  K = X W_K,  V = X W_V
head_h = attention(Q_h, K_h, V_h)
MultiHead(X) = concat(head_1, ..., head_H) W_O
```

## Feed-forward network

`FeedForward` applies the same two-layer MLP to every position independently:

```text
FFN(x) = W_2 GELU(W_1 x + b_1) + b_2
```

The hidden width is `4C` (`expansion_factor = 4`) and the activation is GELU with the
tanh approximation. Dropout is applied after the second projection.

## Transformer block

`TransformerBlock` uses pre-LayerNorm residual connections:

```text
X = X + MultiHead(LayerNorm(X))
X = X + FFN(LayerNorm(X))
```

LayerNorm is applied before each sublayer rather than after the residual addition,
following the GPT-2 convention.

## Language-model head and loss

`GPT` stacks `N` Transformer blocks, applies a final LayerNorm, and projects to
vocabulary logits with a bias-free linear layer:

```text
Logits = LayerNorm(X_N) W_lm
```

When targets are supplied, the model returns the mean cross-entropy loss over all `B * T`
positions:

```text
L = (1 / (B * T)) * sum_{b,t} -log softmax(Logits[b, t])[targets[b, t]]
```

Targets must be `torch.long` tensors shaped `(B, T)` with IDs in `[0, V - 1]`. The caller
is responsible for supplying shifted targets, for example `inputs[1:]` predicts
`targets[:-1]` as produced by `create_next_token_batch`.

## Design decisions

| Decision | Choice | Rationale |
| --- | --- | --- |
| Normalization placement | Pre-LayerNorm | Matches GPT-2 and trains stably without warmup-sensitive post-LN behavior. |
| Position information | Learned absolute position embeddings | Simple, inspectable, and sufficient for a small fixed-context educational model. |
| Attention implementation | Explicit scores, mask, softmax, and value product | Keeps the causal mechanism visible for study and tests instead of hiding it inside fused kernels. |
| Q/K/V projections | Separate linear layers with bias | Readable code and direct correspondence to the equations. |
| MLP activation | GELU (tanh approximation) | GPT-2 convention. |
| MLP expansion | `4 * embedding_dim` | Standard Transformer ratio. |
| Dropout | After embedding sum, after attention weights, and after MLP output | Regularizes the residual stream without changing default deterministic behavior (`dropout=0.0`). |
| Weight tying | Token embedding and LM head are untied | Keeps parameter accounting and the model interface explicit for now; revisit as a documented experiment. |
| Initialization | PyTorch default initialization | No custom scheme yet; deterministic under a fixed seed. |
| KV cache | Not implemented | Generation arrives in Milestone 4; the current forward pass targets training and validation. |

## Validation and tests

Tests live in `tests/test_attention.py` and `tests/test_model.py` and cover:

- Attention output against an explicit reference computation.
- Causal masking: future changes do not affect earlier outputs at both the attention and
  full-model level, while non-causal attention does depend on future positions.
- Numerical stability with large attention logits.
- Shape and configuration validation, including context-window and vocabulary violations.
- Exact parameter count for a small reference configuration.
- Cross-entropy loss against a manual computation.
- Forward and backward passes on a tiny batch built from the tokenizer and batch sampler.
