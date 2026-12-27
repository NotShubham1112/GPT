# GPT-2 architecture implementation

## Scope

The GPT-2 implementation is kept separate from the original educational character-token GPT.
It implements the decoder-only GPT-2 small architecture as a PyTorch model without loading
pretrained weights or replacing the existing training path.

The default `GPT2Config` corresponds to GPT-2 small:

| Parameter | Value |
| --- | ---: |
| Vocabulary | 50,257 |
| Context length | 1,024 |
| Transformer blocks | 12 |
| Attention heads | 12 |
| Hidden dimension | 768 |
| Per-head dimension | 64 |
| MLP dimension | 3,072 |
| Embedding dropout | 0.1 |
| Attention dropout | 0.1 |
| Residual dropout | 0.1 |
| LayerNorm epsilon | 1e-5 |
| Initialization standard deviation | 0.02 |

Smaller configurations are accepted for CPU unit tests and controlled experiments. Those
configurations are GPT-2-style variants, not the 124M reference architecture.

## Data flow

For an input token matrix with shape `(B, T)`:

1. Token embeddings `wte` and learned absolute position embeddings `wpe` are added.
2. Embedding dropout is applied.
3. The hidden states pass through 12 pre-LayerNorm blocks.
4. Each block applies causal multi-head self-attention and a position-wise MLP, each with a
   residual connection.
5. The final LayerNorm `ln_f` is applied.
6. The hidden states are projected to vocabulary logits through `lm_head`.

The output has shape `(B, T, 50_257)` for the default configuration.

## Attention

GPT-2 uses one combined linear projection for queries, keys, and values:

`c_attn: 768 -> 3 * 768`

The result is split into Q, K, and V, reshaped to 12 heads of width 64, and passed to
PyTorch's scaled dot-product attention with `is_causal=True`. This enforces the autoregressive
mask. Attention-probability dropout is applied only during training. The attended heads are
merged, passed through `c_proj`, and residual dropout is applied.

The original OpenAI implementation uses a Conv1D layer whose stored matrix uses the
opposite weight orientation from `torch.nn.Linear`. This implementation uses linear layers
for native PyTorch execution. A future pretrained GPT-2 checkpoint conversion must transpose
the corresponding Conv1D weights and map parameter names explicitly; direct state-dict loading
is not supported by this milestone.

## Transformer block and MLP

Each block uses:

`x = x + Attention(LN1(x))`

`x = x + MLP(LN2(x))`

The MLP expands the hidden dimension by four, applies GPT-2's `gelu_new` activation,

`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`

then projects back to width 768 and applies residual dropout.

LayerNorm uses epsilon `1e-5`. The model uses separate embedding, attention, and residual
dropout probabilities, each defaulting to 0.1.

## Initialization and tied weights

Linear and embedding weights are initialized from a zero-mean normal distribution with
standard deviation 0.02. Linear biases are zero, LayerNorm weights are one, and LayerNorm
biases are zero.

The attention output projection and MLP output projection in every block use the GPT-2
residual-scaled standard deviation:

`0.02 / sqrt(2 * number_of_layers)`

The language-model output projection has no independent parameters. Its weight is tied to
the token embedding matrix:

`lm_head.weight is wte.weight`

This tying is part of the parameter-count contract.

## Loss convention

When labels are passed, the model computes next-token prediction loss by shifting targets:

- model logits at positions `0 .. T-2`
- labels at positions `1 .. T-1`

Label value `-100` is ignored, consistent with PyTorch's cross-entropy convention. The model
returns the full, unshifted logits together with the scalar shifted loss.

## Parameter-count acceptance test

The default configuration must contain exactly **124,439,808 unique trainable parameters**.
The test calculates the count from the instantiated PyTorch model, so tied weights are
counted once. It also checks the shapes of the token/position embeddings, combined QKV
projection, and MLP expansion layer.

## Current limitations

- The model is newly initialized; no OpenAI GPT-2 pretrained weights are loaded.
- No GPT-2-specific optimizer/training/checkpoint CLI is implemented yet.
- Existing trainer, generation, and evaluation paths still target the original character GPT.
- State-dict conversion for OpenAI/Hugging Face GPT-2 checkpoints is not implemented.
- KV caching, generation-time cache reuse, weight quantization, and training optimizations
  are out of scope for this architecture milestone.

Do not describe the model as trained or as reproducing the original OpenAI training run.
