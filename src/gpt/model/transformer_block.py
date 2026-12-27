"""Pre-LayerNorm Transformer block for the decoder-only GPT model."""

from __future__ import annotations

from torch import Tensor, nn

from gpt.config import GPTConfig
from gpt.model.attention import MultiHeadAttention
from gpt.model.mlp import FeedForward


class TransformerBlock(nn.Module):
    """Apply causal self-attention and a feed-forward network with residual paths.

    Input and output hidden states have shape
    ``(batch_size, sequence_length, embedding_dim)``.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(config.embedding_dim)
        self.attention = MultiHeadAttention(
            embedding_dim=config.embedding_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
        )
        self.layer_norm_2 = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForward(
            embedding_dim=config.embedding_dim,
            dropout=config.dropout,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Run one pre-LayerNorm Transformer block."""
        hidden_states = hidden_states + self.attention(self.layer_norm_1(hidden_states))
        hidden_states = hidden_states + self.feed_forward(self.layer_norm_2(hidden_states))
        return hidden_states
