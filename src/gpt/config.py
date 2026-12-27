"""Validated configuration for the decoder-only GPT model."""

from __future__ import annotations

from dataclasses import dataclass


def _validate_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


@dataclass(frozen=True)
class GPTConfig:
    """Architecture hyperparameters for GPT.

    Attributes:
        vocab_size: Number of token IDs the model can embed and predict.
        context_length: Maximum number of positions in one forward pass.
        embedding_dim: Hidden width of token representations.
        num_heads: Number of attention heads; must divide embedding_dim.
        num_layers: Number of stacked Transformer blocks.
        dropout: Dropout probability inside attention and feed-forward layers.
    """

    vocab_size: int
    context_length: int
    embedding_dim: int
    num_heads: int
    num_layers: int
    dropout: float = 0.0

    def __post_init__(self) -> None:
        for name in ("vocab_size", "context_length", "embedding_dim", "num_heads", "num_layers"):
            _validate_positive_int(name, getattr(self, name))
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise ValueError(f"dropout must be a number in [0, 1), got {self.dropout!r}.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout!r}.")

    @property
    def head_dim(self) -> int:
        """Return the width of each attention head."""
        return self.embedding_dim // self.num_heads
