"""Validated architecture configurations for GPT models."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _validate_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


@dataclass(frozen=True)
class GPTConfig:
    """Architecture hyperparameters for the original educational GPT model.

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


@dataclass(frozen=True)
class GPT2Config:
    """Configuration for GPT-2-style decoder-only Transformer models.

    Defaults match GPT-2 small (124M): 12 layers, 12 heads, hidden width 768,
    context length 1024, and the 50,257-token GPT-2 vocabulary. Smaller values
    may be supplied for unit tests and controlled experiments.

    GPT-2 uses separate embedding, attention, and residual dropout rates. Its
    LayerNorm epsilon is 1e-5 and its GELU activation is the tanh-approximated
    `gelu_new` variant.
    """

    vocab_size: int = 50_257
    context_length: int = 1_024
    embedding_dim: int = 768
    num_heads: int = 12
    num_layers: int = 12
    expansion_factor: int = 4
    embedding_dropout: float = 0.1
    residual_dropout: float = 0.1
    attention_dropout: float = 0.1
    layer_norm_epsilon: float = 1e-5
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        integer_fields = (
            "vocab_size",
            "context_length",
            "embedding_dim",
            "num_heads",
            "num_layers",
            "expansion_factor",
        )
        for name in integer_fields:
            _validate_positive_int(name, getattr(self, name))
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")

        for name in ("embedding_dropout", "residual_dropout", "attention_dropout"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number in [0, 1), got {value!r}.")
            if not math.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1), got {value!r}.")

        for name in ("layer_norm_epsilon", "initializer_range"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}.")

    @property
    def head_dim(self) -> int:
        """Return the width of each attention head."""
        return self.embedding_dim // self.num_heads

    @property
    def mlp_dim(self) -> int:
        """Return the inner width of the feed-forward network."""
        return self.embedding_dim * self.expansion_factor
