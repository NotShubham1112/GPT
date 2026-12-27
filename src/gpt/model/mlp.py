"""Position-wise feed-forward network for GPT Transformer blocks."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FeedForward(nn.Module):
    """Two-layer MLP applied independently to each sequence position.

    The hidden width is ``embedding_dim * expansion_factor``. Input and output
    hidden states have shape ``(batch_size, sequence_length, embedding_dim)``.
    """

    def __init__(
        self,
        *,
        embedding_dim: int,
        expansion_factor: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("embedding_dim", embedding_dim),
            ("expansion_factor", expansion_factor),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise ValueError(f"dropout must be a number in [0, 1), got {dropout!r}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")

        self.embedding_dim = embedding_dim
        self.hidden_dim = embedding_dim * expansion_factor
        self.input_projection = nn.Linear(embedding_dim, self.hidden_dim)
        self.activation = nn.GELU(approximate="tanh")
        self.output_projection = nn.Linear(self.hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Transform each position independently with an MLP."""
        if not torch.is_tensor(hidden_states):
            raise TypeError(
                f"hidden_states must be a torch.Tensor, got {type(hidden_states).__name__}."
            )
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.embedding_dim:
            raise ValueError(
                "hidden_states must have shape "
                f"(batch_size, sequence_length, {self.embedding_dim}), "
                f"got {tuple(hidden_states.shape)}."
            )
        return self.dropout(
            self.output_projection(self.activation(self.input_projection(hidden_states)))
        )
