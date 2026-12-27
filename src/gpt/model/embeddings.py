"""Token and learned positional embeddings for the GPT model."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class TokenPositionEmbeddings(nn.Module):
    """Combine token embeddings with learned position embeddings.

    Input token IDs have shape ``(batch_size, sequence_length)`` and dtype
    ``torch.long``. Output hidden states have shape
    ``(batch_size, sequence_length, embedding_dim)``.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("vocab_size", vocab_size),
            ("context_length", context_length),
            ("embedding_dim", embedding_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise ValueError(f"dropout must be a number in [0, 1), got {dropout!r}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embedding_dim = embedding_dim
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(context_length, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Embed token IDs into hidden states with learned position information."""
        if not torch.is_tensor(token_ids):
            raise TypeError(f"token_ids must be a torch.Tensor, got {type(token_ids).__name__}.")
        if token_ids.dtype != torch.long:
            raise TypeError(f"token_ids must have dtype torch.long, got {token_ids.dtype}.")
        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape (batch_size, sequence_length), "
                f"got {tuple(token_ids.shape)}."
            )

        batch_size, sequence_length = token_ids.shape
        if batch_size == 0:
            raise ValueError("batch_size must be greater than zero.")
        if sequence_length == 0:
            raise ValueError("sequence_length must be greater than zero.")
        if sequence_length > self.context_length:
            raise ValueError(
                f"sequence_length {sequence_length} exceeds context_length {self.context_length}."
            )

        minimum = int(token_ids.min().item())
        maximum = int(token_ids.max().item())
        if minimum < 0 or maximum >= self.vocab_size:
            raise ValueError(
                f"Token IDs must be in [0, {self.vocab_size - 1}], "
                f"got range [{minimum}, {maximum}]."
            )

        positions = torch.arange(sequence_length, device=token_ids.device)
        hidden_states = self.token_embedding(token_ids) + self.position_embedding(positions)
        return self.dropout(hidden_states)
