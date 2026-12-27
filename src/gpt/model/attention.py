"""Causal scaled dot-product attention and multi-head self-attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    causal: bool = True,
) -> Tensor:
    """Compute scaled dot-product attention with an optional causal mask.

    All three inputs have shape ``(..., sequence_length, head_dim)``. The output
    has the same shape. With ``causal=True``, position ``i`` can attend only to
    positions ``j <= i``, so future tokens never influence earlier outputs.
    """
    if not (torch.is_tensor(query) and torch.is_tensor(key) and torch.is_tensor(value)):
        raise TypeError("query, key, and value must be torch.Tensor instances.")
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("query, key, and value must have the same shape.")
    if query.ndim < 2:
        raise ValueError("query, key, and value must have at least two dimensions.")
    if query.shape[-2] <= 0:
        raise ValueError("sequence_length must be greater than zero.")
    if query.shape[-1] <= 0:
        raise ValueError("head_dim must be greater than zero.")
    if not (query.is_floating_point() and key.is_floating_point() and value.is_floating_point()):
        raise TypeError("query, key, and value must have floating-point dtypes.")

    sequence_length = query.shape[-2]
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])

    if causal:
        causal_mask = torch.ones(
            (sequence_length, sequence_length), dtype=torch.bool, device=query.device
        ).tril()
        scores = scores.masked_fill(~causal_mask, float("-inf"))

    attention_weights = torch.softmax(scores, dim=-1)
    return torch.matmul(attention_weights, value)


class MultiHeadAttention(nn.Module):
    """Project hidden states into parallel causal attention heads and merge them.

    Input and output hidden states have shape
    ``(batch_size, sequence_length, embedding_dim)``. Intermediate query, key,
    and value tensors have shape
    ``(batch_size, num_heads, sequence_length, head_dim)``.
    """

    def __init__(self, *, embedding_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int):
            raise ValueError("embedding_dim must be a positive integer.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer.")
        if isinstance(num_heads, bool) or not isinstance(num_heads, int):
            raise ValueError("num_heads must be a positive integer.")
        if num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise ValueError(f"dropout must be a number in [0, 1), got {dropout!r}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query_projection = nn.Linear(embedding_dim, embedding_dim)
        self.key_projection = nn.Linear(embedding_dim, embedding_dim)
        self.value_projection = nn.Linear(embedding_dim, embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)
        self.attention_dropout = nn.Dropout(dropout)

    def _split_heads(self, projected: Tensor, batch_size: int, sequence_length: int) -> Tensor:
        # (B, T, C) -> (B, T, H, D) -> (B, H, T, D)
        return projected.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(
            1, 2
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply causal multi-head self-attention to hidden states."""
        if not torch.is_tensor(hidden_states):
            raise TypeError(
                f"hidden_states must be a torch.Tensor, got {type(hidden_states).__name__}."
            )
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape (batch_size, sequence_length, embedding_dim), "
                f"got {tuple(hidden_states.shape)}."
            )

        batch_size, sequence_length, embedding_dim = hidden_states.shape
        if embedding_dim != self.embedding_dim:
            raise ValueError(f"Expected embedding_dim {self.embedding_dim}, got {embedding_dim}.")
        if batch_size == 0:
            raise ValueError("batch_size must be greater than zero.")
        if sequence_length == 0:
            raise ValueError("sequence_length must be greater than zero.")

        query = self._split_heads(self.query_projection(hidden_states), batch_size, sequence_length)
        key = self._split_heads(self.key_projection(hidden_states), batch_size, sequence_length)
        value = self._split_heads(self.value_projection(hidden_states), batch_size, sequence_length)

        attended = scaled_dot_product_attention(query, key, value, causal=True)
        attended = self.attention_dropout(attended)

        # (B, H, T, D) -> (B, T, H, D) -> (B, T, C)
        merged = (
            attended.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, self.embedding_dim)
        )
        return self.output_projection(merged)
