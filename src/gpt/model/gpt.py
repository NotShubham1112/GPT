"""Decoder-only GPT language model."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gpt.config import GPTConfig
from gpt.model.embeddings import TokenPositionEmbeddings
from gpt.model.transformer_block import TransformerBlock


class GPT(nn.Module):
    """Decoder-only GPT model producing next-token logits and optional loss.

    Token IDs have shape ``(batch_size, sequence_length)``. Logits have shape
    ``(batch_size, sequence_length, vocab_size)``. When targets are supplied,
    the model also returns the mean cross-entropy loss between each position's
    logits and the corresponding target token ID.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if not isinstance(config, GPTConfig):
            raise TypeError(f"config must be a GPTConfig, got {type(config).__name__}.")

        self.config = config
        self.embeddings = TokenPositionEmbeddings(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            embedding_dim=config.embedding_dim,
            dropout=config.dropout,
        )
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_layer_norm = nn.LayerNorm(config.embedding_dim)
        self.language_model_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)

    def _validate_targets(self, targets: Tensor, expected_shape: torch.Size) -> None:
        if not torch.is_tensor(targets):
            raise TypeError(f"targets must be a torch.Tensor, got {type(targets).__name__}.")
        if targets.dtype != torch.long:
            raise TypeError(f"targets must have dtype torch.long, got {targets.dtype}.")
        if targets.shape != expected_shape:
            raise ValueError(
                f"targets must have the same shape as token_ids {tuple(expected_shape)}, "
                f"got {tuple(targets.shape)}."
            )
        minimum = int(targets.min().item())
        maximum = int(targets.max().item())
        if minimum < 0 or maximum >= self.config.vocab_size:
            raise ValueError(
                f"Target token IDs must be in [0, {self.config.vocab_size - 1}], "
                f"got range [{minimum}, {maximum}]."
            )

    def forward(
        self, token_ids: Tensor, targets: Tensor | None = None
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return next-token logits, and optionally the cross-entropy loss."""
        hidden_states = self.embeddings(token_ids)
        for block in self.blocks:
            hidden_states = block(hidden_states)
        hidden_states = self.final_layer_norm(hidden_states)
        logits = self.language_model_head(hidden_states)

        if targets is None:
            return logits

        self._validate_targets(targets, token_ids.shape)
        loss = F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size),
            targets.reshape(-1),
        )
        return logits, loss
