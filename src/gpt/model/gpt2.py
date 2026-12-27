"""GPT-2-compatible decoder-only Transformer language model."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gpt.config import GPT2Config


def gelu_new(hidden_states: Tensor) -> Tensor:
    """Apply GPT-2's tanh-approximated GELU activation (gelu_new)."""
    coefficient = math.sqrt(2.0 / math.pi)
    transformed = hidden_states + 0.044715 * hidden_states.pow(3)
    return 0.5 * hidden_states * (1.0 + torch.tanh(coefficient * transformed))


class GPT2Attention(nn.Module):
    """GPT-2 multi-head causal self-attention with one combined QKV projection."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.embedding_dim = config.embedding_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.c_attn = nn.Linear(config.embedding_dim, 3 * config.embedding_dim, bias=True)
        self.c_proj = nn.Linear(config.embedding_dim, config.embedding_dim, bias=True)
        self.attn_dropout = config.attention_dropout
        self.resid_dropout = nn.Dropout(config.residual_dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Return causal attention output with shape (batch, sequence, embedding)."""
        batch_size, sequence_length, _ = hidden_states.shape
        query, key, value = self.c_attn(hidden_states).split(self.embedding_dim, dim=2)

        query = query.view(batch_size, sequence_length, self.num_heads, self.head_dim)
        key = key.view(batch_size, sequence_length, self.num_heads, self.head_dim)
        value = value.view(batch_size, sequence_length, self.num_heads, self.head_dim)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = (
            attended.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, self.embedding_dim)
        )
        return self.resid_dropout(self.c_proj(attended))


class GPT2MLP(nn.Module):
    """GPT-2 position-wise feed-forward network using gelu_new."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.embedding_dim, config.mlp_dim, bias=True)
        self.c_proj = nn.Linear(config.mlp_dim, config.embedding_dim, bias=True)
        self.dropout = nn.Dropout(config.residual_dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply the GPT-2 feed-forward transformation."""
        hidden_states = self.c_fc(hidden_states)
        hidden_states = gelu_new(hidden_states)
        return self.dropout(self.c_proj(hidden_states))


class GPT2Block(nn.Module):
    """GPT-2 pre-LayerNorm block with attention and MLP residual paths."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(
            config.embedding_dim,
            eps=config.layer_norm_epsilon,
        )
        self.attn = GPT2Attention(config)
        self.ln_2 = nn.LayerNorm(
            config.embedding_dim,
            eps=config.layer_norm_epsilon,
        )
        self.mlp = GPT2MLP(config)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply pre-normalized causal attention and feed-forward residuals."""
        hidden_states = hidden_states + self.attn(self.ln_1(hidden_states))
        hidden_states = hidden_states + self.mlp(self.ln_2(hidden_states))
        return hidden_states


class GPT2LMHeadModel(nn.Module):
    """GPT-2 language model with tied token embeddings and output projection.

    Inputs have shape (batch_size, sequence_length). Logits have shape
    (batch_size, sequence_length, vocab_size). When labels are supplied,
    next-token cross entropy is calculated by comparing logits at positions
    0..T-2 with labels at positions 1..T-1. Label value -100 is ignored.
    """

    def __init__(self, config: GPT2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else GPT2Config()

        self.wte = nn.Embedding(self.config.vocab_size, self.config.embedding_dim)
        self.wpe = nn.Embedding(self.config.context_length, self.config.embedding_dim)
        self.drop = nn.Dropout(self.config.embedding_dropout)
        self.h = nn.ModuleList([GPT2Block(self.config) for _ in range(self.config.num_layers)])
        self.ln_f = nn.LayerNorm(
            self.config.embedding_dim,
            eps=self.config.layer_norm_epsilon,
        )
        self.lm_head = nn.Linear(
            self.config.embedding_dim,
            self.config.vocab_size,
            bias=False,
        )

        self.apply(self._init_weights)
        self._init_residual_projections()
        # Tying after initialization avoids initializing the shared parameter twice.
        self.lm_head.weight = self.wte.weight

    def _init_weights(self, module: nn.Module) -> None:
        """Apply GPT-2 normal initialization to embeddings and linear layers."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.config.initializer_range,
            )
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _init_residual_projections(self) -> None:
        """Scale residual output projections by 1/sqrt(2 * number of layers)."""
        scaled_std = self.config.initializer_range / math.sqrt(2 * self.config.num_layers)
        for block in self.h:
            nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=scaled_std)

    def _validate_input_ids(self, input_ids: Tensor) -> None:
        """Validate token ID type, rank, shape, context length, and vocabulary range."""
        if not torch.is_tensor(input_ids):
            raise TypeError(
                f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}."
            )
        if input_ids.dtype != torch.long:
            raise TypeError(
                f"input_ids must have dtype torch.long, got {input_ids.dtype}."
            )
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape (batch_size, sequence_length), "
                f"got {tuple(input_ids.shape)}."
            )
        batch_size, sequence_length = input_ids.shape
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be greater than zero.")
        if sequence_length > self.config.context_length:
            raise ValueError(
                f"sequence_length {sequence_length} exceeds context_length "
                f"{self.config.context_length}."
            )
        minimum = int(input_ids.min().item())
        maximum = int(input_ids.max().item())
        if minimum < 0 or maximum >= self.config.vocab_size:
            raise ValueError(
                f"Token IDs must be in [0, {self.config.vocab_size - 1}], "
                f"got range [{minimum}, {maximum}]."
            )

    def _validate_labels(self, labels: Tensor, expected_shape: torch.Size) -> None:
        """Validate next-token labels, allowing -100 as the ignored label."""
        if not torch.is_tensor(labels):
            raise TypeError(f"labels must be a torch.Tensor, got {type(labels).__name__}.")
        if labels.dtype != torch.long:
            raise TypeError(f"labels must have dtype torch.long, got {labels.dtype}.")
        if labels.shape != expected_shape:
            raise ValueError(
                f"labels must have shape {tuple(expected_shape)}, got {tuple(labels.shape)}."
            )
        shifted_labels = labels[:, 1:]
        valid_labels = shifted_labels[shifted_labels != -100]
        if valid_labels.numel() == 0:
            raise ValueError(
                "labels must contain at least one non-ignored next-token target after shifting."
            )
        minimum = int(valid_labels.min().item())
        maximum = int(valid_labels.max().item())
        if minimum < 0 or maximum >= self.config.vocab_size:
            raise ValueError(
                f"Label IDs must be -100 or in [0, {self.config.vocab_size - 1}], "
                f"got range [{minimum}, {maximum}]."
            )

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Run GPT-2 and optionally return shifted next-token cross-entropy loss."""
        self._validate_input_ids(input_ids)
        batch_size, sequence_length = input_ids.shape
        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)

        hidden_states = self.drop(self.wte(input_ids) + self.wpe(positions))
        for block in self.h:
            hidden_states = block(hidden_states)
        hidden_states = self.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)

        if labels is None:
            return logits
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2 when labels are supplied.")
        self._validate_labels(labels, input_ids.shape)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, self.config.vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return logits, loss
