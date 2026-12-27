"""Checkpoint loading and autoregressive generation for GPT-2."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor

from gpt.config import GPT2Config
from gpt.generation import sample_next_token
from gpt.model.gpt2 import GPT2LMHeadModel
from gpt.training.checkpoint import load_checkpoint


class GPT2TokenizerLike(Protocol):
    """Minimal tokenizer interface required by GPT-2 inference and evaluation."""

    vocab_size: int
    eot_token_id: int

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...

    def to_dict(self) -> dict[str, Any]: ...


def sha256_file(path: str | Path) -> str:
    """Return a file's SHA-256 digest without reading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gpt2_tokenizer_fingerprint(tokenizer: GPT2TokenizerLike) -> str:
    """Hash canonical tokenizer metadata using the data-loader serialization."""
    metadata = tokenizer.to_dict()
    if not isinstance(metadata, dict):
        raise ValueError("GPT-2 tokenizer metadata must be a dictionary.")
    serialized = json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def load_gpt2_checkpoint_model(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str,
    tokenizer: GPT2TokenizerLike | None = None,
) -> tuple[GPT2LMHeadModel, GPT2TokenizerLike, str, str, dict[str, Any]]:
    """Load trusted GPT-2 weights and verify their canonical tokenizer identity.

    The optional tokenizer argument is primarily useful for tests. In normal use
    the canonical GPT2Tokenizer is constructed automatically.
    """
    target_device = torch.device(device)
    if tokenizer is None:
        from gpt.tokenizer.gpt2 import GPT2Tokenizer

        tokenizer = GPT2Tokenizer()

    checkpoint = load_checkpoint(checkpoint_path, map_location=target_device)
    tokenizer_digest = gpt2_tokenizer_fingerprint(tokenizer)
    if checkpoint.get("tokenizer_sha256") != tokenizer_digest:
        raise ValueError("GPT-2 tokenizer fingerprint does not match the checkpoint.")

    model_values = checkpoint.get("model_config")
    if not isinstance(model_values, dict):
        raise ValueError("Checkpoint model_config must be a dictionary.")
    model_config = GPT2Config(**model_values)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match checkpoint model_config.")

    model_state = checkpoint.get("model_state")
    if not isinstance(model_state, dict):
        raise ValueError("Checkpoint model_state must be a dictionary.")
    model = GPT2LMHeadModel(model_config).to(target_device)
    model.load_state_dict(model_state, strict=True)
    model.eval()

    return (
        model,
        tokenizer,
        tokenizer_digest,
        sha256_file(checkpoint_path),
        checkpoint,
    )


@torch.inference_mode()
def generate_gpt2(
    model: GPT2LMHeadModel,
    prompt_token_ids: Sequence[int] | Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Return prompt IDs plus an autoregressive GPT-2 continuation."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise TypeError("max_new_tokens must be a non-negative integer.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative.")

    if torch.is_tensor(prompt_token_ids):
        if prompt_token_ids.ndim != 1 or prompt_token_ids.dtype != torch.long:
            raise ValueError("prompt_token_ids tensor must be one-dimensional torch.long.")
        prompt = prompt_token_ids.detach().tolist()
    else:
        prompt = list(prompt_token_ids)

    if not prompt:
        raise ValueError("The prompt must contain at least one token.")
    if any(isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in prompt):
        raise TypeError("Prompt token IDs must be integers.")
    if min(prompt) < 0 or max(prompt) >= model.config.vocab_size:
        raise ValueError(
            f"Prompt token IDs must be in [0, {model.config.vocab_size - 1}]."
        )
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a finite positive number.")
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero.")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be a positive integer or None.")
        if top_k <= 0 or top_k > model.config.vocab_size:
            raise ValueError(f"top_k must be between 1 and {model.config.vocab_size}.")

    generated = list(prompt)
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        for _ in range(max_new_tokens):
            context = torch.tensor(
                generated[-model.config.context_length :],
                dtype=torch.long,
                device=device,
            ).unsqueeze(0)
            logits = model(context)
            if not torch.is_tensor(logits):
                raise RuntimeError("GPT-2 must return logits when labels are omitted.")
            next_token = sample_next_token(
                logits[0, -1],
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
            generated.append(int(next_token.item()))
    finally:
        model.train(was_training)

    return generated
