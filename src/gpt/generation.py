"""Autoregressive sampling and trusted training-checkpoint loading."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from gpt.config import GPTConfig
from gpt.model import GPT
from gpt.tokenizer import CharacterTokenizer
from gpt.training.checkpoint import load_checkpoint


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample one token from one-dimensional vocabulary logits."""
    if not torch.is_tensor(logits) or logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("logits must be a non-empty one-dimensional tensor.")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("logits contain non-finite values.")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a finite positive number.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero.")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer or None.")
        if top_k <= 0 or top_k > logits.numel():
            raise ValueError(f"top_k must be between 1 and {logits.numel()}.")

    scaled_logits = logits.float() / temperature
    if top_k is not None and top_k < logits.numel():
        top_values, top_indices = torch.topk(scaled_logits, k=top_k)
        filtered_logits = torch.full_like(scaled_logits, float("-inf"))
        filtered_logits.scatter_(0, top_indices, top_values)
        scaled_logits = filtered_logits

    probabilities = torch.softmax(scaled_logits, dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(0)


@torch.inference_mode()
def generate(
    model: GPT,
    prompt_token_ids: Sequence[int] | Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Return prompt IDs followed by a sampled autoregressive continuation."""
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
        raise ValueError(f"Prompt token IDs must be in [0, {model.config.vocab_size - 1}].")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a finite positive number.")
    if not math.isfinite(temperature) or temperature <= 0:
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
                raise RuntimeError("GPT must return logits when targets are omitted.")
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


def sha256_file(path: str | Path) -> str:
    """Return a file's SHA-256 digest without loading the entire file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_model_with_metadata(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    *,
    device: torch.device | str,
) -> tuple[GPT, CharacterTokenizer, str, str, dict[str, Any]]:
    """Load a GPT and tokenizer and return the validated checkpoint payload too.

    Training checkpoints use pickle-backed PyTorch serialization. Only load
    checkpoints from sources you trust.
    """
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    tokenizer_file = Path(tokenizer_path)
    tokenizer = CharacterTokenizer.load(tokenizer_file)
    tokenizer_digest = sha256_file(tokenizer_file)
    if checkpoint.get("tokenizer_sha256") != tokenizer_digest:
        raise ValueError("Tokenizer checksum does not match the selected checkpoint.")

    model_values = checkpoint.get("model_config")
    if not isinstance(model_values, dict):
        raise ValueError("Checkpoint model_config must be a dictionary.")
    config = GPTConfig(**model_values)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match checkpoint model_config.")

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return (
        model,
        tokenizer,
        tokenizer_digest,
        sha256_file(checkpoint_path),
        checkpoint,
    )


def load_checkpoint_model(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    *,
    device: torch.device | str,
) -> tuple[GPT, CharacterTokenizer, str, str]:
    """Load a GPT and tokenizer, rejecting tokenizer/checkpoint mismatches."""
    model, tokenizer, tokenizer_digest, checkpoint_digest, _ = load_checkpoint_model_with_metadata(
        checkpoint_path, tokenizer_path, device=device
    )
    return model, tokenizer, tokenizer_digest, checkpoint_digest
