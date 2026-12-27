"""Deterministic held-out evaluation and prompt generation for GPT-2 checkpoints."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gpt.data.gpt2_stream import load_gpt2_token_streams
from gpt.gpt2_generation import (
    GPT2TokenizerLike,
    generate_gpt2,
    gpt2_tokenizer_fingerprint,
    load_gpt2_checkpoint_model,
)
from gpt.model.gpt2 import GPT2LMHeadModel
from gpt.training.reproducibility import collect_environment

GPT2_EVALUATION_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class GPT2EvaluationConfig:
    """Fixed validation and prompt-generation protocol for GPT-2 checkpoints."""

    prompts: tuple[str, ...]
    batch_size: int = 1
    sequence_length: int = 256
    max_eval_batches: int | None = None
    max_new_tokens: int = 100
    temperature: float = 0.8
    top_k: int | None = 50
    seed: int = 1337

    def __post_init__(self) -> None:
        if isinstance(self.prompts, str) or not isinstance(self.prompts, Sequence):
            raise ValueError("prompts must be a non-empty sequence of strings.")
        if not self.prompts:
            raise ValueError("prompts must contain at least one prompt.")
        for prompt in self.prompts:
            if not isinstance(prompt, str) or not prompt:
                raise ValueError("Every evaluation prompt must be a non-empty string.")
        object.__setattr__(self, "prompts", tuple(self.prompts))

        for name in ("batch_size", "sequence_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.sequence_length < 2:
            raise ValueError("sequence_length must be at least 2 for next-token evaluation.")
        if self.max_eval_batches is not None and (
            isinstance(self.max_eval_batches, bool)
            or not isinstance(self.max_eval_batches, int)
            or self.max_eval_batches <= 0
        ):
            raise ValueError("max_eval_batches must be a positive integer or None.")
        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a non-negative integer.")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(float(self.temperature))
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be a finite positive number.")
        if self.top_k is not None and (
            isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer or None.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable evaluation protocol."""
        payload = asdict(self)
        payload["prompts"] = list(self.prompts)
        return payload


def resolve_device(requested: str) -> torch.device:
    """Resolve auto/cpu/cuda and fail clearly when CUDA is unavailable."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is false. "
            "Use device='auto' or device='cpu'."
        )
    return torch.device(requested)


@torch.inference_mode()
def evaluate_gpt2_cross_entropy(
    model: GPT2LMHeadModel,
    token_ids: Sequence[int] | np.ndarray,
    *,
    batch_size: int = 1,
    sequence_length: int = 256,
    max_batches: int | None = None,
    device: torch.device | str | None = None,
) -> dict[str, float | int]:
    """Evaluate deterministic next-token windows over a one-dimensional token stream.

    Each input window has sequence_length tokens and GPT-2's internally shifted
    loss scores sequence_length - 1 targets. Adjacent windows start that many
    tokens apart, so every evaluated target is counted exactly once. If the
    stream length minus one is not divisible by sequence_length - 1, a final
    full-context window scores only the remaining trailing targets using
    ignore_index=-100 masking on earlier positions.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if (
        isinstance(sequence_length, bool)
        or not isinstance(sequence_length, int)
        or sequence_length < 2
    ):
        raise ValueError("sequence_length must be an integer of at least 2.")
    if max_batches is not None and (
        isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches <= 0
    ):
        raise ValueError("max_batches must be a positive integer or None.")

    tokens = np.asarray(token_ids)
    if tokens.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional token stream.")
    if tokens.dtype.kind not in {"i", "u"}:
        raise TypeError("token_ids must contain integer token IDs.")
    if tokens.size < sequence_length:
        raise ValueError(
            "token_ids must contain at least sequence_length tokens "
            "to evaluate a full next-token window."
        )
    if int(tokens.min()) < 0 or int(tokens.max()) >= model.config.vocab_size:
        raise ValueError(f"token_ids must be in [0, {model.config.vocab_size - 1}].")
    if sequence_length > model.config.context_length:
        raise ValueError("sequence_length cannot exceed the model context_length.")

    stride = sequence_length - 1
    total_targets = int(tokens.size) - 1
    full_windows = total_targets // stride
    remainder = total_targets % stride
    available_windows = full_windows + (1 if remainder > 0 else 0)
    window_count = available_windows
    if max_batches is not None:
        window_count = min(available_windows, max_batches * batch_size)
    include_partial = remainder > 0 and window_count == available_windows
    full_window_count = window_count - 1 if include_partial else window_count

    target_device = next(model.parameters()).device if device is None else torch.device(device)
    model.to(target_device)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    targets_evaluated = 0
    try:
        for batch_start in range(0, full_window_count, batch_size):
            batch_end = min(batch_start + batch_size, full_window_count)
            starts = [window_index * stride for window_index in range(batch_start, batch_end)]
            batch_array = np.stack(
                [tokens[start : start + sequence_length] for start in starts]
            ).astype(np.int64, copy=False)
            inputs = torch.as_tensor(batch_array, dtype=torch.long, device=target_device)
            result = model(inputs, inputs)
            if not isinstance(result, tuple):
                raise RuntimeError("GPT-2 did not return a loss when labels were supplied.")
            _, loss = result
            loss_value = float(loss.detach().float().item())
            if not math.isfinite(loss_value):
                raise FloatingPointError("GPT-2 evaluation loss became non-finite.")
            batch_target_count = len(starts) * stride
            total_loss += loss_value * batch_target_count
            targets_evaluated += batch_target_count

        if include_partial:
            tail_start = int(tokens.size) - sequence_length
            tail_array = np.asarray(tokens[tail_start : tail_start + sequence_length], dtype=np.int64)
            inputs = torch.as_tensor(tail_array, dtype=torch.long, device=target_device).unsqueeze(0)
            labels = inputs.clone()
            labels[:, : sequence_length - remainder] = -100
            result = model(inputs, labels)
            if not isinstance(result, tuple):
                raise RuntimeError("GPT-2 did not return a loss when labels were supplied.")
            _, loss = result
            loss_value = float(loss.detach().float().item())
            if not math.isfinite(loss_value):
                raise FloatingPointError("GPT-2 evaluation loss became non-finite.")
            total_loss += loss_value * remainder
            targets_evaluated += remainder
    finally:
        model.train(was_training)

    mean_loss = total_loss / targets_evaluated
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError as error:
        raise FloatingPointError("Perplexity is not finite for this evaluation loss.") from error

    return {
        "cross_entropy_loss": mean_loss,
        "perplexity": perplexity,
        "available_windows": available_windows,
        "windows_evaluated": window_count,
        "target_tokens_evaluated": targets_evaluated,
    }


def evaluate_gpt2_prompt_generations(
    model: GPT2LMHeadModel,
    tokenizer: GPT2TokenizerLike,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 50,
    seed: int = 1337,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Generate one reproducible continuation per prompt using seed + prompt index."""
    if isinstance(prompts, str) or not isinstance(prompts, Sequence) or not prompts:
        raise ValueError("prompts must be a non-empty sequence of non-empty strings.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    for prompt in prompts:
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("Every evaluation prompt must be a non-empty string.")

    target_device = next(model.parameters()).device if device is None else torch.device(device)
    model.to(target_device)
    records: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts):
        prompt_ids = tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("Every evaluation prompt must encode to at least one token.")
        prompt_seed = seed + index
        generator = torch.Generator(device=target_device)
        generator.manual_seed(prompt_seed)
        generated_ids = generate_gpt2(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
        )
        records.append(
            {
                "prompt": prompt,
                "seed": prompt_seed,
                "prompt_token_count": len(prompt_ids),
                "generated_token_count": len(generated_ids),
                "new_token_count": len(generated_ids) - len(prompt_ids),
                "generated_text": tokenizer.decode(generated_ids),
            }
        )
    return records


def _resolve_validation_files(data_dir: Path) -> list[str]:
    """Read actual validation artifact filename(s) from the dataset manifest."""
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") == 2:
        val_shards = manifest.get("shards", {}).get("validation", [])
        return [str(entry["filename"]) for entry in val_shards]
    return ["validation.bin"]


def evaluate_gpt2_checkpoints(
    checkpoint_paths: Sequence[str | Path],
    *,
    data_dir: str | Path,
    config: GPT2EvaluationConfig,
    device: str = "auto",
    tokenizer: GPT2TokenizerLike | None = None,
) -> dict[str, Any]:
    """Evaluate trusted GPT-2 checkpoints against one verified token-stream manifest."""
    if isinstance(checkpoint_paths, (str, Path)) or not checkpoint_paths:
        raise ValueError("Provide at least one checkpoint path.")

    if tokenizer is None:
        from gpt.tokenizer.gpt2 import GPT2Tokenizer

        tokenizer = GPT2Tokenizer()

    target_device = resolve_device(device)
    directory = Path(data_dir).expanduser().resolve()
    train_tokens, validation_tokens, dataset_tokenizer_sha256, manifest_sha256 = (
        load_gpt2_token_streams(directory, vocab_size=tokenizer.vocab_size)
    )
    tokenizer_sha256 = gpt2_tokenizer_fingerprint(tokenizer)
    if tokenizer_sha256 != dataset_tokenizer_sha256:
        raise ValueError("GPT-2 tokenizer metadata does not match the dataset manifest.")

    results: list[dict[str, Any]] = []
    for checkpoint_path in checkpoint_paths:
        model, _, checkpoint_tokenizer_sha256, checkpoint_sha256, payload = (
            load_gpt2_checkpoint_model(
                checkpoint_path,
                device=target_device,
                tokenizer=tokenizer,
            )
        )
        if checkpoint_tokenizer_sha256 != tokenizer_sha256:
            raise ValueError("Checkpoint GPT-2 tokenizer does not match the evaluation dataset.")
        if payload.get("dataset_manifest_sha256") != manifest_sha256:
            raise ValueError(
                "Checkpoint dataset manifest checksum does not match the evaluation dataset."
            )

        held_out = evaluate_gpt2_cross_entropy(
            model,
            validation_tokens,
            batch_size=config.batch_size,
            sequence_length=config.sequence_length,
            max_batches=config.max_eval_batches,
            device=target_device,
        )
        generations = evaluate_gpt2_prompt_generations(
            model,
            tokenizer,
            config.prompts,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_k=config.top_k,
            seed=config.seed,
            device=target_device,
        )
        results.append(
            {
                "checkpoint": {
                    "path": str(checkpoint_path),
                    "sha256": checkpoint_sha256,
                    "global_step": int(payload["global_step"]),
                    "best_validation_loss": float(payload["best_validation_loss"]),
                    "model_config": dict(payload["model_config"]),
                    "model_parameter_count": sum(
                        parameter.numel() for parameter in model.parameters()
                    ),
                    "tokenizer_sha256": checkpoint_tokenizer_sha256,
                    "dataset_manifest_sha256": payload["dataset_manifest_sha256"],
                },
                "held_out": held_out,
                "prompt_generations": generations,
            }
        )

    validation_files = _resolve_validation_files(directory)
    return {
        "schema_version": GPT2_EVALUATION_SCHEMA_VERSION,
        "device": str(target_device),
        "dataset": {
            "data_dir": str(directory),
            "validation_file": validation_files[0]
            if len(validation_files) == 1
            else validation_files,
            "validation_files": validation_files,
            "train_token_count": len(train_tokens),
            "validation_token_count": len(validation_tokens),
            "tokenizer_sha256": tokenizer_sha256,
            "manifest_sha256": manifest_sha256,
        },
        "protocol": config.to_dict(),
        "results": results,
        "environment": collect_environment(target_device),
    }
