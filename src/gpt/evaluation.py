"""Deterministic held-out evaluation and fixed-prompt generation comparison."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from gpt.data.prepare import sha256_file
from gpt.generation import generate, load_checkpoint_model_with_metadata
from gpt.model import GPT
from gpt.tokenizer import CharacterTokenizer
from gpt.training.reproducibility import collect_environment

EVALUATION_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EvaluationConfig:
    """Validation protocol settings and fixed prompts for one evaluation run."""

    prompts: tuple[str, ...]
    batch_size: int = 16
    sequence_length: int = 128
    max_eval_batches: int | None = None
    max_new_tokens: int = 100
    temperature: float = 0.8
    top_k: int | None = 20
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
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")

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
        """Return a JSON-serializable representation."""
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


def load_validation_dataset(
    processed_dir: str | Path,
) -> tuple[CharacterTokenizer, list[int], dict[str, str]]:
    """Validate processed artifacts and encode the held-out validation split."""
    directory = Path(processed_dir)
    validation_path = directory / "validation.txt"
    tokenizer_path = directory / "tokenizer.json"
    manifest_path = directory / "manifest.json"
    for required_path in (validation_path, tokenizer_path, manifest_path):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Required dataset artifact is missing: {required_path}. "
                "Run scripts/prepare_data.py first."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Dataset manifest must contain a JSON object.")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Dataset manifest must contain an artifacts table.")

    for artifact_path in (validation_path, tokenizer_path):
        record = artifacts.get(artifact_path.name)
        if not isinstance(record, dict) or "sha256" not in record:
            raise ValueError(f"Dataset manifest has no checksum for {artifact_path.name}.")
        actual_sha256 = sha256_file(artifact_path)
        if actual_sha256 != record["sha256"]:
            raise ValueError(
                f"Dataset artifact checksum mismatch for {artifact_path.name}: "
                f"expected {record['sha256']}, got {actual_sha256}."
            )

    tokenizer = CharacterTokenizer.load(tokenizer_path)
    tokenizer_record = manifest.get("tokenizer")
    if (
        not isinstance(tokenizer_record, dict)
        or tokenizer_record.get("vocabulary_size") != tokenizer.vocab_size
    ):
        raise ValueError("Tokenizer vocabulary size does not match dataset manifest.")

    validation_text = validation_path.read_text(encoding="utf-8")
    validation_token_ids = tokenizer.encode(validation_text)
    fingerprints = {
        "validation_sha256": sha256_file(validation_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "manifest_sha256": sha256_file(manifest_path),
    }
    return tokenizer, validation_token_ids, fingerprints


@torch.inference_mode()
def evaluate_cross_entropy(
    model: GPT,
    token_ids: Sequence[int],
    *,
    batch_size: int = 16,
    sequence_length: int = 128,
    max_batches: int | None = None,
    device: torch.device | str | None = None,
) -> dict[str, float | int]:
    """Measure deterministic token cross-entropy and perplexity on a token stream.

    Windows are non-overlapping, begin at token index 0, and stride by
    sequence_length. Each window predicts its next-token shifted targets. The
    final remainder shorter than a full window is excluded.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if (
        isinstance(sequence_length, bool)
        or not isinstance(sequence_length, int)
        or sequence_length <= 0
    ):
        raise ValueError("sequence_length must be a positive integer.")
    if max_batches is not None and (
        isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches <= 0
    ):
        raise ValueError("max_batches must be a positive integer or None.")
    if sequence_length > model.config.context_length:
        raise ValueError("sequence_length cannot exceed the model context_length.")
    if any(isinstance(token, bool) or not isinstance(token, int) for token in token_ids):
        raise TypeError("token_ids must contain integers.")
    if not token_ids:
        raise ValueError("token_ids must not be empty.")
    if min(token_ids) < 0 or max(token_ids) >= model.config.vocab_size:
        raise ValueError(f"token_ids must be in [0, {model.config.vocab_size - 1}].")
    if len(token_ids) < sequence_length + 1:
        raise ValueError(
            "token_ids must contain at least sequence_length + 1 tokens "
            "to evaluate full next-token windows."
        )

    available_windows = (len(token_ids) - 1) // sequence_length
    window_count = available_windows
    if max_batches is not None:
        window_count = min(available_windows, max_batches * batch_size)

    target_device = next(model.parameters()).device if device is None else torch.device(device)
    model.to(target_device)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    targets_evaluated = 0
    try:
        for batch_start in range(0, window_count, batch_size):
            starts = [
                window_index * sequence_length
                for window_index in range(batch_start, min(batch_start + batch_size, window_count))
            ]
            inputs = torch.tensor(
                [token_ids[start : start + sequence_length] for start in starts],
                dtype=torch.long,
                device=target_device,
            )
            targets = torch.tensor(
                [token_ids[start + 1 : start + sequence_length + 1] for start in starts],
                dtype=torch.long,
                device=target_device,
            )
            result = model(inputs, targets)
            if not isinstance(result, tuple):
                raise RuntimeError("GPT did not return a loss when targets were supplied.")
            _, loss = result
            loss_value = float(loss.detach().float().item())
            if not math.isfinite(loss_value):
                raise FloatingPointError("Evaluation loss became non-finite.")
            batch_targets = len(starts) * sequence_length
            total_loss += loss_value * batch_targets
            targets_evaluated += batch_targets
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


def evaluate_prompt_generations(
    model: GPT,
    tokenizer: CharacterTokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 20,
    seed: int = 1337,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Generate one deterministic continuation per prompt using seed + prompt index."""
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
        prompt_seed = seed + index
        generator = torch.Generator(device=target_device)
        generator.manual_seed(prompt_seed)
        generated_ids = generate(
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


@torch.inference_mode()
def evaluate_checkpoints(
    checkpoint_paths: Sequence[str | Path],
    *,
    processed_dir: str | Path,
    config: EvaluationConfig,
    device: str = "auto",
) -> dict[str, Any]:
    """Evaluate trusted checkpoints on the same held-out split and fixed prompts."""
    if isinstance(checkpoint_paths, (str, Path)) or not checkpoint_paths:
        raise ValueError("Provide at least one checkpoint path.")
    paths = [Path(path) for path in checkpoint_paths]
    target_device = resolve_device(device)
    directory = Path(processed_dir)
    tokenizer, validation_token_ids, fingerprints = load_validation_dataset(directory)
    tokenizer_path = directory / "tokenizer.json"

    results: list[dict[str, Any]] = []
    for checkpoint_path in paths:
        model, loaded_tokenizer, tokenizer_sha256, checkpoint_sha256, payload = (
            load_checkpoint_model_with_metadata(
                checkpoint_path, tokenizer_path, device=target_device
            )
        )
        if loaded_tokenizer.vocabulary != tokenizer.vocabulary:
            raise ValueError(
                "Checkpoint tokenizer does not match the evaluation dataset tokenizer."
            )
        if payload.get("dataset_manifest_sha256") != fingerprints["manifest_sha256"]:
            raise ValueError(
                "Checkpoint dataset manifest checksum does not match the evaluation dataset."
            )

        held_out = evaluate_cross_entropy(
            model,
            validation_token_ids,
            batch_size=config.batch_size,
            sequence_length=config.sequence_length,
            max_batches=config.max_eval_batches,
            device=target_device,
        )
        generations = evaluate_prompt_generations(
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
                    "tokenizer_sha256": tokenizer_sha256,
                    "dataset_manifest_sha256": payload["dataset_manifest_sha256"],
                },
                "held_out": held_out,
                "prompt_generations": generations,
            }
        )

    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "device": str(target_device),
        "dataset": {
            "processed_dir": str(directory),
            "validation_file": "validation.txt",
            "validation_token_count": len(validation_token_ids),
            **fingerprints,
        },
        "protocol": config.to_dict(),
        "results": results,
        "environment": collect_environment(target_device),
    }
