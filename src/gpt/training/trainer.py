"""Configurable, reproducible GPT training loop."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from gpt.config import GPTConfig
from gpt.data.batching import create_next_token_batch
from gpt.model import GPT
from gpt.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    load_checkpoint,
    save_checkpoint,
)
from gpt.training.config import TrainingConfig
from gpt.training.reproducibility import (
    capture_rng_state,
    collect_environment,
    restore_rng_state,
)


class Trainer:
    """Train a GPT model with evaluation, mixed precision, and resumable state."""

    def __init__(
        self,
        model: GPT,
        model_config: GPTConfig,
        training_config: TrainingConfig,
        train_token_ids: Sequence[int],
        validation_token_ids: Sequence[int],
        output_dir: str | Path,
        *,
        tokenizer_sha256: str,
        dataset_manifest_sha256: str,
        resume_from: str | Path | None = None,
    ) -> None:
        self.config = training_config
        self.model_config = model_config
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.train_token_ids = train_token_ids
        self.validation_token_ids = validation_token_ids
        self.tokenizer_sha256 = tokenizer_sha256
        self.dataset_manifest_sha256 = dataset_manifest_sha256

        required_tokens = self.config.sequence_length + 1
        if len(train_token_ids) < required_tokens:
            raise ValueError(
                f"Training split needs at least {required_tokens} tokens, "
                f"got {len(train_token_ids)}."
            )
        if len(validation_token_ids) < required_tokens:
            raise ValueError(
                f"Validation split needs at least {required_tokens} tokens, "
                f"got {len(validation_token_ids)}."
            )
        if self.config.sequence_length > model_config.context_length:
            raise ValueError(
                "sequence_length cannot exceed the model context_length."
            )
        if model.config != model_config:
            raise ValueError("The supplied model and model_config do not match.")
        if model_config.vocab_size <= 1:
            raise ValueError("The model vocabulary must contain at least two tokens.")

        self.device = self._resolve_device(self.config.device)
        self.precision, self.autocast_dtype = self._resolve_precision(
            self.config.precision, self.device
        )
        self.autocast_enabled = self.autocast_dtype is not None
        self.scaler_enabled = (
            self.device.type == "cuda" and self.autocast_dtype == torch.float16
        )

        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=self._learning_rate_multiplier
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.scaler_enabled)

        self.train_batch_rng = random.Random(self.config.seed)
        self.validation_batch_rng = random.Random(self.config.seed + 1)
        self.global_step = 0
        self.best_validation_loss = math.inf
        self.elapsed_before_resume = 0.0
        self._started_at = time.monotonic()
        self._last_log_time = self._started_at
        self._tokens_since_log = 0

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        resolved = {
            "model": asdict(self.model_config),
            "model_parameter_count": sum(
                parameter.numel() for parameter in self.model.parameters()
            ),
            "training": self.config.to_dict(),
            "runtime": {
                "device": str(self.device),
                "precision_requested": self.config.precision,
                "precision_resolved": self.precision,
            },
            "data": {
                "train_token_count": len(self.train_token_ids),
                "validation_token_count": len(self.validation_token_ids),
                "tokenizer_sha256": self.tokenizer_sha256,
                "dataset_manifest_sha256": self.dataset_manifest_sha256,
            },
            "environment": collect_environment(self.device),
        }
        config_path = self.output_dir / "resolved_config.json"
        if resume_from is None:
            if self.metrics_path.exists() or (self.checkpoint_dir / "last.pt").exists():
                raise FileExistsError(
                    f"Run directory already contains training state: {self.output_dir}. "
                    "Choose a new output directory or pass --resume."
                )
            self._write_json(config_path, resolved)
        elif not config_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume because {config_path} is missing."
            )

        if resume_from is not None:
            self.load_state(resume_from)
            prior_resolved = json.loads(config_path.read_text(encoding="utf-8"))
            prior_resolved["training"] = self.config.to_dict()
            prior_resolved["runtime"]["device"] = str(self.device)
            prior_resolved["runtime"]["precision_resolved"] = self.precision
            resume_history = prior_resolved.setdefault("resume_history", [])
            resume_history.append(
                {
                    "checkpoint": Path(resume_from).name,
                    "starting_step": self.global_step,
                    "max_steps": self.config.max_steps,
                }
            )
            self._write_json(config_path, prior_resolved)

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is false. "
                "Use device='auto' or device='cpu'."
            )
        return torch.device(requested)

    @staticmethod
    def _resolve_precision(
        requested: str, device: torch.device
    ) -> tuple[str, torch.dtype | None]:
        if requested == "auto":
            if device.type != "cuda":
                return "fp32", None
            if torch.cuda.is_bf16_supported():
                return "bf16", torch.bfloat16
            return "fp16", torch.float16
        if requested == "fp32":
            return "fp32", None
        if device.type != "cuda":
            raise ValueError(
                f"precision={requested!r} currently requires CUDA. "
                "Use precision='auto' or precision='fp32' on CPU."
            )
        if requested == "bf16":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    "BF16 precision was requested, but this CUDA device does not "
                    "report BF16 support. Use precision='fp16' or 'auto'."
                )
            return "bf16", torch.bfloat16
        return "fp16", torch.float16

    def _autocast(self):
        if not self.autocast_enabled:
            return nullcontext()
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
        )

    def _learning_rate_multiplier(self, step: int) -> float:
        if self.config.warmup_steps > 0 and step < self.config.warmup_steps:
            return max((step + 1) / self.config.warmup_steps, 1e-8)

        decay_steps = max(1, self.config.max_steps - self.config.warmup_steps)
        progress = min(
            max((step - self.config.warmup_steps) / decay_steps, 0.0), 1.0
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.config.min_lr_ratio + (1.0 - self.config.min_lr_ratio) * cosine

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def _get_batch(
        self, token_ids: Sequence[int], rng: random.Random
    ) -> tuple[Tensor, Tensor]:
        inputs, targets = create_next_token_batch(
            token_ids,
            batch_size=self.config.batch_size,
            sequence_length=self.config.sequence_length,
            rng=rng,
        )
        return (
            torch.tensor(inputs, dtype=torch.long, device=self.device),
            torch.tensor(targets, dtype=torch.long, device=self.device),
        )

    @torch.inference_mode()
    def evaluate(self) -> float:
        """Return mean validation loss over a fixed number of random batches."""
        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []
        for _ in range(self.config.eval_batches):
            inputs, targets = self._get_batch(
                self.validation_token_ids, self.validation_batch_rng
            )
            with self._autocast():
                result = self.model(inputs, targets)
            if not isinstance(result, tuple):
                raise RuntimeError("GPT did not return a loss when targets were supplied.")
            _, loss = result
            loss_value = float(loss.float().item())
            if not math.isfinite(loss_value):
                raise FloatingPointError("Validation loss became non-finite.")
            losses.append(loss_value)
        self.model.train(was_training)
        return sum(losses) / len(losses)

    def _checkpoint_payload(self) -> dict[str, Any]:
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "model_config": asdict(self.model_config),
            "training_config": self.config.to_dict(),
            "global_step": self.global_step,
            "best_validation_loss": self.best_validation_loss,
            "elapsed_seconds": self.elapsed_before_resume
            + (time.monotonic() - self._started_at),
            "tokenizer_sha256": self.tokenizer_sha256,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "rng_state": capture_rng_state(),
            "train_batch_rng_state": self.train_batch_rng.getstate(),
            "validation_batch_rng_state": self.validation_batch_rng.getstate(),
        }

    def save_state(self, name: str = "last.pt") -> Path:
        """Save a complete training checkpoint under the run's checkpoint directory."""
        path = self.checkpoint_dir / name
        save_checkpoint(self._checkpoint_payload(), path)
        return path

    def load_state(self, path: str | Path) -> None:
        """Restore model, optimizer, scheduler, scaler, and all RNG state."""
        payload = load_checkpoint(path, map_location=self.device)

        if payload["model_config"] != asdict(self.model_config):
            raise ValueError("Checkpoint GPTConfig does not match the current model config.")

        saved_training = payload["training_config"]
        current_training = self.config.to_dict()
        for key, saved_value in saved_training.items():
            current_value = current_training[key]
            if key == "max_steps":
                if current_value < saved_value:
                    raise ValueError(
                        "When resuming, max_steps may stay the same or increase, "
                        "but cannot be smaller than the checkpoint's max_steps."
                    )
            elif current_value != saved_value:
                raise ValueError(
                    f"Training config mismatch for {key}: checkpoint has "
                    f"{saved_value!r}, current config has {current_value!r}."
                )

        if payload.get("tokenizer_sha256") != self.tokenizer_sha256:
            raise ValueError("Checkpoint tokenizer checksum does not match this dataset.")
        if payload.get("dataset_manifest_sha256") != self.dataset_manifest_sha256:
            raise ValueError("Checkpoint dataset manifest checksum does not match.")

        self.model.load_state_dict(payload["model_state"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.scheduler.load_state_dict(payload["scheduler_state"])
        self.scaler.load_state_dict(payload["scaler_state"])
        self.global_step = int(payload["global_step"])
        self.best_validation_loss = float(payload["best_validation_loss"])
        self.elapsed_before_resume = float(payload.get("elapsed_seconds", 0.0))
        self.train_batch_rng.setstate(payload["train_batch_rng_state"])
        self.validation_batch_rng.setstate(payload["validation_batch_rng_state"])
        restore_rng_state(payload["rng_state"])

    def _write_metrics(
        self,
        *,
        train_loss: float | None,
        validation_loss: float,
        grad_norm: float | None,
        learning_rate: float | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        interval_seconds = max(now - self._last_log_time, 1e-12)
        tokens_per_second = (
            self._tokens_since_log / interval_seconds if self._tokens_since_log else None
        )
        record = {
            "step": self.global_step,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": (
                self.optimizer.param_groups[0]["lr"]
                if learning_rate is None
                else learning_rate
            ),
            "gradient_norm": grad_norm,
            "elapsed_seconds": self.elapsed_before_resume + (now - self._started_at),
            "tokens_since_last_log": self._tokens_since_log,
            "tokens_per_second": tokens_per_second,
        }
        with self.metrics_path.open("a", encoding="utf-8", newline="") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")
        self._last_log_time = now
        self._tokens_since_log = 0
        return record

    def train(self) -> dict[str, Any]:
        """Train until max_steps, periodically evaluate, and save resumable checkpoints."""
        if self.global_step == 0:
            validation_loss = self.evaluate()
            improved = validation_loss < self.best_validation_loss
            if improved:
                self.best_validation_loss = validation_loss
            record = self._write_metrics(
                train_loss=None, validation_loss=validation_loss, grad_norm=None
            )
            if improved:
                self.save_state("best.pt")
            self.save_state("last.pt")
            print(json.dumps(record, allow_nan=False))

        while self.global_step < self.config.max_steps:
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0

            for _ in range(self.config.gradient_accumulation_steps):
                inputs, targets = self._get_batch(
                    self.train_token_ids, self.train_batch_rng
                )
                with self._autocast():
                    result = self.model(inputs, targets)
                    if not isinstance(result, tuple):
                        raise RuntimeError(
                            "GPT did not return a loss when targets were supplied."
                        )
                    _, loss = result
                    scaled_loss = loss / self.config.gradient_accumulation_steps
                if not torch.isfinite(loss.detach()):
                    raise FloatingPointError("Training loss became non-finite.")
                accumulated_loss += float(loss.detach().float().item())
                self.scaler.scale(scaled_loss).backward()

            self.scaler.unscale_(self.optimizer)
            grad_norm_tensor = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip, error_if_nonfinite=False
            )
            step_learning_rate = float(self.optimizer.param_groups[0]["lr"])
            grad_norm = float(grad_norm_tensor.detach().float().item())
            if not math.isfinite(grad_norm) and not self.scaler_enabled:
                raise FloatingPointError("Gradient norm became non-finite.")

            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            new_scale = self.scaler.get_scale()
            skipped_update = self.scaler_enabled and new_scale < old_scale
            if skipped_update:
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scheduler.step()
            self.global_step += 1
            self._tokens_since_log += (
                self.config.batch_size
                * self.config.sequence_length
                * self.config.gradient_accumulation_steps
            )

            should_evaluate = (
                self.global_step % self.config.eval_interval == 0
                or self.global_step == self.config.max_steps
            )
            should_checkpoint = (
                self.global_step % self.config.checkpoint_interval == 0
                or self.global_step == self.config.max_steps
            )

            if should_evaluate:
                validation_loss = self.evaluate()
                improved = validation_loss < self.best_validation_loss
                if improved:
                    self.best_validation_loss = validation_loss
                record = self._write_metrics(
                    train_loss=accumulated_loss
                    / self.config.gradient_accumulation_steps,
                    validation_loss=validation_loss,
                    grad_norm=grad_norm,
                    learning_rate=step_learning_rate,
                )
                if improved:
                    self.save_state("best.pt")
                print(json.dumps(record, allow_nan=False))

            if should_checkpoint:
                self.save_state("last.pt")

        return {
            "global_step": self.global_step,
            "best_validation_loss": self.best_validation_loss,
            "last_checkpoint": str(self.checkpoint_dir / "last.pt"),
            "best_checkpoint": str(self.checkpoint_dir / "best.pt"),
            "metrics_file": str(self.metrics_path),
            "elapsed_seconds": self.elapsed_before_resume
            + (time.monotonic() - self._started_at),
        }
