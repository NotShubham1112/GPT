"""Validated training configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and runtime options for one training run."""

    batch_size: int = 16
    sequence_length: int = 128
    max_steps: int = 5_000
    eval_interval: int = 250
    eval_batches: int = 20
    checkpoint_interval: int = 500
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    gradient_accumulation_steps: int = 1
    seed: int = 1337
    device: str = "auto"
    precision: str = "auto"
    deterministic: bool = True

    def __post_init__(self) -> None:
        integer_fields = (
            "batch_size",
            "sequence_length",
            "max_steps",
            "eval_interval",
            "eval_batches",
            "checkpoint_interval",
            "gradient_accumulation_steps",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")

        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int):
            raise ValueError("warmup_steps must be a non-negative integer.")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("warmup_steps must be non-negative and less than max_steps.")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")

        positive_fields = ("learning_rate", "grad_clip")
        for name in positive_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{name} must be a positive number, got {value!r}.")

        non_negative_fields = ("weight_decay",)
        for name in non_negative_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be a non-negative number, got {value!r}.")

        if (
            isinstance(self.min_lr_ratio, bool)
            or not isinstance(self.min_lr_ratio, (int, float))
            or not 0.0 <= self.min_lr_ratio <= 1.0
        ):
            raise ValueError("min_lr_ratio must be a number in [0, 1].")
        for name in ("beta1", "beta2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number in [0, 1), got {value!r}.")
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {value!r}.")

        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda.")
        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("precision must be one of: auto, fp32, fp16, bf16.")
        if not isinstance(self.deterministic, bool):
            raise ValueError("deterministic must be a boolean.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TrainingConfig:
        """Create a config while rejecting unknown keys."""
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values).difference(allowed)
        if unknown:
            raise ValueError(f"Unknown training configuration keys: {sorted(unknown)}.")
        return cls(**values)
