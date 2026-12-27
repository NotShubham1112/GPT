"""Atomic checkpoint save/load helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_SCHEMA_VERSION = 1


def save_checkpoint(payload: dict[str, Any], path: str | Path) -> None:
    """Write a checkpoint atomically so interrupted writes do not corrupt the prior file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def load_checkpoint(path: str | Path, *, map_location: torch.device | str) -> dict[str, Any]:
    """Load a trusted project checkpoint and validate its top-level schema.

    Checkpoints contain Python/NumPy RNG state in addition to tensors. Therefore,
    weights_only=False is required. Only load checkpoints from sources you trust.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {source}")
    payload = torch.load(source, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a dictionary.")
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported checkpoint schema version: "
            f"{payload.get('schema_version')!r}."
        )
    required = {
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "scaler_state",
        "model_config",
        "training_config",
        "global_step",
        "best_validation_loss",
        "rng_state",
        "train_batch_rng_state",
        "validation_batch_rng_state",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {sorted(missing)}.")
    return payload
