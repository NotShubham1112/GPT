"""Train the GPT-2 model from a TOML configuration and prepared token streams."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from gpt.config import GPT2Config
from gpt.data.gpt2_stream import load_gpt2_token_streams
from gpt.model.gpt2 import GPT2LMHeadModel
from gpt.training import Trainer, TrainingConfig
from gpt.training.reproducibility import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    """Create command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train GPT-2 using a reproducible TOML configuration."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "gpt2-124m-colab.toml",
        help="Path to a GPT-2 TOML training configuration.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--run-dir", type=Path)
    return parser


def _resolve_from_root(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (ROOT / expanded).resolve()


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        payload = tomllib.load(file)
    required = {"model", "training", "data", "run"}
    if set(payload) != required:
        expected_sections = ", ".join(sorted(required))
        message = "Configuration must contain exactly these sections: "
        raise ValueError(message + f"{expected_sections}.")
    if any(not isinstance(payload[name], dict) for name in required):
        raise ValueError("Each configuration section must be a TOML table.")
    return payload


def main() -> int:
    """Validate configuration/data, then train or resume GPT-2."""
    args = build_parser().parse_args()
    if args.resume and args.resume_from is not None:
        print("Use either --resume or --resume-from, not both.", file=sys.stderr)
        return 2

    try:
        payload = _load_config(_resolve_from_root(args.config))
        model_values = dict(payload["model"])
        model_config = GPT2Config(**model_values)

        training_values = dict(payload["training"])
        if args.device is not None:
            training_values["device"] = args.device
        if args.max_steps is not None:
            training_values["max_steps"] = args.max_steps
        if args.warmup_steps is not None:
            training_values["warmup_steps"] = args.warmup_steps
        training_config = TrainingConfig.from_dict(training_values)

        data_dir = _resolve_from_root(Path(payload["data"]["processed_dir"]))
        train_tokens, validation_tokens, tokenizer_hash, manifest_hash = (
            load_gpt2_token_streams(data_dir, vocab_size=model_config.vocab_size)
        )
        if training_config.sequence_length > model_config.context_length:
            raise ValueError("training.sequence_length exceeds model.context_length.")

        run_dir = (
            _resolve_from_root(args.run_dir)
            if args.run_dir is not None
            else _resolve_from_root(Path(payload["run"]["output_dir"]))
        )
        resume_from: Path | None = None
        if args.resume:
            resume_from = run_dir / "checkpoints" / "last.pt"
        elif args.resume_from is not None:
            resume_from = _resolve_from_root(args.resume_from)

        seed_everything(
            training_config.seed,
            deterministic=training_config.deterministic,
        )
        model = GPT2LMHeadModel(model_config)
        trainer = Trainer(
            model=model,
            model_config=model_config,
            training_config=training_config,
            train_token_ids=train_tokens,
            validation_token_ids=validation_tokens,
            output_dir=run_dir,
            tokenizer_sha256=tokenizer_hash,
            dataset_manifest_sha256=manifest_hash,
            resume_from=resume_from,
        )
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "device": str(trainer.device),
                    "precision": trainer.precision,
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "train_tokens": len(train_tokens),
                    "validation_tokens": len(validation_tokens),
                    "tokenizer_sha256": tokenizer_hash,
                    "dataset_manifest_sha256": manifest_hash,
                },
                allow_nan=False,
            )
        )
        print(json.dumps(trainer.train(), indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"GPT-2 training failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
