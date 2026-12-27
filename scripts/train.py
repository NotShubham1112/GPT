"""Train the from-scratch GPT model from a TOML configuration."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from gpt.config import GPTConfig
from gpt.data.prepare import sha256_file
from gpt.model import GPT
from gpt.tokenizer import CharacterTokenizer
from gpt.training import Trainer, TrainingConfig
from gpt.training.reproducibility import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    """Create command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a GPT model using a reproducible TOML configuration."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "tiny.toml",
        help="Path to a TOML training configuration.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoints/last.pt inside the configured run directory.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Resume from a specific trusted checkpoint file.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-steps", type=int, help="Override max_steps in the config.")
    parser.add_argument(
        "--warmup-steps", type=int, help="Override warmup_steps in the config."
    )
    parser.add_argument("--run-dir", type=Path, help="Override the configured output directory.")
    return parser


def _resolve_from_root(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (ROOT / expanded).resolve()


def load_toml_config(path: Path) -> dict[str, Any]:
    """Read a TOML file and validate its top-level sections."""
    with path.open("rb") as file:
        payload = tomllib.load(file)
    allowed_sections = {"model", "training", "data", "run"}
    unknown = set(payload).difference(allowed_sections)
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}.")
    for section in ("model", "training", "data", "run"):
        if section not in payload or not isinstance(payload[section], dict):
            raise ValueError(f"Configuration must contain a [{section}] table.")
    return payload


def main() -> int:
    """Load data and configs, then execute training."""
    args = build_parser().parse_args()
    config_path = _resolve_from_root(args.config)

    if args.resume and args.resume_from is not None:
        print("Use either --resume or --resume-from, not both.", file=sys.stderr)
        return 2

    try:
        payload = load_toml_config(config_path)
        training_values = dict(payload["training"])
        if args.device is not None:
            training_values["device"] = args.device
        if args.max_steps is not None:
            training_values["max_steps"] = args.max_steps
        if args.warmup_steps is not None:
            training_values["warmup_steps"] = args.warmup_steps
        training_config = TrainingConfig.from_dict(training_values)

        data_dir = _resolve_from_root(Path(payload["data"]["processed_dir"]))
        train_path = data_dir / "train.txt"
        validation_path = data_dir / "validation.txt"
        tokenizer_path = data_dir / "tokenizer.json"
        manifest_path = data_dir / "manifest.json"

        for required_path in (train_path, validation_path, tokenizer_path, manifest_path):
            if not required_path.is_file():
                raise FileNotFoundError(
                    f"Required dataset artifact is missing: {required_path}. "
                    "Run scripts/prepare_data.py first."
                )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifact_records = manifest.get("artifacts", {})
        for artifact_path in (train_path, validation_path, tokenizer_path):
            record = artifact_records.get(artifact_path.name)
            if not isinstance(record, dict) or "sha256" not in record:
                raise ValueError(f"Dataset manifest has no checksum for {artifact_path.name}.")
            actual_sha256 = sha256_file(artifact_path)
            if actual_sha256 != record["sha256"]:
                raise ValueError(
                    f"Dataset artifact checksum mismatch for {artifact_path.name}: "
                    f"expected {record['sha256']}, got {actual_sha256}."
                )

        tokenizer = CharacterTokenizer.load(tokenizer_path)
        if manifest.get("tokenizer", {}).get("vocabulary_size") != tokenizer.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match dataset manifest.")
        train_text = train_path.read_text(encoding="utf-8")
        validation_text = validation_path.read_text(encoding="utf-8")
        train_token_ids = tokenizer.encode(train_text)
        validation_token_ids = tokenizer.encode(validation_text)

        model_values = dict(payload["model"])
        if "vocab_size" in model_values:
            raise ValueError(
                "Do not set model.vocab_size in TOML; it is derived from tokenizer.json."
            )
        model_config = GPTConfig(vocab_size=tokenizer.vocab_size, **model_values)

        run_values = payload["run"]
        if "output_dir" not in run_values:
            raise ValueError("The [run] table must define output_dir.")
        run_dir = (
            _resolve_from_root(args.run_dir)
            if args.run_dir is not None
            else _resolve_from_root(Path(run_values["output_dir"]))
        )

        resume_from: Path | None = None
        if args.resume:
            resume_from = run_dir / "checkpoints" / "last.pt"
        elif args.resume_from is not None:
            resume_from = _resolve_from_root(args.resume_from)

        seed_everything(
            training_config.seed, deterministic=training_config.deterministic
        )
        model = GPT(model_config)
        trainer = Trainer(
            model=model,
            model_config=model_config,
            training_config=training_config,
            train_token_ids=train_token_ids,
            validation_token_ids=validation_token_ids,
            output_dir=run_dir,
            tokenizer_sha256=sha256_file(tokenizer_path),
            dataset_manifest_sha256=sha256_file(manifest_path),
            resume_from=resume_from,
        )
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "device": str(trainer.device),
                    "precision": trainer.precision,
                    "vocab_size": tokenizer.vocab_size,
                    "train_tokens": len(train_token_ids),
                    "validation_tokens": len(validation_token_ids),
                    "parameters": sum(p.numel() for p in model.parameters()),
                },
                allow_nan=False,
            )
        )
        summary = trainer.train()
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
