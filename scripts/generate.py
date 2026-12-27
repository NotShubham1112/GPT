"""Generate a continuation from a trusted GPT training checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from gpt.generation import generate, load_checkpoint_model

ROOT = Path(__file__).resolve().parents[1]


def _resolve_from_root(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (ROOT / expanded).resolve()


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is false. "
            "Use --device auto or --device cpu."
        )
    return torch.device(requested)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate text from a trusted checkpoint produced by scripts/train.py."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Training checkpoint.")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/processed/tokenizer.json"),
        help="Tokenizer JSON used to train the checkpoint.",
    )
    parser.add_argument(
        "--prompt", required=True, help="Prompt characters must be in the vocabulary."
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, help="Keep only the k most likely next tokens.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON file containing generated text and decoding metadata.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if not args.prompt:
            raise ValueError("--prompt must not be empty.")
        if args.seed < 0:
            raise ValueError("--seed must be non-negative.")

        checkpoint_path = _resolve_from_root(args.checkpoint)
        tokenizer_path = _resolve_from_root(args.tokenizer)
        device = _resolve_device(args.device)
        model, tokenizer, tokenizer_digest, checkpoint_digest = load_checkpoint_model(
            checkpoint_path, tokenizer_path, device=device
        )
        prompt_ids = tokenizer.encode(args.prompt)
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed)
        generated_ids = generate(
            model,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            generator=generator,
        )
        generated_text = tokenizer.decode(generated_ids)
        print(generated_text, end="" if generated_text.endswith("\n") else "\n")

        if args.output is not None:
            output_path = _resolve_from_root(args.output)
            record: dict[str, Any] = {
                "prompt": args.prompt,
                "generated_text": generated_text,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_digest,
                "tokenizer": str(tokenizer_path),
                "tokenizer_sha256": tokenizer_digest,
                "device": str(device),
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_k": args.top_k,
                "seed": args.seed,
            }
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(f"Generation metadata written to: {output_path}", file=sys.stderr)
        return 0
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"Generation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
