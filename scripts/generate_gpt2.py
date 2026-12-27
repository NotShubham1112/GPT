"""Generate text from a trusted GPT-2 training checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from gpt.gpt2_generation import generate_gpt2, load_gpt2_checkpoint_model

ROOT = Path(__file__).resolve().parents[1]


def _resolve_from_root(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (ROOT / expanded).resolve()


def build_parser() -> argparse.ArgumentParser:
    """Create command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate a continuation from a trained GPT-2 checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON file containing generated text and provenance metadata.",
    )
    return parser


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def main() -> int:
    """Load the checkpoint, generate a seeded continuation, and optionally save JSON."""
    args = build_parser().parse_args()
    try:
        if not args.prompt:
            raise ValueError("--prompt must not be empty.")
        if args.seed < 0:
            raise ValueError("--seed must be non-negative.")

        device = _resolve_device(args.device)
        checkpoint_path = _resolve_from_root(args.checkpoint)
        (
            model,
            tokenizer,
            tokenizer_sha256,
            checkpoint_sha256,
            payload,
        ) = load_gpt2_checkpoint_model(checkpoint_path, device=device)
        prompt_ids = tokenizer.encode(args.prompt)
        if not prompt_ids:
            raise ValueError("--prompt must encode to at least one GPT-2 token.")

        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed)
        generated_ids = generate_gpt2(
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
                "checkpoint_sha256": checkpoint_sha256,
                "global_step": int(payload["global_step"]),
                "tokenizer_sha256": tokenizer_sha256,
                "dataset_manifest_sha256": payload["dataset_manifest_sha256"],
                "device": str(device),
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_k": args.top_k,
                "seed": args.seed,
            }
            output_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = output_path.with_suffix(output_path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(output_path)
            print(f"Generation metadata written to: {output_path}", file=sys.stderr)
        return 0
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"GPT-2 generation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
