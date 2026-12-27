"""Evaluate GPT-2 checkpoints on held-out tokens and fixed text prompts."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from gpt.gpt2_evaluation import GPT2EvaluationConfig, evaluate_gpt2_checkpoints

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_KEYS = {
    "batch_size",
    "sequence_length",
    "max_eval_batches",
    "max_new_tokens",
    "temperature",
    "top_k",
    "seed",
}


def _resolve_from_root(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (ROOT / expanded).resolve()


def build_parser() -> argparse.ArgumentParser:
    """Create command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate GPT-2 checkpoints on a verified held-out token stream."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/gpt2-evaluation.toml"),
        help="TOML evaluation protocol and fixed prompts.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        required=True,
        help="GPT-2 training checkpoint. Repeat to compare checkpoints.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/gpt2"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON file for the full evaluation report.",
    )
    return parser


def load_evaluation_config(path: Path, overrides: dict[str, Any]) -> GPT2EvaluationConfig:
    """Read a TOML evaluation protocol, rejecting unknown sections and keys."""
    with path.open("rb") as file:
        payload = tomllib.load(file)
    allowed_sections = {"protocol", "prompts"}
    unknown_sections = set(payload).difference(allowed_sections)
    if unknown_sections:
        raise ValueError(f"Unknown evaluation configuration sections: {sorted(unknown_sections)}.")
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Evaluation configuration must contain a [protocol] table.")
    unknown_keys = set(protocol).difference(PROTOCOL_KEYS)
    if unknown_keys:
        raise ValueError(f"Unknown evaluation protocol keys: {sorted(unknown_keys)}.")
    prompts = payload.get("prompts")
    if not isinstance(prompts, list):
        raise ValueError("Evaluation configuration must define a prompts list.")

    values = dict(protocol)
    values.update({key: value for key, value in overrides.items() if value is not None})
    return GPT2EvaluationConfig(prompts=tuple(prompts), **values)


def main() -> int:
    """Load checkpoints and verified data, evaluate, and save a JSON report."""
    args = build_parser().parse_args()
    try:
        config = load_evaluation_config(
            _resolve_from_root(args.config),
            {
                "batch_size": args.batch_size,
                "sequence_length": args.sequence_length,
                "max_eval_batches": args.max_eval_batches,
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_k": args.top_k,
                "seed": args.seed,
            },
        )
        checkpoint_paths = [_resolve_from_root(path) for path in args.checkpoint]
        data_dir = _resolve_from_root(args.data_dir)
        report = evaluate_gpt2_checkpoints(
            checkpoint_paths,
            data_dir=data_dir,
            config=config,
            device=args.device,
        )
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        print(serialized, end="")

        if args.output is not None:
            output_path = _resolve_from_root(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = output_path.with_suffix(output_path.suffix + ".tmp")
            temporary.write_text(serialized, encoding="utf-8")
            temporary.replace(output_path)
            print(f"GPT-2 evaluation report written to: {output_path}", file=sys.stderr)
        return 0
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"GPT-2 evaluation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
