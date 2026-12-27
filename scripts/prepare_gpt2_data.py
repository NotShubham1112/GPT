"""Prepare GPT-2 uint16 token streams from local UTF-8 text files."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from gpt.data.prepare_gpt2 import prepare_gpt2_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare deterministic GPT-2 train/validation token streams."
    )
    parser.add_argument("inputs", nargs="+", help="UTF-8 .txt paths or shell-style globs.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/gpt2"))
    parser.add_argument("--validation-fraction", type=float, default=0.01)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_paths = []
    for pattern in args.inputs:
        matches = glob.glob(pattern) or [pattern]
        input_paths.extend(Path(match) for match in matches)

    manifest = prepare_gpt2_dataset(
        input_paths,
        args.output_dir,
        validation_fraction=args.validation_fraction,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir.resolve()),
                "train_tokens": manifest["preprocessing"]["train_tokens"],
                "validation_tokens": manifest["preprocessing"]["validation_tokens"],
                "vocab_size": manifest["tokenizer"]["vocab_size"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
