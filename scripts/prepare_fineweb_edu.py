"""Download (optional) and prepare a reproducible FineWeb-Edu GPT-2 dataset."""

from __future__ import annotations

import argparse
import glob
import json
import sys
import urllib.request
from pathlib import Path

from gpt.data.prepare_fineweb_edu import (
    FINEWEB_EDU_CONFIG,
    FINEWEB_EDU_REPO,
    FINEWEB_EDU_REVISION,
    FINEWEB_EDU_SAMPLE_FILE,
    FineWebEduFilterConfig,
    prepare_fineweb_edu_dataset,
)


def _download_parquet_shard(
    *,
    repo: str,
    revision: str,
    remote_file: str,
    cache_dir: Path,
) -> Path:
    """Download a pinned Parquet shard from Hugging Face Hub."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{remote_file}"
    destination = cache_dir / Path(remote_file).name
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"Using cached Parquet shard: {destination}", file=sys.stderr)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".parquet.tmp")
    print(f"Downloading {url} -> {destination}", file=sys.stderr)
    try:
        urllib.request.urlretrieve(url, temporary)
        if temporary.stat().st_size == 0:
            raise RuntimeError("Downloaded Parquet shard is empty.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Filter, deduplicate, split, tokenize, and shard FineWeb-Edu Parquet files "
            "into uint16 GPT-2 token streams."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Local Parquet paths or globs. Omit when using --download.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download a pinned FineWeb-Edu Parquet shard from Hugging Face Hub.",
    )
    parser.add_argument(
        "--remote-file",
        default=FINEWEB_EDU_SAMPLE_FILE,
        help=f"Remote Parquet path inside the dataset repo (default: {FINEWEB_EDU_SAMPLE_FILE}).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw/fineweb-edu"),
        help="Cache directory for downloaded Parquet shards.",
    )
    parser.add_argument("--repo", default=FINEWEB_EDU_REPO)
    parser.add_argument("--config", default=FINEWEB_EDU_CONFIG)
    parser.add_argument("--revision", default=FINEWEB_EDU_REVISION)
    parser.add_argument("--output-dir", type=Path, default=Path("data/fineweb_edu"))
    parser.add_argument("--validation-fraction", type=float, default=0.01)
    parser.add_argument("--split-seed", type=int, default=1337)
    parser.add_argument("--shard-size-tokens", type=int, default=10_000_000)
    parser.add_argument("--max-train-tokens", type=int, default=10_000_000)
    parser.add_argument("--max-validation-tokens", type=int, default=200_000)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--max-chars", type=int)
    parser.add_argument("--min-score", type=float, default=2.0)
    parser.add_argument("--no-score-filter", action="store_true")
    parser.add_argument("--language", default="en")
    parser.add_argument("--no-language-filter", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.download and args.inputs:
        print("Pass either local Parquet inputs or --download, not both.", file=sys.stderr)
        return 2
    if not args.download and not args.inputs:
        print("Provide local Parquet file(s) or pass --download.", file=sys.stderr)
        return 2

    try:
        if args.download:
            parquet_paths = [
                _download_parquet_shard(
                    repo=args.repo,
                    revision=args.revision,
                    remote_file=args.remote_file,
                    cache_dir=args.cache_dir / args.revision,
                )
            ]
        else:
            parquet_paths = []
            for pattern in args.inputs:
                matches = glob.glob(pattern) or [pattern]
                parquet_paths.extend(Path(match) for match in matches)

        filter_config = FineWebEduFilterConfig(
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            min_score=None if args.no_score_filter else args.min_score,
            language=None if args.no_language_filter else args.language,
            deduplicate=not args.no_dedup,
        )
        manifest = prepare_fineweb_edu_dataset(
            args.output_dir,
            parquet_paths=parquet_paths,
            source_repo=args.repo,
            source_config=args.config,
            source_revision=args.revision,
            filter_config=filter_config,
            validation_fraction=args.validation_fraction,
            split_seed=args.split_seed,
            shard_size_tokens=args.shard_size_tokens,
            max_train_tokens=args.max_train_tokens,
            max_validation_tokens=args.max_validation_tokens,
        )
        print(
            json.dumps(
                {
                    "output_dir": str(args.output_dir.resolve()),
                    "revision": manifest["source"]["revision"],
                    "train_tokens": manifest["stats"]["train_tokens"],
                    "validation_tokens": manifest["stats"]["validation_tokens"],
                    "train_shards": len(manifest["shards"]["train"]),
                    "validation_shards": len(manifest["shards"]["validation"]),
                    "dropped_duplicate": manifest["stats"]["dropped_duplicate"],
                },
                indent=2,
            )
        )
        return 0
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"FineWeb-Edu preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
