"""Download and prepare the Tiny Shakespeare character-modeling corpus."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from gpt.data.prepare import prepare_text_dataset, sha256_bytes

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/"
    "data/tinyshakespeare/input.txt"
)
# SHA-256 recorded in the TensorFlow Datasets Tiny Shakespeare download metadata.
DEFAULT_SOURCE_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024


def download_source(url: str, expected_sha256: str) -> bytes:
    """Download the source corpus and verify it before returning any content."""
    request = Request(url, headers={"User-Agent": "gpt-from-scratch/0.1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            content = response.read(MAX_DOWNLOAD_BYTES + 1)
    except (TimeoutError, URLError, OSError) as error:
        raise RuntimeError(f"Could not download dataset from {url}: {error}") from error

    if len(content) > MAX_DOWNLOAD_BYTES:
        raise ValueError(
            f"Downloaded file exceeds the {MAX_DOWNLOAD_BYTES}-byte safety limit."
        )

    actual_sha256 = sha256_bytes(content)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "Dataset checksum mismatch. "
            f"Expected {expected_sha256}, received {actual_sha256}. "
            "The upstream file may have changed; inspect its provenance before updating "
            "the pinned checksum."
        )
    return content


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface."""
    parser = argparse.ArgumentParser(
        description="Prepare a reproducible character-level text dataset."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Use a local UTF-8 text file instead of downloading Tiny Shakespeare.",
    )
    parser.add_argument(
        "--raw-file",
        type=Path,
        default=ROOT / "data" / "raw" / "tinyshakespeare.txt",
        help="Path for the verified raw download (default: data/raw/tinyshakespeare.txt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed",
        help="Directory for train/validation splits and metadata.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="Fraction of characters reserved as the contiguous validation tail (default: 0.1).",
    )
    return parser


def main() -> int:
    """Run the dataset preparation workflow."""
    args = build_parser().parse_args()

    if args.input_file is not None:
        input_path = args.input_file.expanduser().resolve()
        try:
            raw_content = input_path.read_bytes()
        except OSError as error:
            print(f"Could not read input file: {error}", file=sys.stderr)
            return 1

        source = {
            "kind": "local_file",
            "name": input_path.name,
            "sha256": hashlib.sha256(raw_content).hexdigest(),
        }
        dataset_name = input_path.stem
    else:
        raw_path = args.raw_file.expanduser()
        raw_path = raw_path if raw_path.is_absolute() else ROOT / raw_path

        try:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            if raw_path.exists():
                raw_content = raw_path.read_bytes()
                actual_sha256 = hashlib.sha256(raw_content).hexdigest()
                if actual_sha256 != DEFAULT_SOURCE_SHA256:
                    print(
                        f"Existing raw dataset has an unexpected SHA-256: {raw_path}\n"
                        "Move it aside or choose another --raw-file path before downloading.",
                        file=sys.stderr,
                    )
                    return 1
            else:
                raw_content = download_source(DEFAULT_SOURCE_URL, DEFAULT_SOURCE_SHA256)
                raw_path.write_bytes(raw_content)
        except (OSError, RuntimeError, ValueError) as error:
            print(str(error), file=sys.stderr)
            return 1

        source = {
            "kind": "pinned_http_source",
            "url": DEFAULT_SOURCE_URL,
            "revision": "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e",
            "sha256": hashlib.sha256(raw_content).hexdigest(),
        }
        dataset_name = "tiny_shakespeare"

    try:
        text = raw_content.decode("utf-8")
    except UnicodeDecodeError as error:
        print(f"Input file is not valid UTF-8: {error}", file=sys.stderr)
        return 1

    try:
        manifest = prepare_text_dataset(
            text,
            args.output_dir,
            source=source,
            validation_fraction=args.validation_fraction,
            dataset_name=dataset_name,
        )
    except (OSError, ValueError) as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        return 1

    print("Dataset preparation complete.")
    print(f"Dataset: {manifest['dataset_name']}")
    print(f"Characters: {manifest['preprocessing']['total_characters']:,}")
    print(f"Vocabulary size: {manifest['tokenizer']['vocabulary_size']}")
    print(f"Train characters: {manifest['preprocessing']['train_characters']:,}")
    print(f"Validation characters: {manifest['preprocessing']['validation_characters']:,}")
    print(f"Artifacts: {args.output_dir.resolve()}")
    print(f"Manifest: {(args.output_dir / 'manifest.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
