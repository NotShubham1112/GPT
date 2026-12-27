"""Write deterministic train/validation text, tokenizer, and provenance metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from gpt.data.split import split_text
from gpt.tokenizer.character import CharacterTokenizer


def sha256_bytes(content: bytes) -> str:
    """Return the lowercase SHA-256 digest of bytes."""
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading the complete file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_utf8(path: Path, content: str) -> None:
    """Write UTF-8 text without platform-specific newline conversion."""
    with path.open("w", encoding="utf-8", newline="") as file:
        file.write(content)


def prepare_text_dataset(
    text: str,
    output_dir: str | Path,
    *,
    source: dict[str, Any],
    validation_fraction: float = 0.1,
    dataset_name: str = "custom_text",
) -> dict[str, Any]:
    """Create reproducible text splits and their tokenizer/manifest artifacts.

    The tokenizer vocabulary is built from all unique characters in the source
    corpus before the contiguous split. This records the complete character
    inventory without using validation-token frequencies for optimization.
    """
    if not text:
        raise ValueError("Dataset text must not be empty.")

    train_text, validation_text = split_text(text, validation_fraction)
    tokenizer = CharacterTokenizer.from_text(text)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    train_path = destination / "train.txt"
    validation_path = destination / "validation.txt"
    tokenizer_path = destination / "tokenizer.json"
    manifest_path = destination / "manifest.json"

    _write_utf8(train_path, train_text)
    _write_utf8(validation_path, validation_text)
    tokenizer.save(tokenizer_path)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset_name": dataset_name,
        "source": source,
        "preprocessing": {
            "encoding": "UTF-8",
            "normalization": "none",
            "split_method": "contiguous_tail_holdout",
            "validation_fraction": validation_fraction,
            "split_index": len(train_text),
            "total_characters": len(text),
            "train_characters": len(train_text),
            "validation_characters": len(validation_text),
        },
        "tokenizer": {
            "type": "character",
            "schema_version": tokenizer.schema_version,
            "vocabulary_size": tokenizer.vocab_size,
            "vocabulary_source": "all_unique_characters_in_source_corpus",
            "artifact": tokenizer_path.name,
        },
        "artifacts": {
            train_path.name: {
                "sha256": sha256_file(train_path),
                "characters": len(train_text),
            },
            validation_path.name: {
                "sha256": sha256_file(validation_path),
                "characters": len(validation_text),
            },
            tokenizer_path.name: {
                "sha256": sha256_file(tokenizer_path),
            },
        },
    }

    serialized_manifest = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    _write_utf8(manifest_path, serialized_manifest)
    return manifest
