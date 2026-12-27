"""Prepare deterministic GPT-2 token streams from local UTF-8 text files."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from gpt.tokenizer.gpt2 import GPT2Tokenizer


class _Tokenizer(Protocol):
    vocab_size: int
    eot_token_id: int

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]: ...

    def to_dict(self) -> dict[str, Any]: ...


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_gpt2_dataset(
    input_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    validation_fraction: float = 0.01,
    tokenizer: _Tokenizer | None = None,
) -> dict[str, Any]:
    """Tokenize ordered UTF-8 text documents into uint16 train/validation streams.

    Inputs are processed in lexicographic path order. Each file is treated as a
    document and terminated with GPT-2's EOT token. A contiguous tail holdout
    is used; no random shuffling or text normalization is performed.

    The implementation performs two tokenization passes so token counts and
    the exact split boundary are known before writing final binary artifacts.
    It avoids holding the complete corpus token stream in RAM, although each
    individual source text file is read into memory.
    """
    if not input_paths:
        raise ValueError("At least one input text file is required.")
    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not math.isfinite(validation_fraction)
        or not 0.0 < validation_fraction < 1.0
    ):
        raise ValueError("validation_fraction must be finite and strictly between 0 and 1.")

    paths = sorted((Path(path).expanduser().resolve() for path in input_paths), key=str)
    if len(set(paths)) != len(paths):
        raise ValueError("Input paths must be unique.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input text file does not exist: {path}")
        if path.suffix.lower() != ".txt":
            raise ValueError(f"Input must be a .txt file: {path}")

    active_tokenizer = tokenizer or GPT2Tokenizer()
    vocab_size = active_tokenizer.vocab_size
    if vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError("Tokenizer vocabulary does not fit in uint16 storage.")

    source_records = [
        {
            "path": str(path),
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in paths
    ]

    def encode_document(path: Path) -> list[int]:
        with path.open("r", encoding="utf-8", newline="") as file:
            text = file.read()
        ids = active_tokenizer.encode(text)
        ids.append(active_tokenizer.eot_token_id)
        return ids

    token_count = sum(len(encode_document(path)) for path in paths)
    validation_count = max(1, int(token_count * validation_fraction))
    train_count = token_count - validation_count
    if train_count < 1:
        raise ValueError(
            "Corpus is too small to produce non-empty train and validation splits."
        )
    split_index = train_count

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_path = destination / "train.bin"
    validation_path = destination / "validation.bin"
    temporary_path = destination / ".all_tokens.tmp"

    train_temporary = train_path.with_suffix(".bin.tmp")
    validation_temporary = validation_path.with_suffix(".bin.tmp")
    try:
        written_tokens = 0
        with temporary_path.open("wb") as stream:
            for path in paths:
                encoded = encode_document(path)
                np.asarray(encoded, dtype="<u2").tofile(stream)
                written_tokens += len(encoded)
        if written_tokens != token_count or any(
            _sha256(path) != record["sha256"]
            for path, record in zip(paths, source_records, strict=True)
        ):
            raise RuntimeError(
                "Source files changed during preparation; dataset was not finalized."
            )

        tokens = np.memmap(temporary_path, dtype="<u2", mode="r", shape=(token_count,))
        tokens[:split_index].tofile(train_temporary)
        tokens[split_index:].tofile(validation_temporary)
        del tokens
        train_temporary.replace(train_path)
        validation_temporary.replace(validation_path)
    finally:
        temporary_path.unlink(missing_ok=True)
        train_temporary.unlink(missing_ok=True)
        validation_temporary.unlink(missing_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset_name": "local_gpt2_text",
        "sources": source_records,
        "preprocessing": {
            "encoding": "UTF-8",
            "normalization": "none",
            "document_order": "lexicographic_absolute_path",
            "document_separator": "GPT-2 EOT token appended to each file",
            "split_method": "contiguous_token_tail_holdout",
            "validation_fraction_requested": validation_fraction,
            "split_index": split_index,
            "total_tokens": token_count,
            "train_tokens": split_index,
            "validation_tokens": validation_count,
        },
        "tokenizer": active_tokenizer.to_dict(),
        "storage": {"dtype": "uint16", "byte_order": "little"},
        "artifacts": {
            train_path.name: {
                "sha256": _sha256(train_path),
                "tokens": split_index,
                "bytes": train_path.stat().st_size,
            },
            validation_path.name: {
                "sha256": _sha256(validation_path),
                "tokens": validation_count,
                "bytes": validation_path.stat().st_size,
            },
        },
    }
    manifest_path = destination / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest
