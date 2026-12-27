"""Load and verify prepared GPT-2 uint16 token streams."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_gpt2_token_streams(
    data_dir: str | Path,
    *,
    vocab_size: int = 50_257,
) -> tuple[np.memmap, np.memmap, str, str]:
    """Verify a prepared dataset and memory-map its train/validation token IDs.

    Returns train tokens, validation tokens, a canonical tokenizer metadata
    fingerprint, and the dataset manifest fingerprint.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 1:
        raise ValueError("vocab_size must be an integer greater than one.")

    root = Path(data_dir).expanduser().resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"GPT-2 dataset manifest is missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported GPT-2 dataset manifest schema.")
    if manifest.get("storage") != {"dtype": "uint16", "byte_order": "little"}:
        raise ValueError("GPT-2 dataset must use little-endian uint16 token storage.")

    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ValueError("Dataset manifest is missing tokenizer metadata.")
    if tokenizer.get("type") != "gpt2":
        raise ValueError("Dataset was not prepared with the GPT-2 tokenizer.")
    if tokenizer.get("vocab_size") != vocab_size or tokenizer.get("eot_token_id") != 50_256:
        raise ValueError("Dataset tokenizer metadata does not match the GPT-2 model vocabulary.")

    preprocessing = manifest.get("preprocessing")
    artifacts = manifest.get("artifacts")
    if not isinstance(preprocessing, dict) or not isinstance(artifacts, dict):
        raise ValueError("Dataset manifest is missing preprocessing or artifact records.")

    streams: list[np.memmap] = []
    for filename, count_key in (
        ("train.bin", "train_tokens"),
        ("validation.bin", "validation_tokens"),
    ):
        path = root / filename
        record: Any = artifacts.get(filename)
        if not path.is_file() or not isinstance(record, dict):
            raise FileNotFoundError(f"Dataset artifact is missing: {path}")
        token_count = preprocessing.get(count_key)
        if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count <= 0:
            raise ValueError(f"Manifest has an invalid token count for {filename}.")
        expected_bytes = token_count * np.dtype("<u2").itemsize
        if path.stat().st_size != expected_bytes or record.get("bytes") != expected_bytes:
            raise ValueError(f"Dataset artifact size does not match the manifest: {filename}.")
        actual_digest = sha256_file(path)
        if record.get("sha256") != actual_digest:
            raise ValueError(f"Dataset artifact checksum mismatch: {filename}.")
        if record.get("tokens") != token_count:
            raise ValueError(f"Dataset artifact token count mismatch: {filename}.")
        stream = np.memmap(path, dtype="<u2", mode="r", shape=(token_count,))
        if int(stream.min()) < 0 or int(stream.max()) >= vocab_size:
            raise ValueError(f"Dataset contains token IDs outside the model vocabulary: {filename}.")
        streams.append(stream)

    tokenizer_payload = json.dumps(
        tokenizer, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    tokenizer_sha256 = hashlib.sha256(tokenizer_payload).hexdigest()
    manifest_sha256 = sha256_file(manifest_path)
    return streams[0], streams[1], tokenizer_sha256, manifest_sha256
