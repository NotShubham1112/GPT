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


class ShardedTokenStream:
    """Read-only sequence view over multiple little-endian uint16 token memmaps."""

    def __init__(self, shards: list[np.memmap]) -> None:
        if not shards:
            raise ValueError("ShardedTokenStream requires at least one shard.")
        self._shards = shards
        offsets: list[int] = [0]
        for shard in shards:
            offsets.append(offsets[-1] + int(len(shard)))
        self._offsets = offsets
        self._total = offsets[-1]

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int | slice) -> np.ndarray | int:
        if isinstance(index, int):
            if index < 0:
                index += self._total
            if index < 0 or index >= self._total:
                raise IndexError("Token index out of range.")
            for idx, shard in enumerate(self._shards):
                start, end = self._offsets[idx], self._offsets[idx + 1]
                if start <= index < end:
                    return int(shard[index - start])
            raise IndexError("Token index out of range.")

        start, stop, step = index.indices(self._total)
        if step != 1:
            return np.concatenate(
                [np.asarray(self._shards[i], dtype="<u2") for i in range(len(self._shards))]
            )[start:stop:step]
        if start >= stop:
            return np.empty(0, dtype="<u2")
        parts: list[np.ndarray] = []
        for idx, shard in enumerate(self._shards):
            shard_start, shard_end = self._offsets[idx], self._offsets[idx + 1]
            if shard_end <= start:
                continue
            if shard_start >= stop:
                break
            local_start = max(0, start - shard_start)
            local_stop = min(shard_end - shard_start, stop - shard_start)
            parts.append(np.asarray(shard[local_start:local_stop], dtype="<u2"))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def close(self) -> None:
        """Close underlying memory maps (important on Windows before file deletion)."""
        for shard in self._shards:
            mmap = getattr(shard, "_mmap", None)
            if mmap is not None:
                mmap.close()


def _verify_and_open_stream(
    path: Path,
    record: Any,
    expected_tokens: int,
    vocab_size: int,
    label: str,
) -> np.memmap:
    if not path.is_file() or not isinstance(record, dict):
        raise FileNotFoundError(f"Dataset artifact is missing: {path}")
    if (
        isinstance(expected_tokens, bool)
        or not isinstance(expected_tokens, int)
        or expected_tokens <= 0
    ):
        raise ValueError(f"Manifest has an invalid token count for {label}.")
    expected_bytes = expected_tokens * np.dtype("<u2").itemsize
    if path.stat().st_size != expected_bytes or record.get("bytes") != expected_bytes:
        raise ValueError(f"Dataset artifact size does not match the manifest: {label}.")
    actual_digest = sha256_file(path)
    if record.get("sha256") != actual_digest:
        raise ValueError(f"Dataset artifact checksum mismatch: {label}.")
    if record.get("tokens") != expected_tokens:
        raise ValueError(f"Dataset artifact token count mismatch: {label}.")
    stream = np.memmap(path, dtype="<u2", mode="r", shape=(expected_tokens,))
    if int(stream.min()) < 0 or int(stream.max()) >= vocab_size:
        mmap = getattr(stream, "_mmap", None)
        if mmap is not None:
            mmap.close()
        raise ValueError(f"Out-of-vocabulary token ID in {label}.")
    return stream


def load_gpt2_token_streams(
    data_dir: str | Path,
    *,
    vocab_size: int = 50_257,
) -> tuple[np.memmap | ShardedTokenStream, np.memmap | ShardedTokenStream, str, str]:
    """Verify a prepared dataset and memory-map its train/validation token IDs.

    Supports both schema_version 1 (single ``train.bin`` / ``validation.bin``)
    and schema_version 2 (sharded ``train_00000.bin`` / ``validation_00000.bin``).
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
    if not isinstance(manifest, dict):
        raise ValueError("Unsupported GPT-2 dataset manifest schema.")
    schema_version = manifest.get("schema_version")
    if schema_version not in (1, 2):
        raise ValueError("Unsupported GPT-2 dataset manifest schema.")

    storage = manifest.get("storage")
    if (
        not isinstance(storage, dict)
        or storage.get("dtype") != "uint16"
        or storage.get("byte_order") != "little"
    ):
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

    loaded: list[np.memmap | ShardedTokenStream] = []
    if schema_version == 1:
        for filename, count_key in (
            ("train.bin", "train_tokens"),
            ("validation.bin", "validation_tokens"),
        ):
            stream = _verify_and_open_stream(
                root / filename,
                artifacts.get(filename),
                preprocessing.get(count_key),
                vocab_size,
                filename,
            )
            loaded.append(stream)
    else:
        shards_meta = manifest.get("shards")
        if not isinstance(shards_meta, dict):
            raise ValueError("Sharded dataset manifest is missing shards metadata.")
        for split_name, count_key in (
            ("train", "train_tokens"),
            ("validation", "validation_tokens"),
        ):
            split_shards = shards_meta.get(split_name)
            if not isinstance(split_shards, list) or not split_shards:
                raise ValueError(f"Manifest is missing shards for split '{split_name}'.")
            opened: list[np.memmap] = []
            total = 0
            try:
                for entry in split_shards:
                    if not isinstance(entry, dict) or not isinstance(entry.get("filename"), str):
                        raise ValueError(f"Invalid shard record in split '{split_name}'.")
                    filename = entry["filename"]
                    stream = _verify_and_open_stream(
                        root / filename,
                        artifacts.get(filename),
                        entry.get("tokens"),
                        vocab_size,
                        filename,
                    )
                    opened.append(stream)
                    total += int(len(stream))
                if total != preprocessing.get(count_key):
                    raise ValueError(f"Total shard token count mismatch for split '{split_name}'.")
            except Exception:
                for item in opened:
                    mmap = getattr(item, "_mmap", None)
                    if mmap is not None:
                        mmap.close()
                raise
            loaded.append(opened[0] if len(opened) == 1 else ShardedTokenStream(opened))

    tokenizer_payload = json.dumps(
        tokenizer, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    tokenizer_sha256 = hashlib.sha256(tokenizer_payload).hexdigest()
    manifest_sha256 = sha256_file(manifest_path)
    return loaded[0], loaded[1], tokenizer_sha256, manifest_sha256
