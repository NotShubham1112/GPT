"""Prepare reproducible, sharded GPT-2 uint16 token streams from FineWeb-Edu Parquet files."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from gpt.data.gpt2_stream import sha256_file
from gpt.tokenizer.gpt2 import GPT2Tokenizer

FINEWEB_EDU_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_EDU_CONFIG = "sample-10BT"
FINEWEB_EDU_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_EDU_SAMPLE_FILE = "sample/10BT/000_00000.parquet"


class _Tokenizer(Protocol):
    vocab_size: int
    eot_token_id: int

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]: ...

    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class FineWebEduFilterConfig:
    """Filtering and deduplication rules applied before tokenization."""

    min_chars: int = 100
    max_chars: int | None = None
    min_score: float | None = 2.0
    language: str | None = "en"
    deduplicate: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.min_chars, bool) or self.min_chars < 0:
            raise ValueError("min_chars must be a non-negative integer.")
        if self.max_chars is not None and (
            isinstance(self.max_chars, bool) or self.max_chars < self.min_chars
        ):
            raise ValueError("max_chars must be an integer >= min_chars.")
        if self.min_score is not None and (
            isinstance(self.min_score, bool) or not math.isfinite(self.min_score)
        ):
            raise ValueError("min_score must be finite when provided.")


def normalize_for_dedup(text: str) -> str:
    """Normalize text for exact deduplication (lowercase, collapsed whitespace)."""
    return " ".join(text.lower().split())


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_validation_document(doc_key: str, *, validation_fraction: float, seed: int) -> bool:
    """Assign a document deterministically to validation using SHA-256 bucketing."""
    digest = hashlib.sha256(f"{seed}:{doc_key}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return bucket < validation_fraction


class _ShardWriter:
    """Write little-endian uint16 tokens into fixed-max-size shard files."""

    def __init__(self, output_dir: Path, split: str, shard_size_tokens: int) -> None:
        self.output_dir = output_dir
        self.split = split
        self.shard_size_tokens = shard_size_tokens
        self.shard_index = 0
        self.current_tokens = 0
        self.total_tokens = 0
        self._tmp_path: Path | None = None
        self._handle: Any = None
        self.records: list[dict[str, Any]] = []
        self._written_paths: list[Path] = []

    def _open_next(self) -> None:
        filename = f"{self.split}_{self.shard_index:05d}.bin"
        final_path = self.output_dir / filename
        tmp_path = final_path.with_suffix(".bin.tmp")
        self._tmp_path = tmp_path
        self._handle = tmp_path.open("wb")
        self.current_tokens = 0

    def _finalize_current(self) -> None:
        if self._handle is None or self._tmp_path is None:
            return
        self._handle.close()
        self._handle = None
        filename = f"{self.split}_{self.shard_index:05d}.bin"
        final_path = self.output_dir / filename
        self._tmp_path.replace(final_path)
        self._written_paths.append(final_path)
        self.records.append(
            {
                "filename": filename,
                "sha256": sha256_file(final_path),
                "tokens": self.current_tokens,
                "bytes": final_path.stat().st_size,
            }
        )
        self._tmp_path = None
        self.shard_index += 1
        self.current_tokens = 0

    def write(self, token_ids: Sequence[int] | np.ndarray) -> int:
        """Append tokens across one or more shards and return the count written."""
        array = np.asarray(token_ids, dtype="<u2")
        if array.size == 0:
            return 0
        offset = 0
        remaining = int(array.size)
        while remaining > 0:
            if self._handle is None:
                self._open_next()
            space = self.shard_size_tokens - self.current_tokens
            take = min(space, remaining)
            array[offset : offset + take].tofile(self._handle)
            offset += take
            remaining -= take
            self.current_tokens += take
            self.total_tokens += take
            if self.current_tokens >= self.shard_size_tokens:
                self._finalize_current()
        return int(array.size)

    def close(self) -> list[dict[str, Any]]:
        """Flush and finalize any open shard."""
        if self._handle is not None:
            if self.current_tokens > 0:
                self._finalize_current()
            else:
                self._handle.close()
                self._handle = None
                if self._tmp_path is not None:
                    self._tmp_path.unlink(missing_ok=True)
                    self._tmp_path = None
        return list(self.records)

    def abort(self) -> None:
        """Close open handle and remove temporary and written shard files."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if self._tmp_path is not None:
            self._tmp_path.unlink(missing_ok=True)
            self._tmp_path = None
        for path in self._written_paths:
            path.unlink(missing_ok=True)
        self._written_paths.clear()


def iter_parquet_records(
    parquet_paths: Sequence[str | Path],
    *,
    text_column: str = "text",
    id_column: str = "id",
    score_column: str = "score",
    language_column: str = "language",
    batch_size: int = 1024,
) -> Iterator[dict[str, Any]]:
    """Stream document records from one or more Parquet files using PyArrow."""
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError(
            "PyArrow is required to read Parquet files. "
            "Install it with: uv pip install pyarrow"
        ) from error

    for raw_path in sorted((Path(p).expanduser().resolve() for p in parquet_paths), key=str):
        parquet_file = pq.ParquetFile(raw_path)
        available = set(parquet_file.schema_arrow.names)
        if text_column not in available:
            raise ValueError(f"Parquet file {raw_path} is missing required column '{text_column}'.")
        columns = [text_column]
        for col in (id_column, score_column, language_column):
            if col in available:
                columns.append(col)

        for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
            pydict = batch.to_pydict()
            num_rows = len(pydict[text_column])
            for index in range(num_rows):
                yield {
                    "text": pydict[text_column][index],
                    "id": pydict[id_column][index] if id_column in pydict else None,
                    "score": pydict[score_column][index] if score_column in pydict else None,
                    "language": pydict[language_column][index]
                    if language_column in pydict
                    else None,
                }


def _validate_split_and_shard_params(
    validation_fraction: float,
    shard_size_tokens: int,
    max_train_tokens: int | None,
    max_validation_tokens: int | None,
    split_seed: int,
) -> None:
    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not math.isfinite(validation_fraction)
        or not 0.0 < validation_fraction < 1.0
    ):
        raise ValueError("validation_fraction must be finite and strictly between 0 and 1.")
    if isinstance(shard_size_tokens, bool) or shard_size_tokens <= 0:
        raise ValueError("shard_size_tokens must be a positive integer.")
    if max_train_tokens is not None and (
        isinstance(max_train_tokens, bool) or max_train_tokens <= 0
    ):
        raise ValueError("max_train_tokens must be a positive integer when provided.")
    if max_validation_tokens is not None and (
        isinstance(max_validation_tokens, bool) or max_validation_tokens <= 0
    ):
        raise ValueError("max_validation_tokens must be a positive integer when provided.")
    if isinstance(split_seed, bool) or not isinstance(split_seed, int) or split_seed < 0:
        raise ValueError("split_seed must be a non-negative integer.")


def prepare_fineweb_edu_dataset(
    output_dir: str | Path,
    *,
    parquet_paths: Sequence[str | Path] | None = None,
    records: Iterable[dict[str, Any]] | None = None,
    source_repo: str = FINEWEB_EDU_REPO,
    source_config: str = FINEWEB_EDU_CONFIG,
    source_revision: str = FINEWEB_EDU_REVISION,
    filter_config: FineWebEduFilterConfig | None = None,
    validation_fraction: float = 0.01,
    split_seed: int = 1337,
    shard_size_tokens: int = 10_000_000,
    max_train_tokens: int | None = None,
    max_validation_tokens: int | None = None,
    tokenizer: _Tokenizer | None = None,
) -> dict[str, Any]:
    """Filter, deduplicate, split, tokenize, and shard FineWeb-Edu documents.

    Pass either ``parquet_paths`` (local Parquet files read with PyArrow) or an
    in-memory ``records`` iterable (useful for tests). Writes little-endian
    ``uint16`` shards and a schema_version 2 ``manifest.json`` with full
    provenance metadata.
    """
    if (parquet_paths is None) == (records is None):
        raise ValueError("Provide exactly one of parquet_paths or records.")

    _validate_split_and_shard_params(
        validation_fraction,
        shard_size_tokens,
        max_train_tokens,
        max_validation_tokens,
        split_seed,
    )

    active_filters = filter_config or FineWebEduFilterConfig()
    active_tokenizer = tokenizer or GPT2Tokenizer()
    if active_tokenizer.vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError("Tokenizer vocabulary does not fit in uint16 storage.")

    source_files: list[dict[str, Any]] = []
    stream: Iterable[dict[str, Any]]
    if parquet_paths is not None:
        if not parquet_paths:
            raise ValueError("At least one Parquet file is required.")
        resolved_paths = sorted((Path(p).expanduser().resolve() for p in parquet_paths), key=str)
        for path in resolved_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Parquet file does not exist: {path}")
            source_files.append(
                {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
        stream = iter_parquet_records(resolved_paths)
    else:
        assert records is not None
        stream = records

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_writer = _ShardWriter(destination, "train", shard_size_tokens)
    val_writer = _ShardWriter(destination, "validation", shard_size_tokens)

    seen_hashes: set[str] = set()
    stats: dict[str, int] = {
        "rows_seen": 0,
        "dropped_invalid_text": 0,
        "dropped_length": 0,
        "dropped_score": 0,
        "dropped_language": 0,
        "dropped_duplicate": 0,
        "capped_train_docs_skipped": 0,
        "capped_validation_docs_skipped": 0,
        "kept_train_docs": 0,
        "kept_validation_docs": 0,
    }

    try:
        for row in stream:
            train_full = (
                max_train_tokens is not None
                and train_writer.total_tokens >= max_train_tokens
            )
            val_full = (
                max_validation_tokens is not None
                and val_writer.total_tokens >= max_validation_tokens
            )
            if train_full and val_full:
                break

            stats["rows_seen"] += 1
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                stats["dropped_invalid_text"] += 1
                continue

            text_len = len(text)
            if text_len < active_filters.min_chars or (
                active_filters.max_chars is not None and text_len > active_filters.max_chars
            ):
                stats["dropped_length"] += 1
                continue

            if active_filters.min_score is not None:
                score = row.get("score")
                if score is not None and (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                    or float(score) < active_filters.min_score
                ):
                    stats["dropped_score"] += 1
                    continue

            if active_filters.language is not None:
                language = row.get("language")
                if (
                    language is not None
                    and str(language).lower() != active_filters.language.lower()
                ):
                    stats["dropped_language"] += 1
                    continue

            norm_hash = sha256_text(normalize_for_dedup(text))
            if active_filters.deduplicate:
                if norm_hash in seen_hashes:
                    stats["dropped_duplicate"] += 1
                    continue
                seen_hashes.add(norm_hash)

            raw_id = row.get("id")
            doc_key = str(raw_id) if raw_id not in (None, "") else norm_hash
            is_val = is_validation_document(
                doc_key,
                validation_fraction=validation_fraction,
                seed=split_seed,
            )

            if is_val and val_full:
                stats["capped_validation_docs_skipped"] += 1
                continue
            if not is_val and train_full:
                stats["capped_train_docs_skipped"] += 1
                continue

            token_ids = active_tokenizer.encode(text)
            token_ids.append(active_tokenizer.eot_token_id)

            if is_val:
                if max_validation_tokens is not None:
                    remaining = max_validation_tokens - val_writer.total_tokens
                    if len(token_ids) > remaining:
                        token_ids = token_ids[:remaining]
                val_writer.write(token_ids)
                stats["kept_validation_docs"] += 1
            else:
                if max_train_tokens is not None:
                    remaining = max_train_tokens - train_writer.total_tokens
                    if len(token_ids) > remaining:
                        token_ids = token_ids[:remaining]
                train_writer.write(token_ids)
                stats["kept_train_docs"] += 1

        if train_writer.total_tokens == 0 or val_writer.total_tokens == 0:
            raise ValueError(
                "Dataset produced an empty train or validation split "
                f"(train_tokens={train_writer.total_tokens}, "
                f"validation_tokens={val_writer.total_tokens})."
            )

        train_shards = train_writer.close()
        val_shards = val_writer.close()
    except Exception:
        train_writer.abort()
        val_writer.abort()
        raise

    artifacts: dict[str, dict[str, Any]] = {}
    for shard in (*train_shards, *val_shards):
        artifacts[shard["filename"]] = {
            "sha256": shard["sha256"],
            "tokens": shard["tokens"],
            "bytes": shard["bytes"],
        }

    total_tokens = train_writer.total_tokens + val_writer.total_tokens
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "dataset_name": "fineweb_edu",
        "source": {
            "repo": source_repo,
            "config": source_config,
            "revision": source_revision,
            "files": source_files,
        },
        "filters": asdict(active_filters),
        "stats": {
            **stats,
            "train_tokens": train_writer.total_tokens,
            "validation_tokens": val_writer.total_tokens,
            "total_tokens": total_tokens,
        },
        "preprocessing": {
            "encoding": "UTF-8",
            "normalization": "none_before_tokenization",
            "dedup_method": "sha256_lowercase_collapsed_whitespace"
            if active_filters.deduplicate
            else "disabled",
            "document_separator": "GPT-2 EOT token appended to each document",
            "split_method": "deterministic_sha256_document_hash",
            "split_seed": split_seed,
            "validation_fraction_requested": validation_fraction,
            "max_train_tokens": max_train_tokens,
            "max_validation_tokens": max_validation_tokens,
            "total_tokens": total_tokens,
            "train_tokens": train_writer.total_tokens,
            "validation_tokens": val_writer.total_tokens,
        },
        "tokenizer": active_tokenizer.to_dict(),
        "storage": {
            "dtype": "uint16",
            "byte_order": "little",
            "sharded": True,
            "shard_size_tokens": shard_size_tokens,
        },
        "shards": {
            "train": train_shards,
            "validation": val_shards,
        },
        "artifacts": artifacts,
    }

    manifest_path = destination / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest
