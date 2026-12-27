"""Unit tests for the reproducible FineWeb-Edu GPT-2 dataset pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from gpt.data.gpt2_stream import ShardedTokenStream, load_gpt2_token_streams
from gpt.data.prepare_fineweb_edu import (
    FINEWEB_EDU_CONFIG,
    FINEWEB_EDU_REPO,
    FINEWEB_EDU_REVISION,
    FineWebEduFilterConfig,
    is_validation_document,
    normalize_for_dedup,
    prepare_fineweb_edu_dataset,
)


class _FakeGPT2Tokenizer:
    vocab_size = 50_257
    eot_token_id = 50_256

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]:
        del allow_eot
        return [ord(char) % 256 for char in text]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "gpt2",
            "encoding_name": "gpt2",
            "vocab_size": self.vocab_size,
            "eot_token_id": self.eot_token_id,
        }


def _close_stream(stream: np.memmap | ShardedTokenStream) -> None:
    if isinstance(stream, ShardedTokenStream):
        stream.close()
        return
    mmap = getattr(stream, "_mmap", None)
    if mmap is not None:
        mmap.close()


class FineWebEduPipelineTests(unittest.TestCase):
    def test_normalization_and_deterministic_split(self) -> None:
        self.assertEqual(
            normalize_for_dedup("  Hello   WORLD\n\tTest  "),
            "hello world test",
        )
        first = is_validation_document("doc-123", validation_fraction=0.25, seed=1337)
        second = is_validation_document("doc-123", validation_fraction=0.25, seed=1337)
        self.assertEqual(first, second)

    def test_filtering_deduplication_and_manifest_provenance(self) -> None:
        records = [
            {"id": "d1", "text": "   ", "score": 4.0, "language": "en"},
            {"id": "d2", "text": "short", "score": 4.0, "language": "en"},
            {"id": "d3", "text": "x" * 200, "score": 1.0, "language": "en"},
            {"id": "d4", "text": "y" * 200, "score": 4.0, "language": "fr"},
        ]
        # Add enough distinct documents to populate both train and validation.
        for i in range(40):
            records.append(
                {
                    "id": f"valid-{i}",
                    "text": f"Educational sample document number {i}. " * 4,
                    "score": 3.5,
                    "language": "en",
                }
            )
        # Exact duplicate with different casing and extra whitespace.
        records.append(
            {
                "id": "dup-0",
                "text": "  EDUCATIONAL sample document   number 0. " * 4,
                "score": 4.5,
                "language": "en",
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_fineweb_edu_dataset(
                tmp,
                records=records,
                filter_config=FineWebEduFilterConfig(
                    min_chars=20,
                    min_score=2.0,
                    language="en",
                    deduplicate=True,
                ),
                validation_fraction=0.25,
                split_seed=1337,
                shard_size_tokens=1_000,
                tokenizer=_FakeGPT2Tokenizer(),
            )

            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["source"]["repo"], FINEWEB_EDU_REPO)
            self.assertEqual(manifest["source"]["config"], FINEWEB_EDU_CONFIG)
            self.assertEqual(manifest["source"]["revision"], FINEWEB_EDU_REVISION)

            stats = manifest["stats"]
            self.assertEqual(stats["dropped_invalid_text"], 1)
            self.assertEqual(stats["dropped_length"], 1)
            self.assertEqual(stats["dropped_score"], 1)
            self.assertEqual(stats["dropped_language"], 1)
            self.assertEqual(stats["dropped_duplicate"], 1)
            self.assertEqual(stats["kept_train_docs"] + stats["kept_validation_docs"], 40)
            self.assertGreater(len(manifest["shards"]["train"]), 1)

            train, val, tok_hash, man_hash = load_gpt2_token_streams(tmp)
            try:
                self.assertIsInstance(train, ShardedTokenStream)
                self.assertEqual(len(train), stats["train_tokens"])
                self.assertEqual(len(val), stats["validation_tokens"])
                self.assertEqual(len(tok_hash), 64)
                self.assertEqual(len(man_hash), 64)
                # Verify slice across shard boundary.
                cross = train[990:1010]
                self.assertEqual(len(cross), 20)
                self.assertEqual(int(train[0]), ord("E"))
            finally:
                _close_stream(train)
                _close_stream(val)

    def test_single_shard_returns_memmap_and_respects_caps(self) -> None:
        records = [
            {
                "id": f"doc-{i}",
                "text": f"Token stream document {i} content. " * 3,
                "score": 3.0,
                "language": "en",
            }
            for i in range(60)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_fineweb_edu_dataset(
                tmp,
                records=records,
                filter_config=FineWebEduFilterConfig(min_chars=10, min_score=2.0, language="en"),
                validation_fraction=0.25,
                split_seed=7,
                shard_size_tokens=100_000,
                max_train_tokens=500,
                max_validation_tokens=120,
                tokenizer=_FakeGPT2Tokenizer(),
            )
            self.assertEqual(manifest["stats"]["train_tokens"], 500)
            self.assertEqual(manifest["stats"]["validation_tokens"], 120)
            self.assertEqual(len(manifest["shards"]["train"]), 1)
            self.assertEqual(len(manifest["shards"]["validation"]), 1)

            train, val, _, _ = load_gpt2_token_streams(tmp)
            try:
                self.assertIsInstance(train, np.memmap)
                self.assertIsInstance(val, np.memmap)
                self.assertEqual(len(train), 500)
                self.assertEqual(len(val), 120)
            finally:
                _close_stream(train)
                _close_stream(val)

    def test_checksum_mismatch_rejected(self) -> None:
        records = [
            {"id": f"d-{i}", "text": f"Sample educational text {i}. " * 4, "score": 3.0}
            for i in range(40)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_fineweb_edu_dataset(
                tmp,
                records=records,
                filter_config=FineWebEduFilterConfig(min_chars=10, language=None),
                validation_fraction=0.25,
                split_seed=42,
                shard_size_tokens=10_000,
                tokenizer=_FakeGPT2Tokenizer(),
            )
            shard_name = manifest["shards"]["train"][0]["filename"]
            shard_path = Path(tmp) / shard_name
            data = bytearray(shard_path.read_bytes())
            data[0] ^= 0xFF
            shard_path.write_bytes(data)

            with self.assertRaises(ValueError):
                load_gpt2_token_streams(tmp)

    def test_document_split_is_order_independent(self) -> None:
        records = [
            {"id": f"order-{i}", "text": f"Document body {i}. " * 4, "score": 3.0, "language": "en"}
            for i in range(40)
        ]
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            man_a = prepare_fineweb_edu_dataset(
                tmp_a,
                records=records,
                filter_config=FineWebEduFilterConfig(min_chars=10),
                validation_fraction=0.25,
                split_seed=123,
                tokenizer=_FakeGPT2Tokenizer(),
            )
            man_b = prepare_fineweb_edu_dataset(
                tmp_b,
                records=list(reversed(records)),
                filter_config=FineWebEduFilterConfig(min_chars=10),
                validation_fraction=0.25,
                split_seed=123,
                tokenizer=_FakeGPT2Tokenizer(),
            )
            self.assertEqual(man_a["stats"]["kept_train_docs"], man_b["stats"]["kept_train_docs"])
            self.assertEqual(
                man_a["stats"]["kept_validation_docs"], man_b["stats"]["kept_validation_docs"]
            )
            self.assertEqual(man_a["stats"]["train_tokens"], man_b["stats"]["train_tokens"])
            self.assertEqual(
                man_a["stats"]["validation_tokens"], man_b["stats"]["validation_tokens"]
            )

    def test_interrupted_preprocessing_leaves_no_manifest_or_shards(self) -> None:
        def failing_stream():
            for i in range(10):
                yield {
                    "id": f"doc-{i}",
                    "text": f"Educational paragraph {i}. " * 4,
                    "score": 3.0,
                    "language": "en",
                }
            raise RuntimeError("Simulated interruption mid-stream")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                prepare_fineweb_edu_dataset(
                    tmp,
                    records=failing_stream(),
                    filter_config=FineWebEduFilterConfig(min_chars=10),
                    validation_fraction=0.25,
                    split_seed=99,
                    shard_size_tokens=100,
                    tokenizer=_FakeGPT2Tokenizer(),
                )
            remaining = sorted(p.name for p in Path(tmp).iterdir())
            self.assertEqual(remaining, [])


if __name__ == "__main__":
    unittest.main()
