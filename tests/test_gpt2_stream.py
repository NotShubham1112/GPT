"""Tests for verified GPT-2 token-stream loading."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from gpt.data.gpt2_stream import load_gpt2_token_streams


class GPT2StreamLoaderTests(unittest.TestCase):
    def _write_dataset(self, root: Path) -> None:
        train = root / "train.bin"
        validation = root / "validation.bin"
        train.write_bytes(bytes([1, 0, 2, 0, 3, 0]))
        validation.write_bytes(bytes([4, 0, 5, 0]))
        tokenizer = {
            "schema_version": 1,
            "type": "gpt2",
            "encoding": "gpt2",
            "vocab_size": 50257,
            "eot_token": "<|endoftext|>",
            "eot_token_id": 50256,
        }
        manifest = {
            "schema_version": 1,
            "tokenizer": tokenizer,
            "storage": {"dtype": "uint16", "byte_order": "little"},
            "preprocessing": {"train_tokens": 3, "validation_tokens": 2},
            "artifacts": {
                "train.bin": {
                    "sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
                    "tokens": 3,
                    "bytes": 6,
                },
                "validation.bin": {
                    "sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
                    "tokens": 2,
                    "bytes": 4,
                },
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_loads_verified_streams_and_returns_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            train = validation = None
            try:
                root = Path(directory)
                self._write_dataset(root)
                train, validation, tokenizer_hash, manifest_hash = load_gpt2_token_streams(root)
                self.assertEqual(train.tolist(), [1, 2, 3])
                self.assertEqual(validation.tolist(), [4, 5])
                self.assertEqual(len(tokenizer_hash), 64)
                self.assertEqual(len(manifest_hash), 64)
            finally:
                for stream in (train, validation):
                    if stream is not None:
                        stream._mmap.close()

    def test_rejects_artifact_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_dataset(root)
            (root / "train.bin").write_bytes(bytes([9, 0, 2, 0, 3, 0]))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_gpt2_token_streams(root)

    def test_rejects_tokenizer_vocab_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_dataset(root)
            with self.assertRaisesRegex(ValueError, "tokenizer metadata"):
                load_gpt2_token_streams(root, vocab_size=128)


if __name__ == "__main__":
    unittest.main()
