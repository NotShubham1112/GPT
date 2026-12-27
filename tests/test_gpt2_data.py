"""Tests for deterministic GPT-2 token dataset preparation."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gpt.data.prepare_gpt2 import prepare_gpt2_dataset


class FakeTokenizer:
    vocab_size = 128
    eot_token_id = 127

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]:
        del allow_eot
        return [ord(character) % 127 for character in text]

    def to_dict(self) -> dict[str, object]:
        return {"type": "fake", "vocab_size": self.vocab_size}


class PrepareGPT2DatasetTests(unittest.TestCase):
    def test_writes_uint16_contiguous_split_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "b.txt"
            second = root / "a.txt"
            first.write_text("BC", encoding="utf-8")
            second.write_text("A", encoding="utf-8")
            output = root / "prepared"

            manifest = prepare_gpt2_dataset(
                [first, second],
                output,
                validation_fraction=0.25,
                tokenizer=FakeTokenizer(),
            )

            train = np.fromfile(output / "train.bin", dtype=np.uint16)
            validation = np.fromfile(output / "validation.bin", dtype=np.uint16)
            combined = np.concatenate((train, validation))

            # Lexicographic file order: a.txt then b.txt; each gets an EOT.
            np.testing.assert_array_equal(combined, [65, 127, 66, 67, 127])
            self.assertEqual(train.size, 4)
            self.assertEqual(validation.size, 1)
            self.assertEqual(manifest["preprocessing"]["split_index"], 4)
            self.assertEqual(manifest["storage"]["dtype"], "uint16")

            loaded = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded, manifest)
            for name in ("train.bin", "validation.bin"):
                digest = hashlib.sha256((output / name).read_bytes()).hexdigest()
                self.assertEqual(manifest["artifacts"][name]["sha256"], digest)

    def test_rejects_empty_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "At least one"):
                prepare_gpt2_dataset([], Path(temporary), tokenizer=FakeTokenizer())

    def test_rejects_invalid_validation_fraction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "data.txt"
            source.write_text("text", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "validation_fraction"):
                prepare_gpt2_dataset(
                    [source],
                    Path(temporary) / "out",
                    validation_fraction=1.0,
                    tokenizer=FakeTokenizer(),
                )

    def test_rejects_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                prepare_gpt2_dataset(
                    [Path(temporary) / "missing.txt"],
                    Path(temporary) / "out",
                    tokenizer=FakeTokenizer(),
                )


if __name__ == "__main__":
    unittest.main()
