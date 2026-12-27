"""Tests for deterministic splits, preparation, and next-token batches."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from gpt.data import create_next_token_batch, prepare_text_dataset, split_text


class TextSplitTests(unittest.TestCase):
    def test_split_preserves_order_and_contents(self) -> None:
        text = "abcdefghij"
        train_text, validation_text = split_text(text, 0.2)
        self.assertEqual(train_text, "abcdefgh")
        self.assertEqual(validation_text, "ij")
        self.assertEqual(train_text + validation_text, text)

    def test_split_is_deterministic(self) -> None:
        text = "one\ntwo\nthree\nfour\n"
        self.assertEqual(split_text(text), split_text(text))

    def test_invalid_splits_are_rejected(self) -> None:
        for fraction in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                split_text("some text", fraction)
        with self.assertRaises(ValueError):
            split_text("")
        with self.assertRaises(ValueError):
            split_text("x", 0.5)


class NextTokenBatchTests(unittest.TestCase):
    def test_batch_shapes_and_shifted_targets(self) -> None:
        tokens = list(range(20))
        inputs, targets = create_next_token_batch(
            tokens,
            batch_size=4,
            sequence_length=5,
            rng=random.Random(123),
        )
        self.assertEqual(len(inputs), 4)
        self.assertEqual(len(targets), 4)
        for input_row, target_row in zip(inputs, targets, strict=True):
            self.assertEqual(len(input_row), 5)
            self.assertEqual(len(target_row), 5)
            self.assertEqual(input_row[1:], target_row[:-1])

    def test_seeded_batches_are_reproducible(self) -> None:
        tokens = list(range(100))
        first = create_next_token_batch(
            tokens, batch_size=3, sequence_length=8, rng=random.Random(42)
        )
        second = create_next_token_batch(
            tokens, batch_size=3, sequence_length=8, rng=random.Random(42)
        )
        self.assertEqual(first, second)

    def test_invalid_batch_arguments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            create_next_token_batch(
                [1, 2, 3], batch_size=0, sequence_length=2, rng=random.Random(1)
            )
        with self.assertRaises(ValueError):
            create_next_token_batch(
                [1, 2, 3], batch_size=1, sequence_length=0, rng=random.Random(1)
            )
        with self.assertRaises(ValueError):
            create_next_token_batch(
                [1, 2, 3], batch_size=1, sequence_length=3, rng=random.Random(1)
            )


class DatasetPreparationTests(unittest.TestCase):
    def test_preparation_writes_artifacts_and_manifest(self) -> None:
        text = "abcdefghij" * 10
        source = {"kind": "test_fixture", "sha256": "fixture"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "processed"
            manifest = prepare_text_dataset(
                text,
                output,
                source=source,
                validation_fraction=0.2,
                dataset_name="test-corpus",
            )

            self.assertEqual((output / "train.txt").read_text(encoding="utf-8"), text[:80])
            self.assertEqual(
                (output / "validation.txt").read_text(encoding="utf-8"), text[80:]
            )
            self.assertTrue((output / "tokenizer.json").is_file())
            self.assertTrue((output / "manifest.json").is_file())

            saved_manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_manifest, manifest)
            self.assertEqual(manifest["dataset_name"], "test-corpus")
            self.assertEqual(manifest["tokenizer"]["vocabulary_size"], 10)
            self.assertEqual(
                manifest["preprocessing"]["split_method"], "contiguous_tail_holdout"
            )

    def test_empty_dataset_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                prepare_text_dataset("", directory, source={"kind": "test"})


if __name__ == "__main__":
    unittest.main()
