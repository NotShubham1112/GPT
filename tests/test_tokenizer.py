"""Tests for deterministic character tokenization."""

import tempfile
import unittest
from pathlib import Path

from gpt.tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def test_vocabulary_is_sorted_and_deterministic(self) -> None:
        first = CharacterTokenizer.from_text("cabac")
        second = CharacterTokenizer.from_text("abc")
        self.assertEqual(first.vocabulary, ("a", "b", "c"))
        self.assertEqual(first.vocabulary, second.vocabulary)

    def test_encode_and_decode_round_trip(self) -> None:
        tokenizer = CharacterTokenizer.from_text("Hello, 世界!\n")
        text = "世界!\nHello,"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_empty_text_encodes_to_empty_list(self) -> None:
        tokenizer = CharacterTokenizer.from_text("abc")
        self.assertEqual(tokenizer.encode(""), [])

    def test_unknown_characters_are_rejected(self) -> None:
        tokenizer = CharacterTokenizer.from_text("abc")
        with self.assertRaisesRegex(ValueError, "outside the vocabulary"):
            tokenizer.encode("abcd")

    def test_invalid_token_ids_are_rejected(self) -> None:
        tokenizer = CharacterTokenizer.from_text("abc")
        with self.assertRaises(ValueError):
            tokenizer.decode([3])
        with self.assertRaises(ValueError):
            tokenizer.decode([-1])
        with self.assertRaises(TypeError):
            tokenizer.decode([True])

    def test_invalid_vocabularies_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CharacterTokenizer([])
        with self.assertRaises(ValueError):
            CharacterTokenizer(["a", "a"])
        with self.assertRaises(ValueError):
            CharacterTokenizer(["ab"])

    def test_save_and_load_preserve_vocabulary(self) -> None:
        tokenizer = CharacterTokenizer.from_text("The quick brown fox.")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            loaded = CharacterTokenizer.load(path)
        self.assertEqual(loaded.vocabulary, tokenizer.vocabulary)
        self.assertEqual(loaded.encode("The fox."), tokenizer.encode("The fox."))

    def test_unsupported_schema_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "schema version"):
            CharacterTokenizer.from_dict(
                {"schema_version": 99, "type": "character", "vocabulary": ["a"]}
            )


if __name__ == "__main__":
    unittest.main()
