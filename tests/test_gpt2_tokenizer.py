"""Tests for the GPT-2 tokenizer adapter without network-dependent unit tests."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpt.tokenizer.gpt2 import GPT2Tokenizer


class FakeGPT2Encoding:
    """Small deterministic stand-in for tiktoken.Encoding."""

    name = "gpt2"
    n_vocab = GPT2Tokenizer.vocab_size
    eot_token = GPT2Tokenizer.eot_token_id
    special_tokens_set = frozenset({GPT2Tokenizer.eot_token})

    def __init__(self) -> None:
        self.last_allowed_special: set[str] | frozenset[str] | None = None

    def encode(
        self,
        text: str,
        *,
        allowed_special: set[str] | frozenset[str],
        disallowed_special: str,
    ) -> list[int]:
        del disallowed_special
        self.last_allowed_special = allowed_special
        if GPT2Tokenizer.eot_token in text:
            if GPT2Tokenizer.eot_token not in allowed_special:
                raise ValueError("disallowed special token")
            return [self.eot_token]
        return [ord(character) for character in text]

    def decode(self, tokens: list[int], errors: str = "replace") -> str:
        del errors
        return "".join(chr(token_id) for token_id in tokens)

    def decode_bytes(self, tokens: list[int]) -> bytes:
        return bytes(token_id % 256 for token_id in tokens)


class GPT2TokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.encoding = FakeGPT2Encoding()
        self.tokenizer = GPT2Tokenizer(encoding=self.encoding)

    def test_reference_metadata(self) -> None:
        self.assertEqual(self.tokenizer.vocab_size, 50_257)
        self.assertEqual(self.tokenizer.eot_token, "<|endoftext|>")
        self.assertEqual(self.tokenizer.eot_token_id, 50_256)

    def test_encode_delegates_text_without_normalization(self) -> None:
        text = " Hello, 世界!\n"
        self.assertEqual(self.tokenizer.encode(text), [ord(character) for character in text])
        self.assertEqual(self.encoding.last_allowed_special, frozenset())

    def test_eot_is_disallowed_by_default(self) -> None:
        with self.assertRaisesRegex(ValueError, "disallowed special token"):
            self.tokenizer.encode("before<|endoftext|>after")

    def test_eot_can_be_enabled_explicitly(self) -> None:
        self.assertEqual(self.tokenizer.encode("<|endoftext|>", allow_eot=True), [50_256])
        self.assertEqual(
            self.encoding.last_allowed_special,
            frozenset({"<|endoftext|>"}),
        )

    def test_empty_text_encodes_to_empty_list(self) -> None:
        self.assertEqual(self.tokenizer.encode(""), [])

    def test_encode_validates_arguments(self) -> None:
        with self.assertRaises(TypeError):
            self.tokenizer.encode(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.tokenizer.encode("text", allow_eot=1)  # type: ignore[arg-type]

    def test_decode_round_trip_with_injected_encoding(self) -> None:
        text = "Hello, 世界!"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_decode_bytes_preserves_byte_values(self) -> None:
        self.assertEqual(self.tokenizer.decode_bytes([0, 128, 255]), b"\x00\x80\xff")

    def test_decode_rejects_invalid_ids_and_types(self) -> None:
        for invalid_id in (-1, 50_257):
            with self.subTest(token_id=invalid_id), self.assertRaises(ValueError):
                self.tokenizer.decode([invalid_id])
        with self.assertRaises(TypeError):
            self.tokenizer.decode([True])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            self.tokenizer.decode([1.5])  # type: ignore[list-item]

    def test_decode_validates_error_handler(self) -> None:
        with self.assertRaises(ValueError):
            self.tokenizer.decode([65], errors="")

    def test_to_dict_contains_stable_encoding_identity(self) -> None:
        self.assertEqual(
            self.tokenizer.to_dict(),
            {
                "schema_version": 1,
                "type": "gpt2",
                "encoding": "gpt2",
                "vocab_size": 50_257,
                "eot_token": "<|endoftext|>",
                "eot_token_id": 50_256,
            },
        )

    def test_save_and_load_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "tokenizer.json"
            self.tokenizer.save(path)
            saved = json.loads(path.read_text(encoding="utf-8"))
            with patch(
                "gpt.tokenizer.gpt2._load_tiktoken_encoding",
                return_value=self.encoding,
            ):
                loaded = GPT2Tokenizer.load(path)

        self.assertEqual(saved, self.tokenizer.to_dict())
        self.assertEqual(loaded.to_dict(), self.tokenizer.to_dict())

    def test_from_dict_rejects_wrong_schema_and_encoding(self) -> None:
        payload = self.tokenizer.to_dict()
        with self.assertRaisesRegex(ValueError, "schema version"):
            GPT2Tokenizer.from_dict({**payload, "schema_version": 2})
        with self.assertRaisesRegex(ValueError, "tokenizer type"):
            GPT2Tokenizer.from_dict({**payload, "type": "character"})
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            GPT2Tokenizer.from_dict({**payload, "vocab_size": 65})

    def test_constructor_rejects_incompatible_encoding(self) -> None:
        self.encoding.name = "cl100k_base"
        with self.assertRaisesRegex(ValueError, "Expected tiktoken encoding"):
            GPT2Tokenizer(encoding=self.encoding)


@unittest.skipUnless(
    os.environ.get("RUN_GPT2_TOKENIZER_INTEGRATION") == "1",
    "Set RUN_GPT2_TOKENIZER_INTEGRATION=1 to run real tiktoken reference fixtures.",
)
class GPT2TokenizerReferenceIntegrationTests(unittest.TestCase):
    """Opt-in checks against the canonical GPT-2 merge table (may download its cache)."""

    def test_known_gpt2_encoding_fixtures(self) -> None:
        tokenizer = GPT2Tokenizer()
        self.assertEqual(tokenizer.encode("hello world"), [31_373, 995])
        self.assertEqual(tokenizer.encode("Hello world"), [15_496, 995])
        self.assertEqual(tokenizer.encode("<|endoftext|>", allow_eot=True), [50_256])

    def test_unicode_and_whitespace_round_trip(self) -> None:
        tokenizer = GPT2Tokenizer()
        text = "  GPT-2\nbyte-level BPE: café, 世界, 🧠"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)


if __name__ == "__main__":
    unittest.main()
