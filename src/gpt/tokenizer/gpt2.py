"""GPT-2 byte-level BPE tokenizer backed by OpenAI's tiktoken implementation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol


class _Encoding(Protocol):
    """Minimal public tiktoken Encoding interface used by this adapter."""

    name: str
    n_vocab: int
    eot_token: int
    special_tokens_set: set[str] | frozenset[str]

    def encode(
        self,
        text: str,
        *,
        allowed_special: set[str] | frozenset[str],
        disallowed_special: str,
    ) -> list[int]: ...

    def decode(self, tokens: list[int], errors: str = "replace") -> str: ...

    def decode_bytes(self, tokens: list[int]) -> bytes: ...


def _load_tiktoken_encoding() -> _Encoding:
    """Load the canonical GPT-2 encoding, with an actionable optional-dependency error."""
    try:
        import tiktoken
    except ImportError as error:
        raise ImportError(
            "GPT2Tokenizer requires the optional 'tiktoken' package. "
            "Install it with: uv pip install -r requirements-gpt2.txt"
        ) from error

    return tiktoken.get_encoding("gpt2")


class GPT2Tokenizer:
    """Tokenize text with GPT-2's original byte-level BPE vocabulary.

    The implementation delegates the byte-to-token BPE algorithm and canonical
    merge ranks to tiktoken's public gpt2 encoding. The adapter fixes the
    expected vocabulary/special-token contract and provides project-consistent
    validation and JSON metadata serialization.

    The <|endoftext|> string is rejected by default during encoding. Pass
    allow_eot=True only when the caller intentionally wants that marker to
    become the dedicated end-of-text token ID.
    """

    schema_version = 1
    tokenizer_type = "gpt2"
    encoding_name = "gpt2"
    vocab_size = 50_257
    eot_token = "<|endoftext|>"
    eot_token_id = 50_256

    def __init__(self, encoding: _Encoding | None = None) -> None:
        self._encoding = encoding if encoding is not None else _load_tiktoken_encoding()
        self._validate_encoding(self._encoding)

    @classmethod
    def _validate_encoding(cls, encoding: _Encoding) -> None:
        """Reject an encoding that is not the expected GPT-2 tokenizer."""
        if getattr(encoding, "name", None) != cls.encoding_name:
            raise ValueError(f"Expected tiktoken encoding {cls.encoding_name!r}.")
        if getattr(encoding, "n_vocab", None) != cls.vocab_size:
            raise ValueError(
                f"GPT-2 encoding must have {cls.vocab_size} tokens, "
                f"got {getattr(encoding, 'n_vocab', None)!r}."
            )
        if getattr(encoding, "eot_token", None) != cls.eot_token_id:
            raise ValueError(
                f"GPT-2 end-of-text token ID must be {cls.eot_token_id}, "
                f"got {getattr(encoding, 'eot_token', None)!r}."
            )
        special_tokens = getattr(encoding, "special_tokens_set", ())
        if cls.eot_token not in special_tokens:
            raise ValueError(f"GPT-2 encoding is missing {cls.eot_token!r}.")

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]:
        """Encode Unicode text into GPT-2 token IDs without text normalization."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}.")
        if not isinstance(allow_eot, bool):
            raise TypeError(f"allow_eot must be bool, got {type(allow_eot).__name__}.")

        allowed_special = frozenset({self.eot_token}) if allow_eot else frozenset()
        return self._encoding.encode(
            text,
            allowed_special=allowed_special,
            disallowed_special="all",
        )

    @staticmethod
    def _validated_ids(token_ids: Iterable[int]) -> list[int]:
        """Materialize an iterable and reject booleans, non-integers, and invalid IDs."""
        validated: list[int] = []
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(
                    f"Token IDs must be integers, got {type(token_id).__name__}."
                )
            if token_id < 0 or token_id >= GPT2Tokenizer.vocab_size:
                raise ValueError(
                    f"Token ID {token_id} is outside the valid range "
                    f"[0, {GPT2Tokenizer.vocab_size - 1}]."
                )
            validated.append(token_id)
        return validated

    def decode(self, token_ids: Iterable[int], *, errors: str = "replace") -> str:
        """Decode token IDs into text using the requested UTF-8 error handler."""
        if not isinstance(errors, str) or not errors:
            raise ValueError("errors must be a non-empty codec error-handler name.")
        validated = self._validated_ids(token_ids)
        return self._encoding.decode(validated, errors=errors)

    def decode_bytes(self, token_ids: Iterable[int]) -> bytes:
        """Decode token IDs to exact underlying bytes without UTF-8 conversion."""
        validated = self._validated_ids(token_ids)
        return self._encoding.decode_bytes(validated)

    def to_dict(self) -> dict[str, Any]:
        """Return versioned metadata identifying the canonical GPT-2 encoding."""
        return {
            "schema_version": self.schema_version,
            "type": self.tokenizer_type,
            "encoding": self.encoding_name,
            "vocab_size": self.vocab_size,
            "eot_token": self.eot_token,
            "eot_token_id": self.eot_token_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GPT2Tokenizer:
        """Reconstruct the tokenizer after validating its serialized identity."""
        if not isinstance(payload, dict):
            raise ValueError("Tokenizer payload must be a JSON object.")
        if payload.get("schema_version") != cls.schema_version:
            raise ValueError(
                f"Unsupported tokenizer schema version: {payload.get('schema_version')!r}."
            )
        if payload.get("type") != cls.tokenizer_type:
            raise ValueError(f"Unsupported tokenizer type: {payload.get('type')!r}.")

        expected = {
            "encoding": cls.encoding_name,
            "vocab_size": cls.vocab_size,
            "eot_token": cls.eot_token,
            "eot_token_id": cls.eot_token_id,
        }
        for key, expected_value in expected.items():
            if payload.get(key) != expected_value:
                raise ValueError(
                    f"Invalid GPT-2 tokenizer metadata for {key!r}: "
                    f"expected {expected_value!r}, got {payload.get(key)!r}."
                )
        return cls()

    def save(self, path: str | Path) -> None:
        """Save tokenizer identity metadata as stable UTF-8 JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        with destination.open("w", encoding="utf-8", newline="") as file:
            file.write(serialized)

    @classmethod
    def load(cls, path: str | Path) -> GPT2Tokenizer:
        """Load and validate tokenizer metadata from JSON."""
        with Path(path).open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise ValueError("Tokenizer file must contain a JSON object.")
        return cls.from_dict(payload)
