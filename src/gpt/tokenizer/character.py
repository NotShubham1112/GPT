"""Deterministic character-level tokenization for educational language models."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


class CharacterTokenizer:
    """Map individual Unicode code points to stable integer token IDs.

    The vocabulary is sorted lexicographically when built from text, so the same
    input corpus always produces the same character-to-ID mapping.
    """

    schema_version = 1
    tokenizer_type = "character"

    def __init__(self, vocabulary: Sequence[str]) -> None:
        if not vocabulary:
            raise ValueError("Vocabulary must contain at least one character.")
        if any(not isinstance(character, str) or len(character) != 1 for character in vocabulary):
            raise ValueError("Every vocabulary entry must be exactly one Unicode code point.")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary entries must be unique.")

        self._vocabulary = tuple(vocabulary)
        self._char_to_id = {
            character: token_id for token_id, character in enumerate(self._vocabulary)
        }

    @classmethod
    def from_text(cls, text: str) -> CharacterTokenizer:
        """Build a deterministic vocabulary from every unique character in text."""
        if not text:
            raise ValueError("Cannot build a vocabulary from empty text.")
        return cls(sorted(set(text)))

    @property
    def vocabulary(self) -> tuple[str, ...]:
        """Return the vocabulary in token-ID order."""
        return self._vocabulary

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens in the vocabulary."""
        return len(self._vocabulary)

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs, rejecting characters outside the vocabulary."""
        unknown = sorted(set(text).difference(self._char_to_id))
        if unknown:
            preview = ", ".join(repr(character) for character in unknown[:5])
            suffix = " ..." if len(unknown) > 5 else ""
            raise ValueError(f"Text contains characters outside the vocabulary: {preview}{suffix}")
        return [self._char_to_id[character] for character in text]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Convert token IDs back into text, rejecting invalid IDs."""
        characters: list[str] = []
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(f"Token IDs must be integers, got {type(token_id).__name__}.")
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(
                    f"Token ID {token_id} is outside the valid range [0, {self.vocab_size - 1}]."
                )
            characters.append(self._vocabulary[token_id])
        return "".join(characters)

    def to_dict(self) -> dict[str, Any]:
        """Return the versioned, JSON-serializable tokenizer representation."""
        return {
            "schema_version": self.schema_version,
            "type": self.tokenizer_type,
            "vocabulary": list(self._vocabulary),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CharacterTokenizer:
        """Reconstruct a tokenizer from its serialized representation."""
        if payload.get("schema_version") != cls.schema_version:
            raise ValueError(
                f"Unsupported tokenizer schema version: {payload.get('schema_version')!r}."
            )
        if payload.get("type") != cls.tokenizer_type:
            raise ValueError(f"Unsupported tokenizer type: {payload.get('type')!r}.")
        vocabulary = payload.get("vocabulary")
        if not isinstance(vocabulary, list):
            raise ValueError("Tokenizer payload must contain a vocabulary list.")
        return cls(vocabulary)

    def save(self, path: str | Path) -> None:
        """Save tokenizer metadata as UTF-8 JSON with stable newline handling."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        with destination.open("w", encoding="utf-8", newline="") as file:
            file.write(serialized)

    @classmethod
    def load(cls, path: str | Path) -> CharacterTokenizer:
        """Load a tokenizer previously written by this class."""
        with Path(path).open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise ValueError("Tokenizer file must contain a JSON object.")
        return cls.from_dict(payload)
