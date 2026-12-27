"""Deterministic contiguous train/validation splitting."""

from __future__ import annotations


def split_text(text: str, validation_fraction: float = 0.1) -> tuple[str, str]:
    """Split text into an initial training segment and a held-out tail segment.

    The original character order is preserved. No shuffling or normalization is
    performed, which makes the split deterministic and avoids mixing adjacent
    text across train and validation segments.
    """
    if not text:
        raise ValueError("Cannot split empty text.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1.")

    split_index = int(len(text) * (1.0 - validation_fraction))
    if split_index <= 0 or split_index >= len(text):
        raise ValueError(
            "Text is too short for the requested validation_fraction; "
            "both splits must contain at least one character."
        )
    return text[:split_index], text[split_index:]
