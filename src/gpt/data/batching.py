"""Pure-Python next-token batch construction."""

from __future__ import annotations

import random
from collections.abc import Sequence


def create_next_token_batch(
    token_ids: Sequence[int],
    *,
    batch_size: int,
    sequence_length: int,
    rng: random.Random,
) -> tuple[list[list[int]], list[list[int]]]:
    """Sample input and next-token target batches from one contiguous token stream.

    The returned nested lists have shape (batch_size, sequence_length).
    inputs[i][j] predicts targets[i][j]. Supplying a seeded random.Random
    instance makes the sampled windows reproducible.

    Tensor conversion is intentionally left to the model/training layer, which
    will introduce PyTorch in a later milestone.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be greater than zero.")
    if len(token_ids) < sequence_length + 1:
        raise ValueError(
            "token_ids must contain at least sequence_length + 1 tokens "
            "to create shifted input/target pairs."
        )

    max_start = len(token_ids) - sequence_length - 1
    inputs: list[list[int]] = []
    targets: list[list[int]] = []

    for _ in range(batch_size):
        start = rng.randint(0, max_start)
        inputs.append(list(token_ids[start : start + sequence_length]))
        targets.append(list(token_ids[start + 1 : start + sequence_length + 1]))

    return inputs, targets
