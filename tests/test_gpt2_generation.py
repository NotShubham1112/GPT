"""Tests for GPT-2 checkpoint loading and autoregressive generation."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

from gpt.config import GPT2Config
from gpt.gpt2_generation import (
    generate_gpt2,
    gpt2_tokenizer_fingerprint,
    load_gpt2_checkpoint_model,
)
from gpt.model.gpt2 import GPT2LMHeadModel
from gpt.training.checkpoint import CHECKPOINT_SCHEMA_VERSION, save_checkpoint


class FakeTokenizer:
    vocab_size = 32
    eot_token_id = 31

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]:
        del allow_eot
        return [ord(character) % self.vocab_size for character in text]

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(str(token_id) for token_id in token_ids)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, "type": "test", "vocab_size": self.vocab_size}


def make_model(*, context_length: int = 4) -> GPT2LMHeadModel:
    return GPT2LMHeadModel(
        GPT2Config(
            vocab_size=32,
            context_length=context_length,
            embedding_dim=8,
            num_heads=2,
            num_layers=1,
            embedding_dropout=0.0,
            residual_dropout=0.0,
            attention_dropout=0.0,
        )
    )


def write_checkpoint(
    path: Path,
    model: GPT2LMHeadModel,
    *,
    tokenizer_sha256: str,
    dataset_manifest_sha256: str = "manifest",
) -> None:
    save_checkpoint(
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_state": model.state_dict(),
            "optimizer_state": {},
            "scheduler_state": {},
            "scaler_state": {},
            "model_config": dataclasses.asdict(model.config),
            "training_config": {},
            "global_step": 5,
            "best_validation_loss": 2.0,
            "rng_state": {},
            "train_batch_rng_state": None,
            "validation_batch_rng_state": None,
            "tokenizer_sha256": tokenizer_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256,
        },
        path,
    )


class GPT2GenerationTests(unittest.TestCase):
    def test_returns_prompt_plus_requested_continuation_and_crops_context(self) -> None:
        torch.manual_seed(1)
        model = make_model(context_length=4)
        prompt = [0, 1, 2, 3, 4, 5]
        result = generate_gpt2(
            model,
            prompt,
            max_new_tokens=3,
            top_k=1,
            generator=torch.Generator().manual_seed(9),
        )
        self.assertEqual(len(result), len(prompt) + 3)
        self.assertEqual(result[: len(prompt)], prompt)
        self.assertTrue(all(0 <= token < model.config.vocab_size for token in result))

    def test_generation_is_reproducible_and_restores_training_mode(self) -> None:
        model = make_model()
        model.train()
        first = generate_gpt2(
            model,
            [1, 2],
            max_new_tokens=4,
            temperature=0.8,
            top_k=5,
            generator=torch.Generator().manual_seed(23),
        )
        self.assertTrue(model.training)
        second = generate_gpt2(
            model,
            [1, 2],
            max_new_tokens=4,
            temperature=0.8,
            top_k=5,
            generator=torch.Generator().manual_seed(23),
        )
        self.assertEqual(first, second)

    def test_zero_tokens_returns_prompt_and_validates_inputs(self) -> None:
        model = make_model()
        self.assertEqual(generate_gpt2(model, [1, 2], max_new_tokens=0), [1, 2])
        with self.assertRaises(ValueError):
            generate_gpt2(model, [], max_new_tokens=1)
        with self.assertRaises(ValueError):
            generate_gpt2(model, [model.config.vocab_size], max_new_tokens=1)
        with self.assertRaises(TypeError):
            generate_gpt2(model, [True], max_new_tokens=1)
        with self.assertRaises(ValueError):
            generate_gpt2(model, [1], max_new_tokens=-1)
        with self.assertRaises(ValueError):
            generate_gpt2(model, [1], max_new_tokens=1, top_k=0)


class GPT2CheckpointLoadingTests(unittest.TestCase):
    def test_loads_model_and_checks_metadata_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = make_model()
            tokenizer = FakeTokenizer()
            checkpoint_path = root / "last.pt"
            digest = gpt2_tokenizer_fingerprint(tokenizer)
            write_checkpoint(checkpoint_path, model, tokenizer_sha256=digest)

            loaded, loaded_tokenizer, tokenizer_sha256, checkpoint_sha256, payload = (
                load_gpt2_checkpoint_model(
                    checkpoint_path,
                    device="cpu",
                    tokenizer=tokenizer,
                )
            )
            self.assertEqual(loaded_tokenizer.to_dict(), tokenizer.to_dict())
            self.assertEqual(tokenizer_sha256, digest)
            self.assertEqual(len(checkpoint_sha256), 64)
            self.assertEqual(payload["global_step"], 5)
            self.assertFalse(loaded.training)
            for name, expected in model.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[name], expected)

    def test_rejects_tokenizer_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = FakeTokenizer()
            path = root / "last.pt"
            write_checkpoint(path, make_model(), tokenizer_sha256="incorrect")
            with self.assertRaisesRegex(ValueError, "tokenizer fingerprint"):
                load_gpt2_checkpoint_model(path, device="cpu", tokenizer=tokenizer)


if __name__ == "__main__":
    unittest.main()
