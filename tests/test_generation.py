"""Tests for autoregressive generation and checkpoint-based inference."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from gpt.config import GPTConfig
from gpt.generation import generate, load_checkpoint_model, sample_next_token
from gpt.model import GPT
from gpt.tokenizer import CharacterTokenizer
from gpt.training.checkpoint import CHECKPOINT_SCHEMA_VERSION, save_checkpoint


def make_model(*, context_length: int = 4) -> GPT:
    return GPT(
        GPTConfig(
            vocab_size=5,
            context_length=context_length,
            embedding_dim=8,
            num_heads=2,
            num_layers=1,
            dropout=0.0,
        )
    )


def write_checkpoint(path: Path, model: GPT, tokenizer_path: Path, tokenizer_hash: str) -> None:
    save_checkpoint(
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_state": model.state_dict(),
            "optimizer_state": {},
            "scheduler_state": {},
            "scaler_state": {},
            "model_config": {
                "vocab_size": 5,
                "context_length": 4,
                "embedding_dim": 8,
                "num_heads": 2,
                "num_layers": 1,
                "dropout": 0.0,
            },
            "training_config": {},
            "global_step": 1,
            "best_validation_loss": 1.0,
            "rng_state": {},
            "train_batch_rng_state": None,
            "validation_batch_rng_state": None,
            "tokenizer_sha256": tokenizer_hash,
            "dataset_manifest_sha256": "manifest",
        },
        path,
    )


class SamplingTests(unittest.TestCase):
    def test_top_k_one_always_selects_highest_logit(self) -> None:
        logits = torch.tensor([0.0, 3.0, 1.0, -2.0])
        generator = torch.Generator().manual_seed(4)
        for _ in range(5):
            self.assertEqual(sample_next_token(logits, top_k=1, generator=generator).item(), 1)

    def test_sampling_is_reproducible_with_seeded_generator(self) -> None:
        logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
        first = sample_next_token(
            logits, temperature=0.8, generator=torch.Generator().manual_seed(12)
        )
        second = sample_next_token(
            logits, temperature=0.8, generator=torch.Generator().manual_seed(12)
        )
        self.assertEqual(first.item(), second.item())

    def test_rejects_invalid_sampling_options(self) -> None:
        logits = torch.zeros(5)
        for temperature in (0, -1, float("inf"), float("nan")):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                sample_next_token(logits, temperature=temperature)
        for top_k in (0, 6):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                sample_next_token(logits, top_k=top_k)

    def test_rejects_non_finite_logits(self) -> None:
        with self.assertRaises(FloatingPointError):
            sample_next_token(torch.tensor([0.0, float("nan")]))


class GenerationTests(unittest.TestCase):
    def test_returns_prompt_plus_requested_continuation(self) -> None:
        torch.manual_seed(1)
        model = make_model()
        prompt = [0, 1]
        result = generate(
            model,
            prompt,
            max_new_tokens=3,
            generator=torch.Generator().manual_seed(9),
        )
        self.assertEqual(len(result), len(prompt) + 3)
        self.assertEqual(result[: len(prompt)], prompt)
        self.assertTrue(all(0 <= token < model.config.vocab_size for token in result))

    def test_crops_long_prompt_to_context_window(self) -> None:
        torch.manual_seed(2)
        model = make_model(context_length=4)
        result = generate(
            model,
            [0, 1, 2, 3, 4, 0],
            max_new_tokens=2,
            generator=torch.Generator().manual_seed(10),
        )
        self.assertEqual(len(result), 8)

    def test_restores_original_training_mode(self) -> None:
        model = make_model()
        model.train()
        generate(model, [0, 1], max_new_tokens=1, generator=torch.Generator().manual_seed(2))
        self.assertTrue(model.training)

    def test_zero_new_tokens_returns_prompt(self) -> None:
        self.assertEqual(generate(make_model(), [1, 2], max_new_tokens=0), [1, 2])

    def test_rejects_empty_or_invalid_prompt(self) -> None:
        model = make_model()
        with self.assertRaises(ValueError):
            generate(model, [], max_new_tokens=1)
        with self.assertRaises(ValueError):
            generate(model, [5], max_new_tokens=1)
        with self.assertRaises(TypeError):
            generate(model, [True], max_new_tokens=1)

    def test_rejects_invalid_generation_options(self) -> None:
        model = make_model()
        with self.assertRaises(ValueError):
            generate(model, [1], max_new_tokens=-1)
        with self.assertRaises(ValueError):
            generate(model, [1], max_new_tokens=1, top_k=6)


class CheckpointLoadingTests(unittest.TestCase):
    def test_loads_checkpoint_and_checks_tokenizer_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            CharacterTokenizer(["a", "b", "c", "d", "e"]).save(tokenizer_path)
            model = make_model()
            checkpoint_path = root / "last.pt"
            tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
            write_checkpoint(checkpoint_path, model, tokenizer_path, tokenizer_hash)

            loaded_model, loaded_tokenizer, _, _ = load_checkpoint_model(
                checkpoint_path, tokenizer_path, device="cpu"
            )
            self.assertEqual(loaded_tokenizer.vocab_size, 5)
            self.assertFalse(loaded_model.training)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(loaded_model.state_dict()[key], value)

    def test_rejects_tokenizer_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            CharacterTokenizer(["a", "b", "c", "d", "e"]).save(tokenizer_path)
            checkpoint_path = root / "last.pt"
            write_checkpoint(checkpoint_path, make_model(), tokenizer_path, "wrong-hash")
            with self.assertRaisesRegex(ValueError, "Tokenizer checksum"):
                load_checkpoint_model(checkpoint_path, tokenizer_path, device="cpu")


if __name__ == "__main__":
    unittest.main()
