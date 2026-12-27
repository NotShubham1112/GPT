"""Tests for deterministic GPT-2 held-out and fixed-prompt evaluation."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gpt.config import GPT2Config
from gpt.data.prepare_gpt2 import prepare_gpt2_dataset
from gpt.gpt2_evaluation import (
    GPT2EvaluationConfig,
    evaluate_gpt2_checkpoints,
    evaluate_gpt2_cross_entropy,
    evaluate_gpt2_prompt_generations,
)
from gpt.gpt2_generation import gpt2_tokenizer_fingerprint
from gpt.model.gpt2 import GPT2LMHeadModel
from gpt.training.checkpoint import CHECKPOINT_SCHEMA_VERSION, save_checkpoint


class FakeTokenizer:
    vocab_size = 50_257
    eot_token_id = 50_256

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]:
        del allow_eot
        return [ord(character) % 127 for character in text]

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(str(token_id) for token_id in token_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "type": "gpt2",
            "encoding": "gpt2",
            "vocab_size": self.vocab_size,
            "eot_token": "<|endoftext|>",
            "eot_token_id": self.eot_token_id,
        }


def make_model(
    *,
    vocab_size: int = 32,
    context_length: int = 8,
) -> GPT2LMHeadModel:
    return GPT2LMHeadModel(
        GPT2Config(
            vocab_size=vocab_size,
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
    manifest_sha256: str,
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
            "global_step": 12,
            "best_validation_loss": 3.25,
            "rng_state": {},
            "train_batch_rng_state": None,
            "validation_batch_rng_state": None,
            "tokenizer_sha256": tokenizer_sha256,
            "dataset_manifest_sha256": manifest_sha256,
        },
        path,
    )


class GPT2EvaluationConfigTests(unittest.TestCase):
    def test_serializes_protocol(self) -> None:
        config = GPT2EvaluationConfig(prompts=("A", "B"), max_eval_batches=3)
        payload = config.to_dict()
        self.assertEqual(payload["prompts"], ["A", "B"])
        self.assertEqual(payload["max_eval_batches"], 3)
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_rejects_invalid_protocol(self) -> None:
        invalid_configs = (
            {"prompts": ()},
            {"prompts": ("",)},
            {"prompts": "text"},
            {"prompts": ("A",), "batch_size": 0},
            {"prompts": ("A",), "sequence_length": 1},
            {"prompts": ("A",), "max_eval_batches": 0},
            {"prompts": ("A",), "max_new_tokens": -1},
            {"prompts": ("A",), "temperature": float("nan")},
            {"prompts": ("A",), "top_k": 0},
            {"prompts": ("A",), "seed": -1},
        )
        for values in invalid_configs:
            with self.subTest(values=values), self.assertRaises(ValueError):
                GPT2EvaluationConfig(**values)


class SmallFakeTokenizer:
    vocab_size = 32
    eot_token_id = 31

    def encode(self, text: str, *, allow_eot: bool = False) -> list[int]:
        del allow_eot
        return [ord(character) % self.vocab_size for character in text]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(token_id) for token_id in token_ids)


class GPT2CrossEntropyTests(unittest.TestCase):
    def test_matches_manual_loss_and_counts_shifted_targets(self) -> None:
        torch.manual_seed(3)
        model = make_model()
        token_ids = np.asarray([index % 32 for index in range(20)], dtype=np.uint16)
        result = evaluate_gpt2_cross_entropy(
            model,
            token_ids,
            batch_size=2,
            sequence_length=4,
            max_batches=1,
            device="cpu",
        )
        starts = [0, 3]
        inputs = torch.tensor([token_ids[start : start + 4].astype(np.int64) for start in starts])
        _, expected_loss = model(inputs, inputs)
        expected = float(expected_loss.item())
        self.assertAlmostEqual(result["cross_entropy_loss"], expected, places=6)
        self.assertAlmostEqual(result["perplexity"], math.exp(expected), places=5)
        self.assertEqual(result["available_windows"], 7)
        self.assertEqual(result["windows_evaluated"], 2)
        self.assertEqual(result["target_tokens_evaluated"], 6)

    def test_full_evaluation_is_deterministic_and_restores_mode(self) -> None:
        model = make_model()
        model.train()
        tokens = [index % 32 for index in range(20)]
        first = evaluate_gpt2_cross_entropy(model, tokens, sequence_length=4, batch_size=2)
        second = evaluate_gpt2_cross_entropy(model, tokens, sequence_length=4, batch_size=2)
        self.assertEqual(first, second)
        self.assertTrue(model.training)
        self.assertEqual(first["available_windows"], 7)
        self.assertEqual(first["windows_evaluated"], 7)
        self.assertEqual(first["target_tokens_evaluated"], 19)

    def test_partial_trailing_window_matches_manual_masked_loss(self) -> None:
        torch.manual_seed(11)
        model = make_model()
        model.eval()
        tokens = np.asarray([index % 32 for index in range(20)], dtype=np.uint16)
        result = evaluate_gpt2_cross_entropy(
            model,
            tokens,
            batch_size=2,
            sequence_length=4,
            device="cpu",
        )
        full_starts = [0, 3, 6, 9, 12, 15]
        full_inputs = torch.tensor(
            [tokens[start : start + 4].astype(np.int64) for start in full_starts]
        )
        _, full_loss = model(full_inputs, full_inputs)
        tail_inputs = torch.tensor([tokens[16:20].astype(np.int64)])
        tail_labels = tail_inputs.clone()
        tail_labels[:, :3] = -100
        _, tail_loss = model(tail_inputs, tail_labels)
        expected = (float(full_loss.item()) * 18 + float(tail_loss.item()) * 1) / 19
        self.assertAlmostEqual(result["cross_entropy_loss"], expected, places=6)
        self.assertAlmostEqual(result["perplexity"], math.exp(expected), places=5)
        self.assertEqual(result["target_tokens_evaluated"], 19)

    def test_rejects_short_invalid_or_out_of_range_streams(self) -> None:
        model = make_model()
        with self.assertRaises(ValueError):
            evaluate_gpt2_cross_entropy(model, [1, 2, 3], sequence_length=4)
        with self.assertRaises(ValueError):
            evaluate_gpt2_cross_entropy(model, [1, 2, 3, 4], sequence_length=9)
        with self.assertRaises(TypeError):
            evaluate_gpt2_cross_entropy(model, np.asarray([True, False]))
        with self.assertRaises(ValueError):
            evaluate_gpt2_cross_entropy(model, [0, 1, 2, 32], sequence_length=4)


class GPT2PromptGenerationTests(unittest.TestCase):
    def test_generations_are_repeatable_and_use_distinct_prompt_seeds(self) -> None:
        model = make_model()
        tokenizer = SmallFakeTokenizer()
        options = {
            "max_new_tokens": 2,
            "temperature": 0.8,
            "top_k": 3,
            "seed": 17,
            "device": "cpu",
        }
        first = evaluate_gpt2_prompt_generations(model, tokenizer, ("A", "BC"), **options)
        second = evaluate_gpt2_prompt_generations(model, tokenizer, ("A", "BC"), **options)
        self.assertEqual(first, second)
        self.assertEqual([record["seed"] for record in first], [17, 18])
        self.assertEqual([record["new_token_count"] for record in first], [2, 2])


class GPT2CheckpointEvaluationTests(unittest.TestCase):
    def _prepare(self, root: Path) -> tuple[Path, FakeTokenizer, GPT2LMHeadModel, Path]:
        tokenizer = FakeTokenizer()
        source = root / "corpus.txt"
        source.write_text("GPT-2 held-out evaluation fixture. " * 20, encoding="utf-8")
        processed = root / "gpt2-data"
        prepare_gpt2_dataset(
            [source],
            processed,
            validation_fraction=0.25,
            tokenizer=tokenizer,
        )
        model = make_model(vocab_size=tokenizer.vocab_size)
        manifest_sha256 = hashlib.sha256((processed / "manifest.json").read_bytes()).hexdigest()
        checkpoint = root / "checkpoint.pt"
        write_checkpoint(
            checkpoint,
            model,
            tokenizer_sha256=gpt2_tokenizer_fingerprint(tokenizer),
            manifest_sha256=manifest_sha256,
        )
        return processed, tokenizer, model, checkpoint

    def test_evaluates_checkpoint_with_data_and_tokenizer_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed, tokenizer, _, checkpoint = self._prepare(root)
            config = GPT2EvaluationConfig(
                prompts=("GPT", "2"),
                batch_size=2,
                sequence_length=8,
                max_eval_batches=1,
                max_new_tokens=2,
                top_k=3,
                seed=10,
            )
            first = evaluate_gpt2_checkpoints(
                [checkpoint],
                data_dir=processed,
                config=config,
                device="cpu",
                tokenizer=tokenizer,
            )
            second = evaluate_gpt2_checkpoints(
                [checkpoint],
                data_dir=processed,
                config=config,
                device="cpu",
                tokenizer=tokenizer,
            )
            self.assertEqual(first, second)
            self.assertEqual(first["schema_version"], 1)
            self.assertEqual(
                first["dataset"]["tokenizer_sha256"],
                gpt2_tokenizer_fingerprint(tokenizer),
            )
            self.assertEqual(first["dataset"]["validation_file"], "validation.bin")
            self.assertEqual(first["dataset"]["validation_files"], ["validation.bin"])
            result = first["results"][0]
            self.assertEqual(result["checkpoint"]["global_step"], 12)
            self.assertEqual(result["held_out"]["windows_evaluated"], 2)
            self.assertEqual(result["held_out"]["target_tokens_evaluated"], 14)
            self.assertEqual(len(result["prompt_generations"]), 2)

    def test_records_sharded_validation_filenames_for_schema_v2(self) -> None:
        from gpt.data.prepare_fineweb_edu import (
            FineWebEduFilterConfig,
            prepare_fineweb_edu_dataset,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = FakeTokenizer()
            records = [
                {
                    "id": f"doc-{i}",
                    "text": f"Evaluation shard metadata test {i}. " * 4,
                    "score": 3.0,
                    "language": "en",
                }
                for i in range(40)
            ]
            processed = root / "sharded"
            prepare_fineweb_edu_dataset(
                processed,
                records=records,
                filter_config=FineWebEduFilterConfig(min_chars=10, language="en"),
                validation_fraction=0.25,
                split_seed=1337,
                shard_size_tokens=100_000,
                tokenizer=tokenizer,
            )
            model = make_model(vocab_size=tokenizer.vocab_size)
            manifest_sha256 = hashlib.sha256((processed / "manifest.json").read_bytes()).hexdigest()
            checkpoint = root / "checkpoint.pt"
            write_checkpoint(
                checkpoint,
                model,
                tokenizer_sha256=gpt2_tokenizer_fingerprint(tokenizer),
                manifest_sha256=manifest_sha256,
            )
            report = evaluate_gpt2_checkpoints(
                [checkpoint],
                data_dir=processed,
                config=GPT2EvaluationConfig(
                    prompts=("GPT",),
                    batch_size=1,
                    sequence_length=8,
                    max_eval_batches=1,
                    max_new_tokens=1,
                    top_k=2,
                    seed=5,
                ),
                device="cpu",
                tokenizer=tokenizer,
            )
            self.assertEqual(report["dataset"]["validation_file"], "validation_00000.bin")
            self.assertEqual(report["dataset"]["validation_files"], ["validation_00000.bin"])

    def test_rejects_checkpoint_from_another_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed, tokenizer, model, _ = self._prepare(root)
            wrong_checkpoint = root / "wrong-manifest.pt"
            write_checkpoint(
                wrong_checkpoint,
                model,
                tokenizer_sha256=gpt2_tokenizer_fingerprint(tokenizer),
                manifest_sha256="not-the-current-manifest",
            )
            with self.assertRaisesRegex(ValueError, "dataset manifest checksum"):
                evaluate_gpt2_checkpoints(
                    [wrong_checkpoint],
                    data_dir=processed,
                    config=GPT2EvaluationConfig(prompts=("GPT",)),
                    device="cpu",
                    tokenizer=tokenizer,
                )


if __name__ == "__main__":
    unittest.main()
