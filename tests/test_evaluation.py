"""Tests for deterministic held-out evaluation and fixed-prompt comparisons."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from gpt.config import GPTConfig
from gpt.data.prepare import prepare_text_dataset
from gpt.evaluation import (
    EvaluationConfig,
    evaluate_checkpoints,
    evaluate_cross_entropy,
    evaluate_prompt_generations,
    load_validation_dataset,
)
from gpt.generation import generate
from gpt.model import GPT
from gpt.tokenizer import CharacterTokenizer
from gpt.training.checkpoint import CHECKPOINT_SCHEMA_VERSION, save_checkpoint

CORPUS_TEXT = "abcde" * 400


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


def write_checkpoint(
    path: Path,
    model: GPT,
    *,
    tokenizer_hash: str,
    manifest_hash: str,
    global_step: int = 7,
) -> None:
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
            "global_step": global_step,
            "best_validation_loss": 1.25,
            "rng_state": {},
            "train_batch_rng_state": None,
            "validation_batch_rng_state": None,
            "tokenizer_sha256": tokenizer_hash,
            "dataset_manifest_sha256": manifest_hash,
        },
        path,
    )


def prepare_dataset(root: Path) -> Path:
    processed = root / "processed"
    prepare_text_dataset(
        CORPUS_TEXT,
        processed,
        source={"type": "test_fixture"},
        validation_fraction=0.1,
        dataset_name="evaluation_test_fixture",
    )
    return processed


class EvaluationConfigTests(unittest.TestCase):
    def test_serializes_protocol_and_prompts(self) -> None:
        config = EvaluationConfig(prompts=("a", "b"), max_eval_batches=2)
        payload = config.to_dict()
        self.assertEqual(payload["prompts"], ["a", "b"])
        self.assertEqual(payload["max_eval_batches"], 2)
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_rejects_invalid_protocol_values(self) -> None:
        for values in (
            {"prompts": ()},
            {"prompts": ("",)},
            {"prompts": "a"},
            {"prompts": ("a",), "batch_size": 0},
            {"prompts": ("a",), "sequence_length": -1},
            {"prompts": ("a",), "max_eval_batches": 0},
            {"prompts": ("a",), "max_new_tokens": -1},
            {"prompts": ("a",), "temperature": 0.0},
            {"prompts": ("a",), "temperature": float("nan")},
            {"prompts": ("a",), "top_k": 0},
            {"prompts": ("a",), "seed": -1},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                EvaluationConfig(**values)


class ValidationDatasetTests(unittest.TestCase):
    def test_loads_and_fingerprints_validated_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            processed = prepare_dataset(Path(directory))
            tokenizer, token_ids, fingerprints = load_validation_dataset(processed)
            self.assertEqual(tokenizer.vocab_size, 5)
            self.assertEqual(
                token_ids,
                tokenizer.encode((processed / "validation.txt").read_text(encoding="utf-8")),
            )
            for name, key in (
                ("validation.txt", "validation_sha256"),
                ("tokenizer.json", "tokenizer_sha256"),
                ("manifest.json", "manifest_sha256"),
            ):
                expected = hashlib.sha256((processed / name).read_bytes()).hexdigest()
                self.assertEqual(fingerprints[key], expected)

    def test_rejects_tampered_validation_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            processed = prepare_dataset(Path(directory))
            validation_path = processed / "validation.txt"
            validation_path.write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_validation_dataset(processed)


class CrossEntropyEvaluationTests(unittest.TestCase):
    def test_matches_manual_window_loss_and_respects_batch_cap(self) -> None:
        torch.manual_seed(3)
        model = make_model()
        token_ids = [index % 5 for index in range(21)]
        result = evaluate_cross_entropy(
            model,
            token_ids,
            batch_size=2,
            sequence_length=4,
            max_batches=1,
            device="cpu",
        )
        starts = [0, 4]
        inputs = torch.tensor([token_ids[start : start + 4] for start in starts])
        targets = torch.tensor([token_ids[start + 1 : start + 5] for start in starts])
        _, expected_loss = model(inputs, targets)
        expected = float(expected_loss.item())
        self.assertAlmostEqual(result["cross_entropy_loss"], expected, places=6)
        self.assertAlmostEqual(result["perplexity"], math.exp(expected), places=5)
        self.assertEqual(result["available_windows"], 5)
        self.assertEqual(result["windows_evaluated"], 2)
        self.assertEqual(result["target_tokens_evaluated"], 8)

    def test_full_protocol_is_deterministic_and_restores_mode(self) -> None:
        torch.manual_seed(4)
        model = make_model()
        model.train()
        token_ids = [index % 5 for index in range(21)]
        first = evaluate_cross_entropy(model, token_ids, batch_size=2, sequence_length=4)
        second = evaluate_cross_entropy(model, token_ids, batch_size=2, sequence_length=4)
        self.assertEqual(first, second)
        self.assertTrue(model.training)
        self.assertEqual(first["windows_evaluated"], 5)
        self.assertEqual(first["target_tokens_evaluated"], 20)

    def test_rejects_invalid_inputs_and_non_finite_loss(self) -> None:
        model = make_model()
        with self.assertRaises(ValueError):
            evaluate_cross_entropy(model, [0, 1, 2], sequence_length=4)
        with self.assertRaises(ValueError):
            evaluate_cross_entropy(model, list(range(10)), sequence_length=5)
        with self.assertRaises(ValueError):
            evaluate_cross_entropy(model, list(range(10)), batch_size=0)
        with self.assertRaises(ValueError):
            evaluate_cross_entropy(model, list(range(10)), max_batches=0)
        with self.assertRaises(TypeError):
            evaluate_cross_entropy(model, [True, 1, 2, 3, 4], sequence_length=4)
        with self.assertRaises(ValueError):
            evaluate_cross_entropy(model, [0, 1, 2, 3, 5], sequence_length=4)

        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            evaluate_cross_entropy(model, [0, 1, 2, 3, 4] * 2, sequence_length=4)


class PromptGenerationEvaluationTests(unittest.TestCase):
    def test_returns_reproducible_records_per_prompt(self) -> None:
        torch.manual_seed(5)
        model = make_model()
        tokenizer = CharacterTokenizer(["a", "b", "c", "d", "e"])
        options = {
            "max_new_tokens": 3,
            "temperature": 0.9,
            "top_k": 3,
            "seed": 11,
            "device": "cpu",
        }
        first = evaluate_prompt_generations(model, tokenizer, ("a", "bc"), **options)
        second = evaluate_prompt_generations(model, tokenizer, ("a", "bc"), **options)
        self.assertEqual(first, second)
        self.assertEqual([record["seed"] for record in first], [11, 12])
        self.assertEqual([record["prompt_token_count"] for record in first], [1, 2])
        self.assertEqual([record["new_token_count"] for record in first], [3, 3])
        for record in first:
            self.assertTrue(record["generated_text"].startswith(record["prompt"]))
            self.assertEqual(record["generated_token_count"], len(record["generated_text"]))

    def test_matches_direct_seeded_generation(self) -> None:
        torch.manual_seed(6)
        model = make_model()
        tokenizer = CharacterTokenizer(["a", "b", "c", "d", "e"])
        record = evaluate_prompt_generations(
            model,
            tokenizer,
            ("ab",),
            max_new_tokens=2,
            temperature=0.8,
            top_k=2,
            seed=4,
            device="cpu",
        )[0]
        generator = torch.Generator(device="cpu").manual_seed(4)
        expected_ids = generate(
            model,
            tokenizer.encode("ab"),
            max_new_tokens=2,
            temperature=0.8,
            top_k=2,
            generator=generator,
        )
        self.assertEqual(record["generated_text"], tokenizer.decode(expected_ids))

    def test_rejects_invalid_prompts_seed_or_unknown_characters(self) -> None:
        model = make_model()
        tokenizer = CharacterTokenizer(["a", "b", "c", "d", "e"])
        for prompts in ((), "a"):
            with self.subTest(prompts=prompts), self.assertRaises(ValueError):
                evaluate_prompt_generations(model, tokenizer, prompts)
        with self.assertRaises(ValueError):
            evaluate_prompt_generations(model, tokenizer, ("",))
        with self.assertRaises(ValueError):
            evaluate_prompt_generations(model, tokenizer, ("a",), seed=-1)
        with self.assertRaises(ValueError):
            evaluate_prompt_generations(model, tokenizer, ("z",))


class CheckpointComparisonTests(unittest.TestCase):
    def _prepare(self, root: Path) -> tuple[Path, str, str, Path, Path]:
        processed = prepare_dataset(root)
        tokenizer_path = processed / "tokenizer.json"
        tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        manifest_hash = hashlib.sha256((processed / "manifest.json").read_bytes()).hexdigest()
        first_path = root / "first.pt"
        second_path = root / "second.pt"
        torch.manual_seed(7)
        write_checkpoint(
            first_path,
            make_model(),
            tokenizer_hash=tokenizer_hash,
            manifest_hash=manifest_hash,
            global_step=7,
        )
        torch.manual_seed(8)
        write_checkpoint(
            second_path,
            make_model(),
            tokenizer_hash=tokenizer_hash,
            manifest_hash=manifest_hash,
            global_step=14,
        )
        return processed, tokenizer_hash, manifest_hash, first_path, second_path

    def test_compares_multiple_checkpoints_reproducibly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed, tokenizer_hash, manifest_hash, first_path, second_path = self._prepare(root)
            config = EvaluationConfig(
                prompts=("a", "bc"),
                batch_size=2,
                sequence_length=4,
                max_eval_batches=1,
                max_new_tokens=3,
                temperature=0.8,
                top_k=3,
                seed=9,
            )
            first_report = evaluate_checkpoints(
                [first_path, second_path],
                processed_dir=processed,
                config=config,
                device="cpu",
            )
            second_report = evaluate_checkpoints(
                [first_path, second_path],
                processed_dir=processed,
                config=config,
                device="cpu",
            )
            self.assertEqual(first_report, second_report)
            self.assertEqual(first_report["schema_version"], 1)
            self.assertEqual(first_report["protocol"]["prompts"], ["a", "bc"])
            self.assertEqual(first_report["dataset"]["tokenizer_sha256"], tokenizer_hash)
            self.assertEqual(first_report["dataset"]["manifest_sha256"], manifest_hash)
            self.assertEqual(len(first_report["results"]), 2)
            for result, path, step in zip(
                first_report["results"], (first_path, second_path), (7, 14), strict=True
            ):
                self.assertEqual(result["checkpoint"]["path"], str(path))
                self.assertEqual(result["checkpoint"]["global_step"], step)
                self.assertEqual(result["checkpoint"]["dataset_manifest_sha256"], manifest_hash)
                self.assertEqual(
                    result["checkpoint"]["sha256"],
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                self.assertEqual(result["held_out"]["available_windows"], 49)
                self.assertEqual(result["held_out"]["windows_evaluated"], 2)
                self.assertEqual(result["held_out"]["target_tokens_evaluated"], 8)
                self.assertEqual(len(result["prompt_generations"]), 2)
            serialized = json.dumps(first_report, allow_nan=False)
            self.assertIn('"perplexity"', serialized)

    def test_rejects_dataset_manifest_mismatch_and_empty_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed, tokenizer_hash, _, first_path, _ = self._prepare(root)
            with self.assertRaises(ValueError):
                evaluate_checkpoints(
                    [],
                    processed_dir=processed,
                    config=EvaluationConfig(prompts=("a",)),
                    device="cpu",
                )
            mismatched = root / "mismatched.pt"
            write_checkpoint(
                mismatched,
                make_model(),
                tokenizer_hash=tokenizer_hash,
                manifest_hash="wrong-manifest",
            )
            with self.assertRaisesRegex(ValueError, "dataset manifest checksum"):
                evaluate_checkpoints(
                    [mismatched],
                    processed_dir=processed,
                    config=EvaluationConfig(prompts=("a",)),
                    device="cpu",
                )


if __name__ == "__main__":
    unittest.main()
