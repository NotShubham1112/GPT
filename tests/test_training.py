"""Tests for training configuration, optimization, and checkpoint resumption."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from gpt.config import GPTConfig
from gpt.model import GPT
from gpt.training import Trainer, TrainingConfig
from gpt.training.reproducibility import seed_everything


def make_model_config() -> GPTConfig:
    return GPTConfig(
        vocab_size=8,
        context_length=8,
        embedding_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )


def make_training_config(*, max_steps: int = 2) -> TrainingConfig:
    return TrainingConfig(
        batch_size=2,
        sequence_length=8,
        max_steps=max_steps,
        eval_interval=1,
        eval_batches=2,
        checkpoint_interval=1,
        learning_rate=1e-3,
        warmup_steps=0,
        weight_decay=0.0,
        grad_clip=1.0,
        seed=17,
        device="cpu",
        precision="fp32",
    )


def make_trainer(
    output_dir: Path,
    *,
    max_steps: int = 2,
    resume_from: Path | None = None,
    tokenizer_sha256: str = "tokenizer-hash",
) -> Trainer:
    model_config = make_model_config()
    training_config = make_training_config(max_steps=max_steps)
    seed_everything(training_config.seed)
    model = GPT(model_config)
    tokens = [index % model_config.vocab_size for index in range(256)]
    return Trainer(
        model=model,
        model_config=model_config,
        training_config=training_config,
        train_token_ids=tokens,
        validation_token_ids=tokens[32:],
        output_dir=output_dir,
        tokenizer_sha256=tokenizer_sha256,
        dataset_manifest_sha256="manifest-hash",
        resume_from=resume_from,
    )


class TrainingConfigTests(unittest.TestCase):
    def test_deterministic_seed_uses_strict_algorithm_mode(self) -> None:
        with patch(
            "gpt.training.reproducibility.torch.use_deterministic_algorithms"
        ) as set_deterministic:
            seed_everything(17, deterministic=True)

        set_deterministic.assert_called_once_with(True, warn_only=False)

    def test_defaults_are_valid_and_serializable(self) -> None:
        config = TrainingConfig()
        self.assertEqual(config.to_dict()["batch_size"], 16)
        self.assertEqual(
            TrainingConfig.from_dict(config.to_dict()),
            config,
        )

    def test_rejects_invalid_values(self) -> None:
        invalid_values = (
            {"batch_size": 0},
            {"sequence_length": -1},
            {"max_steps": 0},
            {"eval_batches": 0},
            {"warmup_steps": -1},
            {"learning_rate": 0},
            {"weight_decay": -0.1},
            {"min_lr_ratio": 1.1},
            {"beta1": 1.0},
            {"device": "mps"},
            {"precision": "fp8"},
            {"seed": -1},
        )
        for overrides in invalid_values:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                TrainingConfig(**overrides)

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown training"):
            TrainingConfig.from_dict({"batch_size": 4, "unknown": True})


class TrainerTests(unittest.TestCase):
    def test_cpu_training_saves_metrics_and_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            trainer = make_trainer(output)
            before = {
                name: parameter.detach().clone()
                for name, parameter in trainer.model.named_parameters()
            }

            summary = trainer.train()

            self.assertEqual(summary["global_step"], 2)
            self.assertTrue((output / "checkpoints" / "last.pt").is_file())
            self.assertTrue((output / "checkpoints" / "best.pt").is_file())
            self.assertTrue((output / "resolved_config.json").is_file())
            self.assertTrue((output / "metrics.jsonl").is_file())
            self.assertTrue(
                any(
                    not torch.equal(before[name], parameter)
                    for name, parameter in trainer.model.named_parameters()
                )
            )
            records = [
                json.loads(line)
                for line in (output / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([record["step"] for record in records], [0, 1, 2])
            self.assertTrue(all(record["validation_loss"] > 0 for record in records))

    def test_resume_restores_step_and_continues_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            first = make_trainer(output, max_steps=2)
            first.train()
            checkpoint = output / "checkpoints" / "last.pt"

            resumed = make_trainer(
                output,
                max_steps=3,
                resume_from=checkpoint,
            )
            summary = resumed.train()

            self.assertEqual(summary["global_step"], 3)
            self.assertEqual(resumed.global_step, 3)
            resolved = json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))
            self.assertEqual(resolved["training"]["max_steps"], 3)
            self.assertEqual(resolved["resume_history"][0]["starting_step"], 2)

    def test_resume_rejects_tokenizer_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            trainer = make_trainer(output)
            trainer.train()

            with self.assertRaisesRegex(ValueError, "tokenizer checksum"):
                make_trainer(
                    output,
                    resume_from=output / "checkpoints" / "last.pt",
                    tokenizer_sha256="different-tokenizer",
                )

    def test_run_directory_requires_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            trainer = make_trainer(output)
            trainer.train()
            with self.assertRaises(FileExistsError):
                make_trainer(output)

    def test_validation_loss_is_finite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(Path(directory) / "run")
            loss = trainer.evaluate()
            self.assertTrue(torch.isfinite(torch.tensor(loss)))


if __name__ == "__main__":
    unittest.main()
