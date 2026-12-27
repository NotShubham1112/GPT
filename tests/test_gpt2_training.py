"""End-to-end tests for GPT-2 training and checkpoint resumption."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from gpt.config import GPT2Config
from gpt.model.gpt2 import GPT2LMHeadModel
from gpt.training import Trainer, TrainingConfig
from gpt.training.reproducibility import seed_everything


def _make_trainer(output: Path, *, max_steps: int, resume_from: Path | None = None) -> Trainer:
    model_config = GPT2Config(
        vocab_size=32,
        context_length=8,
        embedding_dim=16,
        num_heads=2,
        num_layers=1,
        embedding_dropout=0.0,
        residual_dropout=0.0,
        attention_dropout=0.0,
    )
    training_config = TrainingConfig(
        batch_size=2,
        sequence_length=8,
        max_steps=max_steps,
        eval_interval=1,
        eval_batches=2,
        checkpoint_interval=1,
        learning_rate=1e-3,
        warmup_steps=0,
        weight_decay=0.0,
        gradient_accumulation_steps=2,
        seed=23,
        device="cpu",
        precision="fp32",
    )
    seed_everything(training_config.seed)
    model = GPT2LMHeadModel(model_config)
    tokens = [index % model_config.vocab_size for index in range(128)]
    return Trainer(
        model=model,
        model_config=model_config,
        training_config=training_config,
        train_token_ids=tokens,
        validation_token_ids=tokens[16:],
        output_dir=output,
        tokenizer_sha256="gpt2-tokenizer-fingerprint",
        dataset_manifest_sha256="gpt2-manifest-fingerprint",
        resume_from=resume_from,
    )


class GPT2TrainingTests(unittest.TestCase):
    def test_tiny_gpt2_trains_and_saves_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            trainer = _make_trainer(output, max_steps=2)
            before = trainer.model.wte.weight.detach().clone()
            summary = trainer.train()
            self.assertEqual(summary["global_step"], 2)
            self.assertFalse(torch.equal(before, trainer.model.wte.weight))
            self.assertTrue((output / "checkpoints" / "last.pt").is_file())
            self.assertTrue((output / "checkpoints" / "best.pt").is_file())

    def test_tiny_gpt2_checkpoint_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            first = _make_trainer(output, max_steps=2)
            first.train()
            checkpoint = output / "checkpoints" / "last.pt"
            resumed = _make_trainer(output, max_steps=3, resume_from=checkpoint)
            summary = resumed.train()
            self.assertEqual(summary["global_step"], 3)
            self.assertEqual(resumed.global_step, 3)


if __name__ == "__main__":
    unittest.main()
