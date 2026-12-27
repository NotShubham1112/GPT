"""Tests for the GPT-2-compatible architecture."""

from __future__ import annotations

import math
import unittest

import torch
from torch import nn

from gpt.config import GPT2Config
from gpt.model.gpt2 import GPT2LMHeadModel, gelu_new


def small_config(**overrides: object) -> GPT2Config:
    values: dict[str, object] = {
        "vocab_size": 37,
        "context_length": 12,
        "embedding_dim": 24,
        "num_heads": 4,
        "num_layers": 2,
        "embedding_dropout": 0.0,
        "residual_dropout": 0.0,
        "attention_dropout": 0.0,
    }
    values.update(overrides)
    return GPT2Config(**values)  # type: ignore[arg-type]


class GPT2ConfigTests(unittest.TestCase):
    def test_defaults_match_gpt2_small(self) -> None:
        config = GPT2Config()
        self.assertEqual(config.vocab_size, 50_257)
        self.assertEqual(config.context_length, 1_024)
        self.assertEqual(config.embedding_dim, 768)
        self.assertEqual(config.num_heads, 12)
        self.assertEqual(config.num_layers, 12)
        self.assertEqual(config.head_dim, 64)
        self.assertEqual(config.mlp_dim, 3_072)
        self.assertEqual(config.layer_norm_epsilon, 1e-5)
        self.assertAlmostEqual(config.initializer_range, 0.02)

    def test_rejects_non_positive_dimensions_and_boolean_dimensions(self) -> None:
        for field in (
            "vocab_size",
            "context_length",
            "embedding_dim",
            "num_heads",
            "num_layers",
            "expansion_factor",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                small_config(**{field: 0})
            with self.subTest(field=field), self.assertRaises(ValueError):
                small_config(**{field: True})

    def test_rejects_non_divisible_attention_width(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible"):
            small_config(embedding_dim=25, num_heads=4)

    def test_rejects_invalid_dropout_and_numeric_stability_settings(self) -> None:
        for field in ("embedding_dropout", "residual_dropout", "attention_dropout"):
            for value in (-0.1, 1.0, float("nan")):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    small_config(**{field: value})
        for field in ("layer_norm_epsilon", "initializer_range"):
            for value in (0.0, -1.0, float("inf")):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    small_config(**{field: value})


class GELUNewTests(unittest.TestCase):
    def test_matches_gpt2_gelu_new_formula(self) -> None:
        values = torch.tensor([-3.0, -1.0, 0.0, 0.5, 2.0])
        coefficient = math.sqrt(2.0 / math.pi)
        transformed = values + 0.044715 * values.pow(3)
        expected = 0.5 * values * (1.0 + torch.tanh(coefficient * transformed))
        torch.testing.assert_close(gelu_new(values), expected)


class GPT2LMHeadModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)
        self.config = small_config()
        self.model = GPT2LMHeadModel(self.config)

    def test_forward_logits_shape_and_parameter_tying(self) -> None:
        input_ids = torch.randint(0, self.config.vocab_size, (2, 7))
        logits = self.model(input_ids)
        self.assertEqual(logits.shape, (2, 7, self.config.vocab_size))
        self.assertEqual(
            self.model.wte.weight.data_ptr(),
            self.model.lm_head.weight.data_ptr(),
        )

    def test_shifted_next_token_loss_matches_manual_calculation(self) -> None:
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = input_ids.clone()
        logits, loss = self.model(input_ids, labels)
        expected = nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, self.config.vocab_size),
            labels[:, 1:].reshape(-1),
        )
        torch.testing.assert_close(loss, expected)

    def test_ignored_labels_are_supported(self) -> None:
        input_ids = torch.tensor([[1, 2, 3, 4]])
        labels = torch.tensor([[-100, 2, 3, 4]])
        _, loss = self.model(input_ids, labels)
        self.assertTrue(torch.isfinite(loss))

    def test_backward_updates_shared_token_embedding(self) -> None:
        input_ids = torch.randint(0, self.config.vocab_size, (2, 6))
        _, loss = self.model(input_ids, input_ids)
        loss.backward()
        gradient = self.model.wte.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_causal_attention_prevents_future_token_leakage(self) -> None:
        self.model.eval()
        first = torch.tensor([[1, 2, 3, 4, 5]])
        changed_future = torch.tensor([[1, 2, 31, 32, 33]])
        first_logits = self.model(first)
        changed_logits = self.model(changed_future)
        torch.testing.assert_close(first_logits[:, :2], changed_logits[:, :2])

    def test_residual_projections_use_gpt2_scaled_initialization(self) -> None:
        expected_std = self.config.initializer_range / math.sqrt(2 * self.config.num_layers)
        for block in self.model.h:
            self.assertAlmostEqual(
                float(block.attn.c_proj.weight.std().item()),
                expected_std,
                delta=expected_std * 0.15,
            )
            self.assertAlmostEqual(
                float(block.mlp.c_proj.weight.std().item()),
                expected_std,
                delta=expected_std * 0.15,
            )

    def test_layer_norm_epsilon_and_bias_initialization(self) -> None:
        for module in self.model.modules():
            if isinstance(module, nn.LayerNorm):
                self.assertEqual(module.eps, self.config.layer_norm_epsilon)
                torch.testing.assert_close(module.weight, torch.ones_like(module.weight))
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias))
            elif isinstance(module, nn.Linear) and module.bias is not None:
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias))

    def test_rejects_invalid_input_ids(self) -> None:
        with self.assertRaises(TypeError):
            self.model(torch.tensor([[1.0]]))
        with self.assertRaises(ValueError):
            self.model(torch.tensor([1, 2]))
        with self.assertRaises(ValueError):
            self.model(torch.ones((1, 13), dtype=torch.long))
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[-1]]))
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[self.config.vocab_size]]))

    def test_rejects_invalid_labels(self) -> None:
        input_ids = torch.tensor([[1, 2, 3, 4]])
        with self.assertRaises(TypeError):
            self.model(input_ids, torch.ones((1, 4), dtype=torch.float32))
        with self.assertRaises(ValueError):
            self.model(input_ids, torch.ones((1, 3), dtype=torch.long))
        with self.assertRaises(ValueError):
            self.model(input_ids, torch.tensor([[1, 2, 3, self.config.vocab_size]]))
        with self.assertRaises(ValueError):
            self.model(input_ids, torch.full_like(input_ids, -100))
        with self.assertRaisesRegex(ValueError, "next-token target"):
            self.model(input_ids, torch.tensor([[2, -100, -100, -100]]))

    def test_labels_require_at_least_two_input_tokens(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 2"):
            self.model(torch.tensor([[1]]), torch.tensor([[1]]))

    def test_dropout_is_disabled_in_eval_mode(self) -> None:
        self.model.eval()
        input_ids = torch.randint(0, self.config.vocab_size, (2, 6))
        first = self.model(input_ids)
        second = self.model(input_ids)
        torch.testing.assert_close(first, second)


class GPT2SmallParameterCountTests(unittest.TestCase):
    """The canonical default config must instantiate exactly GPT-2 small parameters."""

    def test_gpt2_small_parameter_count_and_projection_shapes(self) -> None:
        model = GPT2LMHeadModel(GPT2Config())
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(parameter_count, 124_439_808)
        self.assertEqual(model.wte.weight.shape, (50_257, 768))
        self.assertEqual(model.wpe.weight.shape, (1_024, 768))
        self.assertEqual(model.h[0].attn.c_attn.weight.shape, (2_304, 768))
        self.assertEqual(model.h[0].mlp.c_fc.weight.shape, (3_072, 768))
        self.assertEqual(
            model.wte.weight.data_ptr(),
            model.lm_head.weight.data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
