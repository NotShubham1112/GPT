"""Tests for configuration, embeddings, MLP, transformer blocks, and the GPT model."""

import random
import unittest

import torch
from torch import nn

from gpt.config import GPTConfig
from gpt.data import create_next_token_batch
from gpt.model import GPT, FeedForward, TokenPositionEmbeddings, TransformerBlock
from gpt.tokenizer import CharacterTokenizer


def make_config(**overrides: object) -> GPTConfig:
    values: dict[str, object] = {
        "vocab_size": 17,
        "context_length": 8,
        "embedding_dim": 16,
        "num_heads": 2,
        "num_layers": 1,
    }
    values.update(overrides)
    return GPTConfig(**values)  # type: ignore[arg-type]


class GPTConfigTests(unittest.TestCase):
    def test_derives_head_dimension(self) -> None:
        config = make_config()
        self.assertEqual(config.head_dim, 8)

    def test_rejects_non_positive_dimensions(self) -> None:
        for field in (
            "vocab_size",
            "context_length",
            "embedding_dim",
            "num_heads",
            "num_layers",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                make_config(**{field: 0})
            with self.subTest(field=field), self.assertRaises(ValueError):
                make_config(**{field: -1})

    def test_rejects_boolean_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            make_config(num_heads=True)

    def test_rejects_indivisible_embedding_dimension(self) -> None:
        with self.assertRaises(ValueError):
            make_config(embedding_dim=15, num_heads=4)

    def test_rejects_invalid_dropout(self) -> None:
        for dropout in (-0.1, 1.0, 1.5, "0.1"):
            with self.subTest(dropout=dropout), self.assertRaises(ValueError):
                make_config(dropout=dropout)


class TokenPositionEmbeddingsTests(unittest.TestCase):
    def test_output_shape_and_determinism(self) -> None:
        torch.manual_seed(0)
        embeddings = TokenPositionEmbeddings(vocab_size=17, context_length=8, embedding_dim=16)
        tokens = torch.randint(0, 17, (2, 5))

        first = embeddings(tokens)
        second = embeddings(tokens)

        self.assertEqual(first.shape, (2, 5, 16))
        torch.testing.assert_close(first, second)

    def test_position_changes_the_representation(self) -> None:
        torch.manual_seed(1)
        embeddings = TokenPositionEmbeddings(vocab_size=17, context_length=8, embedding_dim=16)
        tokens = torch.tensor([[3, 3, 3]])

        outputs = embeddings(tokens)

        self.assertFalse(torch.allclose(outputs[:, 0], outputs[:, 1]))

    def test_rejects_invalid_tokens(self) -> None:
        embeddings = TokenPositionEmbeddings(vocab_size=17, context_length=8, embedding_dim=16)
        with self.assertRaises(ValueError):
            embeddings(torch.full((1, 9), 1, dtype=torch.long))
        with self.assertRaises(ValueError):
            embeddings(torch.tensor([[17]]))
        with self.assertRaises(ValueError):
            embeddings(torch.tensor([[-1]]))
        with self.assertRaises(TypeError):
            embeddings(torch.tensor([[1.0]]))
        with self.assertRaises(ValueError):
            embeddings(torch.tensor([1, 2]))


class FeedForwardTests(unittest.TestCase):
    def test_output_shape_and_hidden_expansion(self) -> None:
        torch.manual_seed(2)
        mlp = FeedForward(embedding_dim=16)
        hidden_layer = next(layer for layer in mlp.modules() if isinstance(layer, nn.Linear))

        output = mlp(torch.randn(2, 5, 16))

        self.assertEqual(output.shape, (2, 5, 16))
        self.assertEqual(hidden_layer.out_features, 64)

    def test_rejects_invalid_configuration_and_input(self) -> None:
        with self.assertRaises(ValueError):
            FeedForward(embedding_dim=0)
        with self.assertRaises(ValueError):
            FeedForward(embedding_dim=16, expansion_factor=0)
        mlp = FeedForward(embedding_dim=16)
        with self.assertRaises(ValueError):
            mlp(torch.randn(2, 5, 8))


class TransformerBlockTests(unittest.TestCase):
    def test_preserves_shape(self) -> None:
        torch.manual_seed(3)
        block = TransformerBlock(make_config())

        output = block(torch.randn(2, 8, 16))

        self.assertEqual(output.shape, (2, 8, 16))
        self.assertTrue(torch.isfinite(output).all())


class GPTModelTests(unittest.TestCase):
    def test_logits_shape_and_finiteness(self) -> None:
        torch.manual_seed(4)
        model = GPT(make_config())
        tokens = torch.randint(0, 17, (2, 8))

        logits = model(tokens)

        self.assertEqual(logits.shape, (2, 8, 17))
        self.assertTrue(torch.isfinite(logits).all())

    def test_parameter_count_matches_architecture(self) -> None:
        model = GPT(make_config())

        parameter_count = sum(parameter.numel() for parameter in model.parameters())

        self.assertEqual(parameter_count, 3984)

    def test_loss_matches_manual_cross_entropy(self) -> None:
        torch.manual_seed(5)
        model = GPT(make_config())
        tokens = torch.randint(0, 17, (2, 8))
        targets = torch.randint(0, 17, (2, 8))

        logits, loss = model(tokens, targets)
        log_probabilities = torch.log_softmax(logits, dim=-1)
        expected = -log_probabilities.gather(-1, targets.unsqueeze(-1)).mean()

        torch.testing.assert_close(loss, expected)

    def test_forward_pass_does_not_leak_future_tokens(self) -> None:
        torch.manual_seed(6)
        model = GPT(make_config())
        model.eval()
        tokens = torch.randint(0, 17, (1, 8))
        altered = tokens.clone()
        altered[:, 4:] = (altered[:, 4:] + 1) % 17

        baseline = model(tokens)
        changed = model(altered)

        torch.testing.assert_close(changed[:, :4], baseline[:, :4])
        self.assertFalse(torch.allclose(changed[:, 4:], baseline[:, 4:]))

    def test_backward_pass_produces_finite_gradients(self) -> None:
        torch.manual_seed(7)
        model = GPT(make_config(num_layers=2))
        tokens = torch.randint(0, 17, (2, 8))
        targets = torch.randint(0, 17, (2, 8))

        _, loss = model(tokens, targets)
        loss.backward()

        self.assertIsNotNone(loss.grad_fn)
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_rejects_out_of_context_and_out_of_vocabulary_tokens(self) -> None:
        model = GPT(make_config())
        with self.assertRaises(ValueError):
            model(torch.randint(0, 17, (1, 9)))
        with self.assertRaises(ValueError):
            model(torch.tensor([[17]]))
        with self.assertRaises(TypeError):
            model(torch.tensor([[1.0]]))

    def test_rejects_invalid_targets(self) -> None:
        model = GPT(make_config())
        tokens = torch.randint(0, 17, (2, 8))
        with self.assertRaises(ValueError):
            model(tokens, torch.randint(0, 17, (2, 7)))
        with self.assertRaises(ValueError):
            model(tokens, torch.full((2, 8), 17))
        with self.assertRaises(TypeError):
            model(tokens, tokens.to(torch.float32))

    def test_smoke_batch_from_tokenizer_and_batch_sampler(self) -> None:
        text = "to be or not to be, that is the question.\n" * 8
        tokenizer = CharacterTokenizer.from_text(text)
        token_ids = tokenizer.encode(text)
        inputs, targets = create_next_token_batch(
            token_ids,
            batch_size=2,
            sequence_length=8,
            rng=random.Random(7),
        )
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=8,
            embedding_dim=16,
            num_heads=2,
            num_layers=2,
        )
        model = GPT(config)

        logits, loss = model(
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
        )
        loss.backward()

        self.assertEqual(logits.shape, (2, 8, tokenizer.vocab_size))
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(inputs[0][1:], targets[0][:-1])


if __name__ == "__main__":
    unittest.main()
