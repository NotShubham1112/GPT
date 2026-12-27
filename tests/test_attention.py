"""Tests for causal scaled dot-product attention and multi-head attention."""

import math
import unittest

import torch

from gpt.model.attention import MultiHeadAttention, scaled_dot_product_attention


class ScaledDotProductAttentionTests(unittest.TestCase):
    def test_matches_explicit_reference(self) -> None:
        torch.manual_seed(0)
        query = torch.randn(2, 3, 4)
        key = torch.randn(2, 3, 4)
        value = torch.randn(2, 3, 4)

        scores = query @ key.transpose(-2, -1) / math.sqrt(4)
        mask = torch.tril(torch.ones(3, 3, dtype=torch.bool))
        expected = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1) @ value

        actual = scaled_dot_product_attention(query, key, value, causal=True)
        torch.testing.assert_close(actual, expected)

    def test_causal_mask_blocks_future_tokens(self) -> None:
        torch.manual_seed(1)
        query = torch.randn(1, 4, 8)
        key = torch.randn(1, 4, 8)
        value = torch.randn(1, 4, 8)

        baseline = scaled_dot_product_attention(query, key, value, causal=True)
        changed_key = key.clone()
        changed_value = value.clone()
        changed_key[:, 2:] += 100.0
        changed_value[:, 2:] += 100.0
        changed = scaled_dot_product_attention(query, changed_key, changed_value, causal=True)

        torch.testing.assert_close(changed[:, :2], baseline[:, :2])
        self.assertFalse(torch.allclose(changed[:, 2:], baseline[:, 2:]))

    def test_non_causal_attention_allows_future_information(self) -> None:
        torch.manual_seed(2)
        query = torch.randn(1, 4, 8)
        key = torch.randn(1, 4, 8)
        value = torch.randn(1, 4, 8)

        baseline = scaled_dot_product_attention(query, key, value, causal=False)
        changed_value = value.clone()
        changed_value[:, 2:] += 100.0
        changed = scaled_dot_product_attention(query, key, changed_value, causal=False)

        self.assertFalse(torch.allclose(changed[:, :1], baseline[:, :1]))

    def test_large_logits_remain_finite(self) -> None:
        torch.manual_seed(3)
        query = torch.randn(2, 5, 4) * 100.0
        key = torch.randn(2, 5, 4) * 100.0
        value = torch.randn(2, 5, 4)

        output = scaled_dot_product_attention(query, key, value, causal=True)

        self.assertEqual(output.shape, (2, 5, 4))
        self.assertTrue(torch.isfinite(output).all())

    def test_rejects_mismatched_shapes(self) -> None:
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 5)
        value = torch.randn(1, 3, 4)
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(query, key, value, causal=True)


class MultiHeadAttentionTests(unittest.TestCase):
    def test_output_shape_and_finiteness(self) -> None:
        torch.manual_seed(4)
        attention = MultiHeadAttention(embedding_dim=16, num_heads=4)
        inputs = torch.randn(2, 5, 16)

        output = attention(inputs)

        self.assertEqual(output.shape, (2, 5, 16))
        self.assertTrue(torch.isfinite(output).all())

    def test_rejects_indivisible_embedding_dimension(self) -> None:
        with self.assertRaises(ValueError):
            MultiHeadAttention(embedding_dim=15, num_heads=4)

    def test_rejects_invalid_head_count_and_dimensions(self) -> None:
        for embedding_dim, num_heads in ((0, 1), (-4, 1), (8, 0), (8, -1)):
            with self.subTest(embedding_dim=embedding_dim, num_heads=num_heads):
                with self.assertRaises(ValueError):
                    MultiHeadAttention(embedding_dim=embedding_dim, num_heads=num_heads)

    def test_rejects_invalid_input_shape(self) -> None:
        attention = MultiHeadAttention(embedding_dim=16, num_heads=4)
        with self.assertRaises(ValueError):
            attention(torch.randn(5, 16))
        with self.assertRaises(ValueError):
            attention(torch.randn(2, 5, 12))


if __name__ == "__main__":
    unittest.main()
