import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from hospital_bots.costs import ChatUsage, aggregate_chat_usage, estimate_cost


class CostTests(unittest.TestCase):
    def test_cost_includes_chat_and_query_embedding_usage(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            estimate = estimate_cost(
                chat_model="gpt-4o-mini",
                chat_usage=ChatUsage(
                    input_tokens=1000,
                    output_tokens=500,
                    cached_input_tokens=200,
                    model_calls=2,
                    complete=True,
                ),
                embedding_model="text-embedding-3-small",
                embedding_queries=1,
                embedding_tokens=100,
            )

        self.assertEqual(estimate.chat_usd, Decimal("0.000435"))
        self.assertEqual(estimate.embedding_usd, Decimal("0.000002"))
        self.assertEqual(estimate.total_usd, Decimal("0.000437"))

    def test_unknown_model_or_incomplete_usage_is_not_mispriced(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            usage = ChatUsage(10, 5, 0, 1, True)
            estimate = estimate_cost(
                "custom-model", usage, "custom-embedding", 1, 10
            )
            self.assertIsNone(estimate.chat_usd)
            self.assertIsNone(estimate.embedding_usd)
            self.assertIsNone(estimate.total_usd)

            incomplete = ChatUsage(10, 5, 0, 1, False)
            estimate = estimate_cost(
                "gpt-4o-mini", incomplete, "text-embedding-3-small", 0, 0
            )
        self.assertIsNone(estimate.chat_usd)
        self.assertIsNone(estimate.total_usd)

    def test_aggregates_usage_for_each_assistant_model_call(self) -> None:
        messages = [
            SimpleNamespace(
                type="ai",
                usage_metadata={
                    "input_tokens": 12,
                    "output_tokens": 3,
                    "input_token_details": {"cache_read": 2},
                },
            ),
            SimpleNamespace(type="tool"),
            SimpleNamespace(
                type="ai",
                usage_metadata={"input_tokens": 15, "output_tokens": 4},
            ),
        ]

        usage = aggregate_chat_usage(messages)

        self.assertEqual(usage.input_tokens, 27)
        self.assertEqual(usage.output_tokens, 7)
        self.assertEqual(usage.cached_input_tokens, 2)
        self.assertEqual(usage.model_calls, 2)
        self.assertTrue(usage.complete)

    def test_custom_chat_rates_are_supported(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "OPENAI_CHAT_INPUT_PRICE_PER_MILLION": "1",
                "OPENAI_CHAT_OUTPUT_PRICE_PER_MILLION": "2",
            },
            clear=True,
        ):
            estimate = estimate_cost(
                "custom-model",
                ChatUsage(1_000_000, 1_000_000, 0, 1, True),
                "text-embedding-3-small",
                0,
                0,
            )

        self.assertEqual(estimate.chat_usd, Decimal("3"))

    def test_invalid_custom_rate_fails_explicitly(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "OPENAI_CHAT_INPUT_PRICE_PER_MILLION": "invalid",
                "OPENAI_CHAT_OUTPUT_PRICE_PER_MILLION": "2",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "valid non-negative number"):
                estimate_cost(
                    "custom-model",
                    ChatUsage(1, 1, 0, 1, True),
                    "text-embedding-3-small",
                    0,
                    0,
                )


if __name__ == "__main__":
    unittest.main()
