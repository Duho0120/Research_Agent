from decimal import Decimal
import unittest
from unittest.mock import patch

from research_agent import token_cost_policy as policy


class TokenCostPolicyTest(unittest.TestCase):
    def row(self, **changes):
        return {"provider": "openai_responses", "model": "gpt-5", "call_type": "experiment_planning",
                "input_tokens": 1000, "cached_input_tokens": 200, "output_tokens": 100, **changes}

    def test_cached_tokens_are_part_of_input_and_not_billed_twice(self):
        cost = policy.estimate_call_cost(self.row())
        self.assertEqual(Decimal(cost["usd"]), Decimal("0.002025"))

    def test_different_models_and_retries_use_their_own_rates(self):
        expensive = self.row()
        cheap = self.row(model="gpt-5.6-luna", cached_input_tokens=100, cache_write_tokens=200)
        result = policy.estimate_trial_cost([expensive, expensive, cheap])
        self.assertEqual(Decimal(result["calls"][2]["usd"]), Decimal("0.000312"))
        self.assertEqual(Decimal(result["priced_usd"]), Decimal("0.004362"))
        self.assertEqual(result["unpriced_calls"], 0)

    def test_long_context_pricing_is_per_call(self):
        cost = policy.estimate_call_cost(self.row(model="gpt-5.6-luna", input_tokens=300000,
                                                cached_input_tokens=0, cache_write_tokens=0, output_tokens=1000))
        self.assertTrue(cost["long_context"])
        self.assertEqual(Decimal(cost["usd"]), Decimal("0.1218"))

    def test_unknown_model_provider_or_missing_usage_is_not_free(self):
        for changes in [{"model": "unknown"}, {"provider": "anthropic"}, {"input_tokens": None},
                        {"output_tokens": None}, {"service_tier": "priority"}, {"input_tokens": True}]:
            with self.subTest(changes=changes):
                cost = policy.estimate_call_cost(self.row(**changes))
                self.assertIsNone(cost["usd"])
                self.assertTrue(cost["reason"])
        partial = policy.estimate_trial_cost([self.row(), self.row(model="unknown")])
        self.assertEqual(partial["unpriced_calls"], 1)
        self.assertEqual(Decimal(partial["priced_usd"]), Decimal("0.002025"))

    def test_invalid_cache_counts_are_not_silently_clamped(self):
        for changes in [{"cached_input_tokens": 1001}, {"cache_write_tokens": -1},
                        {"cache_write_tokens": 900}, {"cached_input_tokens": True}]:
            self.assertIsNone(policy.estimate_call_cost(self.row(**changes))["usd"])

    def test_zero_and_missing_cache_are_distinct(self):
        zero = policy.estimate_call_cost(self.row(input_tokens=0, cached_input_tokens=0, output_tokens=0))
        self.assertEqual(Decimal(zero["usd"]), 0)
        unknown = policy.estimate_call_cost(self.row(cached_input_tokens=None))
        self.assertTrue(unknown["assumptions"])
        self.assertEqual(Decimal(unknown["usd"]), Decimal("0.00225"))

    def test_saved_estimate_retains_its_price_basis_until_usage_changes(self):
        rows = [self.row()]
        original = policy.estimate_trial_cost(rows)
        with patch.dict(policy.MODEL_RATES, {"gpt-5": ("10", "1", "10", "50")}):
            self.assertEqual(policy.estimate_trial_cost(rows, original), original)
            updated = policy.estimate_trial_cost(rows + rows, original)
        self.assertEqual(Decimal(updated["priced_usd"]), Decimal("0.0264"))
