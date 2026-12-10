import unittest
from datetime import date
from unittest.mock import patch

from strategy.sandbox import preview


class SandboxTests(unittest.TestCase):
    def test_deterministic_fictional_results_without_network(self):
        args = (["AAPL", "MSFT"], date(2026, 12, 18), "P", 10000, 10000, 0)
        with patch("socket.socket", side_effect=AssertionError("Unexpected network access")):
            result = preview(*args)
            self.assertEqual(result, preview(*args))
        self.assertEqual(result["mode"], "synthetic")
        self.assertEqual(len(result["results"]), 2)
        self.assertIn("fictional", result["results"][0]["source"])
        self.assertAlmostEqual(result["results"][0]["candidates"][0]["risk"]["expected_pnl"], -20)

    def test_share_and_cash_requirements_reject(self):
        call = preview(["AAPL"], date(2026, 12, 18), "C", 10000, 10000, 0)
        self.assertIn("INSUFFICIENT_SHARES_TO_COVER", call["results"][0]["rejected"][0]["rejections"])
        put = preview(["AAPL"], date(2026, 12, 18), "P", 10000, 100, 0)
        self.assertIn("INSUFFICIENT_CASH_AFTER_RESERVE", put["results"][0]["rejected"][0]["rejections"])
