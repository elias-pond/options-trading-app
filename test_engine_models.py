"""End-to-end numerical regression using synthetic, fixed market observations."""
from datetime import date, datetime, timedelta, timezone
import importlib.util
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from data.feeds import Bars, ChainSnapshot, OptionQuote
from data.feeds import DataUnavailable
from engine import scan

AVAILABLE = all(importlib.util.find_spec(name) for name in
                ("numpy", "scipy", "exchange_calendars"))
ASOF = datetime(2026, 12, 10, 16, tzinfo=timezone.utc)
EXPIRY = date(2026, 12, 18)


class SyntheticProvider:
    source = "synthetic fixture"

    def __init__(self):
        from quant.pricing import bsm_price, years_to_expiry

        quotes = {"P": [], "C": []}
        horizon = years_to_expiry(ASOF, EXPIRY)
        for kind, strikes in (("P", (8.5, 9, 9.25, 9.5, 9.75)),
                              ("C", (10.25, 10.5, 10.75, 11, 11.5))):
            for strike in strikes:
                price = float(bsm_price(10, strike, horizon, 0, 0, 0.65, kind))
                spread = min(price * 0.05, 0.003)
                quotes[kind].append(OptionQuote(
                    "TEST", EXPIRY, kind, strike, price - spread, price + spread,
                    None, 100, 100, 0.65, False, f"TEST-{kind}-{strike}", self.source,
                    10, ASOF, True))
        self.snapshot = ChainSnapshot(
            "TEST", EXPIRY, ASOF, 10, tuple(quotes["C"]), tuple(quotes["P"]),
            self.source, 0, (), True)

    def expirations(self, symbol):
        return [EXPIRY]

    def chain(self, symbol, expiry):
        return self.snapshot

    def daily_bars(self, symbol):
        timestamps = tuple(ASOF - timedelta(days=260 - index) for index in range(260))
        close = tuple(10 * math.exp(0.015 * math.sin(index * 0.37)
                                    + 0.005 * math.sin(index * 0.11))
                      for index in range(260))
        return Bars(symbol, "1d", timestamps, close, close, close, close,
                    (100000.0,) * len(close), True, self.source)

    def fundamentals(self, symbol):
        return SimpleNamespace(symbol=symbol, next_earnings=ASOF + timedelta(days=90),
                               earnings_is_estimate=False, ex_dividend=None,
                               dividend_rate=0.0)


@unittest.skipUnless(AVAILABLE, "requires numpy, scipy, and exchange_calendars")
class NumericalEngineTests(unittest.TestCase):
    def test_data_failures_explain_which_input_is_missing(self):
        args = dict(symbol="TEST", expiry=EXPIRY, kind="P", nav=10000,
                    cash=10000, asof=ASOF)
        provider = SyntheticProvider()
        with patch.object(provider, "daily_bars", side_effect=DataUnavailable("private detail")):
            result = scan(provider, **args)
        self.assertEqual(result.error_code, "DAILY_HISTORY_UNAVAILABLE")
        self.assertNotIn("private detail", result.message)
        with patch.object(provider, "fundamentals", side_effect=DataUnavailable("private detail")):
            result = scan(provider, **args)
        self.assertEqual(result.error_code, "EVENT_DATA_UNAVAILABLE")
        self.assertNotIn("private detail", result.message)

    def test_put_and_covered_call_reach_real_model_and_are_deterministic(self):
        provider = SyntheticProvider()
        for kind in ("P", "C"):
            with self.subTest(kind=kind):
                args = dict(symbol="TEST", expiry=EXPIRY, kind=kind, nav=10000,
                            cash=10000, shares=100 if kind == "C" else 0, asof=ASOF)
                result = scan(provider, **args)
                self.assertIn(result.status, ("ok", "no_trade"), result.message)
                rows = result.candidates + result.rejected
                self.assertEqual(len(rows), 5)
                for row in rows:
                    self.assertEqual(row["kind"], kind)
                    self.assertIsNotNone(row.get("risk"), row["rejections"])
                    self.assertTrue(math.isfinite(row["risk"]["expected_pnl"]))
                    self.assertGreaterEqual(row["risk"]["prob_assign"], 0)
                    self.assertLessEqual(row["risk"]["prob_assign"], 1)
                self.assertEqual(result.to_dict(), scan(provider, **args).to_dict())

    def test_one_contract_model_error_does_not_drop_other_contracts(self):
        from research.qualitative import analyze

        def analyze_one(symbol, **kwargs):
            if kwargs["strike"] == 9.0:
                raise ValueError("Unusable inputs for this strike.")
            return analyze(symbol, **kwargs)

        provider = SyntheticProvider()
        with patch("research.qualitative.analyze", side_effect=analyze_one):
            result = scan(provider, symbol="TEST", expiry=EXPIRY, kind="P",
                          nav=10000, cash=10000, asof=ASOF)
        self.assertIn(result.status, ("ok", "no_trade"), result.message)
        rejected = {row["strike"]: row for row in result.rejected}
        self.assertEqual(rejected[9.0]["rejections"], ("CONTRACT_MODEL_ERROR",))
        modeled = [row for row in result.candidates + result.rejected if row.get("risk") is not None]
        self.assertEqual(len(modeled), 4)
