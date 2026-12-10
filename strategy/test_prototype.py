"""Tests for the provisional chain preview."""
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from data.feeds import ChainSnapshot, DataUnavailable, OptionQuote
from strategy.prototype import scan

NOW = datetime(2026, 12, 10, 16, tzinfo=timezone.utc)
EXPIRY = date(2026, 12, 18)


class Calendar:
    tz = timezone.utc

    def is_session(self, day):
        return True

    def session_open(self, day):
        return NOW - timedelta(hours=1)

    def session_close(self, day):
        return NOW + timedelta(hours=6)


class Provider:
    source = "fixture"

    def __init__(self):
        self.put = OptionQuote("TEST", EXPIRY, "P", 10, 0.30, 0.32, None, 5, 10,
                               None, False, "TEST261218P00010000", self.source,
                               2, NOW, None, NOW)
        self.call = replace(self.put, kind="C", contract_symbol="TEST261218C00010000")

    def expirations(self, symbol):
        return [EXPIRY]

    def chain(self, symbol, expiry):
        return ChainSnapshot("TEST", EXPIRY, NOW, 10, (self.call,), (self.put,),
                             self.source, None, (), False, NOW)


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        self.provider = Provider()
        self.patch = patch("strategy.prototype._xnys_calendar", return_value=Calendar())
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def run_scan(self, **changes):
        params = dict(symbol="TEST", expiry=EXPIRY, kind="P", nav=6500,
                      cash=6500, shares=0, asof=NOW)
        params.update(changes)
        return scan(self.provider, **params)

    def test_put_premium_collateral_and_transparent_limits(self):
        result = self.run_scan()
        self.assertEqual(result["status"], "research")
        row = result["contracts"][0]
        self.assertEqual((row["premium_at_bid"], row["collateral"]), (30, 1000))
        self.assertAlmostEqual(row["premium_after_fee"], 29.9)
        self.assertIn("unverified", " ".join(result["warnings"]))
        self.assertIn("not been applied", " ".join(result["warnings"]))
        json.dumps(result, allow_nan=False)

    def test_share_coverage_and_put_cash_reserve_are_rejected(self):
        result = self.run_scan(kind="C", shares=99)
        self.assertIn("INSUFFICIENT_SHARES_TO_COVER", result["rejected"][0]["rejections"])
        result = self.run_scan(cash=1200)
        self.assertIn("INSUFFICIENT_CASH_AFTER_RESERVE", result["rejected"][0]["rejections"])

    def test_stale_quote_and_missing_bid_are_rejected(self):
        self.provider.put = replace(self.provider.put, bid=float("nan"),
                                    quote_asof=NOW - timedelta(seconds=16))
        result = self.run_scan()
        row = result["rejected"][0]
        self.assertEqual(result["error_code"], "OPTION_QUOTES_UNVERIFIED_OR_STALE")
        self.assertIn("OPTION_QUOTE_UNVERIFIED_OR_STALE", row["rejections"])
        self.assertIn("NO_VALID_TWO_SIDED_QUOTE", row["rejections"])
        self.assertIsNone(row["bid"])
        self.assertIsNone(row["premium_at_bid"])
        json.dumps(result, allow_nan=False)

    def test_adjusted_root_never_gets_100_share_math(self):
        self.provider.put = replace(self.provider.put, contract_symbol="TEST1261218P00010000")
        result = self.run_scan()
        row = result["rejected"][0]
        self.assertIn("NONSTANDARD_CONTRACT_ROOT", row["rejections"])
        self.assertIsNone(row["collateral"])
        self.assertIsNone(row["premium_at_bid"])

    def test_acquisition_clock_can_make_underlying_quote_stale(self):
        result = self.run_scan(clock=lambda: NOW + timedelta(seconds=16))
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "UNDERLYING_QUOTE_UNVERIFIED_OR_STALE")
        self.assertEqual(result["contracts"], [])

    def test_future_newer_option_side_is_rejected_even_if_older_side_is_fresh(self):
        self.provider.put = replace(self.provider.put, quote_asof=NOW,
                                    quote_latest_asof=NOW + timedelta(seconds=1))
        result = self.run_scan()
        self.assertEqual(result["error_code"], "OPTION_QUOTES_UNVERIFIED_OR_STALE")
        self.assertIn("OPTION_QUOTE_UNVERIFIED_OR_STALE", result["rejected"][0]["rejections"])

    def test_missing_newer_option_side_is_rejected(self):
        self.provider.put = replace(self.provider.put, quote_latest_asof=None)
        result = self.run_scan()
        self.assertIn("OPTION_QUOTE_UNVERIFIED_OR_STALE", result["rejected"][0]["rejections"])

    def test_future_newer_underlying_side_is_rejected(self):
        original_chain = self.provider.chain
        self.provider.chain = lambda symbol, expiry: replace(
            original_chain(symbol, expiry), latest_asof=NOW + timedelta(seconds=1))
        result = self.run_scan()
        self.assertEqual(result["error_code"], "UNDERLYING_QUOTE_UNVERIFIED_OR_STALE")

    def test_expiry_and_provider_errors_are_explicit(self):
        result = self.run_scan(expiry=date(2026, 12, 25))
        self.assertEqual(result["error_code"], "EXPIRY_NOT_LISTED")
        self.provider.chain = lambda *args: (_ for _ in ()).throw(DataUnavailable("private provider detail"))
        result = self.run_scan()
        self.assertEqual(result["error_code"], "MARKET_DATA_UNAVAILABLE")
        self.assertNotIn("private provider detail", result["message"])


if __name__ == "__main__":
    unittest.main()
