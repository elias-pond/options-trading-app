"""Offline engine gates with fixed timestamps and no provider access."""
from datetime import date, datetime, timedelta, timezone
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from data.feeds import DataUnavailable
from engine import scan


ASOF = datetime(2026, 12, 10, 16, tzinfo=timezone.utc)
EXPIRY = date(2026, 12, 18)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.data = Mock()
        self.data.expirations.return_value = [EXPIRY]
        self.option = SimpleNamespace(symbol="TEST", expiry=EXPIRY, kind="P",
                                      strike=12.0, bid=0.2, ask=0.22,
                                      source="test-feed", contract_symbol="TEST-P",
                                      bid_size=5, quote_asof=ASOF,
                                      standard_deliverable=True)
        self.data.source = "test-feed"
        self.chain = SimpleNamespace(symbol="TEST", expiry=EXPIRY, source="test-feed", warnings=("fixture",),
                                     calls=(), puts=(self.option,), asof=ASOF,
                                     delay_minutes=0, live_verified=True)
        self.data.chain.return_value = self.chain

    def run_scan(self, **kwargs):
        args = dict(symbol="test", expiry=EXPIRY, kind="P", nav=10000, cash=10000, asof=ASOF)
        return scan(self.data, **(args | kwargs))

    def test_unlisted_expiry_does_not_fetch_chain(self):
        result = self.run_scan(expiry=date(2026, 12, 11))
        self.assertEqual(result.error_code, "EXPIRY_NOT_LISTED")
        self.data.chain.assert_not_called()

    def test_provider_failure_is_an_error(self):
        self.data.chain.side_effect = DataUnavailable("offline")
        result = self.run_scan()
        self.assertEqual((result.status, result.error_code), ("error", "LIVE_DATA_UNAVAILABLE"))

    def test_post_acquisition_clock_controls_freshness(self):
        later = ASOF + timedelta(seconds=3)
        self.chain.asof = later
        self.option.quote_asof = later
        with patch("engine._xnys_calendar", return_value=None):
            fixed = self.run_scan()
            live = self.run_scan(clock=lambda: later)
        self.assertEqual(fixed.error_code, "LIVE_COVERAGE_UNVERIFIED_OR_STALE")
        self.assertEqual(live.error_code, "MARKET_SESSION_UNVERIFIED")
        self.assertEqual(live.asof, later)

    def test_future_newer_bid_or_ask_is_rejected(self):
        self.option.quote_latest_asof = ASOF + timedelta(seconds=1)
        result = self.run_scan()
        self.assertIn("OPTION_QUOTE_TIME_UNVERIFIED_OR_STALE", result.rejected[0]["rejections"])
        self.option.quote_latest_asof = ASOF
        self.chain.latest_asof = ASOF + timedelta(seconds=1)
        self.assertEqual(self.run_scan().error_code, "LIVE_COVERAGE_UNVERIFIED_OR_STALE")

    def test_provider_prepares_inputs_before_fetching_chain(self):
        order = []
        self.data.prepare_scan.side_effect = lambda symbol, expiry: order.append("prepare")
        self.data.chain.side_effect = lambda symbol, expiry: (order.append("chain"), self.chain)[1]
        with patch("engine._xnys_calendar", return_value=None):
            self.run_scan()
        self.assertEqual(order, ["prepare", "chain"])

    def test_invalid_individual_quote_is_rejected(self):
        self.option.bid = None
        result = self.run_scan()
        self.assertIn("INVALID_QUOTE", result.rejected[0]["rejections"])

    def test_delayed_chain_is_never_ranked(self):
        self.chain.delay_minutes = 15
        result = self.run_scan()
        self.assertEqual(result.error_code, "LIVE_COVERAGE_UNVERIFIED_OR_STALE")
        self.assertFalse(result.candidates)
        self.data.daily_bars.assert_not_called()
        payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        self.assertEqual(payload["source"], "test-feed")
        self.assertEqual(payload["expiry"], "2026-12-18")

    def test_unknown_bid_size_and_independent_quote_clock_are_rejected(self):
        self.option.bid_size = None
        self.option.quote_asof = ASOF - timedelta(minutes=1)
        result = self.run_scan()
        self.assertEqual(result.error_code, "LIVE_CONTRACT_COVERAGE_UNAVAILABLE")
        self.assertEqual(set(result.rejected[0]["rejections"]),
                         {"BID_SIZE_UNAVAILABLE", "OPTION_QUOTE_TIME_UNVERIFIED_OR_STALE"})
        self.data.daily_bars.assert_not_called()

    def test_unverified_exchange_session_is_an_error(self):
        with patch("engine._xnys_calendar", return_value=None):
            result = self.run_scan()
        self.assertEqual(result.error_code, "MARKET_SESSION_UNVERIFIED")
        self.data.daily_bars.assert_not_called()

    def test_mismatched_chain_and_misclassified_rows_are_rejected(self):
        self.chain.symbol = "OTHER"
        self.assertEqual(self.run_scan().error_code, "LIVE_COVERAGE_UNVERIFIED_OR_STALE")
        self.chain.symbol = "TEST"
        self.option.kind = "C"
        self.assertEqual(self.run_scan().rejected[0]["rejections"], ("MISMATCHED_CONTRACT",))

    def test_covered_call_requires_verified_deliverable(self):
        self.option.kind = "C"
        self.option.standard_deliverable = None
        self.chain.puts, self.chain.calls = (), (self.option,)
        result = self.run_scan(kind="C", shares=100)
        self.assertEqual(result.rejected[0]["rejections"], ("DELIVERABLE_UNVERIFIED",))

    def test_duplicate_same_side_strikes_keep_both_rejection_identities(self):
        duplicate = SimpleNamespace(**{**vars(self.option), "contract_symbol": "DUPLICATE"})
        self.chain.puts = (self.option, duplicate)

        result = self.run_scan()

        self.assertEqual(result.error_code, "LIVE_CONTRACT_COVERAGE_UNAVAILABLE")
        self.assertEqual([row["contract_symbol"] for row in result.rejected], ["TEST-P", "DUPLICATE"])
        self.assertTrue(all(row["rejections"] == ("DUPLICATE_CONTRACT_STRIKE",) for row in result.rejected))


if __name__ == "__main__":
    unittest.main()
