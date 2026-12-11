"""Offline tests at the ranker's Tradier market-data boundary."""
import io
import json
import unittest
from datetime import date, datetime, timedelta, timezone
from email.message import Message
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPSHandler
from urllib.response import addinfourl
from unittest.mock import patch

import numpy as np

from quant.density import TerminalDistribution
from ranker_data.tradier import TradierFeed
from ranker_engine import scan
from ranker_types import FeedUnavailable


NOW = datetime(2026, 12, 9, 15, 30, tzinfo=timezone.utc)
EXPIRY = date(2026, 12, 11)
SYMBOLS = ("AAPL", "MSFT", "NVDA", "QQQ", "SPY")
FAKE_TOKEN = "synthetic-test-marker-never-a-credential"
PRODUCTION = "api.tradier.com"
SANDBOX = "sandbox.tradier.com"


def milliseconds(stamp):
    return int(stamp.timestamp() * 1000)


class SimulatedTime:
    def __init__(self, now=NOW):
        self.start = now
        self.elapsed = 0.0

    def now(self):
        return self.start + timedelta(seconds=self.elapsed)

    def monotonic(self):
        return self.elapsed

    def sleep(self, seconds):
        self.elapsed += seconds


class MarketReplies:
    """Serve JSON behind an opener that records, but never forwards, requests."""

    def __init__(self, time, *, accepted=PRODUCTION, state="open"):
        self.time = time
        self.accepted = accepted
        self.state = state
        self.calls = []
        self.stock_changes = {}
        self.option_changes = {}

    def __call__(self, request, timeout):
        url = urlsplit(request.full_url)
        self.calls.append((url, request.get_method(), self.time.monotonic()))
        if url.hostname != self.accepted:
            raise HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO())
        body = self.payload(url.path, parse_qs(url.query))
        return addinfourl(io.BytesIO(json.dumps(body).encode("utf-8")), Message(), request.full_url, code=200)

    def payload(self, path, params):
        now = self.time.now()
        older = milliseconds(now - timedelta(seconds=4))
        newer = milliseconds(now - timedelta(seconds=2))
        timestamps = {"bid_date": older, "ask_date": newer}
        if path == "/v1/markets/clock":
            return {"clock": {"state": self.state, "timestamp": int(now.timestamp())}}
        if path == "/v1/markets/quotes":
            symbol = params["symbols"][0]
            row = {"symbol": symbol, "type": "stock", "bid": 99.99, "ask": 100.01,
                   **timestamps, **self.stock_changes}
            return {"quotes": {"quote": row}}
        if path == "/v1/markets/options/expirations":
            return {"expirations": {"date": [EXPIRY.isoformat(), "2026-12-18"]}}
        if path == "/v1/markets/options/chains":
            if params["expiration"] != [EXPIRY.isoformat()]:
                raise AssertionError("Unexpected request for an expiration outside the scan window")
            symbol = params["symbol"][0]
            root = self.option_changes.get("root_symbol", symbol)
            options = []
            for kind, strike, letter in (("put", 97, "P"), ("call", 103, "C")):
                row = {"symbol": f"{root}{EXPIRY:%y%m%d}{letter}{strike * 1000:08d}", "underlying": symbol,
                       "root_symbol": symbol, "option_type": kind, "expiration_date": EXPIRY.isoformat(),
                       "expiration_type": "weeklys", "contract_size": 100, "strike": strike,
                       "bid": 0.48, "ask": 0.52, "bidsize": 4, "asksize": 6, "open_interest": 250,
                       "greeks": {"delta": -0.99 if kind == "put" else 0.99, "mid_iv": 0.9},
                       **timestamps, **self.option_changes}
                options.append(row)
            return {"options": {"option": options}}
        if path == "/v1/markets/history":
            return {"history": {"day": [{"date": "2026-12-08", "open": 99.5, "high": 101.2,
                                         "low": 98.5, "close": 100.0, "volume": 10000}]}}
        raise AssertionError(f"Unexpected request route {path}")


def feed_using(time, opener):
    return TradierFeed(FAKE_TOKEN, opener=opener, now=time.now, monotonic=time.monotonic, sleep=time.sleep)


class TradierRankerTests(unittest.TestCase):
    def setUp(self):
        self.time = SimulatedTime()
        self.replies = MarketReplies(self.time)
        self.feed = feed_using(self.time, self.replies)

    def test_detects_production_using_read_only_market_route(self):
        self.assertEqual(self.feed.credentials(), "production")
        self.assertEqual(self.feed.credentials(), "production")
        self.assertEqual(len(self.replies.calls), 1)
        url, method, _ = self.replies.calls[0]
        self.assertEqual((url.hostname, url.path, method), (PRODUCTION, "/v1/markets/clock", "GET"))

    def test_sandbox_fallback_labels_chain_delayed(self):
        self.replies.accepted = SANDBOX
        self.replies.option_changes = {
            "bid_date": milliseconds(NOW - timedelta(minutes=15)),
            "ask_date": milliseconds(NOW - timedelta(minutes=15)),
        }
        self.assertEqual(self.feed.credentials(), "sandbox")
        chain = self.feed.fetch("AAPL", NOW.date(), EXPIRY)
        self.assertEqual(chain.status, "delayed")
        self.assertTrue(chain.contracts)
        self.assertTrue(all(contract.delta is None for contract in chain.contracts))
        self.assertEqual([call[0].hostname for call in self.replies.calls].count(PRODUCTION), 1)

    def test_non_401_does_not_send_token_to_sandbox(self):
        attempted = []

        def forbidden(request, timeout):
            attempted.append(urlsplit(request.full_url).hostname)
            raise HTTPError(request.full_url, 403, FAKE_TOKEN, {}, io.BytesIO(FAKE_TOKEN.encode()))

        feed = feed_using(self.time, forbidden)
        with self.assertRaises(FeedUnavailable) as failure:
            feed.credentials()
        self.assertEqual(attempted, [PRODUCTION])
        self.assertNotIn(FAKE_TOKEN, str(failure.exception))

    def test_orders_account_routes_and_variants_never_dispatch(self):
        endpoints = (
            "orders", "accounts", "accounts/123/orders", "../accounts/123/orders",
            "options/%63hains", "quotes/../orders", "quotes?symbols=AAPL",
            "quotes#orders", "/v1/markets/quotes",
            "https://api.tradier.com/v1/markets/quotes", "//example.invalid/orders",
        )
        for endpoint in endpoints:
            with self.subTest(endpoint=endpoint), self.assertRaises((FeedUnavailable, ValueError)):
                self.feed._request("production", endpoint, {})
        for environment in ("https://example.invalid", "production/../sandbox"):
            with self.subTest(environment=environment), self.assertRaises((FeedUnavailable, ValueError)):
                self.feed._request(environment, "quotes", {"symbols": "AAPL"})
        for method in ("POST", "DELETE", "PUT"):
            with self.subTest(method=method), self.assertRaises((FeedUnavailable, ValueError, TypeError)):
                self.feed._request("production", "quotes", {"symbols": "AAPL"}, method=method)
        self.assertEqual(self.replies.calls, [])

    def test_redirect_is_blocked_by_real_transport_handler(self):
        dispatched = []

        def redirect(handler, request):
            dispatched.append(request.full_url)
            headers = Message()
            headers["Location"] = "https://example.invalid/v1/accounts/123/orders"
            reply = addinfourl(io.BytesIO(), headers, request.full_url, code=302)
            reply.msg = "Found"
            return reply

        with patch.object(HTTPSHandler, "https_open", redirect):
            feed = TradierFeed(FAKE_TOKEN, now=self.time.now, monotonic=self.time.monotonic, sleep=self.time.sleep)
            with self.assertRaises(FeedUnavailable):
                feed.credentials()
        self.assertEqual(dispatched, [f"https://{PRODUCTION}/v1/markets/clock"])

    def test_retry_after_defers_one_read_only_retry(self):
        calls = []

        def throttled(request, timeout):
            calls.append(self.time.monotonic())
            if len(calls) == 1:
                headers = Message()
                headers["Retry-After"] = "2"
                raise HTTPError(request.full_url, 429, "Too Many Requests", headers, io.BytesIO())
            return self.replies(request, timeout)

        feed = feed_using(self.time, throttled)
        self.assertEqual(feed.credentials(), "production")
        self.assertEqual(len(calls), 2)
        self.assertGreaterEqual(calls[1] - calls[0], 2.0)

    def test_current_side_times_survive_and_greeks_come_from_prices(self):
        chain = self.feed.fetch("AAPL", NOW.date(), EXPIRY)
        self.assertEqual(chain.status, "verified")
        self.assertLess(chain.stock_bid_time, chain.stock_ask_time)
        self.assertEqual(chain.stock_quote_time, chain.stock_bid_time)
        self.assertEqual({contract.kind for contract in chain.contracts}, {"C", "P"})
        for contract in chain.contracts:
            with self.subTest(kind=contract.kind):
                self.assertTrue(contract.standard)
                self.assertLess(contract.bid_time, contract.ask_time)
                self.assertEqual(contract.quote_time, contract.bid_time)
                self.assertTrue(0.0 < abs(contract.delta) < 0.45)
                self.assertGreater(contract.delta if contract.kind == "C" else -contract.delta, 0)
                self.assertTrue(0.0 < contract.iv < 0.9)

    def test_invalid_stale_or_future_option_side_prevents_local_greeks(self):
        rejected_ask_values = (None, "invalid", milliseconds(NOW - timedelta(minutes=15)),
                               milliseconds(NOW + timedelta(minutes=15)))
        for ask_date in rejected_ask_values:
            with self.subTest(ask_date=ask_date):
                self.replies.option_changes = {"ask_date": ask_date}
                chain = self.feed.fetch("AAPL", NOW.date(), EXPIRY)
                self.assertNotEqual(chain.status, "verified")
                self.assertTrue(chain.contracts)
                self.assertTrue(all(contract.delta is None and contract.iv is None for contract in chain.contracts))
                if type(ask_date) is int:
                    self.assertTrue(all(milliseconds(contract.ask_time) == ask_date for contract in chain.contracts))

    def test_missing_numeric_fields_and_invalid_underlying_side_remain_missing(self):
        self.replies.stock_changes = {"ask_date": None}
        self.replies.option_changes = {"bidsize": None, "asksize": None, "open_interest": None}
        chain = self.feed.fetch("AAPL", NOW.date(), EXPIRY)
        self.assertIsNone(chain.stock_ask_time)
        self.assertNotEqual(chain.status, "verified")
        self.assertTrue(chain.contracts)
        for contract in chain.contracts:
            with self.subTest(kind=contract.kind):
                self.assertIsNone(contract.bid_size)
                self.assertIsNone(contract.ask_size)
                self.assertIsNone(contract.open_interest)

    def test_market_clock_and_local_regular_hours_gate_live_status(self):
        for now, state in ((NOW, "postmarket"), (NOW.replace(hour=21), "open")):
            with self.subTest(now=now, state=state):
                time = SimulatedTime(now)
                replies = MarketReplies(time, state=state)
                feed = feed_using(time, replies)
                chain = feed.fetch("AAPL", now.date(), EXPIRY)
                self.assertEqual(chain.status, "closed")
                self.assertTrue(all(contract.delta is None for contract in chain.contracts))

    def test_neither_short_deliverables_nor_adjusted_roots_count_as_standard(self):
        self.replies.option_changes = {"contract_size": 10}
        small = self.feed.fetch("AAPL", NOW.date(), EXPIRY)
        self.assertFalse(any(contract.standard for contract in small.contracts))
        self.replies.option_changes = {"root_symbol": "AAPL1"}
        adjusted = self.feed.fetch("AAPL", NOW.date(), EXPIRY)
        self.assertFalse(any(contract.standard for contract in adjusted.contracts))

    def test_five_ticker_scan_uses_puts_and_covered_calls_via_same_feed(self):
        def forecast(chain, bars, expiry, asof):
            self.assertEqual(bars.symbol, chain.symbol)
            return TerminalDistribution(chain.symbol, chain.spot, np.array([99.9, 100.1]),
                                        np.array([0.5, 0.5]), "synthetic")

        request = {"tickers": ", ".join(SYMBOLS), "shares": {symbol: 100 for symbol in SYMBOLS}}
        for strategy, kind in (("put", "P"), ("owned", "C")):
            with self.subTest(strategy=strategy):
                result = scan(self.feed, {**request, "strategy": strategy}, clock=self.time.now, forecast=forecast)
                self.assertEqual(result["status"], "ok", result["messages"])
                self.assertEqual({row["symbol"] for row in result["results"]}, set(SYMBOLS))
                self.assertTrue(all(row["code"][-9] == kind for row in result["results"]))

    def test_final_response_omits_quotes_that_age_out_during_forecast(self):
        def slow_forecast(chain, bars, expiry, asof):
            self.time.sleep(121)
            return TerminalDistribution(chain.symbol, chain.spot, np.array([99.9, 100.1]),
                                        np.array([0.5, 0.5]), "synthetic")

        result = scan(self.feed, {"tickers": "AAPL"}, clock=self.time.now, forecast=slow_forecast)
        self.assertEqual(result["quote_status"], "unverified")
        self.assertEqual(result["results"], [])
        self.assertEqual(result["market_data"][0]["puts"], 1)

    def test_daily_history_preserves_real_closes_and_reports_bad_records(self):
        original = self.replies.payload
        sample = {"open": 99.5, "high": 101.2, "low": 98.5, "close": 100, "volume": 10000}
        rows = [dict(sample, date="2026-12-09"), dict(sample, date="2026-12-08", close=0),
                dict(sample, date="2026-12-07", high=0, low=None, volume=None), dict(sample, date="2026-12-04"),
                dict(sample, date="2026-12-04", close=101), dict(sample, date="2026-12-03")]

        def payload(path, params):
            if path == "/v1/markets/history":
                return {"history": {"day": rows}}
            return original(path, params)

        self.replies.payload = payload
        bars = self.feed.history_range("AAPL", date(2026, 12, 3), date(2026, 12, 8))
        self.assertEqual(tuple(stamp.day for stamp in bars.timestamps), (3, 7))
        self.assertEqual(bars.close, (100.0, 100.0))
        self.assertEqual(bars.high, (101.2, None))
        self.assertEqual(bars.low, (98.5, None))
        self.assertEqual(bars.volume, (10000, None))
        self.assertIn('1 out-of-window', bars.warnings[0])
        self.assertIn('1 conflicting duplicate', bars.warnings[0])


if __name__ == "__main__":
    unittest.main()
