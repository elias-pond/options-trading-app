"""Offline tests for :mod:`data.feeds`.

Every test runs without network access: ``data.feeds._http_get`` is replaced by
a router that replays JSON recorded in ``data/fixtures/`` (see
``data/capture_fixtures.py``).  No test performs a live request.
"""

from __future__ import annotations

import copy
import json
import logging
import tempfile
import unittest
import unittest.mock
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from data import feeds
from data.feeds import (
    Bars,
    ChainSnapshot,
    DataUnavailable,
    Fundamentals,
    MarketData,
    MarketDataError,
    OptionQuote,
    Quote,
    RateLimited,
    SourceUnreachable,
    nasdaq_chain,
)

UTC = timezone.utc
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MANIFEST = json.loads((FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))
DATED_EXPIRY = date.fromisoformat(MANIFEST["dated_expiry"])
NEAREST_EXPIRY = date.fromisoformat(MANIFEST["nearest_expiry"])
#: Fixed clock so bar windows, cache ages and fundamentals retrieval date are
#: deterministic.
FROZEN_NOW = 1796870000.0


def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


OPTIONS_DATED = load("yahoo_options_aapl_dated.json")
OPTIONS_NODATE = load("yahoo_options_aapl_nodate.json")
CHART_1D = load("yahoo_chart_aapl_1d.json")
CHART_5M = load("yahoo_chart_aapl_5m.json")
SUMMARY = load("yahoo_quoteSummary_aapl.json")
QUOTE = load("yahoo_quote_aapl.json")
NASDAQ = load("nasdaq_options_aapl.json")
ERROR_INVALID_CRUMB = load("yahoo_error_invalid_crumb.json")
ERROR_NOT_FOUND = load("yahoo_error_not_found.json")

CRUMB = "AbCdEf1234"


def setUpModule() -> None:
    """Keep expected retry warnings out of the test report."""
    logger = logging.getLogger("data.feeds")
    logger.addHandler(logging.NullHandler())
    logger.propagate = False


class FakeHttp:
    """Replacement for ``feeds._http_get``.

    ``routes`` maps a URL substring to either a ``(status, payload)`` pair, a
    list of such pairs consumed in order, or a callable returning one.
    Unmatched URLs fail the test rather than reaching the network.
    """

    def __init__(self, routes: Mapping[str, Any]) -> None:
        self.routes = {key: value for key, value in routes.items()}
        self.calls: list[str] = []

    def __call__(
        self,
        url: str,
        *,
        opener: Any = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, bytes]:
        self.calls.append(url)
        for key, route in self.routes.items():
            if key in url:
                response = route
                if isinstance(response, list):
                    response = response.pop(0) if len(response) > 1 else response[0]
                if callable(response):
                    response = response(url)
                status, payload = response
                if isinstance(payload, bytes):
                    return status, payload
                return status, json.dumps(payload).encode("utf-8")
        raise AssertionError(f"unrouted URL in offline test: {url}")

    def count(self, needle: str) -> int:
        return sum(1 for url in self.calls if needle in url)


def crumb_route(status: int = 200, body: Any = None) -> tuple[int, Any]:
    return status, (CRUMB.encode("utf-8") if body is None else body)


def base_routes(**overrides: Any) -> dict[str, Any]:
    routes: dict[str, Any] = {
        "fc.yahoo.com": (404, b"<html>404</html>"),
        "/v1/test/getcrumb": crumb_route(),
    }
    routes.update(overrides)
    return routes


class FeedsTestCase(unittest.TestCase):
    """Common wiring: frozen clock, temporary cache, patched transport."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_dir = Path(self._tmp.name)

        clock = unittest.mock.patch.object(feeds, "_now_epoch", lambda: FROZEN_NOW)
        clock.start()
        self.addCleanup(clock.stop)

        self.slept: list[float] = []
        self.http = FakeHttp(base_routes())
        patch = unittest.mock.patch.object(feeds, "_http_get", self.http)
        patch.start()
        self.addCleanup(patch.stop)

    def market(self, **kwargs: Any) -> MarketData:
        market = MarketData(cache_dir=self.cache_dir, **kwargs)
        market._session._sleep = self.slept.append
        return market

    def route(self, **overrides: Any) -> None:
        self.http.routes.update(overrides)


# ---------------------------------------------------------------------------
# Crumb lifecycle
# ---------------------------------------------------------------------------


class CrumbLifecycleTests(FeedsTestCase):
    def test_crumb_is_acquired_lazily_and_reused(self) -> None:
        self.route(**{"/v7/finance/options/": (200, OPTIONS_DATED)})
        market = self.market()
        self.assertEqual(self.http.count("/v1/test/getcrumb"), 0)

        market.chain("AAPL", DATED_EXPIRY)
        market.chain("AAPL", DATED_EXPIRY, )  # second call, same session
        self.assertEqual(self.http.count("/v1/test/getcrumb"), 1)
        self.assertIn(f"crumb={CRUMB}", self.http.calls[-1])

    def test_crumb_is_reacquired_once_on_401(self) -> None:
        self.route(
            **{
                "/v7/finance/options/": [
                    (401, ERROR_INVALID_CRUMB["body"]),
                    (200, OPTIONS_DATED),
                ]
            }
        )
        market = self.market()
        chain = market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(len(chain.puts) + len(chain.calls), 28)
        self.assertEqual(self.http.count("/v1/test/getcrumb"), 2)

    def test_second_401_raises_instead_of_looping(self) -> None:
        self.route(**{"/v7/finance/options/": (401, ERROR_INVALID_CRUMB["body"])})
        market = self.market()
        with self.assertRaises(DataUnavailable):
            market.chain("AAPL", DATED_EXPIRY)
        # one initial acquisition plus exactly one re-acquisition
        self.assertEqual(self.http.count("/v1/test/getcrumb"), 2)

    def test_embedded_unauthorized_triggers_one_refresh(self) -> None:
        unauthorized = {"optionChain": {"result": None, "error": ERROR_INVALID_CRUMB["body"]["finance"]["error"]}}
        self.route(**{"/v7/finance/options/": [(200, unauthorized), (200, OPTIONS_DATED)]})
        market = self.market()
        chain = market.chain("AAPL", DATED_EXPIRY)
        self.assertTrue(chain.calls)
        self.assertEqual(self.http.count("/v1/test/getcrumb"), 2)

    def test_non_crumb_body_is_not_accepted(self) -> None:
        body = {"finance": {"error": {"code": "x"}}}
        self.route(**{"/v1/test/getcrumb": (200, body)})
        market = self.market()
        with self.assertRaises(SourceUnreachable):
            market.chain("AAPL", DATED_EXPIRY)
        # bounded retries only
        self.assertEqual(self.http.count("/v1/test/getcrumb"), feeds.MAX_RETRIES + 1)

    def test_crumb_404_body_is_expected_not_an_error(self) -> None:
        self.route(**{"/v7/finance/options/": (200, OPTIONS_DATED)})
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("fc.yahoo.com"), 1)


# ---------------------------------------------------------------------------
# Rate limiting and transport failures
# ---------------------------------------------------------------------------


class RateLimitTests(FeedsTestCase):
    def test_429_retries_with_backoff_then_raises_rate_limited(self) -> None:
        self.route(**{"/v7/finance/options/": (429, b"Too Many Requests")})
        market = self.market()
        with self.assertRaises(RateLimited):
            market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("/v7/finance/options/"), feeds.MAX_RETRIES + 1)
        self.assertEqual(self.slept, list(feeds.BACKOFF_SECONDS[: feeds.MAX_RETRIES]))

    def test_429_then_success_returns_data(self) -> None:
        self.route(
            **{
                "/v7/finance/options/": [
                    (429, b"slow down"),
                    (200, OPTIONS_DATED),
                ]
            }
        )
        market = self.market()
        chain = market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(chain.symbol, "AAPL")
        self.assertEqual(len(self.slept), 1)

    def test_5xx_exhausts_retries_then_raises_source_unreachable(self) -> None:
        self.route(**{"/v7/finance/options/": (503, b"oops")})
        market = self.market()
        with self.assertRaises(SourceUnreachable):
            market.chain("AAPL", DATED_EXPIRY)

    def test_404_raises_data_unavailable(self) -> None:
        self.route(**{"/v8/finance/chart/": (404, ERROR_NOT_FOUND["body"])})
        market = self.market()
        with self.assertRaises(DataUnavailable):
            market.daily_bars("AAPL")

    def test_rate_limited_and_data_unavailable_are_market_data_errors(self) -> None:
        self.assertTrue(issubclass(RateLimited, MarketDataError))
        self.assertTrue(issubclass(DataUnavailable, MarketDataError))
        self.assertTrue(issubclass(SourceUnreachable, MarketDataError))


# ---------------------------------------------------------------------------
# Chain normalization
# ---------------------------------------------------------------------------


class ChainNormalizationTests(FeedsTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.route(**{"/v7/finance/options/": (200, OPTIONS_DATED)})

    def chain_for(self, payload: Any, expiry: date = DATED_EXPIRY) -> ChainSnapshot:
        self.route(**{"/v7/finance/options/": (200, payload)})
        return self.market().chain("AAPL", expiry)

    def test_snapshot_matches_contract_shape(self) -> None:
        chain = self.market().chain("AAPL", DATED_EXPIRY)
        self.assertIsInstance(chain, ChainSnapshot)
        self.assertEqual(chain.symbol, "AAPL")
        self.assertEqual(chain.expiry, DATED_EXPIRY)
        self.assertEqual(chain.source, "yahoo")
        self.assertEqual(chain.delay_minutes, 15)
        self.assertIsInstance(chain.asof, datetime)
        self.assertIsNotNone(chain.asof.tzinfo)
        self.assertEqual(chain.asof.utcoffset().total_seconds(), 0)
        self.assertEqual(len(chain.calls), 14)
        self.assertEqual(len(chain.puts), 14)

    def test_spot_uses_last_price_outside_regular_session(self) -> None:
        chain = self.market().chain("AAPL", DATED_EXPIRY)
        quote_block = OPTIONS_DATED["optionChain"]["result"][0]["quote"]
        self.assertEqual(chain.spot, quote_block["regularMarketPrice"])
        self.assertTrue(any("market_state" in w for w in chain.warnings))

    def test_spot_uses_midpoint_during_regular_session(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        quote_block = payload["optionChain"]["result"][0]["quote"]
        quote_block["marketState"] = "REGULAR"
        quote_block["bid"] = 350.0
        quote_block["ask"] = 352.0
        chain = self.chain_for(payload)
        self.assertEqual(chain.spot, 351.0)

    def test_quotes_are_normalized_to_contract_fields(self) -> None:
        chain = self.market().chain("AAPL", DATED_EXPIRY)
        raw = OPTIONS_DATED["optionChain"]["result"][0]["options"][0]["puts"][0]
        quote = next(q for q in chain.puts if q.contract_symbol == raw["contractSymbol"])
        self.assertIsInstance(quote, OptionQuote)
        self.assertEqual(quote.symbol, "AAPL")
        self.assertEqual(quote.expiry, DATED_EXPIRY)
        self.assertEqual(quote.kind, "P")
        self.assertIsInstance(quote.strike, float)
        self.assertIsInstance(quote.bid, float)
        self.assertIsInstance(quote.ask, float)
        self.assertEqual(quote.source, "yahoo")
        self.assertIsInstance(quote.implied_vol, float)
        self.assertGreater(quote.implied_vol, 0)
        self.assertIsInstance(quote.in_the_money, bool)
        self.assertEqual(quote.open_interest, raw["openInterest"])

    def test_strikes_are_ascending(self) -> None:
        chain = self.market().chain("AAPL", DATED_EXPIRY)
        self.assertEqual([q.strike for q in chain.calls], sorted(q.strike for q in chain.calls))
        self.assertEqual([q.strike for q in chain.puts], sorted(q.strike for q in chain.puts))

    def test_every_snapshot_carries_provenance_warnings(self) -> None:
        chain = self.market().chain("AAPL", DATED_EXPIRY)
        self.assertTrue(chain.warnings)
        self.assertTrue(all(isinstance(w, str) and w for w in chain.warnings))
        self.assertTrue(any("delayed" in w.lower() for w in chain.warnings))
        self.assertEqual(chain.delay_minutes, 15)

    def test_unknown_delay_is_reported_not_assumed_zero(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        payload["optionChain"]["result"][0]["quote"].pop("exchangeDataDelayedBy")
        chain = self.chain_for(payload)
        self.assertIsNone(chain.delay_minutes)
        self.assertTrue(any("delay" in w for w in chain.warnings))

    def test_non_regular_contract_size_is_rejected(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        victim = payload["optionChain"]["result"][0]["options"][0]["puts"][0]
        victim["contractSize"] = "MINI"
        chain = self.chain_for(payload)
        self.assertNotIn(victim["contractSymbol"], {q.contract_symbol for q in chain.puts})
        self.assertEqual(len(chain.puts), 13)
        self.assertTrue(any("dropped" in w for w in chain.warnings))

    def test_crossed_quote_is_dropped(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        victim = payload["optionChain"]["result"][0]["options"][0]["calls"][0]
        victim["bid"] = victim["ask"] + 1.0
        chain = self.chain_for(payload)
        self.assertNotIn(victim["contractSymbol"], {q.contract_symbol for q in chain.calls})
        self.assertEqual(len(chain.calls), 13)

    def test_missing_ask_is_dropped(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        victim = payload["optionChain"]["result"][0]["options"][0]["calls"][0]
        victim["ask"] = 0.0
        chain = self.chain_for(payload)
        self.assertEqual(len(chain.calls), 13)

    def test_no_bid_is_kept_and_flagged(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        victim = payload["optionChain"]["result"][0]["options"][0]["puts"][0]
        victim["bid"] = 0.0
        chain = self.chain_for(payload)
        quote = next(q for q in chain.puts if q.contract_symbol == victim["contractSymbol"])
        self.assertEqual(quote.bid, 0.0)
        self.assertTrue(any("no bid" in w for w in chain.warnings))

    def test_non_positive_implied_volatility_becomes_none(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        victim = payload["optionChain"]["result"][0]["options"][0]["puts"][0]
        victim["impliedVolatility"] = 0.0
        chain = self.chain_for(payload)
        quote = next(q for q in chain.puts if q.contract_symbol == victim["contractSymbol"])
        self.assertIsNone(quote.implied_vol)
        self.assertTrue(any("implied volatility" in w for w in chain.warnings))

    def test_contract_for_another_expiry_is_dropped(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        victim = payload["optionChain"]["result"][0]["options"][0]["puts"][0]
        victim["expiration"] = int(victim["expiration"]) + 86400
        chain = self.chain_for(payload)
        self.assertEqual(len(chain.puts), 13)

    def test_wrong_expiry_response_raises(self) -> None:
        with self.assertRaises(DataUnavailable) as ctx:
            self.market().chain("AAPL", date(2030, 1, 18))
        self.assertIn("expiry", str(ctx.exception))

    def test_missing_underlying_quote_raises(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        payload["optionChain"]["result"][0].pop("quote")
        with self.assertRaises(DataUnavailable):
            self.chain_for(payload)

    def test_underlying_quote_without_timestamp_raises(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        payload["optionChain"]["result"][0]["quote"].pop("regularMarketTime")
        with self.assertRaises(DataUnavailable):
            self.chain_for(payload)

    def test_empty_result_raises_data_unavailable(self) -> None:
        payload = {"optionChain": {"result": None, "error": None}}
        with self.assertRaises(DataUnavailable):
            self.chain_for(payload)

    def test_empty_chain_sides_raise(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        block = payload["optionChain"]["result"][0]["options"][0]
        block["calls"] = []
        block["puts"] = []
        with self.assertRaises(DataUnavailable):
            self.chain_for(payload)

    def test_chain_with_only_rejected_contracts_raises(self) -> None:
        payload = copy.deepcopy(OPTIONS_DATED)
        block = payload["optionChain"]["result"][0]["options"][0]
        for side in ("calls", "puts"):
            for row in block[side]:
                row["contractSize"] = "MINI"
        with self.assertRaises(DataUnavailable) as ctx:
            self.chain_for(payload)
        self.assertIn("dropped", str(ctx.exception))

    def test_symbol_is_normalized_and_validated(self) -> None:
        chain = self.market().chain("aapl", DATED_EXPIRY)
        self.assertEqual(chain.symbol, "AAPL")
        with self.assertRaises(ValueError):
            self.market().chain("not a symbol", DATED_EXPIRY)

    def test_expirations_are_sorted_dates(self) -> None:
        self.route(**{"/v7/finance/options/": (200, OPTIONS_NODATE)})
        expirations = self.market().expirations("AAPL")
        self.assertTrue(expirations)
        self.assertEqual(expirations, sorted(expirations))
        self.assertEqual(expirations[0], NEAREST_EXPIRY)
        self.assertTrue(all(isinstance(d, date) for d in expirations))

    def test_expirations_empty_raises(self) -> None:
        payload = copy.deepcopy(OPTIONS_NODATE)
        payload["optionChain"]["result"][0]["expirationDates"] = []
        self.route(**{"/v7/finance/options/": (200, payload)})
        with self.assertRaises(DataUnavailable):
            self.market().expirations("AAPL")


# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------


class BarsTests(FeedsTestCase):
    def test_daily_bars_are_adjusted_and_aligned(self) -> None:
        self.route(**{"/v8/finance/chart/": (200, CHART_1D)})
        bars = self.market().daily_bars("AAPL", lookback_days=800)
        self.assertIsInstance(bars, Bars)
        self.assertEqual(bars.symbol, "AAPL")
        self.assertEqual(bars.interval, "1d")
        self.assertEqual(bars.source, "yahoo")
        self.assertTrue(bars.adjusted)
        count = len(bars.timestamps)
        for series in (bars.open, bars.high, bars.low, bars.close, bars.volume):
            self.assertEqual(len(series), count)
        self.assertEqual(list(bars.timestamps), sorted(bars.timestamps))
        self.assertTrue(all(t.tzinfo is not None for t in bars.timestamps))
        self.assertEqual(bars.timestamps[0].utcoffset().total_seconds(), 0)
        raw_close = CHART_1D["chart"]["result"][0]["indicators"]["quote"][0]["close"][-1]
        raw_adj = CHART_1D["chart"]["result"][0]["indicators"]["adjclose"][0]["adjclose"][-1]
        self.assertAlmostEqual(bars.close[-1], raw_adj)
        # the fixture really is dividend-adjusted somewhere in the window
        self.assertTrue(
            any(
                adj != close
                for adj, close in zip(
                    CHART_1D["chart"]["result"][0]["indicators"]["adjclose"][0]["adjclose"],
                    CHART_1D["chart"]["result"][0]["indicators"]["quote"][0]["close"],
                )
            )
        )

    def test_intraday_bars_are_unadjusted(self) -> None:
        self.route(**{"/v8/finance/chart/": (200, CHART_5M)})
        bars = self.market().intraday_bars("AAPL")
        self.assertEqual(bars.interval, "5m")
        self.assertFalse(bars.adjusted)
        self.assertTrue(bars.timestamps)

    def test_bar_request_window_is_stable_within_a_utc_day(self) -> None:
        self.route(**{"/v8/finance/chart/": (200, CHART_1D)})
        market = self.market()
        market.daily_bars("AAPL")
        first = self.http.calls[-1]
        market.daily_bars("AAPL")
        self.assertEqual(self.http.calls[-1], first)
        self.assertIn("period1=", first)
        self.assertIn("interval=1d", first)

    def test_ragged_series_raise(self) -> None:
        payload = copy.deepcopy(CHART_1D)
        payload["chart"]["result"][0]["indicators"]["quote"][0]["close"].pop()
        self.route(**{"/v8/finance/chart/": (200, payload)})
        with self.assertRaises(DataUnavailable):
            self.market().daily_bars("AAPL")

    def test_incomplete_bars_are_dropped(self) -> None:
        payload = copy.deepcopy(CHART_1D)
        payload["chart"]["result"][0]["indicators"]["quote"][0]["close"][0] = None
        self.route(**{"/v8/finance/chart/": (200, payload)})
        bars = self.market().daily_bars("AAPL")
        expected = len(CHART_1D["chart"]["result"][0]["timestamp"]) - 1
        self.assertEqual(len(bars.timestamps), expected)

    def test_empty_chart_raises(self) -> None:
        self.route(**{"/v8/finance/chart/": (200, {"chart": {"result": None, "error": None}})})
        with self.assertRaises(DataUnavailable):
            self.market().daily_bars("AAPL")

    def test_missing_adjusted_close_downgrades_adjusted_flag(self) -> None:
        payload = copy.deepcopy(CHART_1D)
        payload["chart"]["result"][0]["indicators"].pop("adjclose")
        self.route(**{"/v8/finance/chart/": (200, payload)})
        bars = self.market().daily_bars("AAPL")
        self.assertFalse(bars.adjusted)

    def test_intraday_lookback_is_clamped_to_provider_window(self) -> None:
        self.route(**{"/v8/finance/chart/": (200, CHART_5M)})
        self.market().intraday_bars("AAPL", lookback_days=180)
        self.assertIn(f"period1={int(FROZEN_NOW // 86400) * 86400 + 86400 - feeds.INTRADAY_MAX_DAYS * 86400}",
                      self.http.calls[-1])


# ---------------------------------------------------------------------------
# Quote and fundamentals
# ---------------------------------------------------------------------------


class QuoteAndFundamentalsTests(FeedsTestCase):
    def test_quote_from_fixture(self) -> None:
        self.route(**{"/v10/finance/quoteSummary/": (200, QUOTE)})
        quote = self.market().quote("AAPL")
        self.assertIsInstance(quote, Quote)
        self.assertEqual(quote.symbol, "AAPL")
        self.assertEqual(quote.source, "yahoo")
        self.assertIsInstance(quote.last, float)
        self.assertIsNotNone(quote.asof.tzinfo)
        self.assertEqual(quote.market_state, "PREPRE")
        self.assertIsNotNone(quote.prev_close)

    def test_quote_without_price_raises(self) -> None:
        payload = copy.deepcopy(QUOTE)
        payload["quoteSummary"]["result"][0]["price"]["regularMarketPrice"] = {}
        self.route(**{"/v10/finance/quoteSummary/": (200, payload)})
        with self.assertRaises(DataUnavailable):
            self.market().quote("AAPL")

    def test_fundamentals_from_fixture(self) -> None:
        self.route(**{"/v10/finance/quoteSummary/": (200, SUMMARY)})
        fundamentals = self.market().fundamentals("AAPL")
        self.assertIsInstance(fundamentals, Fundamentals)
        self.assertEqual(fundamentals.symbol, "AAPL")
        self.assertEqual(fundamentals.source, "yahoo")
        self.assertEqual(fundamentals.sector, "Technology")
        self.assertEqual(fundamentals.industry, "Consumer Electronics")
        self.assertIsInstance(fundamentals.market_cap, float)
        self.assertGreater(fundamentals.market_cap, 0)
        self.assertEqual(fundamentals.asof, datetime.fromtimestamp(FROZEN_NOW, UTC).date())

    def test_debt_to_equity_is_a_ratio_not_a_percentage(self) -> None:
        self.route(**{"/v10/finance/quoteSummary/": (200, SUMMARY)})
        fundamentals = self.market().fundamentals("AAPL")
        raw = SUMMARY["quoteSummary"]["result"][0]["financialData"]["debtToEquity"]["raw"]
        self.assertAlmostEqual(fundamentals.debt_to_equity, raw / 100.0)

    def test_next_earnings_is_utc_and_not_in_the_past(self) -> None:
        self.route(**{"/v10/finance/quoteSummary/": (200, SUMMARY)})
        fundamentals = self.market().fundamentals("AAPL")
        self.assertIsNotNone(fundamentals.next_earnings)
        self.assertIsNotNone(fundamentals.next_earnings.tzinfo)
        self.assertGreaterEqual(
            fundamentals.next_earnings.date(), datetime.fromtimestamp(FROZEN_NOW, UTC).date()
        )
        self.assertIs(fundamentals.earnings_is_estimate, True)

    def test_past_earnings_date_is_not_reported_as_next(self) -> None:
        payload = copy.deepcopy(SUMMARY)
        payload["quoteSummary"]["result"][0]["calendarEvents"]["earnings"]["earningsDate"] = [
            {"raw": 1500000000, "fmt": "2017-07-14"}
        ]
        self.route(**{"/v10/finance/quoteSummary/": (200, payload)})
        self.assertIsNone(self.market().fundamentals("AAPL").next_earnings)

    def test_missing_modules_yield_none_never_zero(self) -> None:
        payload = copy.deepcopy(SUMMARY)
        payload["quoteSummary"]["result"][0].pop("financialData")
        self.route(**{"/v10/finance/quoteSummary/": (200, payload)})
        fundamentals = self.market().fundamentals("AAPL")
        for field in (
            "return_on_equity",
            "profit_margin",
            "current_ratio",
            "total_cash",
            "free_cash_flow",
            "revenue_growth",
            "recommendation_mean",
            "target_mean_price",
        ):
            self.assertIsNone(getattr(fundamentals, field), field)
        self.assertIsNotNone(fundamentals.market_cap)

    def test_empty_summary_raises(self) -> None:
        self.route(**{"/v10/finance/quoteSummary/": (200, {"quoteSummary": {"result": None}})})
        with self.assertRaises(DataUnavailable):
            self.market().fundamentals("AAPL")


# ---------------------------------------------------------------------------
# Nasdaq cross-check
# ---------------------------------------------------------------------------


class NasdaqTests(FeedsTestCase):
    def nasdaq(self, payload: Any = None) -> tuple[OptionQuote, ...]:
        self.route(**{"api.nasdaq.com": (200, NASDAQ if payload is None else payload)})
        return nasdaq_chain("AAPL", DATED_EXPIRY, cache_dir=self.cache_dir)

    def test_rows_are_normalized(self) -> None:
        quotes = self.nasdaq()
        self.assertTrue(quotes)
        self.assertTrue(all(isinstance(q, OptionQuote) for q in quotes))
        self.assertTrue(all(q.source == "nasdaq" for q in quotes))
        self.assertTrue(all(q.expiry == DATED_EXPIRY for q in quotes))
        self.assertTrue(all(q.kind in ("C", "P") for q in quotes))
        self.assertTrue(all(isinstance(q.strike, float) and q.strike > 0 for q in quotes))
        self.assertTrue(all(q.ask > 0 for q in quotes))
        self.assertTrue(all(q.bid <= q.ask for q in quotes))

    def test_nasdaq_supplies_no_iv_or_greeks(self) -> None:
        quotes = self.nasdaq()
        self.assertTrue(all(q.implied_vol is None for q in quotes))
        self.assertTrue(all(q.in_the_money is None for q in quotes))

    def test_group_header_row_with_null_strike_is_skipped(self) -> None:
        rows = NASDAQ["data"]["table"]["rows"]
        self.assertTrue(any(r.get("strike") is None for r in rows))
        quotes = self.nasdaq()
        self.assertTrue(all(q.strike > 0 for q in quotes))

    def test_dash_strings_become_no_bid_not_zero_price(self) -> None:
        quotes = self.nasdaq()
        self.assertTrue(any(q.bid == 0.0 for q in quotes))

    def test_dash_ask_drops_the_contract_side(self) -> None:
        payload = copy.deepcopy(NASDAQ)
        body = [r for r in payload["data"]["table"]["rows"] if r.get("strike")]
        for row in body:
            row["c_Bid"] = "--"
            row["c_Ask"] = "--"
        payload["data"]["table"]["rows"] = body
        quotes = self.nasdaq(payload)
        self.assertTrue(all(q.kind == "P" for q in quotes))

    def test_crossed_nasdaq_quote_is_dropped(self) -> None:
        payload = copy.deepcopy(NASDAQ)
        row = next(r for r in payload["data"]["table"]["rows"] if r.get("strike"))
        row["p_Bid"] = "99.00"
        row["p_Ask"] = "1.00"
        payload["data"]["table"]["rows"] = [row]
        quotes = self.nasdaq(payload)
        self.assertFalse(any(q.kind == "P" for q in quotes))

    def test_thousands_separators_and_currency_symbols_parse(self) -> None:
        payload = copy.deepcopy(NASDAQ)
        row = next(r for r in payload["data"]["table"]["rows"] if r.get("strike"))
        row["c_Bid"] = "$1,234.50"
        row["c_Ask"] = "1,240.00"
        row["c_Volume"] = "1,024"
        payload["data"]["table"]["rows"] = [row]
        quote = next(q for q in self.nasdaq(payload) if q.kind == "C")
        self.assertEqual(quote.bid, 1234.50)
        self.assertEqual(quote.ask, 1240.00)
        self.assertEqual(quote.volume, 1024)

    def test_contract_symbol_comes_from_drilldown_url(self) -> None:
        quotes = self.nasdaq()
        self.assertTrue(all(q.contract_symbol.startswith("AAPL") for q in quotes))
        self.assertTrue(all(q.contract_symbol.isupper() for q in quotes))
        self.assertNotIn("--", "".join(q.contract_symbol for q in quotes))

    def test_row_for_another_expiry_is_skipped(self) -> None:
        payload = copy.deepcopy(NASDAQ)
        for row in payload["data"]["table"]["rows"]:
            if row.get("strike"):
                row["expiryDate"] = "Jan 15"
        with self.assertRaises(DataUnavailable):
            self.nasdaq(payload)

    def test_truncated_chain_raises(self) -> None:
        payload = copy.deepcopy(NASDAQ)
        payload["data"]["totalRecord"] = 5000
        with self.assertRaises(DataUnavailable) as ctx:
            self.nasdaq(payload)
        self.assertIn("truncated", str(ctx.exception))

    def test_missing_table_raises(self) -> None:
        with self.assertRaises(DataUnavailable):
            self.nasdaq({"data": None, "message": None, "status": None})

    def test_rate_limited(self) -> None:
        self.route(**{"api.nasdaq.com": (429, b"slow down")})
        with self.assertRaises(RateLimited):
            nasdaq_chain("AAPL", DATED_EXPIRY, cache_dir=self.cache_dir)

    def test_market_data_method_delegates(self) -> None:
        self.route(**{"api.nasdaq.com": (200, NASDAQ)})
        quotes = self.market().nasdaq_chain("AAPL", DATED_EXPIRY)
        self.assertTrue(quotes)


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


class CacheTests(FeedsTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.route(**{"/v7/finance/options/": (200, OPTIONS_DATED)})

    def test_second_call_is_served_from_disk(self) -> None:
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("/v7/finance/options/"), 1)
        market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("/v7/finance/options/"), 1)

    def test_cached_document_is_plain_inspectable_json(self) -> None:
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        files = list(self.cache_dir.glob("*.json"))
        self.assertEqual(len(files), 1)
        document = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertIn("url", document)
        self.assertIn("fetched_at", document)
        self.assertIn("ttl_seconds", document)
        self.assertIn("optionChain", document["payload"])
        self.assertNotIn("crumb", document["url"])

    def test_force_refresh_bypasses_the_cache(self) -> None:
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        market.force_refresh = True
        market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("/v7/finance/options/"), 2)

    def test_expired_entry_is_a_miss(self) -> None:
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        document_path = next(self.cache_dir.glob("*.json"))
        document = json.loads(document_path.read_text(encoding="utf-8"))
        document["fetched_at"] = FROZEN_NOW - document["ttl_seconds"] - 1
        document_path.write_text(json.dumps(document), encoding="utf-8")
        market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("/v7/finance/options/"), 2)

    def test_failed_fetch_never_serves_a_stale_entry(self) -> None:
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        document_path = next(self.cache_dir.glob("*.json"))
        document = json.loads(document_path.read_text(encoding="utf-8"))
        document["fetched_at"] = FROZEN_NOW - document["ttl_seconds"] - 1
        document_path.write_text(json.dumps(document), encoding="utf-8")
        self.route(**{"/v7/finance/options/": (503, b"down")})
        with self.assertRaises(SourceUnreachable):
            market.chain("AAPL", DATED_EXPIRY)

    def test_corrupt_entry_is_ignored(self) -> None:
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        next(self.cache_dir.glob("*.json")).write_text("{not json", encoding="utf-8")
        market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("/v7/finance/options/"), 2)

    def test_entry_with_mismatched_url_is_ignored(self) -> None:
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        path = next(self.cache_dir.glob("*.json"))
        document = json.loads(path.read_text(encoding="utf-8"))
        document["url"] = "https://example.invalid/other"
        path.write_text(json.dumps(document), encoding="utf-8")
        market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("/v7/finance/options/"), 2)

    def test_clear_cache_forces_a_refetch(self) -> None:
        market = self.market()
        market.chain("AAPL", DATED_EXPIRY)
        market.clear_cache()
        self.assertEqual(list(self.cache_dir.glob("*.json")), [])
        market.chain("AAPL", DATED_EXPIRY)
        self.assertEqual(self.http.count("/v7/finance/options/"), 2)

    def test_default_ttl_is_used_for_chains(self) -> None:
        market = self.market(ttl_seconds=42)
        market.chain("AAPL", DATED_EXPIRY)
        document = json.loads(next(self.cache_dir.glob("*.json")).read_text(encoding="utf-8"))
        self.assertEqual(document["ttl_seconds"], 42)


# ---------------------------------------------------------------------------
# Parsing helpers and calendar
# ---------------------------------------------------------------------------


class HelperTests(unittest.TestCase):
    def test_to_float_handles_provider_strings(self) -> None:
        self.assertEqual(feeds._to_float("1,234.50"), 1234.5)
        self.assertEqual(feeds._to_float("$1.00"), 1.0)
        self.assertEqual(feeds._to_float("  2.5 "), 2.5)
        self.assertIsNone(feeds._to_float("--"))
        self.assertIsNone(feeds._to_float(""))
        self.assertIsNone(feeds._to_float("N/A"))
        self.assertIsNone(feeds._to_float(None))
        self.assertIsNone(feeds._to_float(True))
        self.assertIsNone(feeds._to_float(float("nan")))
        self.assertIsNone(feeds._to_float(float("inf")))

    def test_raw_unwraps_yahoo_envelopes(self) -> None:
        self.assertEqual(feeds._raw({"raw": 1.5, "fmt": "1.50"}), 1.5)
        self.assertIsNone(feeds._raw({}))
        self.assertIsNone(feeds._raw({"raw": None, "fmt": "N/A"}))
        self.assertEqual(feeds._raw(7), 7)

    def test_epoch_helpers_are_utc(self) -> None:
        self.assertEqual(feeds._utc_from_epoch(0), datetime(1970, 1, 1, tzinfo=UTC))
        self.assertEqual(feeds._date_from_epoch(1796947200), date(2026, 12, 11))
        self.assertEqual(feeds._epoch_for_date(date(2026, 12, 11)), 1796947200)
        self.assertIsNone(feeds._utc_from_epoch("nope"))

    def test_option_quote_is_frozen(self) -> None:
        quote = OptionQuote(
            symbol="AAPL", expiry=date(2026, 12, 11), kind="P", strike=100.0, bid=1.0,
            ask=1.1, last=None, volume=None, open_interest=None, implied_vol=None,
            in_the_money=None, contract_symbol="X", source="yahoo",
        )
        with self.assertRaises(Exception):
            quote.bid = 2.0  # type: ignore[misc]

    def test_calendar_helpers_do_not_raise_when_unavailable(self) -> None:
        self.assertIn(feeds.is_trading_session(date(2026, 12, 11)), (True, False, None))
        self.assertIn(feeds.sessions_between(date(2026, 12, 10), date(2026, 12, 11)),
                      (0, 1, None))

    @unittest.skipUnless(feeds._xnys_calendar() is not None, "exchange-calendars missing")
    def test_calendar_knows_sessions_and_holidays(self) -> None:
        self.assertTrue(feeds.is_trading_session(date(2026, 12, 11)))
        self.assertFalse(feeds.is_trading_session(date(2026, 12, 25)))
        self.assertEqual(feeds.sessions_between(date(2026, 12, 10), date(2026, 12, 11)), 1)


if __name__ == "__main__":
    unittest.main()
