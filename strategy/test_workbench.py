"""Offline HTTP tests for the local v2 workbench."""

from contextlib import contextmanager
from datetime import date, datetime, timezone
from http.client import HTTPConnection
import json
from threading import Thread
import unittest
from unittest.mock import patch

from data.feeds import DataUnavailable
from data.tradier import TradierUnavailable
from strategy.workbench import create_server

NOW = datetime(2026, 12, 10, 15, tzinfo=timezone.utc)
FRIDAY = date(2026, 12, 11)


class FixtureProvider:
    source = "fixture provider"

    def expirations(self, symbol):
        return [date(2026, 12, 18), FRIDAY, date(2026, 12, 9)]


@contextmanager
def fixture_server(**kwargs):
    with create_server(0, **kwargs) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        try:
            yield connection
        finally:
            connection.close()
            server.shutdown()
            worker.join()


def read_json(conn, method, route, *, payload=None, headers=None):
    body = json.dumps(payload) if payload is not None else None
    headers = dict(headers or {})
    if body is not None:
        headers.setdefault("Content-Type", "application/json")
    conn.request(method, route, body, headers=headers)
    response = conn.getresponse()
    return response.status, json.loads(response.read())


class WorkbenchTests(unittest.TestCase):
    def test_connection_reports_provider_setup_error(self):
        def unavailable():
            return {
                "status": "error", "code": "TRADIER_TOKEN_MISSING",
                "message": "Set TRADIER_API_TOKEN in the server environment.", "source": "Tradier",
            }

        with fixture_server(check_connection=unavailable) as conn:
            status, body = read_json(conn, "GET", "/api/connection")
        self.assertEqual(status, 503)
        self.assertEqual(body["code"], "TRADIER_TOKEN_MISSING")

    def test_connection_returns_quote_session_state(self):
        result = {"status": "ok", "message": "Quote rights remain unverified.", "source": "Tradier"}
        with fixture_server(check_connection=lambda: result) as conn:
            status, body = read_json(conn, "GET", "/api/connection")
        self.assertEqual((status, body), (200, result))

    def test_serves_workbench_and_defaults_to_a_listed_weekly(self):
        with fixture_server(provider_factory=FixtureProvider, clock=lambda: NOW) as conn:
            conn.request("GET", "/")
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn(b"Optionism.ai", response.read())
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            status, body = read_json(conn, "GET", "/api/expirations?symbol=aapl")
        self.assertEqual(status, 200)
        self.assertEqual(body["expirations"], ["2026-12-11", "2026-12-18"])
        self.assertEqual(body["default_expiry"], "2026-12-11")
        self.assertEqual(body["source"], "fixture provider")

    def test_holiday_weekly_falls_on_the_listed_thursday(self):
        class HolidayProvider:
            def expirations(self, symbol):
                return [date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 31)]

        with patch("strategy.workbench.is_trading_session", return_value=False):
            now = lambda: datetime(2026, 12, 21, 15, tzinfo=timezone.utc)
            with fixture_server(provider_factory=HolidayProvider, clock=now) as conn:
                _, body = read_json(conn, "GET", "/api/expirations?symbol=AAPL")
        self.assertEqual(body["default_expiry"], "2026-12-24")

    def test_same_day_expiration_is_selectable_without_being_default(self):
        now = lambda: datetime(2026, 12, 11, 15, tzinfo=timezone.utc)
        with fixture_server(provider_factory=FixtureProvider, clock=now) as conn:
            _, body = read_json(conn, "GET", "/api/expirations?symbol=AAPL")
        self.assertIn("2026-12-11", body["expirations"])
        self.assertEqual(body["default_expiry"], "2026-12-18")

    def test_scan_passes_explicit_expiration_and_covered_shares(self):
        recorded = []

        def run_scan(provider, settings, asof):
            recorded.append((settings, asof))
            return {"status": "no_trade", "rejected": []}

        with fixture_server(provider_factory=FixtureProvider, run_scan=run_scan, clock=lambda: NOW) as conn:
            payload = {"symbol": "AAPL", "expiry": "2026-12-18", "kind": "C",
                       "nav": 10000, "cash": 1000, "shares": 100}
            status, body = read_json(conn, "POST", "/api/scan", payload=payload)
        self.assertEqual((status, body["status"]), (200, "no_trade"))
        self.assertEqual(recorded[0], ({**payload, "expiry": date(2026, 12, 18)}, NOW))

    def test_tradier_ranking_uses_enriched_market_data(self):
        from data.enriched import EnrichedMarketData
        from data.tradier import TradierMarketData

        payload = {"symbol": "AAPL", "expiry": FRIDAY.isoformat(), "kind": "P",
                   "nav": 6500, "cash": 6500, "shares": 0}
        with patch("strategy.workbench._scan", return_value={"status": "no_trade"}) as scan:
            with fixture_server(provider_factory=lambda: TradierMarketData(token="fixture")) as conn:
                status, body = read_json(conn, "POST", "/api/scan", payload=payload)
        self.assertEqual((status, body["status"]), (200, "no_trade"))
        self.assertIsInstance(scan.call_args.args[0], EnrichedMarketData)

    def test_batch_preserves_order_and_reports_partial_coverage(self):
        def run_scan(provider, settings, asof):
            self.assertEqual(settings["expiry"], FRIDAY)
            self.assertEqual(settings["cash"], 6000)
            if settings["symbol"] == "AAPL":
                raise TradierUnavailable("Options permission required.", code="TRADIER_AUTH_FAILED")
            return {"status": "no_trade", "rejected": []}

        payload = {"symbols": ["aapl", "MSFT"], "expiry": FRIDAY.isoformat(), "kind": "P",
                   "nav": 6000, "cash": 6000, "shares": 0}
        with fixture_server(provider_factory=FixtureProvider, run_scan=run_scan, clock=lambda: NOW) as conn:
            status, body = read_json(conn, "POST", "/api/scans", payload=payload)
            self.assertEqual((status, body["status"]), (200, "partial"))
            self.assertEqual([row["symbol"] for row in body["results"]], ["AAPL", "MSFT"])
            self.assertEqual(body["results"][0]["error_code"], "TRADIER_AUTH_FAILED")
            self.assertEqual(body["results"][1]["status"], "no_trade")

            status, _ = read_json(conn, "POST", "/api/scans", payload={**payload, "kind": "C"})
            self.assertEqual(status, 400)
            status, _ = read_json(conn, "POST", "/api/scans", payload={**payload, "symbols": ["AAPL", "aapl"]})
            self.assertEqual(status, 400)

    def test_sandbox_requires_no_provider_and_identifies_each_example(self):
        def unused_provider():
            self.fail("Offline examples must not access a provider.")

        payload = {"symbols": ["AAPL", "MSFT"], "expiry": FRIDAY.isoformat(), "kind": "P",
                   "nav": 6000, "cash": 6000, "shares": 0}
        with fixture_server(provider_factory=unused_provider) as conn:
            status, body = read_json(conn, "POST", "/api/sandbox", payload=payload)
        self.assertEqual((status, body["mode"]), (200, "synthetic"))
        self.assertEqual([row["symbol"] for row in body["results"]], payload["symbols"])
        self.assertTrue(all("fictional" in row["source"] for row in body["results"]))

    def test_prototype_routes_preserve_input_and_partial_failures(self):
        def run_prototype(provider, settings, asof):
            if settings["symbol"] == "MSFT":
                raise TradierUnavailable("Data unavailable.", code="DATA_UNAVAILABLE")
            return {"status": "research", "mode": "research", "contracts": [],
                    "symbol": settings["symbol"], "expiry": settings["expiry"].isoformat()}

        payload = {"symbol": "AAPL", "expiry": FRIDAY.isoformat(), "kind": "P",
                   "nav": 6500, "cash": 6500, "shares": 0}
        with fixture_server(provider_factory=FixtureProvider, run_prototype=run_prototype, clock=lambda: NOW) as conn:
            status, body = read_json(conn, "POST", "/api/prototype", payload=payload)
            self.assertEqual((status, body["status"], body["expiry"]), (200, "research", FRIDAY.isoformat()))
            batch = {key: value for key, value in payload.items() if key != "symbol"}
            batch["symbols"] = ["AAPL", "MSFT"]
            status, body = read_json(conn, "POST", "/api/prototypes", payload=batch)
            self.assertEqual((status, body["status"]), (200, "partial"))
            self.assertEqual(body["results"][1]["error_code"], "DATA_UNAVAILABLE")

    def test_prototype_runs_contract_calculations_through_http(self):
        from strategy.test_prototype import Calendar, Provider, NOW as PROTOTYPE_NOW, EXPIRY

        payload = {"symbol": "TEST", "expiry": EXPIRY.isoformat(), "kind": "P",
                   "nav": 6500, "cash": 6500, "shares": 0}
        with patch("strategy.prototype._xnys_calendar", return_value=Calendar()):
            with fixture_server(provider_factory=Provider, clock=lambda: PROTOTYPE_NOW) as conn:
                status, body = read_json(conn, "POST", "/api/prototype", payload=payload)
        self.assertEqual((status, body["status"]), (200, "research"))
        self.assertEqual(body["contracts"][0]["premium_at_bid"], 30)
        self.assertEqual(body["contracts"][0]["collateral"], 1000)
        self.assertIn("DELIVERABLE_UNVERIFIED", body["contracts"][0]["limitations"])

    def test_unavailable_provider_is_an_explicit_error(self):
        class OfflineProvider(FixtureProvider):
            source = "fixture"

            def chain(self, symbol, expiry):
                raise DataUnavailable("No verified quote.")

        with fixture_server(provider_factory=OfflineProvider, clock=lambda: NOW) as conn:
            payload = {"symbol": "AAPL", "expiry": FRIDAY.isoformat(), "kind": "P",
                       "nav": 10000, "cash": 10000, "shares": 0}
            status, body = read_json(conn, "POST", "/api/scan", payload=payload)
        self.assertEqual((status, body["status"]), (503, "error"))
        self.assertEqual(body["error_code"], "LIVE_DATA_UNAVAILABLE")
        self.assertFalse(body["candidates"])

    def test_rejects_nonloopback_host_cross_origin_and_invalid_cash(self):
        with fixture_server(provider_factory=FixtureProvider) as conn:
            status, _ = read_json(conn, "GET", "/", headers={"Host": "remote.example"})
            self.assertEqual(status, 403)
            status, _ = read_json(conn, "POST", "/api/scan", payload={}, headers={"Origin": "https://remote.example"})
            self.assertEqual(status, 403)
            payload = {"symbol": "AAPL", "expiry": FRIDAY.isoformat(), "kind": "P",
                       "nav": 10000, "cash": True, "shares": 0}
            status, _ = read_json(conn, "POST", "/api/scan", payload=payload)
        self.assertEqual(status, 400)
