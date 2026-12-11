"""Offline checks of the scan and its research-only entry point."""
from dataclasses import replace
from datetime import timedelta
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread
import unittest

import numpy as np

from quant.density import TerminalDistribution
from models.log_har import VarianceObservation
from models.tiny_time_mixer import available_variances
from ranker_demo import DEMO_NOW, DemoFeed
from ranker_engine import evaluate, rank, review_position, scan
from ranker_server import Handler
from ranker_signals.text import PublishedText, available_text


def demo_clock():
    return DEMO_NOW


class RankerTests(unittest.TestCase):
    def test_fair_quotes_have_no_edge_after_costs(self):
        expiry = DEMO_NOW.date()
        chain = DemoFeed().fetch("AAPL", expiry, expiry)
        template = chain.contracts[0]
        distribution = TerminalDistribution("AAPL", 100, np.array([99.0, 101.0]),
                                            np.array([0.5, 0.5]), "fixture")
        chain = replace(chain, spot=100.0, stock_ask=100.0)
        for strategy, kind in (("put", "P"), ("owned", "C"), ("buy-write", "C")):
            contract = replace(template, kind=kind, bid=.5, strike=100.0)
            row = evaluate(chain, contract, strategy, distribution, DEMO_NOW)
            self.assertLess(row["expected_profit"], 0)
            self.assertEqual(rank([row]), [])

    def test_five_ticker_scan_is_deterministic(self):
        req = {"tickers": "AAPL, SPY, QQQ, MSFT, NVDA", "demo": True}
        result = scan(DemoFeed(), req, clock=demo_clock)
        self.assertEqual(len(result["results"]), 5)
        self.assertEqual(result, scan(DemoFeed(), req, clock=demo_clock))
        self.assertTrue(all(row["expected_profit"] > 0 for row in result["results"]))
        self.assertTrue(all(row["source"] == "Synthetic demo" for row in result["results"]))
        contract = result["results"][0]
        position = review_position(DemoFeed(), {**contract, "demo": True}, clock=demo_clock)
        self.assertIn(position["action"], {"Hold", "Close", "Roll"})
        self.assertEqual(position["quote_time"], contract["quote_time"])

    def test_cash_cap_and_unverified_source(self):
        req = {"tickers": "AAPL", "demo": True, "capital_available": 0, "max_dte": 0}
        result = scan(DemoFeed(), req, clock=demo_clock)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["results"], [])
        self.assertIn("Capital exceeds limit", result["rejections"])
        result = scan(DemoFeed(), {**req, "demo": False}, clock=demo_clock)
        self.assertEqual(result["status"], "unavailable")

    def test_trade_or_order_route_cannot_reach_provider(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                try:
                    for method, route in (("POST", "/api/orders"), ("POST", "/api/trade"),
                                          ("GET", "/api/orders"), ("DELETE", "/api/orders")):
                        conn.request(method, route, b"{}", {"Content-Type": "application/json"})
                        response = conn.getresponse()
                        self.assertIn(response.status, {404, 501})
                        response.read()
                finally:
                    conn.close()
            finally:
                server.shutdown()
                thread.join(2)

    def test_expired_quote_does_not_pass(self):
        result = scan(DemoFeed(), {"tickers": "AAPL", "demo": True},
                      clock=lambda: DEMO_NOW + timedelta(minutes=3))
        self.assertEqual(result["status"], "unavailable")

    def test_research_inputs_exclude_unpublished_observations(self):
        current = PublishedText("Issuer update", "Issuer", DEMO_NOW)
        later = replace(current, available_at=DEMO_NOW + timedelta(minutes=1))
        self.assertEqual(available_text([current, later], DEMO_NOW), (current,))
        origin = DEMO_NOW.date()
        observation = VarianceObservation(origin - timedelta(days=1), origin, .001)
        later_observation = VarianceObservation(origin, origin + timedelta(days=1), .002)
        self.assertEqual(available_variances([observation, later_observation], origin, 1), (.001,))
