"""Synthetic, reproducible dashboard demonstration with a fixed market clock."""
from datetime import date, datetime, timedelta, timezone
import math
import random

from data.feeds import Bars
from ranker_types import Chain, Contract, Event


DEMO_NOW = datetime(2026, 12, 9, 15, 30, tzinfo=timezone.utc)
SOURCE = "Synthetic demo"


class DemoFeed:
    def fetch(self, symbol, start, end):
        spot = _spot(symbol)
        seen = DEMO_NOW - timedelta(seconds=15)
        contracts = []
        for days in (0, 2, 5, 9, 14):
            expiry = DEMO_NOW.date() + timedelta(days=days)
            if not start <= expiry <= end:
                continue
            for kind, direction in (("P", -1), ("C", 1)):
                for offset, delta, premium in ((.015, .36, .009), (.032, .23, .005), (.058, .12, .002)):
                    strike = round(spot * (1 + direction * offset), 2)
                    bid = round(spot * premium * (1 + .1 * days), 2)
                    contracts.append(Contract(f"{symbol}-{expiry}-{kind}-{strike}", expiry, kind, strike,
                                              bid, bid + .02, 25, 22, 550, direction * delta,
                                              .29, seen, True, SOURCE))
        events = ()
        if symbol == "AAPL":
            events = (Event("earnings", date(2026, 12, 10), SOURCE, seen),)
        if symbol == "SPY":
            events = (Event("ex_dividend", date(2026, 12, 11), SOURCE, seen, .40),)
        return Chain(symbol, spot, spot + .01, seen, DEMO_NOW, SOURCE, "demo", tuple(contracts), events,
                     ("Synthetic example. Prices, events and returns are illustrative.",))

    def history(self, symbol, asof):
        import exchange_calendars

        calendar = exchange_calendars.get_calendar("XNYS")
        sessions = calendar.sessions_in_range("2024-11-01", "2026-12-08")
        times = tuple(calendar.session_close(session).to_pydatetime() for session in sessions)
        generator = random.Random(symbol)
        spot = _spot(symbol)
        closes = [spot]
        for _ in times[1:]:
            closes.append(closes[-1] * math.exp(generator.gauss(0, .009)))
        factor = spot / closes[-1]
        prices = tuple(close * factor for close in closes)
        return Bars(symbol, "1d", times, prices, tuple(p * 1.004 for p in prices),
                    tuple(p * .996 for p in prices), prices, tuple(10000.0 for _ in prices), True, SOURCE)


def _spot(symbol):
    return float(30 + sum((index + 1) * ord(char) for index, char in enumerate(symbol)) % 430)
