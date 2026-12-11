import csv
from datetime import datetime, time, timezone
from pathlib import Path
import tempfile
import unittest

from data.feeds import Bars
from ranker_data.stock_history import _session_window, audit_history


ASOF = datetime(2026, 12, 10, 17, tzinfo=timezone.utc)


def _prices(index):
    price = 60 + index * 0.02
    return price, price + 0.5, price - 0.5, price + 0.1


class Provider:
    def __init__(self, sessions, skip, *, inside_gap=False):
        indices = range(skip, len(sessions))
        if inside_gap:
            indices = [index for index in indices if index != 40]
        stamps = tuple(datetime.combine(sessions[index], time(), timezone.utc) for index in indices)
        prices = tuple(zip(*[_prices(index) for index in indices]))
        self.bars = Bars("SPY", "1d", stamps, *prices, tuple(100 for _ in indices), False, "Tradier")

    def history_range(self, symbol, start, end):
        self.request = (symbol, start, end)
        return self.bars


class StockHistoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.start, cls.sessions = _session_window(ASOF)

    def _stooq(self, *, split=False, from_index=0):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "spy.us.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            rows = csv.writer(file)
            rows.writerow(("Date", "Open", "High", "Low", "Close", "Volume"))
            for index in range(from_index, 65):
                scale = 4 if split and index < 23 else 2
                rows.writerow((self.sessions[index], *(value / scale for value in _prices(index)), ""))
        return path

    def test_full_history_uses_tradier_and_only_completed_dates(self):
        provider = Provider(self.sessions, 0)
        result = audit_history(provider, "spy", ASOF, stooq_csv="unreadable.csv")
        report = result.report()
        self.assertEqual(provider.request, ("SPY", self.start, self.sessions[-1]))
        self.assertLess(self.sessions[-1], ASOF.date())
        self.assertGreater(report["tradier_observations"], 4900)
        self.assertEqual(report["status"], "COVERED")
        self.assertIs(result.bars, provider.bars)

    def test_matching_older_prefix_joins_without_inventing_volume(self):
        provider = Provider(self.sessions, 12)
        result = audit_history(provider, "SPY", ASOF, stooq_csv=self._stooq())
        self.assertEqual(result.report()["status"], "COVERED")
        self.assertAlmostEqual(result.bars.close[0], _prices(0)[3])
        self.assertIsNone(result.bars.volume[0])
        self.assertEqual(result.bars.volume[12], 100)
        self.assertIn("overlapping sessions agreed", result.evidence)

    def test_incompatible_split_blocks_fallback(self):
        provider = Provider(self.sessions, 12)
        result = audit_history(provider, "SPY", ASOF, stooq_csv=self._stooq(split=True))
        self.assertEqual(result.report()["status"], "INCOMPLETE")
        self.assertIn("split and dividend adjustments", result.evidence)
        self.assertIs(result.bars, provider.bars)

    def test_inside_gap_is_not_filled(self):
        provider = Provider(self.sessions, 12, inside_gap=True)
        result = audit_history(provider, "SPY", ASOF, stooq_csv=self._stooq())
        self.assertEqual(result.missing_sessions, 13)
        self.assertIn("older prefix only", result.evidence)
