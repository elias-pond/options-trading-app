import json
from datetime import date, datetime, timezone
from pathlib import Path
import tempfile
import unittest

from ranker_signals import calendar_at, load_calendar


class CalendarTests(unittest.TestCase):
    def load(self, snapshots):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calendar.json"
            path.write_text(json.dumps({"version": 1, "snapshots": snapshots}), encoding="utf-8")
            return load_calendar(path)

    def row(self, kind="earnings", available="2026-01-02T12:00:00Z", events=None, **overrides):
        row = dict(symbol="ABC", kind=kind, source="source", available_at=available,
                   coverage_start="2026-01-01", coverage_end="2026-01-31", events=events or [])
        row.update(overrides)
        return row

    def query(self, snapshots, when="2026-01-03T12:00:00+00:00"):
        return calendar_at(snapshots, "abc", datetime.fromisoformat(when), date(2026, 1, 3), date(2026, 1, 20))

    def test_unknown_future_and_known_empty(self):
        snapshots = self.load([self.row(events=[{"day": "2026-01-10"}]),
                               self.row(kind="ex_dividend", available="2026-01-04T12:00:00Z")])
        result = self.query(snapshots)
        self.assertEqual(result.unknown, ("ex_dividend",))
        self.assertEqual(result.events[0].day, date(2026, 1, 10))
        self.assertIn("source", result.warnings[-2] if len(result.warnings) > 1 else result.warnings[0])
        self.assertEqual(self.query(snapshots, "2026-01-05T00:00:00+00:00").unknown, ())

    def test_new_snapshot_replaces_cancelled_and_narrow_coverage_unknown(self):
        snapshots = self.load([self.row(events=[{"day": "2026-01-10"}]),
                               self.row(available="2026-01-03T00:00:00Z", coverage_end="2026-01-15")])
        result = self.query(snapshots)
        self.assertEqual(result.events, ())
        self.assertIn("earnings", result.unknown)

    def test_invalid_or_ambiguous_data_fails(self):
        with self.assertRaises(ValueError):
            self.load([self.row(available="2026-01-02T12:00:00")])
        with self.assertRaises(ValueError):
            self.load([self.row(), self.row()])
        with self.assertRaises(ValueError):
            self.load([self.row(events=[{"day": "2026-02-01"}])])
        with self.assertRaises(ValueError):
            self.query((), "2026-01-03T00:00:00")


if __name__ == "__main__":
    unittest.main()
