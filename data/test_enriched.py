"""Source attribution and failure behavior for the combined provider."""
from types import SimpleNamespace
from datetime import date, datetime, timezone
import unittest

from data.enriched import EnrichedMarketData
from data.feeds import ChainSnapshot, DataUnavailable, OptionQuote


class EnrichedTests(unittest.TestCase):
    def test_calendar_is_returned_with_original_source_and_confirmation(self):
        snapshot = SimpleNamespace(source="yahoo", earnings_is_estimate=None,
                                   next_earnings=None, ex_dividend=None)
        primary = SimpleNamespace(source="Tradier", daily_bars=lambda symbol: "bars")
        secondary = SimpleNamespace(fundamentals=lambda symbol: snapshot)
        provider = EnrichedMarketData(primary, secondary)
        self.assertIs(provider.fundamentals("AAPL"), snapshot)
        self.assertIsNone(snapshot.earnings_is_estimate)
        self.assertEqual(provider.source, "Tradier")
        self.assertEqual(provider.daily_bars("AAPL"), "bars")

    def test_calendar_failure_is_not_converted_into_clear_status(self):
        class Unavailable:
            def fundamentals(self, symbol):
                raise DataUnavailable("calendar unavailable")

        provider = EnrichedMarketData(SimpleNamespace(source="Tradier"), Unavailable())
        with self.assertRaises(DataUnavailable):
            provider.fundamentals("AAPL")

    def test_preparation_fetches_metadata_before_quote_and_preserves_provenance(self):
        calls = []
        expiry = date(2026, 12, 18)
        now = datetime(2026, 12, 10, tzinfo=timezone.utc)
        quote = OptionQuote("AAPL", expiry, "P", 10, 1, 2, None, None, None,
                            None, None, "option-id", "Tradier")
        chain = ChainSnapshot("AAPL", expiry, now, 10, (), (quote,), "Tradier", 0, ())

        class Primary:
            source = "Tradier"
            def daily_bars(self, symbol):
                calls.append("history")
                return "history"
            def chain(self, symbol, expiry):
                calls.append("quotes")
                return chain

        def calendar(symbol):
            calls.append("calendar")
            return SimpleNamespace(source="yahoo", earnings_is_estimate=None)

        def deliverables(symbol, expiry):
            calls.append("deliverables")
            return {"option-id": True}

        provider = EnrichedMarketData(Primary(), SimpleNamespace(fundamentals=calendar), deliverables)
        provider.prepare_scan("AAPL", expiry)
        result = provider.chain("AAPL", expiry)
        self.assertEqual(calls, ["history", "calendar", "deliverables", "quotes"])
        self.assertTrue(result.puts[0].standard_deliverable)
        self.assertIn("Alpaca", result.warnings[-1])
        self.assertEqual(provider.fundamentals("AAPL").source, "yahoo")
        self.assertEqual(provider.daily_bars("AAPL"), "history")

    def test_prepared_calendar_failure_is_re_raised(self):
        def fail(symbol):
            raise DataUnavailable("calendar unavailable")
        provider = EnrichedMarketData(SimpleNamespace(source="Tradier", daily_bars=lambda _: "bars"),
                                      SimpleNamespace(fundamentals=fail))
        provider.prepare_scan("AAPL", date(2026, 12, 18))
        with self.assertRaises(DataUnavailable):
            provider.fundamentals("AAPL")

    def test_missing_contract_metadata_keeps_deliverable_unknown(self):
        expiry = date(2026, 12, 18)
        now = datetime(2026, 12, 10, tzinfo=timezone.utc)
        quote = OptionQuote("AAPL", expiry, "P", 10, 1, 2, None, None, None,
                            None, None, "option-id", "Tradier")
        chain = ChainSnapshot("AAPL", expiry, now, 10, (), (quote,), "Tradier", 0, ())
        primary = SimpleNamespace(source="Tradier", chain=lambda *args: chain)
        def fail(*args):
            raise DataUnavailable("provider failure")
        result = EnrichedMarketData(primary, SimpleNamespace(), fail).chain("AAPL", expiry)
        self.assertIsNone(result.puts[0].standard_deliverable)
        self.assertIn("unavailable", result.warnings[-1])


if __name__ == "__main__":
    unittest.main()
