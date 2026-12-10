import unittest
from datetime import date
from unittest.mock import patch

from data.feeds import DataUnavailable
from data.futu import FutuMarketData


class Rows:
    def to_dict(self, orient):
        return [{"strike_time": "2026-12-18"}, {"strike_time": "2026-12-11"}]


class Context:
    def __init__(self, **kwargs):
        self.args = kwargs
        self.closed = False

    def get_global_state(self):
        return 0, {"qot_logined": True}

    def get_option_expiration_date(self, code):
        return 0, Rows()

    def close(self):
        self.closed = True


class SDK:
    RET_OK = 0
    OpenQuoteContext = Context


class FutuTests(unittest.TestCase):
    def test_expirations(self):
        self.assertEqual(FutuMarketData(SDK).expirations("aapl"),
                         [date(2026, 12, 11), date(2026, 12, 18)])

    def test_chain_rejects_unverified_quote(self):
        with self.assertRaises(DataUnavailable):
            FutuMarketData(SDK).chain("AAPL", date(2026, 12, 11))

    def test_signed_out(self):
        class SignedOut(Context):
            def get_global_state(self):
                return 0, {"qot_logined": False}

        class SignedOutSDK(SDK):
            OpenQuoteContext = SignedOut

        with self.assertRaises(DataUnavailable):
            FutuMarketData(SignedOutSDK).expirations("AAPL")

    def test_connection_failure(self):
        class FailedSDK(SDK):
            @staticmethod
            def OpenQuoteContext(**kwargs):
                raise OSError("offline")

        with self.assertRaises(DataUnavailable):
            FutuMarketData(FailedSDK).expirations("AAPL")

    @patch("futu_probe.probe")
    def test_coverage_uses_selected_side_and_reports_quote_status(self, probe):
        probe.return_value = {"session": "Signed in", "stock": "Stock book present",
                              "option": "Option quote clock unavailable"}
        notes = FutuMarketData(SDK).coverage("AAPL", date(2026, 12, 11), "C")
        self.assertIn("Option: Option quote clock unavailable", notes)
        probe.assert_called_once_with({"symbols": ["AAPL"], "expiry": "2026-12-11",
                                       "portfolio": {"position": True}})


if __name__ == "__main__":
    unittest.main()
