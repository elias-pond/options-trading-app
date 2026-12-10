import io
import json
import os
import unittest
from datetime import date
from unittest.mock import patch
from urllib.error import HTTPError

from data.alpaca_contracts import standard_deliverables
from data.feeds import DataUnavailable


class AlpacaContractTests(unittest.TestCase):
    def setUp(self):
        self.credentials = patch.dict(os.environ, {"APCA_API_KEY_ID": "key", "APCA_API_SECRET_KEY": "secret"})
        self.credentials.start()
        self.addCleanup(self.credentials.stop)
        self.contract = {"symbol": "AAPL261218P00100000", "underlying_symbol": "AAPL",
                         "expiration_date": "2026-12-18", "underlying_asset_id": "asset",
                         "multiplier": "100", "deliverables": [{"type": "equity", "symbol": "AAPL",
                         "amount": "100", "asset_id": "asset", "delayed_settlement": False}]}

    def query(self, payload):
        def opener(request, timeout):
            self.assertIn("show_deliverables=true", request.full_url)
            self.assertNotIn("secret", request.full_url)
            return io.BytesIO(json.dumps(payload).encode())
        return standard_deliverables("AAPL", date(2026, 12, 18), opener=opener)

    def test_standard_and_missing_deliverable(self):
        result = self.query({"option_contracts": [self.contract]})
        self.assertTrue(result[self.contract["symbol"]])
        self.contract.pop("deliverables")
        self.assertIsNone(self.query({"option_contracts": [self.contract]})[self.contract["symbol"]])

    def test_nonstandard_and_delayed_contracts_rejected(self):
        self.contract["deliverables"].append({"type": "cash"})
        self.assertFalse(self.query({"option_contracts": [self.contract]})[self.contract["symbol"]])
        self.contract["deliverables"].pop()
        self.contract["deliverables"][0]["delayed_settlement"] = True
        self.assertFalse(self.query({"option_contracts": [self.contract]})[self.contract["symbol"]])

    def test_pagination_and_duplicate_contracts(self):
        pages = [{"option_contracts": [self.contract], "next_page_token": "page2"},
                 {"option_contracts": [self.contract]}]
        def opener(request, timeout):
            return io.BytesIO(json.dumps(pages.pop(0)).encode())
        with self.assertRaises(DataUnavailable):
            standard_deliverables("AAPL", date(2026, 12, 18), opener=opener)

    def test_credentials_never_appear_in_errors(self):
        def opener(request, timeout):
            raise HTTPError(request.full_url, 401, "secret", {}, None)
        with self.assertRaises(DataUnavailable) as error:
            standard_deliverables("AAPL", date(2026, 12, 18), opener=opener)
        self.assertNotIn("secret", str(error.exception))


if __name__ == "__main__":
    unittest.main()
