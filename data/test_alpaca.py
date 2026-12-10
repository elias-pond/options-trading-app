import io
import json
import os
import unittest
from datetime import date
from unittest.mock import patch

from data.alpaca import indicative_chain
from data.feeds import DataUnavailable


class Response(io.BytesIO):
    pass


class AlpacaTests(unittest.TestCase):
    @patch.dict(os.environ, {"APCA_API_KEY_ID": "test", "APCA_API_SECRET_KEY": "test"})
    def test_pagination_and_provenance(self):
        requests = []
        pages = [
            {"snapshots": {"AAPL261218P00100000": {"latestQuote": {
                "bp": 1.0, "ap": 1.2, "bs": 2, "as": 3, "t": "2026-12-10T15:00:00Z"}}},
             "next_page_token": "next"},
            {"snapshots": {"AAPL261218C00110000": {"latestQuote": {"bp": 2.0, "ap": 2.2}}},
             "next_page_token": None},
        ]
        def opener(request, timeout):
            requests.append(request)
            return Response(json.dumps(pages.pop(0)).encode())
        result = indicative_chain("AAPL", date(2026, 12, 18), opener=opener)
        self.assertEqual(len(result["contracts"]), 2)
        self.assertEqual(result["contracts"][0]["strike"], 100)
        self.assertEqual(result["contracts"][0]["quote_asof"], "2026-12-10T15:00:00Z")
        self.assertIn("feed=indicative", requests[0].full_url)
        self.assertIn("page_token=next", requests[1].full_url)
        self.assertIn("indicative", result["source"].lower())

    @patch.dict(os.environ, {"APCA_API_KEY_ID": "test", "APCA_API_SECRET_KEY": "test"})
    def test_duplicate_contract_is_rejected(self):
        page = {"snapshots": {"AAPL261218P00100000": {}}, "next_page_token": "same"}
        with self.assertRaises(DataUnavailable):
            indicative_chain("AAPL", date(2026, 12, 18),
                             opener=lambda request, timeout: Response(json.dumps(page).encode()))
