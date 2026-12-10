import io
import json
import unittest
from datetime import date, datetime, timezone
from urllib.error import HTTPError

from data.tradier import TradierMarketData, TradierUnavailable


class TradierTests(unittest.TestCase):
    def test_expirations_single_string_and_auth_header(self):
        requests = []
        def opener(request, timeout):
            requests.append(request)
            return io.BytesIO(json.dumps({"expirations": {"date": "2026-12-11"}}).encode())
        provider = TradierMarketData(token="secret", opener=opener)
        self.assertEqual(provider.expirations("aapl"), [date(2026, 12, 11)])
        self.assertEqual(requests[0].get_header("Authorization"), "Bearer secret")
        self.assertNotIn("secret", requests[0].full_url)

    def test_production_chain_records_quote_times_and_unverified_deliverable(self):
        responses = [
            {"quotes": {"quote": {"symbol": "AAPL", "bid": 99, "ask": 101,
                                     "bid_date": 1796914800, "ask_date": 1796914801000}}},
            {"options": {"option": {"symbol": "AAPL261211P00100000", "underlying": "AAPL",
                                     "expiration_date": "2026-12-11", "option_type": "put",
                                     "strike": 100, "bid": 1, "ask": 1.2, "bidsize": 3,
                                     "bid_date": 1796914800, "ask_date": 1796914801,
                                     "contract_size": 100}}},
        ]
        def opener(request, timeout):
            return io.BytesIO(json.dumps(responses.pop(0)).encode())
        chain = TradierMarketData(token="secret", opener=opener).chain("AAPL", date(2026, 12, 11))
        self.assertEqual(chain.spot, 100)
        self.assertEqual(chain.puts[0].quote_asof, datetime.fromtimestamp(1796914800, timezone.utc))
        self.assertEqual(chain.puts[0].quote_latest_asof, datetime.fromtimestamp(1796914801, timezone.utc))
        self.assertEqual(chain.latest_asof, datetime.fromtimestamp(1796914801, timezone.utc))
        self.assertEqual(chain.puts[0].bid_size, 3)
        self.assertIsNone(chain.puts[0].standard_deliverable)
        self.assertTrue(chain.live_verified)
        self.assertEqual(chain.delay_minutes, 0)

    def test_auth_error_does_not_expose_credentials(self):
        def opener(request, timeout):
            raise HTTPError(request.full_url, 401, "secret", {}, None)
        with self.assertRaises(TradierUnavailable) as error:
            TradierMarketData(token="secret", opener=opener).expirations("AAPL")
        self.assertNotIn("secret", str(error.exception))
        self.assertEqual(error.exception.code, "TRADIER_AUTH_FAILED")

    def test_missing_ask_timestamp_is_not_substituted(self):
        from data.tradier import _quote_time, _quote_latest_time
        self.assertIsNone(_quote_time({"bid_date": 1796914800, "trade_date": 1796914800}))
        self.assertIsNone(_quote_latest_time({"bid_date": 1796914800, "trade_date": 1796914800}))

    def test_adjusted_root_is_retained_as_unverified(self):
        stock = {"symbol": "AAPL", "bid": 99, "ask": 101,
                 "bid_date": 1796914800, "ask_date": 1796914800}
        option = {"symbol": "AAPL1261211P00100000", "underlying": "AAPL",
                  "expiration_date": "2026-12-11", "option_type": "put", "strike": 100,
                  "bid": 1, "ask": 1.2, "bidsize": 1,
                  "bid_date": 1796914800, "ask_date": 1796914800}
        responses = [{"quotes": {"quote": stock}}, {"options": {"option": option}}]
        def opener(request, timeout):
            return io.BytesIO(json.dumps(responses.pop(0)).encode())
        chain = TradierMarketData(token="secret", opener=opener).chain("AAPL", date(2026, 12, 11))
        self.assertEqual(chain.puts[0].contract_symbol, option["symbol"])
        self.assertIsNone(chain.puts[0].standard_deliverable)


if __name__ == "__main__":
    unittest.main()
