import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ranker_data.opend import OpenDFeed, _book, _qualified, _unpack_order_book
from ranker_types import FeedUnavailable

UTC = timezone.utc

class Fake:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []
    def get_option_chain(self, code, **kw):
        self.calls.append('get_option_chain')
        return 0, [{'code':'US.AAPL261218C00100000', 'strike_time':'2026-12-18', 'strike_price':100, 'option_type':'CALL'}]
    def get_market_snapshot(self, codes):
        self.calls.append('get_market_snapshot')
        if self.fail: return -1, 'denied'
        return 0, [{'code':'US.AAPL', 'last_price':100}, {'code':'US.AAPL261218C00100000', 'option_implied_volatility':25, 'option_delta':0.3, 'option_open_interest':42}]
    def subscribe(self, *a, **k): return 0, None
    def unsubscribe(self, *a, **k): return 0, None
    def get_order_book(self, code, **kw):
        return 0, {'code':code, 'Bid':[(1, 5)], 'Ask':[(2, 6)], 'svr_recv_time_bid':'2026-12-10 12:00:00', 'svr_recv_time_ask':'2026-12-10 12:00:00'}
    def request_history_kline(self, *a, **kw):
        self.calls.append('request_history_kline')
        self.history_args = kw
        return 0, [{'time_key':'2026-12-09 00:00:00', 'open':1, 'high':3, 'low':1, 'close':2, 'volume':10}], None
    def close(self): pass

class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.feed = OpenDFeed()
        self.feed._cache = Path(self.tmp.name)
        self.fake = Fake()
        api = SimpleNamespace(SubType=SimpleNamespace(ORDER_BOOK='book'), KLType=SimpleNamespace(K_DAY='day'), AuType=SimpleNamespace(QFQ='qfq'))
        self.feed._connect = lambda: (api, self.fake)
    def test_unverified_and_audited(self):
        result = self.feed.fetch('AAPL', date(2026,12,10), date(2026,12,20))
        self.assertEqual(result.status, 'unverified')
        self.assertEqual(result.contracts[0].iv, .25)
        self.assertIsNone(result.contracts[0].standard)
        self.assertIsNone(result.contracts[0].quote_time)
        saved = json.loads(next(Path(self.tmp.name).glob('*.json')).read_text())
        self.assertEqual(len(saved['chains']), 1)
        self.assertEqual(len(saved['snapshots']), 2)
    def test_partial_failure_is_audited(self):
        self.fake.fail = True
        with self.assertRaises(FeedUnavailable):
            self.feed.fetch('AAPL', date(2026,12,10), date(2026,12,20))
        saved = json.loads(next(Path(self.tmp.name).glob('*.json')).read_text())
        self.assertEqual(len(saved['chains']), 1)
        self.assertIsNotNone(saved['error'])
    def test_book_clocks_and_cross(self):
        now = datetime.now(UTC)
        book = {'code':'US.AAPL', 'Bid':[(1, 2)], 'Ask':[(2, 3)], 'svr_recv_time_bid':now.isoformat(), 'svr_recv_time_ask':now.isoformat()}
        self.assertIsNotNone(_book(book, 'US.AAPL', now))
        book['svr_recv_time_bid'] = (now - timedelta(seconds=31)).isoformat()
        self.assertIsNone(_book(book, 'US.AAPL', now))
        book['svr_recv_time_bid'] = now.replace(tzinfo=None).isoformat()
        self.assertIsNone(_book(book, 'US.AAPL', now))

    def test_raw_order_book_retains_epoch_fields(self):
        now = datetime.now(UTC)
        received = now.timestamp() - 1
        book = {'code': 'US.AAPL', 'Bid': [(1, 2)], 'Ask': [(2, 3)]}
        query = SimpleNamespace(unpack_rsp=lambda response: (0, '', book))
        event = SimpleNamespace(HasField=lambda field: True,
                                svrRecvTimeBidTimestamp=received, svrRecvTimeAskTimestamp=received)
        _, _, decoded = _unpack_order_book(query, SimpleNamespace(s2c=event))
        self.assertEqual(_book(decoded, 'US.AAPL', now)[-1], datetime.fromtimestamp(received, UTC))

    def test_option_denial_is_specific(self):
        self.fake.get_option_chain = lambda *args, **kwargs: (-1, 'No market permission')
        with self.assertRaisesRegex(FeedUnavailable, 'OpenD denied U.S. options market-data permission'):
            self.feed.fetch('AAPL', date(2026, 12, 10), date(2026, 12, 17))
    def test_history_adjusted_and_completed(self):
        bars = self.feed.history('AAPL', datetime(2026,12,10,17,tzinfo=UTC))
        self.assertTrue(bars.adjusted)
        self.assertEqual(self.fake.history_args['end'], '2026-12-09')
        self.assertEqual(self.fake.history_args['autype'], 'qfq')
    def test_independent_attestation_exact_and_expiring(self):
        path = Path(self.tmp.name) / 'deliverables.json'
        path.write_text(json.dumps({'US.AAPL261218C00100000': {'standard_100_shares': True,
            'evidence': 'OCC memo', 'checked_at': '2026-12-09'}}))
        with patch.dict('os.environ', {'OPEND_DELIVERABLES_FILE': str(path)}):
            self.assertEqual(_qualified(datetime(2026,12,10,tzinfo=UTC)), {'US.AAPL261218C00100000'})
            self.assertEqual(_qualified(datetime(2027,2,1,tzinfo=UTC)), set())
    def test_method_allowlist(self):
        with self.assertRaises(ValueError): self.feed._call(self.fake, 'place_order')

if __name__ == '__main__': unittest.main()

