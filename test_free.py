import unittest
from datetime import date,datetime,timezone
from unittest.mock import patch
from free_research import research
from test_live import fixture

NOW=datetime(2026,1,5,20,30,tzinfo=timezone.utc)

class FakeBasic:
    def __init__(self):
        self.ref,_,_,self.bars=fixture()
        self.calls=[]; self.next_url=None; self.adjusted=True
    def get(self,path,params,deadline):
        self.calls.append((path,params))
        if path.startswith('/v2/aggs/'):
            return {'adjusted':self.adjusted,'results':[{'t':int(datetime.fromisoformat(d+'T05:00:00+00:00').timestamp()*1000),'c':p/100} for d,p in self.bars]}
        if path=='/v3/reference/options/contracts':
            return {'results':[self.ref],'next_url':self.next_url}
        raise AssertionError('Research must never call a quote endpoint')

class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.feed=FakeBasic();self.p={'symbols':['SYN'],'expiry':'2026-01-09'}
    def run_it(self):return research(self.p,self.feed,lambda:NOW)
    def test_non_live_and_only_free_endpoints(self):
        r=self.run_it()
        self.assertEqual(r['close_date'],'2026-01-02')
        self.assertIn('NOT LIVE',r['state'])
        self.assertNotIn('picks',r)
        self.assertEqual(len(self.feed.calls),2)
        q=r['contracts'][0]
        self.assertEqual(q['provider_id'],'O:SYN260109P00015750')
        self.assertEqual(q['collateral_cents'],157500)
        self.assertGreater(q['minimum_bid_cents'],0)
        self.assertNotIn('bid_cents',q)
    def test_collateral_and_metadata(self):
        self.p['settings']={'cap_bp':1000}
        self.assertIn('collateral',self.run_it()['contracts'][0]['reason'])
        self.feed.ref['additional_underlyings']=[{'type':'currency'}]
        self.assertIn('not verified',self.run_it()['contracts'][0]['reason'])
    def test_no_partial_reference_or_stale_close(self):
        self.feed.next_url='https://api.massive.com/page/2'
        with self.assertRaisesRegex(ValueError,'one page'):self.run_it()
        self.feed.bars.pop()
        with self.assertRaisesRegex(ValueError,'prior session close'):self.run_it()
    def test_no_adjustment_or_multiple_tickers(self):
        self.feed.adjusted=False
        with self.assertRaisesRegex(ValueError,'split-adjusted'):self.run_it()
        self.p['symbols'].append('MISS')
        with self.assertRaisesRegex(ValueError,'one ticker'):self.run_it()
    def test_missing_key(self):
        with patch.dict('os.environ',{'MASSIVE_API_KEY':''}):
            with self.assertRaisesRegex(ValueError,'MASSIVE_API_KEY'):research(self.p,clock=lambda:NOW)

if __name__=='__main__':unittest.main()
