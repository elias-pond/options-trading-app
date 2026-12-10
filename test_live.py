import copy
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch
from massive_feed import FeedError, Massive, run_live
from scanner import demo

NOW=datetime(2026,1,5,20,30,tzinfo=timezone.utc)
EXP=date(2026,1,9)
NS=int(NOW.timestamp())*10**9

def fixture(side='P'):
    strike=15.75 if side=='P' else 18
    kind='put' if side=='P' else 'call'
    oid=f'O:SYN260109{side}{int(strike*1000):08d}'
    det=dict(ticker=oid, contract_type=kind, strike_price=strike,expiration_date=str(EXP),exercise_style='american',shares_per_contract=100)
    ref=dict(det,underlying_ticker='SYN',cfi=f'O{side}ASPS')
    chain=dict(details=det,greeks={'delta':-.2 if side=='P' else .2},last_quote=dict(bid=.30,ask=.34,bid_size=5,ask_size=4,last_updated=NS-2*10**9,timeframe='REAL-TIME'))
    stock=dict(p=16.99,P=17.01,s=10,S=10,t=NS-10**9)
    bars=demo()['closes_cents']['SYN']
    return ref,chain,stock,bars

class MockMassive(Massive):
    def __init__(self, *data):
        self.ref,self.chain,self.stock,self.bars=data
        self.calls=[]
    def get(self,path,params,deadline):
        self.calls.append((path,params))
        ps=dict(params)
        if path=='/v3/reference/options/contracts': return {'results':[self.ref] if ps['underlying_ticker']=='SYN' else []}
        if '/aggs/' in path: return {'results':[{'t':int(datetime.fromisoformat(d+'T14:30:00+00:00').timestamp()*1000),'c':c/100} for d,c in self.bars]}
        if path.endswith('/SYN') and '/options/' in path:
            if 'cursor' not in ps: return {'results':[], 'next_url':'https://api.massive.com'+path+'?cursor=2'}
            return {'results':[self.chain]}
        if path.endswith('/SYN'): return {'ticker':{'ticker':'SYN','lastQuote':self.stock}}
        raise FeedError('Provider access unavailable for this test ticker')

class LiveTests(unittest.TestCase):
    def setUp(self):
        self.data=fixture()
        self.payload={'symbols':['SYN'],'expiry':str(EXP)}
    def scan(self): return run_live(self.payload,MockMassive(*self.data),lambda:NOW)
    def test_rank_and_paginate(self):
        result=self.scan()
        row=result['contracts'][0]
        self.assertEqual(row['rank'],1)
        self.assertEqual(row['provider_id'],'O:SYN260109P00015750')
        self.assertEqual(row['quote_at'],'2026-01-05T20:29:58.000000000Z')
        self.assertGreater(row['edge_cents'],0)
        self.assertEqual(result['coverage'][0]['fresh_validated'],1)
    def test_option_clock_and_entitlement(self):
        for patcher in ({'timeframe':'DELAYED'},{'last_updated':NS+10**9},{'last_updated':NS-31*10**9},{'last_updated':NS-20*10**9},{'bid_size':0},{'ask':.29}):
            with self.subTest(patcher=patcher):
                self.data=fixture()
                self.data[1]['last_quote'].update(patcher)
                r=self.scan()
                self.assertIsNone(r['picks']['edge'])
                self.assertEqual(r['counts']['provider_rejected'],1)
    def test_stock_quote_stale(self):
        self.data[2]['t']=NS-31*10**9
        r=self.scan()
        self.assertIn('stale',r['coverage'][0]['status'])
        self.assertIsNone(r['picks']['edge'])
    def test_adjusted_and_unverified(self):
        for updates in ({'additional_underlyings':[{'type':'currency'}]},{'shares_per_contract':50},{'cfi':'OCASCS'},{'correction':1},{'underlying_ticker':'OTHER'}):
            with self.subTest(updates=updates):
                self.data=fixture()
                self.data[0].update(updates)
                r=self.scan()
                self.assertIn('not verified',r['contracts'][0]['edge_status'])
                self.assertIsNone(r['picks']['edge'])
    def test_partial_watchlist(self):
        self.payload['symbols'].append('MISS')
        r=self.scan()
        self.assertEqual(len(r['coverage']),2)
        self.assertIn('unavailable',r['coverage'][1]['status'])
    def test_no_cash_or_too_little_history(self):
        self.payload['portfolio']={'settled_cash_cents':100000}
        self.assertIn('collateral',self.scan()['contracts'][0]['edge_status'])
        self.payload.pop('portfolio')
        self.data[3].clear()
        self.assertIn('121',self.scan()['contracts'][0]['edge_status'])
    def test_covered_call_and_cap(self):
        self.data=fixture('C')
        self.payload['symbols'].append('MISS')
        self.payload['portfolio']={'position':{'symbol':'SYN','shares':100},'settled_cash_cents':480000}
        r=self.scan()
        self.assertIn('share lot exceeds position cap',r['contracts'][0]['edge_status'])
        self.payload['settings']={'cap_bp':3500}
        self.assertIn('gap loss budget',self.scan()['contracts'][0]['edge_status'])
        self.payload['settings']['gap_budget_bp']=700
        r=self.scan()
        self.assertEqual(r['contracts'][0]['rank'],1)
        self.assertIn('Not scanned',r['coverage'][1]['status'])
        self.payload['portfolio']['position']['shares']=99
        with self.assertRaisesRegex(ValueError,'100'): self.scan()
    def test_closed(self):
        with self.assertRaisesRegex(ValueError,'outside regular'):
            run_live(self.payload,MockMassive(*self.data),lambda:NOW+timedelta(hours=1))
    def test_offsite_pagination_blocked(self):
        client=Massive('TESTKEY')
        with patch.object(client,'get',return_value={'next_url':'https://example.com/v3/reference/options/contracts'}):
            with self.assertRaisesRegex(FeedError,'pagination'): client.pages('/v3/reference/options/contracts',{},0)
    def test_missing_credentials(self):
        with patch.dict('os.environ',{'MASSIVE_API_KEY':''}):
            with self.assertRaisesRegex(FeedError,'MASSIVE_API_KEY'): run_live(self.payload)

if __name__=='__main__': unittest.main()
