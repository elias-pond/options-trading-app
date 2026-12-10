import unittest
from datetime import datetime,timezone,timedelta
from types import SimpleNamespace as N
from unittest.mock import patch
from futu_probe import check_book,inspect,probe

NOW=datetime(2026,1,5,20,30,tzinfo=timezone.utc)
EXP='2026-01-09'
STOCK='US.SYN'
OPT='US.SYN260109P15750'

def book(code, stamp='2026-01-05 15:29:58'):
    return {'code':code,'svr_recv_time_bid':stamp,'svr_recv_time_ask':stamp,'Bid':[(1.0,2)],'Ask':[(1.05,3)]}

class FakeContext:
    def __init__(self,logged=True):
        self.logged=logged;self.calls=[]
    def get_global_state(self):self.calls.append('state');return 0,{'qot_logined':self.logged,'trd_logined':False}
    def get_option_chain(self,code,start,end,option_type):
        self.calls.append('chain')
        return 0,N(to_dict=lambda _: [{'code':OPT,'lot_size':100,'strike_price':15.75,'stock_owner':STOCK,'strike_time':EXP}])
    def subscribe(self,codes,types,subscribe_push):
        assert not subscribe_push and types==['ORDER_BOOK']
        self.calls.append(('sub',codes[0]));return 0,None
    def get_order_book(self,code,num):
        self.calls.append(('book',code));return 0,book(code)
    def close(self):self.calls.append('close')

def sdk(ctx):
    return N(RET_OK=0,OptionType=N(PUT='PUT',CALL='CALL'),SubType=N(ORDER_BOOK='ORDER_BOOK'),OpenQuoteContext=lambda **_:ctx)

class FutuTests(unittest.TestCase):
    def test_naive_never_fresh(self):
        self.assertIn('no UTC offset',check_book(book(STOCK),STOCK,NOW))
    def test_aware_does_not_confirm_entitlement(self):
        self.assertIn('not established',check_book(book(STOCK,'2026-01-05 15:29:58-05:00'),STOCK,NOW))
    def test_stale_future_missing_and_crossed(self):
        for stamp,msg in [('', 'missing'),('2026-01-05T20:29:00Z','outside'),('2026-01-05T20:30:01Z','outside'),('bad','unusable')]:
            self.assertIn(msg,check_book(book(STOCK,stamp),STOCK,NOW))
        b=book(STOCK);b['Ask']=[(.99,2)]
        self.assertIn('Crossed',check_book(b,STOCK,NOW))
    def test_diagnostic_samples_stock_and_option_no_trade(self):
        ctx=FakeContext(); out=inspect('SYN',EXP,'P',sdk=sdk(ctx),now=lambda:NOW,wait=lambda _:None)
        self.assertIn('NO TRADE CANDIDATES',out['state'])
        self.assertNotIn('contracts',out)
        self.assertEqual(out['option_code'],OPT)
        self.assertIn('no UTC offset',out['option'])
        self.assertEqual(ctx.calls,['state','chain',('sub',STOCK),('book',STOCK),('sub',OPT),('book',OPT),'close'])
    def test_logged_out_releases_context(self):
        ctx=FakeContext(False)
        out=inspect('SYN',EXP,'P',sdk=sdk(ctx))
        self.assertIn('not signed in',out['session']);self.assertEqual(ctx.calls,['state','close'])
    def test_offline_before_worker(self):
        with patch('futu_probe.socket.create_connection',side_effect=ConnectionRefusedError):
            with patch('futu_probe.subprocess.run') as worker:
                with self.assertRaisesRegex(ValueError,'not reachable'):
                    probe({'symbols':['SYN'],'expiry':(datetime.now(timezone.utc)+timedelta(days=2)).date().isoformat()})
                worker.assert_not_called()

if __name__=='__main__':unittest.main()
