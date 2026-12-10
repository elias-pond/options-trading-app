"""Loopback-only, read-only option chain scanner. Python 3.10+."""
import argparse
import json
import math
import re
import statistics
import webbrowser
from datetime import date, datetime, timedelta
from fractions import Fraction as F
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from wheel import Ledger, Quote, choose

HERE = Path(__file__).resolve().parent
LIVE_LOCK = Lock()
LIMIT = 2_000_000
SYMBOL = re.compile(r'[A-Z][A-Z0-9.-]{0,11}\Z')


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def integer(x, lo=0, hi=100_000_000):
    need(type(x) is int and lo <= x <= hi, f'Expected integer in {lo}..{hi}')
    return x


def mapping(x):
    need(isinstance(x, dict), 'Expected a JSON object')
    return x


def timestamp(x):
    need(isinstance(x, str) and x.endswith('Z') and 'T' in x, 'Timestamp must be UTC ISO ending in Z')
    return datetime.fromisoformat(x[:-1] + '+00:00')


def iso_date(x):
    d = date.fromisoformat(x)
    need(d.isoformat() == x, 'Date must be YYYY-MM-DD')
    return d


def historical_paths(rows, asof, spot, sessions):
    """Rescale empirical h-session log returns by recent/base daily volatility.

    Only completed closes strictly before the signal UTC date may enter the model.
    Input is split-adjusted, ascending, one close per completed trading session.
    """
    need(isinstance(rows, list) and len(rows) <= 1500, 'Closes must be a list of up to 1500 rows')
    recent = []
    last = date.min
    for r in rows:
        need(isinstance(r, list) and len(r) == 2, 'Close format is [date, cents]')
        d, p = iso_date(r[0]), integer(r[1], 1)
        need(d > last, 'Closes must be unique and sorted chronologically')
        last = d
        if d < asof.date():
            recent.append((d, p))
    if len(recent) < 121:
        return (), 'Need at least 121 completed prior closes'
    if (asof.date() - recent[-1][0]).days > 7:
        return (), 'Underlying history ends over seven calendar days before signal'
    logs = [math.log(p) for _, p in recent[-253:]]
    daily = [b-a for a, b in zip(logs, logs[1:])]
    base = statistics.stdev(daily)
    current = statistics.stdev(daily[-20:])
    if base <= 0 or current <= 0:
        return (), 'Zero realized volatility in the base or recent window'
    scale = min(2.0, max(0.5, current / base))
    # Overlapping windows are scenarios, not independent observations.
    values = tuple(round(spot * math.exp(scale * (b-a))) for a, b in zip(logs, logs[sessions:]))
    return values, f'{len(values)} empirical outcomes; recent/base volatility multiplier {scale:.2f} (clipped 0.50–2.00)'


def screen_reason(q, *, book, spots, now, expiry, fee, cap, reserve, gap_budget):
    s = spots.get(q.symbol, 0)
    if q.expiry != expiry: return 'Different expiry'
    if not q.standard: return 'Physical 100-share deliverable not verified'
    if book.stock and (q.kind != 'C' or q.symbol != book.stock): return 'Not a call on the held stock'
    if not book.stock and q.kind != 'P': return 'Flat account requires a put'
    if s <= 0: return 'Missing underlying spot'
    if (q.kind == 'P' and q.strike >= s) or (q.kind == 'C' and q.strike <= s): return 'Not out of the money'
    if not (-3000 <= q.delta_bp <= -1000 if q.kind == 'P' else 1000 <= q.delta_bp <= 3000): return 'Outside signed 10–30 delta band'
    if not 0 < q.bid <= q.ask or q.size < 1: return 'Missing valid bid, ask or bid size'
    if not timedelta(0) <= now - q.timestamp <= timedelta(seconds=30): return 'Stale or future-dated quote'
    spread = q.ask - q.bid
    if spread > 10 or 10 * spread > q.ask + q.bid: return 'Bid/ask spread too wide'
    credit = 100 * q.bid - fee
    if credit <= 0: return 'Fee consumes the bid credit'
    if q.kind == 'P':
        nav, collateral = book.nav(spots), 100 * q.strike
        if collateral > cap * nav: return 'Assignment collateral exceeds cap'
        if collateral + fee + reserve * nav > book.cash: return 'Insufficient settled cash after reserve and fee'
        if q.intrinsic(F(3,4) * s) - credit > gap_budget * nav: return '25% down-gap loss exceeds budget'
    return None


def scan(d, *, live=False):
    d = mapping(d)
    now, expiry = timestamp(d['asof']), iso_date(d['expiry'])
    need(1 <= (expiry-now.date()).days <= 7, 'Expiry must be 1–7 UTC calendar days after signal')
    sessions = integer(d['sessions_to_expiry'], 1, 6)
    need(sessions <= (expiry-now.date()).days + 1, 'Session horizon inconsistent with expiry')
    quality = d['quote_clock']
    need(quality in ('event', 'interval', 'synthetic'), 'quote_clock must be event, interval or synthetic')
    portfolio = mapping(d.get('portfolio', {}))
    book = Ledger(integer(portfolio.get('settled_cash_cents', 650000), 0, 1_000_000_000))
    need(not portfolio.get('open_short'), 'Resolve open short positions before scanning')
    position = portfolio.get('position')
    if position is not None:
        position = mapping(position)
        need(type(position.get('shares')) is int and position['shares'] == 100 and isinstance(position.get('symbol'), str) and SYMBOL.fullmatch(position['symbol']), 'Only a single unencumbered 100-share position is supported')
        book.stock = position['symbol']
    spots = mapping(d['spots_cents'])
    need(len(spots) <= 50, 'Limit to 50 underlyings')
    for k,v in spots.items():
        need(SYMBOL.fullmatch(k), 'Invalid stock symbol')
        integer(v,1)
    need(not book.stock or book.stock in spots, 'Need spot for the stock held')
    cfg = mapping(d.get('settings', {}))
    fees = integer(cfg.get('fee_cents', 10), 0, 10000)
    rates = {k:F(integer(cfg.get(k+'_bp', v),0,10000),10000) for k,v in [('cap',2500),('reserve',1000),('gap_budget',500)]}
    history = mapping(d.get('closes_cents', {}))
    paths, model = {}, {}
    for symbol, spot in spots.items():
        paths[symbol], model[symbol] = historical_paths(history.get(symbol, []), now, spot, sessions)
    raw_quotes = d['quotes']
    need(isinstance(raw_quotes,list) and len(raw_quotes) <= 10000, 'Limit to 10,000 quotes')
    per = []
    audit = {}
    keys = set()
    for raw in raw_quotes:
        raw = mapping(raw)
        symbol, kind = raw['symbol'], raw['kind']
        need(isinstance(symbol,str) and SYMBOL.fullmatch(symbol) and kind in ('P','C'), 'Invalid quote symbol or side')
        standard = raw['standard_physical_100']
        need(type(standard) is bool, 'Explicit physical 100-share verification flag required')
        quote_at = None if quality == 'interval' else timestamp(raw['quote_at'])
        q = Quote(symbol,kind,iso_date(raw['expiry']),integer(raw['strike_cents'],1),integer(raw['bid_cents']),integer(raw['ask_cents']),integer(raw['bid_size']),integer(raw['delta_bp'],-10000,10000),quote_at or now,standard)
        need(q.key not in keys, 'Duplicate contract in chain')
        keys.add(q.key)
        audit[q.key] = (raw.get('provider_id') if live else None, raw.get('quote_at') if quote_at else None)
        common = 'Interval timestamp does not establish quote age; ranking blocked' if quality == 'interval' else screen_reason(q,book=book,spots=spots,now=now,expiry=expiry,fee=fees,**rates)
        spot = spots.get(symbol, 0)
        stress = max(0, (q.intrinsic(F(3,4)*spot) if kind=='P' else
                       100*(spot-min(F(3,4)*spot,q.strike))) - 100*q.bid + fees) if spot else None
        if live and not common and kind == 'C':
            if 100*spot > rates['cap']*book.nav(spots): common = 'Covered share lot exceeds position cap'
            elif stress > rates['gap_budget']*book.nav(spots): common = 'Covered share lot exceeds 25% gap loss budget'
            elif book.cash < fees: common = 'Insufficient settled cash for fee'
        edge, breach, model_reason = None, None, common
        if not common:
            ps = paths.get(q.symbol, ())
            if not ps:
                model_reason = model.get(q.symbol, 'No prior closes')
            else:
                loss = [q.intrinsic(p) for p in ps]
                edge = 100*q.bid-fees-F(sum(loss),len(loss))
                breach = F(sum(x>0 for x in loss),len(loss))
                if edge <= 0: model_reason = 'Nonpositive modeled edge'
                elif breach > F(1,5): model_reason = 'Scenario breach exceeds 20%'
        per.append((q,common,model_reason,edge,breach,stress))
    def identity(q): return f'{q.symbol} {q.expiry} {q.kind} {q.strike/100:.2f}'
    picks = {}
    for mode in ['delta','edge']:
        if quality == 'interval':
            picks[mode] = None
        else:
            pick = choose(book,[q for q,*_ in per],spots,now,expiry,mode=mode,scenarios=paths,fee=fees,**rates)
            picks[mode] = identity(pick[0]) if pick else None
    ordered = sorted((r for r in per if r[2] is None),
                     key=lambda r: (-r[3], r[4], r[5], identity(r[0])))
    ranks = {r[0].key:i for i,r in enumerate(ordered,1)}
    if live:
        picks = {'edge':identity(ordered[0][0]) if ordered else None}
    return {'state':'SYNTHETIC DEMO' if quality=='synthetic' else 'IMPORTED SNAPSHOT · NOT LIVE',
            'asof': d['asof'], 'quote_clock':quality, 'model':model,'picks':picks,
            'counts':{'quotes':len(per),'delta_eligible':sum(x[1] is None for x in per),'edge_eligible':sum(x[2] is None for x in per)},
            'contracts':[{'contract':identity(q),'provider_id':audit[q.key][0],'quote_at':audit[q.key][1],
                          'rank':ranks.get(q.key),'gap_loss_cents':round(float(stress),2) if stress is not None else None,'bid_cents':q.bid,'ask_cents':q.ask,'bid_size':q.size,'delta_bp':q.delta_bp,
                          'net_credit_cents':100*q.bid-fees,'put_collateral_cents':100*q.strike if q.kind=='P' else 0,
                          'edge_cents':round(float(edge),2) if edge is not None else None,
                          'breach_pct':round(100*float(breach),2) if breach is not None else None,
                          'delta_status':common or ('Selected' if identity(q)==picks.get('delta') else 'Eligible, lower rank'),
                          'edge_status':why or ('Selected' if identity(q)==picks['edge'] else 'Eligible, lower rank')} for q,common,why,edge,breach,stress in per]}


def demo():
    t = date(2026,1,5)
    history=[]
    for i in range(380,0,-1):
        d=t-timedelta(days=i)
        if d.weekday()<5:
            j=len(history)
            history.append([d.isoformat(),round(1700*math.exp(.017*math.sin(j*.82)+.007*math.sin(j*.19)))])
    q=lambda strike,bid,delta:{'symbol':'SYN','kind':'P','expiry':'2026-01-09','strike_cents':strike,'bid_cents':bid,'ask_cents':bid+4,'bid_size':1,'delta_bp':delta,'standard_physical_100':True,'quote_at':'2026-01-05T20:29:54Z'}
    return {'asof':'2026-01-05T20:30:00Z','expiry':'2026-01-09','sessions_to_expiry':4,'quote_clock':'synthetic','spots_cents':{'SYN':1700}, 'closes_cents':{'SYN':history},'quotes':[q(1600,25,-2000),q(1575,30,-1400),q(1650,35,-2500)]}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, content, typ='application/json; charset=utf-8'):
        if not isinstance(content, bytes): content=json.dumps(content,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',typ)
        self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def valid_host(self):
        return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

    def do_GET(self):
        if not self.valid_host(): return self.send(403,{'error':'Local access only'})
        if self.path == '/': return self.send(200,(HERE/'scanner.html').read_bytes(),'text/html; charset=utf-8')
        if self.path == '/snapshot': return self.send(200,(HERE/'snapshot.html').read_bytes(),'text/html; charset=utf-8')
        if self.path == '/replay': return self.send(200,(HERE/'replay.html').read_bytes(),'text/html; charset=utf-8')
        if self.path == '/api/demo': return self.send(200,demo())
        self.send(404,{'error':'Not found'})

    def do_POST(self):
        if not self.valid_host() or self.headers.get('Origin') not in (None,f'http://127.0.0.1:{self.server.server_port}'):
            return self.send(403,{'error':'Local same-origin requests only'})
        if self.path not in ('/api/scan','/api/live','/api/research','/api/futu'): return self.send(404,{'error':'Not found'})
        try:
            need(self.headers.get_content_type()=='application/json','Content-Type must be application/json')
            n = integer(int(self.headers.get('Content-Length','0')),1,LIMIT)
            payload = json.loads(self.rfile.read(n))
            if self.path in ('/api/live','/api/research','/api/futu'):
                if (self.headers.get('Origin') != f'http://127.0.0.1:{self.server.server_port}'
                        and self.headers.get('Sec-Fetch-Site') != 'same-origin'):
                    return self.send(403,{'error':'Use the local scanner page to request provider data'})
                from massive_feed import run_live
                from free_research import research
                from futu_probe import probe
                if not LIVE_LOCK.acquire(blocking=False):
                    return self.send(429,{'error':'A provider request is already running'})
                try:
                    action = {'/api/live':run_live,'/api/research':research,'/api/futu':probe}[self.path]
                    result = action(payload)
                except ImportError:
                    return self.send(503,{'error':'Install live dependencies with python -m pip install -r requirements.txt'})
                finally:
                    LIVE_LOCK.release()
                self.send(200,result)
            else:
                self.send(200,scan(payload))
        except (ValueError,KeyError,TypeError,OverflowError,RecursionError) as e:
            self.send(400,{'error':str(e) or 'Invalid input'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--no-browser',action='store_true')
    p.add_argument('--scan',type=Path,help='Scan a JSON file without starting browser/server')
    p.add_argument('--demo-json',action='store_true',help='Print synthetic input as JSON')
    a=p.parse_args()
    if a.demo_json: print(json.dumps(demo(),indent=2)); return
    if a.scan:
        need(a.scan.stat().st_size<=LIMIT,'Input exceeds 2 MB')
        print(json.dumps(scan(json.loads(a.scan.read_text(encoding='utf-8-sig'))),indent=2)); return
    with ThreadingHTTPServer(('127.0.0.1',a.port),Handler) as server:
        url=f'http://127.0.0.1:{server.server_port}/'
        print(f'Wheel Lab Scanner: {url} (Ctrl+C to stop)',flush=True)
        if not a.no_browser: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass

if __name__=='__main__': main()
