"""Read-only Massive REST snapshots. No broker operations."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo

UTC = timezone.utc

class FeedError(ValueError):
    pass

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

class Massive:
    def __init__(self, key):
        if not key or not key.isascii() or not key.isalnum():
            raise FeedError('Set MASSIVE_API_KEY locally with a valid Massive API key.')
        self.key = key

    def get(self, path, params, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FeedError('Provider request deadline exceeded')
        req = Request('https://api.massive.com' + path + '?' + urlencode(params),
                      headers={'Authorization': 'Bearer ' + self.key, 'Accept': 'application/json'})
        try:
            with build_opener(NoRedirect()).open(req, timeout=min(6, remaining)) as r:
                data = r.read(8_000_001)
            if len(data) > 8_000_000 or time.monotonic() > deadline:
                raise FeedError('Provider response exceeded size or time limit')
            obj = json.loads(data, parse_float=Decimal)
        except HTTPError as e:
            msg = {401:'invalid credentials or missing access',403:'endpoint not entitled',429:'rate limit reached'}.get(e.code, 'request rejected')
            raise FeedError(f'Massive HTTP {e.code}: {msg}') from None
        except (URLError, OSError, ValueError) as e:
            if isinstance(e, FeedError): raise
            raise FeedError('Provider connection or response failed') from None
        if not isinstance(obj, dict) or obj.get('status') != 'OK':
            raise FeedError('Provider did not return an OK response')
        return obj

    def pages(self, path, params, deadline):
        rows, seen = [], set()
        for _ in range(5):
            obj = self.get(path, params, deadline)
            page = obj.get('results', [])
            if not isinstance(page, list): raise FeedError('Invalid provider chain response')
            rows.extend(page)
            nxt = obj.get('next_url')
            if not nxt: return rows
            u = urlsplit(nxt)
            if (u.scheme, u.netloc, u.path) != ('https','api.massive.com',path) or u.fragment or nxt in seen:
                raise FeedError('Unexpected or repeated provider pagination URL')
            seen.add(nxt)
            params = [(k,v) for k,v in parse_qsl(u.query) if k.lower() != 'apikey']
        raise FeedError('Chain exceeded five pages; skipped rather than rank a partial chain')


def dec(x):
    if isinstance(x, bool) or not isinstance(x, (int, float, Decimal)):
        raise FeedError('Missing or nonnumeric provider value')
    d = Decimal(str(x))
    if not d.is_finite() or abs(d) > 1_000_000_000:
        raise FeedError('Invalid provider numeric value')
    return d


def ns_iso(t):
    if type(t) is not int or not 10**18 <= t < 4*10**18:
        raise FeedError('Missing or invalid nanosecond quote timestamp')
    s, n = divmod(t, 10**9)
    return datetime.fromtimestamp(s, UTC).strftime('%Y-%m-%dT%H:%M:%S') + f'.{n:09d}Z'


def stamp(t):
    return datetime.fromisoformat(ns_iso(t)[:-1] + '+00:00')


def fresh(t, now, opened):
    dt = stamp(t)
    return opened <= dt <= now and now-dt <= timedelta(seconds=30)


def validate_contract(meta, det, symbol, expiry, side):
    strike = dec(det.get('strike_price'))
    oid = f'O:{symbol}{expiry:%y%m%d}{side}{int(strike*1000):08d}'
    keys = ('ticker','contract_type','exercise_style','expiration_date','shares_per_contract','strike_price')
    return (0 < strike < 100000 and strike*100 == int(strike*100)
            and det.get('ticker') == oid and str(det.get('expiration_date')) == expiry.isoformat()
            and meta.get('contract_type') == {'P':'put','C':'call'}[side]
            and meta.get('exercise_style') == 'american' and meta.get('shares_per_contract') == 100
            and meta.get('underlying_ticker') == symbol and meta.get('cfi') == f'O{side}ASPS'
            and not meta.get('additional_underlyings') and not det.get('additional_underlyings')
            and meta.get('correction',0) == 0 and det.get('correction',0) == 0
            and all(meta.get(k) == det.get(k) for k in keys))


def collect(feed, symbol, expiry, side, today):
    dl = time.monotonic() + 20
    date_str = expiry.isoformat()
    contract_type = {'P':'put','C':'call'}[side]
    rows = feed.pages('/v3/reference/options/contracts',{'underlying_ticker':symbol,'expiration_date':date_str,
                      'contract_type':contract_type,'limit':1000},dl)
    ref = {x['ticker']:x for x in rows}
    if len(ref) != len(rows): raise FeedError('Duplicate contract reference records')
    start = today - timedelta(days=400)
    bars = feed.get(f'/v2/aggs/ticker/{symbol}/range/1/day/{start}/{today-timedelta(days=1)}',
                    {'adjusted':'true','sort':'asc','limit':1000},dl)
    et = ZoneInfo('America/New_York')
    closes = [[datetime.fromtimestamp(x['t']/1000,UTC).astimezone(et).date().isoformat(),round(dec(x['c'])*100)]
              for x in bars.get('results',[])]
    chain = feed.pages(f'/v3/snapshot/options/{symbol}',{'expiration_date':date_str,'contract_type':contract_type,'limit':250},dl)
    stock = feed.get(f'/v2/snapshot/locale/us/markets/stocks/tickers/{symbol}',{},dl).get('ticker',{})
    if stock.get('ticker') != symbol: raise FeedError('Underlying snapshot unavailable or mismatched')
    return ref, closes, chain, stock.get('lastQuote',{})


def normalize(bundle, symbol, expiry, side, now, opened):
    ref, closes, chain, stock = bundle
    stock_time = stock.get('t')
    if not fresh(stock_time, now, opened): raise FeedError('Underlying quote stale, future-dated or outside session')
    b,a = dec(stock.get('p')),dec(stock.get('P'))
    if not (0 < b <= a and dec(stock.get('s')) >= 1 and dec(stock.get('S')) >= 1):
        raise FeedError('Underlying bid/ask unavailable or crossed')
    spot = round((a+b)*50)
    usable, blocked, seen = [], [], set()
    for row in chain:
        if not isinstance(row,dict): raise FeedError('Malformed chain record')
        det = row.get('details') or {}
        q = row.get('last_quote') or {}
        oid = det.get('ticker')
        if not isinstance(oid,str) or oid in seen: raise FeedError('Missing or duplicate provider contract ID')
        seen.add(oid)
        quote_at = None
        try:
            if q.get('last_updated') is not None: quote_at = ns_iso(q['last_updated'])
            if q.get('timeframe') != 'REAL-TIME': raise FeedError('Real-time quote unavailable or delayed')
            if not fresh(q.get('last_updated'),now,opened): raise FeedError('Option quote stale, future-dated or outside session')
            if abs(q['last_updated']-stock_time)>10_000_000_000: raise FeedError('Option and equity quote timestamps differ by more than 10 seconds')
            if not validate_contract(ref.get(oid,{}),det,symbol,expiry,side):
                raise FeedError('Standard physical 100-share contract not verified by metadata')
            bid,ask = dec(q.get('bid')),dec(q.get('ask'))
            sz,az = dec(q.get('bid_size')),dec(q.get('ask_size'))
            if not (0 < bid <= ask and sz >= 1 and az >= 1): raise FeedError('Invalid two-sided quote or size')
            delta = dec((row.get('greeks') or {}).get('delta'))
            if not -1 <= delta <= 1: raise FeedError('Invalid provider delta')
            usable.append({'symbol':symbol,'kind':side,'expiry':expiry.isoformat(),'standard_physical_100':True,
                           'strike_cents':int(dec(det['strike_price'])*100),'bid_cents':int((bid*100).to_integral_value(rounding=ROUND_FLOOR)),
                           'ask_cents':int((ask*100).to_integral_value(rounding=ROUND_CEILING)), 'bid_size':int(sz),
                           'delta_bp':round(delta*10000),'quote_at':quote_at,'provider_id':oid})
        except FeedError as e:
            blocked.append({'provider_id':oid,'quote_at':quote_at,'edge_status':str(e)})
    return spot, ns_iso(stock_time), closes, usable, blocked


def run_live(payload, feed=None, clock=None):
    from scanner import scan, need, iso_date, integer, mapping
    from exchange_calendars import get_calendar
    import re
    payload = mapping(payload)
    symbols = payload.get('symbols')
    need(isinstance(symbols,list) and 1 <= len(symbols) <= 5 and all(isinstance(s,str) and re.fullmatch(r'[A-Z]{1,6}',s) for s in symbols), 'Enter 1 to 5 distinct plain U.S. equity/ETF tickers')
    need(len(set(symbols)) == len(symbols),'Duplicate watchlist ticker')
    portfolio = mapping(payload.get('portfolio',{}))
    need(not portfolio.get('open_short'),'Resolve open shorts before scanning')
    pos = portfolio.get('position')
    if pos is not None:
        need(mapping(pos).get('symbol') in symbols and integer(pos.get('shares'),100,100)==100,'Enter exactly 100 unencumbered shares of one watchlist ticker')
    side = 'C' if pos is not None else 'P'
    expiry = iso_date(payload['expiry'])
    feed = feed or Massive(os.environ.get('MASSIVE_API_KEY',''))
    clock = clock or (lambda: datetime.now(UTC))
    begin = clock()
    today = begin.astimezone(ZoneInfo('America/New_York')).date()
    cal = get_calendar('XNYS')
    need(cal.is_session(today) and cal.session_open(today) <= begin < cal.session_close(today),'No scan: outside regular U.S. equity session')
    need(1 <= (expiry-today).days <= 7 and cal.is_session(expiry),'Choose a trading-session expiration 1–7 calendar days ahead')
    opened, closed = cal.session_open(today), cal.session_close(today)
    # Intraday-to-expiry differs from close-to-close. Include today's remaining partial session conservatively.
    sessions = len(cal.sessions_in_range(today,expiry))
    payload_norm = {'expiry':expiry.isoformat(),'sessions_to_expiry':min(sessions,6),'quote_clock':'event',
                    'spots_cents':{},'closes_cents':{},'quotes':[],'portfolio':portfolio,'settings':payload.get('settings',{})}
    targets = [pos['symbol']] if pos else symbols
    coverage = {s:{'symbol':s,'status':'Not scanned: covered-call mode targets the held ticker'} for s in symbols if s not in targets}
    bundles = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {s:pool.submit(collect,feed,s,expiry,side,today) for s in targets}
        for s,f in futures.items():
            try: bundles[s] = f.result()
            except FeedError as e: coverage[s] = {'symbol':s,'status':str(e)}
            except (ValueError,KeyError,TypeError,AttributeError,OverflowError): coverage[s] = {'symbol':s,'status':'Malformed provider payload; symbol skipped'}
    now = clock()
    need(opened <= now < closed,'Regular session ended during scan; no ranking')
    payload_norm['asof'] = now.isoformat().replace('+00:00','Z')
    rejects = []
    for s,bundle in bundles.items():
        try:
            spot, t, bars, qs, blocked = normalize(bundle,s,expiry,side,now,opened)
            from scanner import historical_paths
            _,note = historical_paths(bars,now,spot,payload_norm['sessions_to_expiry'])
            payload_norm['spots_cents'][s] = spot
            payload_norm['closes_cents'][s] = bars
            payload_norm['quotes'].extend(qs)
            rejects.extend(blocked)
            coverage[s] = {'symbol':s,'status':'Chain retrieved' if qs or blocked else 'No contracts returned',
                           'received':len(qs)+len(blocked),'fresh_validated':len(qs),'spot_cents':spot,
                           'stock_quote_at':t,'model':note}
        except FeedError as e: coverage[s] = {'symbol':s,'status':str(e)}
        except (ValueError,KeyError,TypeError,AttributeError,OverflowError): coverage[s] = {'symbol':s,'status':'Malformed provider data; symbol skipped'}
    if pos and pos['symbol'] not in payload_norm['spots_cents']:
        payload_norm['portfolio'] = dict(portfolio,position=None)
    result = scan(payload_norm, live=True)
    result['contracts'].extend(rejects)
    result['coverage'] = [coverage[s] for s in symbols]
    result['counts']['provider_rejected'] = len(rejects)
    result['state'] = ('MASSIVE · REAL-TIME OPTION QUOTES PRESENT' if payload_norm['quotes'] else
                       'MASSIVE · NO VALIDATED REAL-TIME QUOTES')
    return result
