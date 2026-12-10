"""End-of-day contract research using Massive Basic. Never produces a live candidate."""
import os
import re
import time
from datetime import datetime, timedelta
from fractions import Fraction as F
from math import ceil, floor
from zoneinfo import ZoneInfo

from massive_feed import Massive, FeedError, UTC, dec, validate_contract


def research(payload, feed=None, clock=None):
    from scanner import historical_paths, integer, iso_date, mapping, need
    from exchange_calendars import get_calendar
    payload=mapping(payload)
    symbols=payload.get('symbols')
    need(isinstance(symbols,list) and len(symbols)==1 and isinstance(symbols[0],str) and re.fullmatch(r'[A-Z]{1,6}',symbols[0]), 'Free research takes exactly one ticker per request')
    symbol=symbols[0]
    portfolio=mapping(payload.get('portfolio',{}))
    cash=integer(portfolio.get('settled_cash_cents',650000),0,1_000_000_000)
    need(not portfolio.get('open_short'),'Resolve open shorts before scanning')
    pos=portfolio.get('position')
    if pos is not None:
        need(mapping(pos).get('symbol') == symbol and integer(pos.get('shares'),100,100)==100,'Enter exactly 100 unencumbered shares of the ticker being researched')
    side='C' if pos else 'P'
    cfg=mapping(payload.get('settings',{}))
    cap,reserve,gap=[F(integer(cfg.get(k,v),0,10000),10000) for k,v in [('cap_bp',2500),('reserve_bp',1000),('gap_budget_bp',500)]]
    fee=integer(cfg.get('fee_cents',10),0,10000)
    expiry=iso_date(payload['expiry'])
    now=(clock or (lambda: datetime.now(UTC)))()
    et=ZoneInfo('America/New_York')
    today=now.astimezone(et).date()
    cal=get_calendar('XNYS')
    need(1 <= (expiry-today).days <= 7 and cal.is_session(expiry),'Choose a trading-session expiration 1–7 calendar days ahead')
    last_day=(cal.previous_session(today) if cal.is_session(today) else cal.date_to_session(today,direction='previous')).date()
    sessions=len(cal.sessions_in_range(last_day,expiry))-1
    need(1<=sessions<=6,'Expiration is more than six trading sessions from the last usable close')
    feed=feed or Massive(os.environ.get('MASSIVE_API_KEY',''))
    deadline=time.monotonic()+14
    # Exactly two requests on success: no automatic pagination on a 5 calls/minute tier.
    bars=feed.get(f'/v2/aggs/ticker/{symbol}/range/1/day/{last_day-timedelta(days=400)}/{last_day}',{'adjusted':'true','sort':'asc','limit':1000},deadline)
    need(bars.get('adjusted') is True,'Provider did not confirm split-adjusted daily bars')
    rows=[[datetime.fromtimestamp(integer(x['t'],10**12,4*10**12)/1000,UTC).astimezone(et).date().isoformat(),round(dec(x['c'])*100)] for x in bars.get('results',[])]
    need(rows and rows[-1][0]==last_day.isoformat(),'Latest prior session close is missing; no research thresholds')
    spot=integer(rows[-1][1],1)
    scenarios,note=historical_paths(rows,now,spot,sessions)
    need(scenarios,note)
    ref=feed.get('/v3/reference/options/contracts',{'underlying_ticker':symbol,'expiration_date':str(expiry),'contract_type':'call' if side=='C' else 'put','limit':1000},deadline)
    need(not ref.get('next_url'),'Reference exceeds one page; no partial result on the free tier')
    records=ref.get('results',[])
    need(isinstance(records,list) and len(records)<=1000,'Invalid reference response')
    nav=cash+(100*spot if pos else 0)
    result=[]; seen=set()
    for m in records:
        m=mapping(m); oid=m.get('ticker')
        need(isinstance(oid,str) and oid not in seen,'Missing or duplicate reference contract ID')
        seen.add(oid)
        row={'provider_id':oid,'minimum_bid_cents':None}
        result.append(row)
        if not validate_contract(m,m,symbol,expiry,side):
            row['reason']='Standard physical 100-share contract not verified'; continue
        k=int(dec(m['strike_price'])*100)
        row.update(strike_cents=k,collateral_cents=100*k if side=='P' else None)
        if (side=='P' and k>=spot) or (side=='C' and k<=spot):
            row['reason']='Not out of the money versus prior close'; continue
        if side=='P' and (100*k>cap*nav or 100*k+fee+reserve*nav>cash):
            row['reason']='Put collateral or cash reserve limit'; continue
        if side=='C' and (100*spot>cap*nav or cash<fee):
            row['reason']='Covered share lot or fee exceeds limit'; continue
        payoff=[100*max(0,k-p if side=='P' else p-k) for p in scenarios]
        breach=F(sum(p>0 for p in payoff),len(payoff))
        row['breach_pct']=round(100*float(breach),2)
        if breach>F(1,5):
            row['reason']='Modeled expiry breach exceeds 20%'; continue
        down=F(3,4)*spot
        stress=100*max(0,k-down) if side=='P' else 100*(spot-down)
        # Dollar quote is expressed in cents/share. Positive edge is a strict inequality.
        edge_min=floor((fee+F(sum(payoff),len(payoff)))/100)+1
        gap_min=ceil((fee+stress-gap*nav)/100)
        row.update(minimum_bid_cents=max(1,edge_min,gap_min),reason='Model threshold only; no real quote or delta checked')
    result.sort(key=lambda r:(r.get('strike_cents',0),r['provider_id']))
    return {'state':'END-OF-DAY RESEARCH · NOT LIVE · NO TRADE CANDIDATES','asof':now.isoformat(),
            'symbol':symbol,'close_date':str(last_day),'spot_cents':spot,'expiry':str(expiry),'model':note,'session_horizon':sessions,
            'contracts':result,'counts':{'contracts':len(result),'thresholds':sum(r['minimum_bid_cents'] is not None for r in result)}}
