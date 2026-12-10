"""Local, read-only Futu OpenD diagnostics. This path never ranks contracts."""
import json
import math
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

UTC = timezone.utc
MARKER = 'WHEEL_FUTU_RESULT:'
HOST, PORT = '127.0.0.1', 11111


def check_book(book, code, now):
    if not isinstance(book,dict) or book.get('code') != code:
        return 'No matching order book'
    try:
        prices=[]
        for side in ('Bid','Ask'):
            price,size=book[side][0][:2]
            if not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in (price,size)):
                return 'Invalid or empty top-of-book prices/sizes'
            prices.append(price)
    except (KeyError,TypeError,ValueError,IndexError):
        return 'No two-sided top of book'
    if prices[0] > prices[1]: return 'Crossed top of book'
    observed=[]
    for side in ('bid','ask'):
        # Use explicit offsets only. No zone inference from a wall-clock value,
        # OpenD system time, exchange trade timestamps, or local receipt time.
        raw=book.get('svr_recv_time_'+side)
        if not isinstance(raw,str) or not raw.strip() or raw.strip() in ('0','N/A'):
            return 'Top of book present; Futu receipt clock missing'
        try:
            dt=datetime.fromisoformat(raw.replace('Z','+00:00'))
        except ValueError:
            return 'Top of book present; Futu receipt clock unusable'
        if dt.utcoffset() is None:
            return 'Top of book present; Futu receipt clock has no UTC offset'
        observed.append(dt.astimezone(UTC))
    if any(not timedelta(0)<=now-d<=timedelta(seconds=30) for d in observed):
        return 'Futu receipt clock outside the 30-second window'
    return 'Recent offset-aware Futu receipt times; exchange event age and live entitlement not established'


def inspect(token, expiry, side, *, sdk, now=lambda:datetime.now(UTC), wait=time.sleep):
    code='US.'+token
    ctx=sdk.OpenQuoteContext(host=HOST,port=PORT)
    result={'state':'FUTU OPEND DIAGNOSTIC · NO TRADE CANDIDATES','symbol':token,'expiry':expiry,'side':side,
            'session':'Not checked','stock':'Not checked','option':'Not checked','option_code':None,
            'limit':'Receipt timestamps are not exchange event timestamps. Quote rights must be checked in OpenD.'}
    try:
        ret,state=ctx.get_global_state()
        if ret!=sdk.RET_OK or not isinstance(state,dict):
            result['session']='OpenD quote state unavailable'; return result
        if state.get('qot_logined') is not True:
            result['session']='OpenD not signed in to the quote server'; return result
        result['session']='Signed in to quote server; real-time stock and OPRA rights not confirmed'
        ret,chain=ctx.get_option_chain(code,start=expiry,end=expiry,option_type=sdk.OptionType.PUT if side=='P' else sdk.OptionType.CALL)
        choices=[]
        if ret==sdk.RET_OK and hasattr(chain,'to_dict'):
            for row in chain.to_dict('records'):
                opt=row.get('code'); strike=row.get('strike_price')
                if (isinstance(opt,str) and re.fullmatch(r'US\.'+re.escape(token)+r'\d{6}'+side+r'\d{1,10}',opt)
                    and opt.startswith('US.'+token+expiry[2:].replace('-','')+side)
                    and row.get('stock_owner')==code and row.get('strike_time')==expiry
                    and row.get('lot_size')==100 and type(strike) in (int,float) and math.isfinite(strike) and strike>0):
                    choices.append((opt,strike))
        result['option']='No matching chain entry for sampling; check the expiration and quote rights'
        # Pick a near-midpoint strike only to test availability. No model or rating.
        ret,ack=ctx.subscribe([code],[sdk.SubType.ORDER_BOOK],subscribe_push=False)
        mid=None
        if ret==sdk.RET_OK:
            wait(.7)
            ret,book=ctx.get_order_book(code,num=1)
            result['stock']=check_book(book,code,now()) if ret==sdk.RET_OK else 'Stock book unavailable'
            if ret==sdk.RET_OK and result['stock'].startswith(('Top of book present','Recent offset-aware','Futu receipt clock')):
                mid=(book['Bid'][0][0]+book['Ask'][0][0])/2
        else: result['stock']='Stock book subscription unavailable; check quote rights or quota in OpenD'
        if choices:
            opt,_=min(choices,key=lambda x:(abs(x[1]-mid),x[0])) if mid is not None else sorted(choices)[len(choices)//2]
            result['option_code']=opt
            ret,ack=ctx.subscribe([opt],[sdk.SubType.ORDER_BOOK],subscribe_push=False)
            if ret==sdk.RET_OK:
                wait(.7)
                ret,book=ctx.get_order_book(opt,num=1)
                result['option']=check_book(book,opt,now()) if ret==sdk.RET_OK else 'Option book unavailable'
            else: result['option']='Option book subscription unavailable; check U.S. OPRA quote rights or quota in OpenD'
        return result
    finally:
        ctx.close()


def validated(payload):
    from scanner import iso_date, mapping, need
    payload=mapping(payload)
    symbols=payload.get('symbols')
    need(isinstance(symbols,list) and len(symbols)==1 and isinstance(symbols[0],str) and re.fullmatch(r'[A-Z]{1,6}',symbols[0]),'Enter one U.S. equity or ETF ticker for the OpenD check')
    expiry=iso_date(payload['expiry'])
    need(0 <= (expiry-datetime.now(UTC).date()).days <= 14,'Select an expiration within the next 14 calendar days for the check')
    return symbols[0],expiry.isoformat(),'C' if payload.get('portfolio',{}).get('position') else 'P'


def probe(payload):
    token,expiry,side=validated(payload)
    try:
        with socket.create_connection((HOST,PORT),timeout=1): pass
    except OSError:
        raise ValueError('OpenD is not reachable at 127.0.0.1:11111. Open and sign in to Futu OpenD on this same computer; keep its API address local.') from None
    try:
        proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),token,expiry,side],
                            capture_output=True,text=True,timeout=24,encoding='utf-8',errors='replace')
    except subprocess.TimeoutExpired:
        raise ValueError('OpenD check timed out. Confirm the GUI says it is connected to the quote server.') from None
    lines=[x[len(MARKER):] for x in proc.stdout.splitlines() if x.startswith(MARKER)]
    if len(lines)!=1: raise ValueError('OpenD worker did not return a diagnostic')
    result=json.loads(lines[0]);
    if result.get('error'): raise ValueError(result['error'])
    return result


if __name__=='__main__':
    try:
        import futu
    except ImportError:
        out={'error':'Install the Futu SDK with python -m pip install -r requirements-futu.txt'}
    else:
        try: out=inspect(*sys.argv[1:],sdk=futu)
        except Exception: out={'error':'The Futu quote diagnostics failed. Check OpenD connection and your installed SDK version.'}
    print(MARKER+json.dumps(out))
