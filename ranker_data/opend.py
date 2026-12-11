"""OpenD quote-only adapter. No trading context or trading methods are used.

Set OPEND_REALTIME_STOCK_AND_OPTIONS=confirmed only after verifying both US
stock and OPRA real-time API entitlements in OpenD. This is an assertion, not
provider proof. Order-book clocks lacking an explicit UTC offset or epoch are rejected.
OPEND_DELIVERABLES_FILE may name a JSON object keyed by exact option code,
with standard_100_shares=true, evidence (independent source), and checked_at
(YYYY-MM-DD, no older than 30 days). This is a user attestation.
Snapshots are preserved for audit and never used as a freshness clock. Option
deliverables cannot be verified by the snapshot multiplier, so standard=None.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

from data.feeds import Bars
from ranker_types import Chain, Contract, FeedUnavailable, ticker

UTC = timezone.utc
CACHE = Path(__file__).resolve().parent.parent / 'data' / '.cache' / 'opend'
ROOT = CACHE.parents[2]
ALLOWED = frozenset({'get_option_chain', 'get_market_snapshot', 'subscribe',
                     'get_order_book', 'unsubscribe', 'request_history_kline', 'close'})


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _rows(value):
    if hasattr(value, 'to_dict'):
        return value.to_dict('records')
    return list(value) if isinstance(value, (list, tuple)) else []


def _qualified(now):
    """Independent exact-code deliverable attestations, valid for 30 days."""
    path = os.environ.get('OPEND_DELIVERABLES_FILE')
    if not path:
        return set()
    try:
        data = json.loads((ROOT / path).read_text(encoding='utf-8'))
        result = set()
        for code, entry in data.items():
            checked = date.fromisoformat(entry['checked_at'])
            if (entry.get('standard_100_shares') is True and entry.get('evidence')
                    and 0 <= (now.date() - checked).days <= 30):
                result.add(code)
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return set()


def _clock(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value, UTC)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        d = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        return d.astimezone(UTC) if d.tzinfo and d.utcoffset() is not None else None
    except (ValueError, TypeError, OverflowError):
        return None


def _book(book, code, now):
    if not isinstance(book, dict) or book.get('code') != code:
        return None
    try:
        bid, bs = book['Bid'][0][:2]
        ask, az = book['Ask'][0][:2]
        bid, bs, ask, az = map(_num, (bid, bs, ask, az))
        times = [_clock(book.get('svr_recv_time_' + side + '_timestamp', book.get('svr_recv_time_' + side))) for side in ('bid', 'ask')]
        if (None in (bid, bs, ask, az) or bid <= 0 or ask < bid or bs <= 0 or az <= 0
                or any(t is None or not 0 <= (now - t).total_seconds() <= 30 for t in times)):
            return None
        return bid, ask, int(bs), int(az), min(times)
    except (KeyError, IndexError, TypeError):
        return None


def _unpack_order_book(query, response):
    status, message, book = query.unpack_rsp(response)
    if status != 0:
        return status, message, book
    for side, field in (('bid', 'svrRecvTimeBidTimestamp'), ('ask', 'svrRecvTimeAskTimestamp')):
        if response.s2c.HasField(field):
            book[f'svr_recv_time_{side}_timestamp'] = getattr(response.s2c, field)
    return status, message, book


def _get_timestamped_order_book(ctx, code, *, num=1):
    """Retain the epoch fields discarded by the pinned moomoo Python wrapper."""
    if not type(ctx).__module__.startswith('moomoo.'):
        return ctx.get_order_book(code, num=num)
    query = import_module('moomoo.quote.quote_query').OrderBookQuery
    processor = ctx._get_sync_query_processor(query.pack_req, lambda response: _unpack_order_book(query, response))
    status, message, book = processor(code=code, num=num, conn_id=ctx.get_sync_conn_id())
    return status, book if status == 0 else message


class OpenDFeed:
    """Reads a bounded option chain and adjusted daily bars from localhost OpenD."""
    def __init__(self):
        self._cache = CACHE

    def _connect(self):
        try:
            import moomoo as api
        except ImportError:
            try:
                import futu as api
            except ImportError as exc:
                raise FeedUnavailable('Install the moomoo or futu OpenD Python SDK.') from exc
        except OSError as exc:
            raise FeedUnavailable('The moomoo SDK could not open its Windows log directory. Start the ranker from Windows Explorer.') from exc
        try:
            return api, api.OpenQuoteContext(host='127.0.0.1', port=11111)
        except Exception as exc:
            raise FeedUnavailable('Cannot connect to local OpenD quote service.') from exc

    def _call(self, ctx, method, *args, **kwargs):
        if method not in ALLOWED:
            raise ValueError('OpenD method is not allowed')
        try:
            if method == 'get_order_book':
                result = _get_timestamped_order_book(ctx, *args, **kwargs)
            else:
                result = getattr(ctx, method)(*args, **kwargs)
        except Exception as exc:
            raise FeedUnavailable('OpenD quote request failed: ' + method) from exc
        if method == 'close':
            return None
        if not isinstance(result, tuple) or result[0] != 0:
            if method == 'get_option_chain' and isinstance(result, tuple) and len(result) >= 2:
                detail = str(result[1]).casefold()
                if any(keyword in detail for keyword in ('permission', 'entitlement', 'quote right', 'authority')):
                    raise FeedUnavailable('OpenD denied U.S. options market-data permission. Check OPRA access in the OpenD quote-permissions screen.')
            raise FeedUnavailable('OpenD denied or could not complete ' + method)
        return result[1:]

    def _save(self, record):
        try:
            self._cache.mkdir(parents=True, exist_ok=True)
            fd, path = tempfile.mkstemp(prefix='snapshot-', suffix='.tmp', dir=self._cache)
            with os.fdopen(fd, 'w', encoding='utf-8') as out:
                json.dump(_json_safe(record), out, default=str, allow_nan=False)
            os.replace(path, path[:-4] + '.json')
        except (OSError, ValueError) as exc:
            raise FeedUnavailable('Unable to save OpenD snapshot audit record.') from exc

    def fetch(self, symbol: str, start: date, end: date) -> Chain:
        symbol = ticker(symbol)
        if end < start:
            raise ValueError('Expiry end must not precede start.')
        if (end - start).days >= 300:
            raise FeedUnavailable('OpenD chain request exceeds 10 windows per 30 seconds.')
        now = datetime.now(UTC)
        record = {'symbol': symbol, 'start': start, 'end': end, 'requested_at': now,
                  'chains': [], 'snapshots': [], 'books': {}, 'error': None}
        ctx = None
        try:
            api, ctx = self._connect()
            underlying = 'US.' + symbol
            day = start
            while day <= end:
                last = min(end, day + timedelta(days=29))
                rows = _rows(self._call(ctx, 'get_option_chain', underlying,
                           start=day.isoformat(), end=last.isoformat())[0])
                record['chains'].extend(rows)
                day = last + timedelta(days=1)
                if len(record['chains']) > 10000:
                    raise FeedUnavailable('Option chain exceeds adapter safety limit.')
            codes = [underlying] + list(dict.fromkeys(str(x.get('code')) for x in record['chains'] if x.get('code')))
            for i in range(0, len(codes), 400):
                record['snapshots'].extend(_rows(self._call(ctx, 'get_market_snapshot', codes[i:i+400])[0]))
            by_code = {str(x.get('code')): x for x in record['snapshots']}
            stock = by_code.get(underlying, {})
            snapshot_spot = _num(stock.get('last_price'))
            # Book requests are deliberately bounded. Snapshot prices do not prove freshness.
            qualified = _qualified(now)
            selected = sorted(record['chains'], key=lambda row: (
                str(row.get('code')) not in qualified,
                abs((_num(row.get('strike_price')) or snapshot_spot or 0) - (snapshot_spot or 0)),
                str(row.get('code')),
            ))[:60]
            books = {}
            for code in [underlying] + [str(x['code']) for x in selected if x.get('code')]:
                try:
                    self._call(ctx, 'subscribe', [code], [api.SubType.ORDER_BOOK], subscribe_push=False)
                    raw = self._call(ctx, 'get_order_book', code, num=1)[0]
                    record['books'][code] = raw
                    books[code] = _book(raw, code, datetime.now(UTC))
                except FeedUnavailable:
                    books[code] = None
                finally:
                    try:
                        self._call(ctx, 'unsubscribe', [code], [api.SubType.ORDER_BOOK])
                    except FeedUnavailable:
                        pass
            contracts = []
            for row in record['chains']:
                code = str(row.get('code', ''))
                snap = by_code.get(code, {})
                match = re.search(r'(\d{6})([CP])(\d{8})$', code)
                try:
                    expiry = date.fromisoformat(str(row.get('strike_time', ''))[:10])
                except ValueError:
                    if not match:
                        continue
                    expiry = datetime.strptime(match.group(1), '%y%m%d').date()
                kind = str(row.get('option_type', '')).upper()
                kind = {'CALL': 'C', 'PUT': 'P', 'C': 'C', 'P': 'P'}.get(kind, match.group(2) if match else None)
                strike = _num(row.get('strike_price')) or _num(snap.get('option_strike_price'))
                if not kind or strike is None or strike <= 0:
                    continue
                b = books.get(code)
                iv = _num(snap.get('option_implied_volatility'))
                oi = _num(snap.get('option_open_interest'))
                contracts.append(Contract(code, expiry, kind, strike,
                    b[0] if b else None, b[1] if b else None, b[2] if b else None,
                    b[3] if b else None, int(oi) if oi is not None and oi >= 0 else None,
                    _num(snap.get('option_delta')), iv / 100 if iv is not None and iv > 0 else None,
                    b[4] if b else None, True if code in qualified else None, 'opend'))
            stockbook = books.get(underlying)
            spot = (stockbook[0] + stockbook[1]) / 2 if stockbook else None
            warnings = ['OpenD order-book coverage is limited to 60 contracts per ticker.']
            if not any(c.standard for c in contracts):
                warnings.append('OpenD returned no independently qualified standard deliverables.')
            if stockbook is None or not any(c.quote_time for c in contracts):
                warnings.append('Current two-sided order-book quotes with explicit clocks are unavailable.')
            if os.environ.get('OPEND_REALTIME_STOCK_AND_OPTIONS') != 'confirmed':
                warnings.append('US stock and OPRA real-time API entitlements not confirmed.')
            finish = datetime.now(UTC)
            record['observed_at'] = finish
            live = (os.environ.get('OPEND_REALTIME_STOCK_AND_OPTIONS') == 'confirmed'
                    and stockbook is not None and 0 <= (finish - stockbook[4]).total_seconds() <= 30
                    and any(c.standard and c.quote_time and 0 <= (finish - c.quote_time).total_seconds() <= 30
                            for c in contracts))
            chain = Chain(symbol, spot, stockbook[1] if stockbook else None,
                          stockbook[4] if stockbook else None, finish, 'opend', 'verified' if live else 'unverified',
                          tuple(contracts), None, tuple(warnings))
            record['normalized'] = asdict(chain)
            return chain
        except Exception as exc:
            record['error'] = type(exc).__name__ + ': ' + str(exc)
            if isinstance(exc, (FeedUnavailable, ValueError)):
                raise
            raise FeedUnavailable('OpenD data could not be normalized.') from exc
        finally:
            if ctx is not None:
                try:
                    self._call(ctx, 'close')
                except Exception:
                    pass
            self._save(record)

    def history(self, symbol: str, asof: datetime) -> Bars:
        symbol = ticker(symbol)
        if asof.tzinfo is None or asof.utcoffset() is None:
            raise ValueError('asof must include a timezone.')
        # Exclude the current US date even after close; avoids incomplete daily bars.
        end = asof.astimezone(ZoneInfo('America/New_York')).date() - timedelta(days=1)
        start = end - timedelta(days=800)
        api, ctx = self._connect()
        rows, key, seen = [], None, set()
        try:
            while True:
                result = self._call(ctx, 'request_history_kline', 'US.' + symbol,
                    start=start.isoformat(), end=end.isoformat(), ktype=api.KLType.K_DAY,
                    autype=api.AuType.QFQ, max_count=1000, page_req_key=key)
                rows.extend(_rows(result[0]))
                key = result[1] if len(result) > 1 else None
                if not key:
                    break
                if key in seen:
                    raise FeedUnavailable('OpenD returned a repeated history page.')
                seen.add(key)
            parsed = []
            for row in rows:
                day = date.fromisoformat(str(row['time_key'])[:10])
                vals = [_num(row.get(k)) for k in ('open', 'high', 'low', 'close', 'volume')]
                if day > end or any(v is None for v in vals):
                    raise FeedUnavailable('OpenD returned incomplete history.')
                parsed.append((day, vals))
            parsed.sort(key=lambda x: x[0])
            if not parsed or len({x[0] for x in parsed}) != len(parsed):
                raise FeedUnavailable('OpenD history is empty or contains duplicate days.')
            return Bars(symbol, '1d', tuple(datetime.combine(d, datetime.min.time(), UTC) for d, _ in parsed),
                        *(tuple(v[i] for _, v in parsed) for i in range(5)), True, 'opend-qfq')
        except (KeyError, ValueError, TypeError) as exc:
            raise FeedUnavailable('OpenD history contains invalid data.') from exc
        finally:
            self._call(ctx, 'close')


