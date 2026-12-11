"""Quote-only Tradier implementation of the ranker's MarketFeed protocol."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
import math
import re
from time import monotonic, sleep
from types import MappingProxyType
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from zoneinfo import ZoneInfo

from data.feeds import Bars
from data.tradier import _integer, _number, _rows, _timestamp
from ranker_types import Chain, Contract, FeedUnavailable, ticker


UTC = timezone.utc
ET = ZoneInfo("America/New_York")
_ORIGINS = MappingProxyType({"production": "https://api.tradier.com", "sandbox": "https://sandbox.tradier.com"})
_ENDPOINTS = MappingProxyType({
    "clock": frozenset(),
    "quotes": frozenset({"symbols", "greeks"}),
    "history": frozenset({"symbol", "interval", "start", "end"}),
    "options/expirations": frozenset({"symbol", "includeAllRoots"}),
    "options/chains": frozenset({"symbol", "expiration", "greeks"}),
})
_MAX_RESPONSE_BYTES = 8_000_000
_MAX_RETRY_WAIT = 12.0
_QUOTE_AGE = 120
_CLOCK_CACHE = 8.0
_OSI = re.compile(r"([A-Z][A-Z0-9.\-]*)([0-9]{6})([CP])([0-9]{8})\Z")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(request, *, timeout):
    # Keep credentialed requests on the two HTTPS origins, including on systems
    # with an automatically discovered proxy.
    return build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout)


class _Unauthorized(FeedUnavailable):
    pass


def _now():
    return datetime.now(UTC)


def _symbol(value):
    if not isinstance(value, str):
        raise ValueError("Enter a valid U.S. stock or ETF symbol.")
    return ticker(value.replace("/", "."))


def _same_symbol(left, right):
    return isinstance(left, str) and left.replace("/", ".").replace("-", ".") == right.replace("-", ".")


def _as_date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _side_time(bid_time, ask_time):
    return min(bid_time, ask_time) if bid_time is not None and ask_time is not None else None


def _fresh(bid_time, ask_time, now):
    return all(stamp is not None and 0 <= (now - stamp).total_seconds() <= _QUOTE_AGE
               for stamp in (bid_time, ask_time))


def _mid(bid, ask):
    return (bid + ask) / 2 if bid is not None and ask is not None and 0 < bid <= ask else None


def _daily_prices(row):
    opening, high, low, close = (_number(row.get(field)) for field in ("open", "high", "low", "close"))
    if close is None or close <= 0:
        return None
    opening = opening if opening is not None and opening > 0 else None
    observed = (opening, close) if opening is not None else (close,)
    if high is None or high < max(observed):
        high = None
    if low is None or not 0 < low <= min(observed):
        low = None
    return opening, high, low, close, _integer(row.get("volume"))


def _retry_seconds(headers, now):
    if headers is None:
        return 0.0
    wait = 0.0
    retry_after = headers.get("Retry-After")
    if retry_after is not None:
        try:
            wait = max(wait, float(retry_after))
        except (TypeError, ValueError):
            try:
                stamp = parsedate_to_datetime(retry_after)
                if stamp.tzinfo is not None:
                    wait = max(wait, (stamp - now).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    expiry = headers.get("X-Ratelimit-Expiry")
    try:
        stamp = _timestamp(float(expiry))
        if stamp is not None:
            wait = max(wait, (stamp - now).total_seconds())
    except (TypeError, ValueError, OverflowError):
        pass
    return wait if math.isfinite(wait) else _MAX_RETRY_WAIT + 1


@dataclass(frozen=True)
class MarketClock:
    state: str
    timestamp: datetime | None

    def regular_session(self, now):
        local = now.astimezone(ET)
        return self.state == "open" and local.weekday() < 5 and time(9, 30) <= local.time() < time(16)


class TradierFeed:
    """Read stocks, bars and contracts from one detected Tradier environment."""

    def __init__(self, token, *, opener=_open, now=_now, monotonic=monotonic, sleep=sleep,
                 risk_free_rate=0.0, dividend_yield=0.0):
        if not isinstance(token, str) or not token.strip():
            raise FeedUnavailable("Set TRADIER_TOKEN in the ranker's local .env file.")
        self._token = token.strip()
        if not re.fullmatch(r"[!-~]+", self._token):
            raise FeedUnavailable("TRADIER_TOKEN must contain a single valid token.")
        if not all(math.isfinite(value) for value in (risk_free_rate, dividend_yield)):
            raise ValueError("The model rate and dividend yield must be finite.")
        self._open = opener
        self._now = now
        self._monotonic = monotonic
        self._sleep = sleep
        self._next_request = {environment: 0.0 for environment in _ORIGINS}
        self._environment = None
        self._clock = None
        self._clock_read_at = None
        self._rate = risk_free_rate
        self._dividend = dividend_yield

    def _request(self, environment, endpoint, params=None):
        if environment not in _ORIGINS or endpoint not in _ENDPOINTS:
            raise ValueError("Tradier destination is outside the market-data allowlist.")
        params = {} if params is None else params
        if set(params) - _ENDPOINTS[endpoint]:
            raise ValueError("Tradier request includes an unsupported market-data parameter.")
        url = f"{_ORIGINS[environment]}/v1/markets/{endpoint}"
        if params:
            url = f"{url}?{urlencode(params)}"
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        spacing = 0.55 if environment == "production" else 1.1
        for attempt in range(3):
            wait = self._next_request[environment] - self._monotonic()
            if wait > _MAX_RETRY_WAIT:
                raise FeedUnavailable(f"Tradier rate limit. Retry after {math.ceil(wait)} seconds.")
            if wait > 0:
                self._sleep(wait)
            self._next_request[environment] = self._monotonic() + spacing
            try:
                request = Request(url, headers=headers, method="GET")
                with self._open(request, timeout=10) as response:
                    if hasattr(response, "geturl") and response.geturl() != url:
                        raise FeedUnavailable("Tradier attempted an unexpected redirect.")
                    response_headers = getattr(response, "headers", None)
                    body = response.read(_MAX_RESPONSE_BYTES + 1)
                if len(body) > _MAX_RESPONSE_BYTES:
                    raise FeedUnavailable("Tradier returned an oversized market-data response.")
                if response_headers is not None and response_headers.get("X-Ratelimit-Available") == "0":
                    self._defer(environment, _retry_seconds(response_headers, self._now()))
                data = json.loads(body)
                if not isinstance(data, dict) or "errors" in data or "fault" in data:
                    raise FeedUnavailable("Tradier returned an invalid market-data response.")
                return data
            except HTTPError as exc:
                if exc.code == 401:
                    raise _Unauthorized("Tradier did not accept the token for this environment.") from None
                if exc.code == 403:
                    raise FeedUnavailable("Tradier did not permit this market-data request.") from None
                quota_body = exc.read(1024) if exc.code == 400 else b""
                quota = exc.code == 429 or b"Quota Violation" in quota_body
                if quota or exc.code in (500, 502, 503, 504):
                    delay = max(2 ** attempt, _retry_seconds(exc.headers, self._now()))
                    if quota and delay == 2 ** attempt:
                        # A quota body can carry a reset even when headers were omitted.
                        expires = re.search(rb"Expires\s+([0-9]{10,13})", quota_body)
                        reset = _timestamp(int(expires[1])) if expires else None
                        if reset is not None:
                            delay = max(delay, (reset - self._now()).total_seconds())
                    self._defer(environment, delay)
                    if attempt < 2 and delay <= _MAX_RETRY_WAIT:
                        continue
                    if quota:
                        raise FeedUnavailable(f"Tradier rate limit. Retry after {math.ceil(delay)} seconds.") from None
                raise FeedUnavailable(f"Tradier market data returned HTTP {exc.code}.") from None
            except (URLError, TimeoutError, OSError):
                if attempt == 2:
                    raise FeedUnavailable("Could not connect to Tradier market data.") from None
                self._defer(environment, 2 ** attempt)
            except (ValueError, UnicodeError):
                raise FeedUnavailable("Tradier returned unreadable market data.") from None
        raise FeedUnavailable("Could not complete the Tradier market-data request.")

    def _defer(self, environment, seconds):
        self._next_request[environment] = max(self._next_request[environment], self._monotonic() + seconds)

    def _read_clock(self, environment):
        data = self._request(environment, "clock").get("clock")
        if not isinstance(data, dict) or data.get("state") not in {"open", "closed", "premarket", "postmarket"}:
            raise FeedUnavailable("Tradier returned an unrecognized market-clock state.")
        self._clock = MarketClock(data["state"], _timestamp(data.get("timestamp")))
        self._clock_read_at = self._monotonic()
        return self._clock

    def credentials(self):
        """Find the environment with a market-clock GET and retain its clock."""
        if self._environment is None:
            for environment in _ORIGINS:
                try:
                    self._read_clock(environment)
                except _Unauthorized:
                    continue
                self._environment = environment
                break
            else:
                raise FeedUnavailable("Tradier rejected the token in production and sandbox. Check the token in Tradier API Settings.")
        return self._environment

    def market_clock(self):
        environment = self.credentials()
        if self._monotonic() - self._clock_read_at >= _CLOCK_CACHE:
            return self._read_clock(environment)
        return self._clock

    def stock_quote(self, symbol):
        symbol = _symbol(symbol)
        rows = _rows(self._request(self.credentials(), "quotes", {"symbols": symbol.replace(".", "/")}).get("quotes"), "quote")
        if len(rows) != 1 or not isinstance(rows[0], dict) or not _same_symbol(rows[0].get("symbol"), symbol):
            raise FeedUnavailable("Tradier returned no matching stock quote.")
        if rows[0].get("type") not in (None, "stock", "etf"):
            raise FeedUnavailable("Tradier identifies this underlying as something other than a stock or ETF.")
        return rows[0]

    def expirations(self, symbol):
        symbol = _symbol(symbol)
        data = self._request(self.credentials(), "options/expirations", {
            "symbol": symbol.replace(".", "/"), "includeAllRoots": "false",
        }).get("expirations")
        if data in (None, "null"):
            return ()
        if not isinstance(data, dict):
            raise FeedUnavailable("Tradier returned invalid expiration data.")
        raw = data.get("date")
        if isinstance(raw, str):
            raw = [raw]
        if raw is None:
            raw = [row.get("date") for row in _rows(data, "expiration") if isinstance(row, dict)]
        if not isinstance(raw, list) or any(_as_date(value) is None for value in raw):
            raise FeedUnavailable("Tradier returned invalid expiration dates.")
        return tuple(sorted({_as_date(value) for value in raw}))

    def _options(self, symbol, expiry, source):
        data = self._request(self.credentials(), "options/chains", {
            "symbol": symbol.replace(".", "/"), "expiration": expiry.isoformat(), "greeks": "false",
        })
        contracts = []
        for row in _rows(data.get("options"), "option"):
            contract = self._contract(row, symbol, expiry, source)
            if contract is not None:
                contracts.append(contract)
        if len({contract.code for contract in contracts}) != len(contracts):
            raise FeedUnavailable("Tradier returned duplicate option records.")
        return contracts

    @staticmethod
    def _contract(row, symbol, expiry, source):
        if not isinstance(row, dict):
            return None
        code = row.get("symbol")
        match = _OSI.fullmatch(code) if isinstance(code, str) else None
        strike = _number(row.get("strike"))
        kind = {"put": "P", "call": "C"}.get(row.get("option_type"))
        if (match is None or kind is None or strike is None or strike <= 0
                or _as_date(row.get("expiration_date")) != expiry
                or not _same_symbol(row.get("underlying"), symbol)
                or match[2] != expiry.strftime("%y%m%d") or match[3] != kind
                or not math.isclose(int(match[4]), strike * 1000, rel_tol=0, abs_tol=0.0001)):
            return None
        size = _integer(row.get("contract_size"))
        root = row.get("root_symbol")
        standard = None
        if size is not None and isinstance(root, str) and root:
            # Tradier's size plus canonical OCC/root checks reject mini and
            # adjusted-root series. The provider has no full deliverable record.
            standard = (size == 100 and root == match[1] and _same_symbol(root, symbol)
                        and row.get("adjusted") is not True and row.get("non_standard") is not True)
        bid_time, ask_time = _timestamp(row.get("bid_date")), _timestamp(row.get("ask_date"))
        return Contract(code, expiry, kind, strike, _number(row.get("bid")), _number(row.get("ask")),
                        _integer(row.get("bidsize")), _integer(row.get("asksize")),
                        _integer(row.get("open_interest")), None, None, _side_time(bid_time, ask_time),
                        standard, source, bid_time=bid_time, ask_time=ask_time)

    def _reprice(self, contracts, spot, now):
        import numpy as np

        from quant.pricing import bsm_greeks, implied_vol, years_to_expiry

        priced = list(contracts)
        for expiry, kind in sorted({(c.expiry, c.kind) for c in contracts}):
            years = years_to_expiry(now, expiry)
            if years <= 0:
                continue
            eligible = []
            for index, contract in enumerate(contracts):
                if contract.expiry != expiry or contract.kind != kind or contract.standard is not True:
                    continue
                midpoint = _mid(contract.bid, contract.ask)
                if midpoint is not None and _fresh(contract.bid_time, contract.ask_time, now):
                    eligible.append((index, contract.strike, midpoint))
            if not eligible:
                continue
            indices, strikes, mids = zip(*eligible)
            strikes = np.asarray(strikes)
            iv = implied_vol(np.asarray(mids), spot, strikes, years, self._rate, self._dividend, kind)
            delta = bsm_greeks(spot, strikes, years, self._rate, self._dividend, iv, kind)["delta"]
            for index, vol, sensitivity in zip(indices, iv, delta):
                if math.isfinite(vol) and vol > 0 and math.isfinite(sensitivity):
                    priced[index] = replace(contracts[index], iv=float(vol), delta=float(sensitivity))
        return tuple(priced)

    def fetch(self, symbol, start, end):
        symbol = _symbol(symbol)
        if type(start) is not date or type(end) is not date or end < start or (end - start).days > 366:
            raise ValueError("Choose an expiration window of up to one year.")
        environment = self.credentials()
        source = f"Tradier {environment}"
        self.market_clock()
        stock = self.stock_quote(symbol)
        bid, ask = _number(stock.get("bid")), _number(stock.get("ask"))
        spot = _mid(bid, ask)
        bid_time, ask_time = _timestamp(stock.get("bid_date")), _timestamp(stock.get("ask_date"))
        contracts = []
        for expiry in self.expirations(symbol):
            if start <= expiry <= end:
                contracts.extend(self._options(symbol, expiry, source))
        clock = self.market_clock()
        observed = self._now()
        regular = clock.regular_session(observed)
        clock_current = _fresh(clock.timestamp, clock.timestamp, observed)
        stock_current = spot is not None and _fresh(bid_time, ask_time, observed)
        warnings = []
        if environment == "sandbox":
            warnings.append("DELAYED: Tradier sandbox quotes are delayed 15 minutes.")
        if not regular:
            warnings.append("Market closed for regular-session ranking.")
        elif not clock_current:
            warnings.append("Tradier market-clock timestamp is missing or stale.")
        if not stock_current:
            warnings.append("Stock bid and ask are missing, stale, or crossed.")

        verified = environment == "production" and regular and clock_current and stock_current
        priced = tuple(contracts)
        if verified:
            priced = self._reprice(priced, spot, observed)
            warnings.append(f"IV and delta estimated from Tradier bid/ask midpoints with BSM, "
                            f"rate {self._rate:.2%}, and dividend yield {self._dividend:.2%}. "
                            "Tradier's hourly Greeks are excluded.")
            warnings.append("Contract screening uses reported size and the standard option root. "
                            "Confirm the actual deliverable before trading.")
            if not any(c.delta is not None for c in priced):
                warnings.append("No option has a fresh two-sided quote with an estimable delta.")
                verified = False
        status = ("delayed" if environment == "sandbox" else "closed" if not regular
                  else "verified" if verified else "unverified")
        return Chain(symbol, spot, ask, _side_time(bid_time, ask_time), observed, source, status, priced,
                     warnings=tuple(warnings), stock_bid_time=bid_time, stock_ask_time=ask_time)

    def history_range(self, symbol, start, end):
        symbol = _symbol(symbol)
        if type(start) is not date or type(end) is not date or end < start:
            raise ValueError("Enter a valid daily history date range.")
        environment = self.credentials()
        data = self._request(environment, "history", {"symbol": symbol.replace(".", "/"),
            "interval": "daily", "start": start.isoformat(), "end": end.isoformat()})
        rows_by_day = {}
        conflicts = set()
        outside = invalid = 0
        for row in _rows(data.get("history"), "day"):
            day = _as_date(row.get("date")) if isinstance(row, dict) else None
            if day is not None and not start <= day <= end:
                outside += 1
                continue
            prices = _daily_prices(row) if day is not None else None
            if prices is None:
                invalid += 1
                continue
            if day in rows_by_day and rows_by_day[day] != prices:
                conflicts.add(day)
            rows_by_day[day] = prices
        ordered = [(datetime.combine(day, time(16), ET).astimezone(UTC), *prices)
                   for day, prices in sorted(rows_by_day.items()) if day not in conflicts]
        if not ordered:
            raise FeedUnavailable("Tradier returned no usable daily closing prices for the requested window.")
        warnings = []
        if outside or invalid or conflicts:
            warnings.append(f"Tradier excluded {outside} out-of-window records, {invalid} invalid closes "
                            f"or dates, and {len(conflicts)} conflicting duplicate dates.")
        partial = sum(None in row[1:4] for row in ordered)
        if partial:
            warnings.append(f"Tradier returned {partial} valid closes with incomplete open, high or low prices.")
        return Bars(symbol, "1d", *(tuple(column) for column in zip(*ordered)), False, f"Tradier {environment}",
                    warnings=tuple(warnings))

    def history(self, symbol, asof):
        if not isinstance(asof, datetime) or asof.utcoffset() is None:
            raise ValueError("asof must include a timezone.")
        end = asof.astimezone(ET).date() - timedelta(days=1)
        try:
            start = end.replace(year=end.year - 20)
        except ValueError:
            start = end.replace(year=end.year - 20, day=28)
        return self.history_range(symbol, start, end)
