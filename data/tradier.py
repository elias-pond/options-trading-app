"""Read-only Tradier production market-data adapter.

The API token is read from the server process environment and never cached.
Tradier documents consolidated real-time stock and option quotes for its
production Brokerage API. Quote timestamps still require freshness checks.
Contract physical deliverables require separate verification.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, time, timezone
import json
import math
import os
import re
from zoneinfo import ZoneInfo
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from data.feeds import Bars, ChainSnapshot, DataUnavailable, OptionQuote

SOURCE = "Tradier production"
_BASE = "https://api.tradier.com/v1/markets/"
_MARKET_PATHS = frozenset({"quotes", "history", "options/expirations", "options/chains"})
_SYMBOL = re.compile(r"^[A-Z]{1,6}$")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(request, timeout):
    return build_opener(_NoRedirect()).open(request, timeout=timeout)


class TradierUnavailable(DataUnavailable):
    def __init__(self, message: str, code: str = "TRADIER_DATA_UNAVAILABLE"):
        super().__init__(message)
        self.code = code
        self.public_message = message


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    return float(value)


def _integer(value):
    number = _number(value)
    if number is None or not number.is_integer() or number < 0:
        return None
    return int(number)


def _timestamp(value):
    number = _number(value)
    if number is None or number <= 0:
        return None
    if number >= 100_000_000_000:
        number /= 1000
    try:
        return datetime.fromtimestamp(number, timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def _quote_time(row):
    bid_time, ask_time = _timestamp(row.get("bid_date")), _timestamp(row.get("ask_date"))
    return min(bid_time, ask_time) if bid_time and ask_time else None


def _quote_latest_time(row):
    bid_time, ask_time = _timestamp(row.get("bid_date")), _timestamp(row.get("ask_date"))
    return max(bid_time, ask_time) if bid_time and ask_time else None


def _rows(container, key):
    if not isinstance(container, dict):
        return []
    rows = container.get(key)
    if isinstance(rows, dict):
        return [rows]
    return rows if isinstance(rows, list) else []


class TradierMarketData:
    source = SOURCE

    def __init__(self, *, token=None, opener=_open):
        self._token = token if token is not None else os.environ.get("TRADIER_API_TOKEN")
        self._opener = opener

    def _get(self, path, params):
        if path not in _MARKET_PATHS:
            raise ValueError("Tradier request is outside the read-only market-data allowlist.")
        if not self._token:
            raise TradierUnavailable("Set TRADIER_API_TOKEN in the terminal before starting Optionism.ai.", "TRADIER_TOKEN_MISSING")
        request = Request(_BASE + path + "?" + urlencode(params), headers={
            "Authorization": "Bearer " + self._token, "Accept": "application/json"})
        try:
            with self._opener(request, timeout=10) as response:
                body = response.read(5_000_001)
            if len(body) > 5_000_000:
                raise TradierUnavailable("Tradier returned an oversized response.")
            data = json.loads(body)
        except HTTPError as exc:
            if exc.code in (401, 403):
                raise TradierUnavailable("Tradier rejected the token or market-data access.", "TRADIER_AUTH_FAILED") from None
            raise TradierUnavailable(f"Tradier returned HTTP {exc.code}.") from None
        except (URLError, TimeoutError, OSError, ValueError, UnicodeError):
            raise TradierUnavailable("Tradier could not be reached or returned invalid data.") from None
        if not isinstance(data, dict) or "errors" in data:
            raise TradierUnavailable("Tradier returned an error or invalid response.")
        return data

    @staticmethod
    def _symbol(symbol):
        if not isinstance(symbol, str) or not _SYMBOL.fullmatch(symbol.strip().upper()):
            raise ValueError("Enter a valid U.S. stock or ETF symbol.")
        return symbol.strip().upper()

    def expirations(self, symbol):
        symbol = self._symbol(symbol)
        data = self._get("options/expirations", {"symbol": symbol})
        container = data.get("expirations")
        raw = container.get("date") if isinstance(container, dict) else None
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list):
            raise TradierUnavailable("Tradier returned no listed expirations for this symbol.")
        try:
            dates = sorted({date.fromisoformat(value) for value in raw})
        except (TypeError, ValueError):
            raise TradierUnavailable("Tradier returned invalid expiration dates.") from None
        if not dates:
            raise TradierUnavailable("Tradier returned no listed expirations for this symbol.")
        return dates

    def chain(self, symbol, expiry):
        symbol = self._symbol(symbol)
        if type(expiry) is not date:
            raise ValueError("Choose a listed expiration.")
        stock_data = self._get("quotes", {"symbols": symbol})
        stocks = _rows(stock_data.get("quotes"), "quote")
        if len(stocks) != 1 or not isinstance(stocks[0], dict) or stocks[0].get("symbol") != symbol:
            raise TradierUnavailable("Tradier returned no matching underlying quote.")
        stock = stocks[0]
        bid, ask = _number(stock.get("bid")), _number(stock.get("ask"))
        stock_asof = _quote_time(stock)
        if bid is None or ask is None or not 0 < bid <= ask or stock_asof is None:
            raise TradierUnavailable("Tradier returned an incomplete underlying bid or ask quote.")
        data = self._get("options/chains", {"symbol": symbol, "expiration": expiry.isoformat(), "greeks": "true"})
        rows = _rows(data.get("options"), "option")
        if not rows:
            raise TradierUnavailable("Tradier returned no contracts for this expiration.")
        calls, puts = [], []
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise TradierUnavailable("Tradier returned an invalid option chain.")
            kind = {"call": "C", "put": "P"}.get(row.get("option_type"))
            contract = row.get("symbol")
            strike = _number(row.get("strike"))
            pattern = re.escape(symbol) + r"\d*" + f"{expiry:%y%m%d}{kind}" + r"\d{8}"
            if (kind is None or not isinstance(contract, str)
                    or not re.fullmatch(pattern, contract)
                    or row.get("underlying") != symbol or row.get("expiration_date") != expiry.isoformat()
                    or strike is None or strike <= 0 or int(contract[-8:]) != round(strike * 1000)
                    or contract in seen):
                raise TradierUnavailable("Tradier returned inconsistent option contract details.")
            seen.add(contract)
            bid, ask = _number(row.get("bid")), _number(row.get("ask"))
            greeks = row.get("greeks") if isinstance(row.get("greeks"), dict) else {}
            quote = OptionQuote(
                symbol=symbol, expiry=expiry, kind=kind, strike=strike,
                bid=bid if bid is not None else float("nan"),
                ask=ask if ask is not None else float("nan"), last=_number(row.get("last")),
                volume=_integer(row.get("volume")), open_interest=_integer(row.get("open_interest")),
                implied_vol=_number(greeks.get("mid_iv")), in_the_money=None,
                contract_symbol=contract, source=SOURCE, bid_size=_integer(row.get("bidsize")),
                quote_asof=_quote_time(row), standard_deliverable=None,
                quote_latest_asof=_quote_latest_time(row),
            )
            (calls if kind == "C" else puts).append(quote)
        return ChainSnapshot(symbol=symbol, expiry=expiry, asof=stock_asof, spot=(_number(stock["bid"]) + _number(stock["ask"])) / 2,
                             calls=tuple(calls), puts=tuple(puts), source=SOURCE,
                             delay_minutes=0, live_verified=True,
                             latest_asof=_quote_latest_time(stock),
                             warnings=("Tradier production data is documented as real-time; quote timestamps must be checked. Contract deliverables require verification.",))

    def daily_bars(self, symbol):
        symbol = self._symbol(symbol)
        end = datetime.now(timezone.utc).date()
        data = self._get("history", {"symbol": symbol, "interval": "daily",
                                     "start": (end - timedelta(days=550)).isoformat(),
                                     "end": end.isoformat()})
        rows = _rows(data.get("history"), "day")
        parsed = []
        for row in rows:
            if not isinstance(row, dict):
                raise TradierUnavailable("Tradier returned invalid daily history.")
            try:
                day = date.fromisoformat(row["date"])
                values = [_number(row.get(key)) for key in ("open", "high", "low", "close", "volume")]
                if any(value is None or value < 0 for value in values) or min(values[:4]) <= 0:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise TradierUnavailable("Tradier returned invalid daily history.") from None
            timestamp = datetime.combine(day, time(16), ZoneInfo("America/New_York")).astimezone(timezone.utc)
            parsed.append((timestamp, *values))
        parsed.sort(key=lambda item: item[0])
        if not parsed or len({row[0] for row in parsed}) != len(parsed):
            raise TradierUnavailable("Tradier daily history is empty or contains duplicate dates.")
        return Bars(symbol=symbol, interval="1d", timestamps=tuple(row[0] for row in parsed),
                    open=tuple(row[1] for row in parsed), high=tuple(row[2] for row in parsed),
                    low=tuple(row[3] for row in parsed), close=tuple(row[4] for row in parsed),
                    volume=tuple(row[5] for row in parsed), adjusted=False, source=SOURCE)

    def fundamentals(self, symbol):
        self._symbol(symbol)
        raise TradierUnavailable("A verified earnings and dividend calendar is unavailable.")


def connection_status():
    try:
        TradierMarketData().expirations("AAPL")
    except TradierUnavailable as exc:
        return {"status": "error", "code": exc.code, "message": exc.public_message, "source": SOURCE}
    return {"status": "ok", "message": "Tradier connection works. Live quote rights remain unverified.", "source": SOURCE}
