"""Wheel Lab v2 market data layer.

Yahoo Finance is the primary source; Nasdaq's public option-chain endpoint is
available as an independent cross-check.  Everything returned here is
normalized into the dataclasses defined in ``CONTRACT.md``.

Assumptions and hard limits, stated once here:

* **Money is float USD per share.**  The 100-share multiplier is never applied
  in this module.
* **All datetimes are timezone-aware UTC.**  Expiries are ``datetime.date``.
  Yahoo publishes expiry epochs as midnight UTC of the expiry day, so the UTC
  date of the epoch *is* the expiry date; no timezone conversion is required
  and none is performed.
* **Yahoo option quotes are delayed** (15 minutes for US equities, reported per
  symbol as ``exchangeDataDelayedBy``).  Every :class:`ChainSnapshot` carries
  ``source``, ``delay_minutes`` and a non-empty ``warnings`` tuple saying so.
  This app must never present delayed data as live.
* **Only standard 100-share deliverables are kept.**  Contracts whose
  ``contractSize`` is not ``"REGULAR"`` are dropped.
* **Nothing is fabricated.**  A field a provider cannot supply is ``None``.
  ``0.0`` for ``OptionQuote.bid`` means "there is no bid", per the contract.
* **The disk cache never serves stale data to hide a failure.**  An expired
  entry is a miss; a failed live fetch raises rather than silently degrading
  to an old cached value.
* **A partially built object is never returned.**  Missing underlying quote,
  truncated chain, mismatched expiry or empty result all raise.

The module deliberately avoids ``zoneinfo`` so that it imports on any of the
Python interpreters installed on this machine.  Session/expiry knowledge comes
from the already-installed ``exchange-calendars`` package; if that package is
not importable the calendar helpers return ``None`` (unknown) and callers
degrade by recording a warning rather than hand-rolling a calendar.
"""

from __future__ import annotations

import hashlib
import http.cookiejar
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = [
    "MarketDataError",
    "DataUnavailable",
    "RateLimited",
    "SourceUnreachable",
    "OptionQuote",
    "ChainSnapshot",
    "Bars",
    "Quote",
    "Fundamentals",
    "MarketData",
    "default_market_data",
    "nasdaq_chain",
    "is_trading_session",
    "sessions_between",
]

LOGGER = logging.getLogger(__name__)

UTC = timezone.utc

# ---------------------------------------------------------------------------
# Transport configuration
# ---------------------------------------------------------------------------

#: A realistic browser UA is mandatory; Yahoo answers 401/429 without one.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
ACCEPT_JSON = "application/json,text/plain,*/*"
DEFAULT_TIMEOUT = 20.0
#: Bounded retries with a fixed (deterministic) backoff ladder.
MAX_RETRIES = 3
BACKOFF_SECONDS: tuple[float, ...] = (1.0, 2.0, 4.0)

YAHOO_COOKIE_URL = "https://fc.yahoo.com/"
YAHOO_CRUMB_URL = "https://query2.finance.yahoo.com/v1/test/getcrumb"
YAHOO_OPTIONS_URL = "https://query2.finance.yahoo.com/v7/finance/options/{symbol}"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
YAHOO_SUMMARY_URL = "https://query2.finance.yahoo.com/v10/finance/quoteSummary/{symbol}"
NASDAQ_CHAIN_URL = "https://api.nasdaq.com/api/quote/{symbol}/option-chain"

FUNDAMENTAL_MODULES = (
    "financialData",
    "defaultKeyStatistics",
    "earnings",
    "calendarEvents",
    "recommendationTrend",
    "insiderTransactions",
    "assetProfile",
    "summaryDetail",
)
QUOTE_MODULES = ("price", "summaryDetail")

#: Yahoo refuses 5m bars older than 60 days.  We ask for 59 to stay clear of
#: the boundary once the request end is snapped to the end of the UTC day.
INTRADAY_MAX_DAYS = 59

#: Default cache TTLs in seconds.  ``ttl_seconds`` (constructor) governs quotes
#: and chains; bars and fundamentals get longer, fixed lifetimes.
TTL_DAILY_BARS = 3600
TTL_INTRADAY_BARS = 900
TTL_FUNDAMENTALS = 86400
TTL_NASDAQ = 300

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".cache"

_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-^]{0,11}$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MarketDataError(Exception):
    """Base class for every error raised by this module."""


class DataUnavailable(MarketDataError):
    """A source had nothing for this request, or we are not entitled to it."""


class RateLimited(MarketDataError):
    """HTTP 429 or provider throttling; back off and retry later."""


class SourceUnreachable(MarketDataError):
    """Transport failure (DNS, TLS, timeout, 5xx) after bounded retries.

    Not part of ``CONTRACT.md``.  It is an addition, not a substitution: it is
    raised only where the contract would otherwise force a misleading
    ``DataUnavailable`` (which means "the source has no data", and would make a
    network outage look like an empty chain).
    """


# ---------------------------------------------------------------------------
# Contract dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptionQuote:
    symbol: str  # underlying, uppercase
    expiry: date
    kind: str  # 'C' or 'P'
    strike: float  # USD per share
    bid: float  # USD per share; 0.0 means no bid
    ask: float  # USD per share
    last: float | None
    volume: int | None
    open_interest: int | None
    implied_vol: float | None  # annualized decimal, provider-supplied
    in_the_money: bool | None
    contract_symbol: str  # provider's contract id, e.g. AAPL261211C00120000
    source: str  # e.g. 'yahoo', 'nasdaq'
    bid_size: int | None = None  # contracts at the bid
    quote_asof: datetime | None = None  # older of the bid and ask event times, UTC
    standard_deliverable: bool | None = None  # independently verified 100 shares
    quote_latest_asof: datetime | None = None  # newer of the bid and ask event times, UTC


@dataclass(frozen=True)
class ChainSnapshot:
    symbol: str
    expiry: date
    asof: datetime  # UTC timestamp of the UNDERLYING quote
    spot: float  # underlying mid/last price, USD
    calls: tuple[OptionQuote, ...]
    puts: tuple[OptionQuote, ...]
    source: str
    delay_minutes: int | None  # 15 for delayed feeds, None if unknown
    warnings: tuple[str, ...]  # human-readable caveats, never empty if degraded
    live_verified: bool = False  # entitled consolidated live stock and option quotes
    latest_asof: datetime | None = None  # newer underlying bid/ask event time


@dataclass(frozen=True)
class Bars:
    symbol: str
    interval: str  # '1d' or '5m'
    timestamps: tuple[datetime, ...]  # UTC, ascending
    open: tuple[float | None, ...]
    high: tuple[float | None, ...]
    low: tuple[float | None, ...]
    close: tuple[float, ...]
    volume: tuple[float | None, ...]
    adjusted: bool  # split/dividend adjusted
    source: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Quote:
    symbol: str
    asof: datetime  # UTC
    last: float
    bid: float | None
    ask: float | None
    prev_close: float | None
    market_state: str | None  # 'REGULAR','POST','CLOSED',...
    source: str


@dataclass(frozen=True)
class Fundamentals:
    symbol: str
    asof: date | None
    sector: str | None
    industry: str | None
    market_cap: float | None
    # profitability / quality
    return_on_equity: float | None
    return_on_assets: float | None
    profit_margin: float | None
    operating_margin: float | None
    gross_margin: float | None
    # leverage / balance sheet
    debt_to_equity: float | None
    current_ratio: float | None
    quick_ratio: float | None
    total_cash: float | None
    total_debt: float | None
    free_cash_flow: float | None
    # valuation
    trailing_pe: float | None
    forward_pe: float | None
    price_to_book: float | None
    price_to_sales: float | None
    enterprise_to_ebitda: float | None
    # growth
    revenue_growth: float | None
    earnings_growth: float | None
    # risk / market
    beta: float | None
    short_percent_of_float: float | None
    dividend_yield: float | None
    payout_ratio: float | None
    # calendar — these are load-bearing for weekly options
    next_earnings: datetime | None  # UTC, next scheduled earnings
    earnings_is_estimate: bool | None
    ex_dividend: date | None
    dividend_rate: float | None  # annual USD per share
    # analyst
    recommendation_mean: float | None  # 1=strong buy .. 5=sell
    number_of_analysts: int | None
    target_mean_price: float | None
    source: str


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _now_epoch() -> float:
    """Wall clock in epoch seconds.  Indirection exists so tests can freeze it."""
    return time.time()


def _norm_symbol(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ValueError(f"symbol must be a string, got {type(symbol).__name__}")
    sym = symbol.strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise ValueError(f"invalid symbol {symbol!r}")
    return sym


def _raw(node: Any) -> Any:
    """Unwrap Yahoo's ``{"raw": ..., "fmt": ...}`` envelope.

    Yahoo returns an empty dict for absent values; that becomes ``None``.
    """
    if isinstance(node, Mapping):
        if "raw" in node:
            return node["raw"]
        if not node:
            return None
        return None
    return node


def _to_float(value: Any) -> float | None:
    """Parse a provider number into a finite float, or ``None``.

    Accepts Yahoo's numeric JSON and Nasdaq's string fields, including
    thousands separators and a leading ``$``.  The literal ``"--"`` and empty
    strings mean "not supplied" and map to ``None``.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "").replace("$", "").strip()
        if not text or text in {"--", "-", "N/A", "n/a", "NA"}:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _to_int(value: Any) -> int | None:
    number = _to_float(value)
    if number is None:
        return None
    return int(number)


def _to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _utc_from_epoch(value: Any) -> datetime | None:
    seconds = _to_float(value)
    if seconds is None:
        return None
    try:
        return datetime.fromtimestamp(seconds, UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _date_from_epoch(value: Any) -> date | None:
    moment = _utc_from_epoch(value)
    return None if moment is None else moment.date()


def _epoch_for_date(day: date) -> int:
    """Midnight UTC of ``day`` — the form Yahoo uses for expiry epochs."""
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())


def _end_of_utc_day(now: float | None = None) -> int:
    """Epoch of the end of the current UTC day.

    Bar requests are snapped to this so the cache key is stable for a whole
    day instead of changing on every call.
    """
    current = _now_epoch() if now is None else now
    day_start = int(current // 86400) * 86400
    return day_start + 86400


# ---------------------------------------------------------------------------
# Trading calendar (exchange-calendars, never hand-rolled)
# ---------------------------------------------------------------------------

_CALENDAR: Any = None
_CALENDAR_UNAVAILABLE = False


def _xnys_calendar() -> Any:
    """Return the XNYS calendar, or ``None`` if the package is unavailable."""
    global _CALENDAR, _CALENDAR_UNAVAILABLE
    if _CALENDAR is None and not _CALENDAR_UNAVAILABLE:
        try:
            from exchange_calendars import get_calendar  # local import: optional

            _CALENDAR = get_calendar("XNYS")
        except Exception as exc:  # pragma: no cover - depends on environment
            _CALENDAR_UNAVAILABLE = True
            LOGGER.warning(
                "exchange-calendars unavailable (%s); session checks degrade to "
                "'unknown' and are reported as such",
                exc,
            )
    return _CALENDAR


def is_trading_session(day: date) -> bool | None:
    """Is ``day`` an XNYS session?  ``None`` when the calendar is unavailable."""
    calendar = _xnys_calendar()
    if calendar is None:
        return None
    try:
        return bool(calendar.is_session(day))
    except Exception:  # pragma: no cover - defensive
        return None


def sessions_between(start: date, end: date) -> int | None:
    """Number of XNYS sessions in ``(start, end]``; ``None`` if unknown."""
    calendar = _xnys_calendar()
    if calendar is None:
        return None
    try:
        if end <= start:
            return 0
        return len(calendar.sessions_in_range(start, end)) - 1
    except Exception:  # pragma: no cover - defensive
        return None


# ---------------------------------------------------------------------------
# HTTP transport
# ---------------------------------------------------------------------------


def _http_get(
    url: str,
    *,
    opener: Any = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[int, bytes]:
    """One GET.  Returns ``(status, body)`` and never raises on HTTP status.

    Tests patch this function; it is the single network chokepoint.
    """
    request_headers = {"User-Agent": USER_AGENT, "Accept": ACCEPT_JSON}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, headers=request_headers)
    open_with = opener.open if opener is not None else urllib.request.urlopen
    try:
        with open_with(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:  # pragma: no cover - defensive
            body = b""
        return int(exc.code), body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SourceUnreachable(f"GET {url} failed: {exc}") from exc


def _parse_json(body: bytes, url: str) -> Any:
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise DataUnavailable(f"Yahoo returned a non-JSON body for {url}: {exc}") from exc


def _embedded_error(payload: Any) -> Mapping[str, Any] | None:
    """Find Yahoo's ``error`` object, if the payload carries one."""
    if not isinstance(payload, Mapping):
        return None
    for root in ("finance", "chart", "quoteSummary", "optionChain"):
        node = payload.get(root)
        if isinstance(node, Mapping) and node.get("error"):
            error = node["error"]
            if isinstance(error, Mapping):
                return error
    return None


class _YahooSession:
    """Cookie + crumb lifecycle and bounded retries for Yahoo endpoints."""

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = MAX_RETRIES,
        backoff: Sequence[float] = BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff = tuple(backoff)
        self._sleep = sleep
        self._jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self._jar)
        )
        self._crumb: str | None = None

    # -- crumb ------------------------------------------------------------

    @property
    def crumb(self) -> str:
        if self._crumb is None:
            self._acquire_crumb()
        assert self._crumb is not None
        return self._crumb

    def invalidate_crumb(self) -> None:
        self._crumb = None

    def _acquire_crumb(self) -> None:
        """Fetch a fresh cookie + crumb pair.

        ``fc.yahoo.com`` answers HTTP 404 while setting the ``A3`` cookie; that
        404 is expected and is not an error.  The crumb endpoint itself can
        answer 406/429 transiently, so acquisition is retried on the same
        bounded backoff ladder as everything else.
        """
        last_status: int | None = None
        last_body = b""
        for attempt in range(self._max_retries + 1):
            _http_get(
                YAHOO_COOKIE_URL,
                opener=self._opener,
                headers={"Accept": "text/html,application/xhtml+xml,*/*"},
                timeout=self._timeout,
            )
            if not any(cookie.name == "A3" for cookie in self._jar):
                LOGGER.debug("fc.yahoo.com did not set an A3 cookie")
            status, body = _http_get(
                YAHOO_CRUMB_URL, opener=self._opener, timeout=self._timeout
            )
            last_status, last_body = status, body
            if status == 200:
                crumb = body.decode("utf-8", "replace").strip()
                if crumb and len(crumb) <= 32 and not set(crumb) & set(" \n\r\t{}"):
                    self._crumb = crumb
                    LOGGER.debug("acquired Yahoo crumb")
                    return
                LOGGER.warning("Yahoo crumb response was not a crumb: %r", crumb[:40])
            elif status == 429:
                LOGGER.warning("Yahoo throttled crumb acquisition (HTTP 429)")
            if attempt < self._max_retries:
                delay = self._backoff[min(attempt, len(self._backoff) - 1)]
                LOGGER.info("retrying crumb acquisition in %.1fs", delay)
                self._sleep(delay)
        if last_status == 429:
            raise RateLimited("Yahoo throttled crumb acquisition (HTTP 429)")
        raise SourceUnreachable(
            f"could not acquire a Yahoo crumb (last status {last_status}, "
            f"body {last_body[:120]!r})"
        )

    # -- requests ---------------------------------------------------------

    def _build_url(
        self, base: str, params: Mapping[str, Any] | None, needs_crumb: bool
    ) -> str:
        query = dict(params or {})
        if needs_crumb:
            query["crumb"] = self.crumb
        if not query:
            return base
        return f"{base}?{urllib.parse.urlencode(query)}"

    def get_json(
        self,
        base: str,
        params: Mapping[str, Any] | None = None,
        *,
        needs_crumb: bool = True,
    ) -> Any:
        """GET ``base`` and return parsed JSON.

        On HTTP 401/403 (or an embedded ``Unauthorized``) the crumb is
        re-acquired exactly once before the call fails.  On HTTP 429 the call
        backs off and retries, then raises :class:`RateLimited`.
        """
        refreshed = False
        attempt = 0
        while True:
            url = self._build_url(base, params, needs_crumb)
            status, body = _http_get(url, opener=self._opener, timeout=self._timeout)
            LOGGER.debug("GET %s -> %s", url, status)

            if status in (401, 403):
                if needs_crumb and not refreshed:
                    refreshed = True
                    LOGGER.info("Yahoo rejected the crumb (HTTP %s); re-acquiring", status)
                    self._acquire_crumb()
                    continue
                raise DataUnavailable(
                    f"Yahoo refused {base} with HTTP {status} (not entitled or bad crumb)"
                )

            if status == 429:
                if attempt >= self._max_retries:
                    raise RateLimited(f"Yahoo throttled {base} (HTTP 429)")
                delay = self._backoff[min(attempt, len(self._backoff) - 1)]
                attempt += 1
                LOGGER.warning(
                    "Yahoo throttled %s (HTTP 429); retry %s in %.1fs",
                    base,
                    attempt,
                    delay,
                )
                self._sleep(delay)
                continue

            if status >= 500:
                if attempt >= self._max_retries:
                    raise SourceUnreachable(f"Yahoo returned HTTP {status} for {base}")
                delay = self._backoff[min(attempt, len(self._backoff) - 1)]
                attempt += 1
                LOGGER.warning(
                    "Yahoo returned HTTP %s for %s; retry %s in %.1fs",
                    status,
                    base,
                    attempt,
                    delay,
                )
                self._sleep(delay)
                continue

            if status == 404:
                raise DataUnavailable(f"Yahoo has no data for {base} (HTTP 404)")
            if status != 200:
                raise DataUnavailable(f"Yahoo returned HTTP {status} for {base}")

            payload = _parse_json(body, base)
            error = _embedded_error(payload)
            if error:
                code = error.get("code")
                description = error.get("description")
                if code == "Unauthorized" and needs_crumb and not refreshed:
                    refreshed = True
                    LOGGER.info("Yahoo reported an invalid crumb; re-acquiring")
                    self._acquire_crumb()
                    continue
                raise DataUnavailable(f"Yahoo error for {base}: {code}: {description}")
            return payload


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


class _DiskCache:
    """TTL cache of plain JSON documents, one file per request URL.

    Each file is ``{"url", "fetched_at", "ttl_seconds", "payload"}`` so a run
    can be inspected afterwards with any JSON viewer.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.directory / f"{digest}.json"

    def get(self, key: str) -> Any | None:
        path = self.path_for(key)
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            LOGGER.warning("ignoring unreadable cache entry %s: %s", path, exc)
            return None
        if not isinstance(document, Mapping) or document.get("url") != key:
            LOGGER.warning("ignoring cache entry with mismatched key: %s", path)
            return None
        fetched_at = _to_float(document.get("fetched_at"))
        ttl = _to_float(document.get("ttl_seconds"))
        if fetched_at is None or ttl is None:
            return None
        age = _now_epoch() - fetched_at
        if age < 0:
            LOGGER.warning("cache entry %s is dated in the future; ignoring", path)
            return None
        if age >= ttl:
            LOGGER.debug("cache entry %s expired (age %.0fs)", path, age)
            return None
        return document.get("payload")

    def put(self, key: str, payload: Any, ttl_seconds: int) -> None:
        document = {
            "url": key,
            "fetched_at": _now_epoch(),
            "ttl_seconds": ttl_seconds,
            "payload": payload,
        }
        path = self.path_for(key)
        tmp = path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(document), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:  # cache failures must never break a fetch
            LOGGER.warning("could not write cache entry %s: %s", path, exc)

    def clear(self) -> None:
        for path in self.directory.glob("*.json"):
            try:
                path.unlink()
            except OSError as exc:  # pragma: no cover - defensive
                LOGGER.warning("could not delete cache entry %s: %s", path, exc)


# ---------------------------------------------------------------------------
# Normalization: Yahoo options
# ---------------------------------------------------------------------------


def _spot_from_quote(quote: Mapping[str, Any]) -> tuple[float, datetime, list[str]]:
    """Return ``(spot, asof, warnings)`` from an options-chain quote block.

    Spot is the bid/ask midpoint only while the market is in ``REGULAR``
    trading; outside regular hours the midpoint is a pre/post-market book and
    the last regular-session price is used instead, with a warning.
    """
    warnings: list[str] = []
    asof = _utc_from_epoch(quote.get("regularMarketTime"))
    if asof is None:
        raise DataUnavailable("Yahoo underlying quote carries no timestamp")
    last = _to_float(quote.get("regularMarketPrice"))
    bid = _to_float(quote.get("bid"))
    ask = _to_float(quote.get("ask"))
    state = quote.get("marketState")
    if state != "REGULAR" and isinstance(state, str):
        warnings.append(
            f"underlying market_state={state}; spot is the last regular-session "
            "price, not a live tradable quote"
        )
    if state == "REGULAR" and bid and ask and 0 < bid <= ask:
        return (bid + ask) / 2.0, asof, warnings
    if last is None or last <= 0:
        raise DataUnavailable("Yahoo underlying quote carries no usable price")
    return last, asof, warnings


def _normalize_yahoo_contract(
    raw: Any,
    *,
    symbol: str,
    expiry: date,
    kind: str,
    source: str,
) -> tuple[OptionQuote | None, str | None, str | None]:
    """Normalize one Yahoo contract.

    Returns ``(quote, drop_reason, flag)``.  ``quote`` is ``None`` when the
    contract must be dropped; ``flag`` is a human-readable caveat for a
    contract that is kept but degraded.
    """
    if not isinstance(raw, Mapping):
        return None, "malformed row", None

    contract_size = raw.get("contractSize")
    if contract_size != "REGULAR":
        return None, f"non-standard contract size {contract_size!r}", None

    contract_symbol = raw.get("contractSymbol")
    if not isinstance(contract_symbol, str) or not contract_symbol:
        return None, "missing contract symbol", None

    row_expiry = _date_from_epoch(raw.get("expiration"))
    if row_expiry != expiry:
        return None, f"contract expiry {row_expiry} does not match {expiry}", None

    strike = _to_float(raw.get("strike"))
    if strike is None or strike <= 0:
        return None, "missing or non-positive strike", None

    ask = _to_float(raw.get("ask"))
    if ask is None or ask <= 0:
        return None, "no ask", None

    bid = _to_float(raw.get("bid"))
    if bid is None:
        bid = 0.0
    if bid < 0:
        return None, "negative bid", None
    if bid > ask:
        return None, f"crossed quote (bid {bid} > ask {ask})", None

    flag: str | None = None
    if bid == 0.0:
        flag = "no bid"

    last = _to_float(raw.get("lastPrice"))
    if last is not None and last <= 0:
        last = None

    implied_vol = _to_float(raw.get("impliedVolatility"))
    if implied_vol is not None and implied_vol <= 0:
        implied_vol = None

    volume = _to_int(raw.get("volume")) if "volume" in raw else None
    open_interest = _to_int(raw.get("openInterest")) if "openInterest" in raw else None

    quote = OptionQuote(
        symbol=symbol,
        expiry=expiry,
        kind=kind,
        strike=strike,
        bid=bid,
        ask=ask,
        last=last,
        volume=volume,
        open_interest=open_interest,
        implied_vol=implied_vol,
        in_the_money=_to_bool(raw.get("inTheMoney")),
        contract_symbol=contract_symbol,
        source=source,
    )
    return quote, None, flag


def _normalize_yahoo_side(
    rows: Any,
    *,
    symbol: str,
    expiry: date,
    kind: str,
    source: str,
    tally: dict[str, int],
) -> tuple[OptionQuote, ...]:
    if not isinstance(rows, list):
        raise DataUnavailable(f"Yahoo returned no {kind} list for {symbol} {expiry}")
    kept: list[OptionQuote] = []
    for raw in rows:
        quote, drop_reason, flag = _normalize_yahoo_contract(
            raw, symbol=symbol, expiry=expiry, kind=kind, source=source
        )
        if quote is None:
            tally["dropped"] += 1
            LOGGER.debug("dropped %s %s %s: %s", symbol, expiry, kind, drop_reason)
            continue
        if flag == "no bid":
            tally["no_bid"] += 1
        if quote.implied_vol is None:
            tally["no_iv"] += 1
        kept.append(quote)
    kept.sort(key=lambda q: q.strike)
    return tuple(kept)


# ---------------------------------------------------------------------------
# Normalization: Yahoo bars and fundamentals
# ---------------------------------------------------------------------------


def _bars_from_chart(
    payload: Any, symbol: str, interval: str, *, want_adjusted: bool
) -> Bars:
    chart = payload.get("chart") if isinstance(payload, Mapping) else None
    results = chart.get("result") if isinstance(chart, Mapping) else None
    if not results:
        raise DataUnavailable(f"Yahoo returned no chart result for {symbol}")
    result = results[0]
    timestamps = result.get("timestamp")
    indicators = result.get("indicators") or {}
    quote_block = indicators.get("quote")
    if not timestamps or not quote_block:
        raise DataUnavailable(f"Yahoo chart for {symbol} has no bars")
    quote = quote_block[0]
    adjclose_block = indicators.get("adjclose")
    adjclose = adjclose_block[0].get("adjclose") if adjclose_block else None

    lengths = {len(timestamps)}
    for field in ("open", "high", "low", "close", "volume"):
        series = quote.get(field)
        if not isinstance(series, list):
            raise DataUnavailable(f"Yahoo chart for {symbol} is missing {field}")
        lengths.add(len(series))
    if adjclose is not None:
        lengths.add(len(adjclose))
    if len(lengths) != 1:
        raise DataUnavailable(f"Yahoo chart for {symbol} has ragged series {lengths}")

    adjusted = bool(want_adjusted and adjclose is not None)
    if want_adjusted and adjclose is None:
        LOGGER.warning(
            "Yahoo returned no adjusted close for %s; bars are unadjusted", symbol
        )

    rows: list[tuple[datetime, float, float, float, float, float]] = []
    skipped = 0
    for index, epoch in enumerate(timestamps):
        moment = _utc_from_epoch(epoch)
        o = _to_float(quote["open"][index])
        h = _to_float(quote["high"][index])
        l = _to_float(quote["low"][index])
        c = _to_float(quote["close"][index])
        v = _to_float(quote["volume"][index])
        if moment is None or None in (o, h, l, c):
            skipped += 1
            continue
        if adjusted:
            adj = _to_float(adjclose[index])
            if adj is None or c == 0:
                skipped += 1
                continue
            ratio = adj / c
            o, h, l, c = o * ratio, h * ratio, l * ratio, adj
        rows.append((moment, o, h, l, c, 0.0 if v is None else v))

    if skipped:
        LOGGER.warning("dropped %s incomplete %s bars for %s", skipped, interval, symbol)
    if not rows:
        raise DataUnavailable(f"Yahoo chart for {symbol} had no usable {interval} bars")
    rows.sort(key=lambda row: row[0])

    return Bars(
        symbol=symbol,
        interval=interval,
        timestamps=tuple(row[0] for row in rows),
        open=tuple(row[1] for row in rows),
        high=tuple(row[2] for row in rows),
        low=tuple(row[3] for row in rows),
        close=tuple(row[4] for row in rows),
        volume=tuple(row[5] for row in rows),
        adjusted=adjusted,
        source="yahoo",
    )


def _module(result: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    node = result.get(name)
    return node if isinstance(node, Mapping) else {}


def _field(result: Mapping[str, Any], module: str, key: str) -> Any:
    return _raw(_module(result, module).get(key))


def _number(result: Mapping[str, Any], module: str, key: str) -> float | None:
    return _to_float(_field(result, module, key))


def _first_number(
    result: Mapping[str, Any], candidates: Iterable[tuple[str, str]]
) -> float | None:
    for module, key in candidates:
        value = _number(result, module, key)
        if value is not None:
            return value
    return None


def _fundamentals_from_summary(
    result: Mapping[str, Any], symbol: str, retrieval_date: date
) -> Fundamentals:
    """Map Yahoo quoteSummary modules onto :class:`Fundamentals`.

    Two normalizations are worth stating explicitly:

    * ``debt_to_equity`` is reported by Yahoo as a *percentage* (84.286 means
      84.286%).  It is divided by 100 so the field is a plain ratio.
    * ``asof`` is the date the snapshot was retrieved.  quoteSummary exposes no
      data as-of timestamp, so anything else would be invented.
    """
    sector = _field(result, "assetProfile", "sector")
    industry = _field(result, "assetProfile", "industry")

    next_earnings: datetime | None = None
    earnings_is_estimate: bool | None = None
    earnings = _module(result, "calendarEvents").get("earnings")
    if isinstance(earnings, Mapping):
        earnings_is_estimate = _to_bool(earnings.get("isEarningsDateEstimate"))
        for entry in earnings.get("earningsDate") or []:
            moment = _utc_from_epoch(_raw(entry))
            if moment is not None and moment.date() >= retrieval_date:
                next_earnings = moment
                break
        if next_earnings is None:
            LOGGER.warning("Yahoo listed no future earnings date for %s", symbol)

    debt_to_equity = _number(result, "financialData", "debtToEquity")
    if debt_to_equity is not None:
        debt_to_equity = debt_to_equity / 100.0

    return Fundamentals(
        symbol=symbol,
        asof=retrieval_date,
        sector=sector if isinstance(sector, str) else None,
        industry=industry if isinstance(industry, str) else None,
        market_cap=_first_number(
            result, (("summaryDetail", "marketCap"), ("price", "marketCap"))
        ),
        return_on_equity=_number(result, "financialData", "returnOnEquity"),
        return_on_assets=_number(result, "financialData", "returnOnAssets"),
        profit_margin=_number(result, "financialData", "profitMargins"),
        operating_margin=_number(result, "financialData", "operatingMargins"),
        gross_margin=_number(result, "financialData", "grossMargins"),
        debt_to_equity=debt_to_equity,
        current_ratio=_number(result, "financialData", "currentRatio"),
        quick_ratio=_number(result, "financialData", "quickRatio"),
        total_cash=_number(result, "financialData", "totalCash"),
        total_debt=_number(result, "financialData", "totalDebt"),
        free_cash_flow=_number(result, "financialData", "freeCashflow"),
        trailing_pe=_number(result, "summaryDetail", "trailingPE"),
        forward_pe=_first_number(
            result, (("summaryDetail", "forwardPE"), ("defaultKeyStatistics", "forwardPE"))
        ),
        price_to_book=_number(result, "defaultKeyStatistics", "priceToBook"),
        price_to_sales=_number(result, "summaryDetail", "priceToSalesTrailing12Months"),
        enterprise_to_ebitda=_number(result, "defaultKeyStatistics", "enterpriseToEbitda"),
        revenue_growth=_number(result, "financialData", "revenueGrowth"),
        earnings_growth=_number(result, "financialData", "earningsGrowth"),
        beta=_first_number(
            result, (("defaultKeyStatistics", "beta"), ("summaryDetail", "beta"))
        ),
        short_percent_of_float=_number(result, "defaultKeyStatistics", "shortPercentOfFloat"),
        dividend_yield=_number(result, "summaryDetail", "dividendYield"),
        payout_ratio=_number(result, "summaryDetail", "payoutRatio"),
        next_earnings=next_earnings,
        earnings_is_estimate=earnings_is_estimate,
        ex_dividend=_date_from_epoch(_field(result, "calendarEvents", "exDividendDate")),
        dividend_rate=_number(result, "summaryDetail", "dividendRate"),
        recommendation_mean=_number(result, "financialData", "recommendationMean"),
        number_of_analysts=_to_int(_field(result, "financialData", "numberOfAnalystOpinions")),
        target_mean_price=_number(result, "financialData", "targetMeanPrice"),
        source="yahoo",
    )


# ---------------------------------------------------------------------------
# MarketData
# ---------------------------------------------------------------------------


class MarketData:
    """Read-only market data backed by Yahoo Finance, with a JSON disk cache.

    ``ttl_seconds`` governs quotes and option chains.  Daily bars, intraday
    bars and fundamentals use their own longer TTLs (module constants).

    Set :attr:`force_refresh` to ``True`` to bypass cache reads for subsequent
    calls; fetched responses are still written to the cache.
    """

    def __init__(self, cache_dir: str | Path | None = None, ttl_seconds: int = 300) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.ttl_seconds = int(ttl_seconds)
        self.force_refresh = False
        self._cache = _DiskCache(self.cache_dir)
        self._session = _YahooSession()

    # -- plumbing ---------------------------------------------------------

    def clear_cache(self) -> None:
        """Delete every cached response."""
        self._cache.clear()

    def _cached(
        self, cache_key: str, ttl_seconds: int, fetch: Callable[[], Any]
    ) -> Any:
        if not self.force_refresh:
            cached = self._cache.get(cache_key)
            if cached is not None:
                LOGGER.debug("cache hit for %s", cache_key)
                return cached
        payload = fetch()
        self._cache.put(cache_key, payload, ttl_seconds)
        return payload

    def _options_payload(self, symbol: str, expiry: date | None) -> Any:
        base = YAHOO_OPTIONS_URL.format(symbol=symbol)
        params: dict[str, Any] = {}
        if expiry is not None:
            params["date"] = _epoch_for_date(expiry)
        cache_key = base if not params else f"{base}?{urllib.parse.urlencode(params)}"
        return self._cached(
            cache_key,
            self.ttl_seconds,
            lambda: self._session.get_json(base, params, needs_crumb=True),
        )

    @staticmethod
    def _chain_result(payload: Any, symbol: str) -> Mapping[str, Any]:
        chain = payload.get("optionChain") if isinstance(payload, Mapping) else None
        results = chain.get("result") if isinstance(chain, Mapping) else None
        if not results:
            raise DataUnavailable(f"Yahoo returned no option chain for {symbol}")
        result = results[0]
        if not isinstance(result, Mapping):
            raise DataUnavailable(f"Yahoo returned a malformed chain for {symbol}")
        return result

    # -- public API -------------------------------------------------------

    def quote(self, symbol: str) -> Quote:
        """Underlying quote.  Yahoo's stock quote, not an option quote."""
        sym = _norm_symbol(symbol)
        base = YAHOO_SUMMARY_URL.format(symbol=sym)
        params = {"modules": ",".join(QUOTE_MODULES)}
        cache_key = f"{base}?{urllib.parse.urlencode(params)}"
        payload = self._cached(
            cache_key,
            self.ttl_seconds,
            lambda: self._session.get_json(base, params, needs_crumb=True),
        )
        summary = payload.get("quoteSummary", {}).get("result")
        if not summary:
            raise DataUnavailable(f"Yahoo returned no quote for {sym}")
        result = summary[0]

        last = _first_number(result, (("price", "regularMarketPrice"),))
        asof = _utc_from_epoch(_field(result, "price", "regularMarketTime"))
        if last is None or last <= 0 or asof is None:
            raise DataUnavailable(f"Yahoo quote for {sym} is incomplete")
        state = _field(result, "price", "marketState")
        return Quote(
            symbol=sym,
            asof=asof,
            last=last,
            bid=_number(result, "summaryDetail", "bid"),
            ask=_number(result, "summaryDetail", "ask"),
            prev_close=_number(result, "price", "regularMarketPreviousClose"),
            market_state=state if isinstance(state, str) else None,
            source="yahoo",
        )

    def expirations(self, symbol: str) -> list[date]:
        """Every expiry Yahoo lists for ``symbol``, ascending."""
        sym = _norm_symbol(symbol)
        result = self._chain_result(self._options_payload(sym, None), sym)
        epochs = result.get("expirationDates")
        if not isinstance(epochs, list) or not epochs:
            raise DataUnavailable(f"Yahoo listed no expirations for {sym}")
        days = sorted({_date_from_epoch(epoch) for epoch in epochs} - {None})
        if not days:
            raise DataUnavailable(f"Yahoo listed no usable expirations for {sym}")
        return days  # type: ignore[return-value]

    def chain(self, symbol: str, expiry: date) -> ChainSnapshot:
        """Normalized option chain for one expiry.

        Raises rather than returning a chain whose expiry differs from the one
        requested, whose underlying quote is missing, or that has no usable
        contracts on either side.
        """
        sym = _norm_symbol(symbol)
        if not isinstance(expiry, date) or isinstance(expiry, datetime):
            raise ValueError("expiry must be a datetime.date")
        result = self._chain_result(self._options_payload(sym, expiry), sym)

        quote_block = result.get("quote")
        if not isinstance(quote_block, Mapping):
            raise DataUnavailable(f"Yahoo chain for {sym} has no underlying quote")
        spot, asof, warnings = _spot_from_quote(quote_block)

        options = result.get("options")
        if not isinstance(options, list) or not options or not isinstance(options[0], Mapping):
            raise DataUnavailable(f"Yahoo returned no contracts for {sym} {expiry}")
        block = options[0]
        returned = _date_from_epoch(block.get("expirationDate"))
        if returned != expiry:
            raise DataUnavailable(
                f"Yahoo returned expiry {returned} for {sym}, not the requested {expiry}"
            )

        delay = _to_int(quote_block.get("exchangeDataDelayedBy"))
        if delay is None:
            warnings.append("provider did not state the option quote delay; treat as delayed")
        elif delay > 0:
            warnings.append(
                f"Yahoo Finance option quotes are delayed {delay} minutes; this is "
                "not live data"
            )
        else:
            warnings.append("Yahoo reported no delay for this symbol's quotes")

        tally = {"dropped": 0, "no_bid": 0, "no_iv": 0}
        calls = _normalize_yahoo_side(
            block.get("calls"), symbol=sym, expiry=expiry, kind="C", source="yahoo", tally=tally
        )
        puts = _normalize_yahoo_side(
            block.get("puts"), symbol=sym, expiry=expiry, kind="P", source="yahoo", tally=tally
        )
        if not calls and not puts:
            raise DataUnavailable(
                f"no usable {sym} {expiry} contracts after filtering "
                f"({tally['dropped']} dropped)"
            )

        if tally["dropped"]:
            warnings.append(
                f"{tally['dropped']} contracts dropped (non-standard size, no ask, "
                "crossed or malformed quote)"
            )
        if tally["no_bid"]:
            warnings.append(f"{tally['no_bid']} contracts have no bid (bid=0.0)")
        if tally["no_iv"]:
            warnings.append(f"{tally['no_iv']} contracts have no provider implied volatility")

        session = is_trading_session(expiry)
        if session is False:
            warnings.append(f"{expiry} is not an XNYS trading session")

        return ChainSnapshot(
            symbol=sym,
            expiry=expiry,
            asof=asof,
            spot=spot,
            calls=calls,
            puts=puts,
            source="yahoo",
            delay_minutes=delay,
            warnings=tuple(warnings),
        )

    def _bars(self, symbol: str, lookback_days: int, interval: str, ttl: int) -> Bars:
        sym = _norm_symbol(symbol)
        if lookback_days <= 0:
            raise ValueError("lookback_days must be positive")
        if interval == "5m" and lookback_days > INTRADAY_MAX_DAYS:
            LOGGER.warning(
                "Yahoo serves 5m bars for at most 60 days; clamping %s to %s days",
                lookback_days,
                INTRADAY_MAX_DAYS,
            )
            lookback_days = INTRADAY_MAX_DAYS
        period2 = _end_of_utc_day()
        period1 = period2 - int(lookback_days) * 86400
        base = YAHOO_CHART_URL.format(symbol=sym)
        params = {"period1": period1, "period2": period2, "interval": interval}
        cache_key = f"{base}?{urllib.parse.urlencode(params)}"
        payload = self._cached(
            cache_key,
            ttl,
            lambda: self._session.get_json(base, params, needs_crumb=False),
        )
        return _bars_from_chart(payload, sym, interval, want_adjusted=interval == "1d")

    def daily_bars(self, symbol: str, lookback_days: int = 800) -> Bars:
        """Daily bars, split/dividend adjusted via Yahoo's ``adjclose``.

        OHLC are scaled by ``adjclose/close`` so the whole bar stays
        internally consistent; ``adjusted`` is ``True`` only when Yahoo
        actually supplied an adjusted close.
        """
        return self._bars(symbol, lookback_days, "1d", TTL_DAILY_BARS)

    def intraday_bars(self, symbol: str, lookback_days: int = 60) -> Bars:
        """5-minute bars.  Yahoo caps 5m history at 60 days and serves no
        adjusted close for it, so ``adjusted`` is ``False``."""
        return self._bars(symbol, lookback_days, "5m", TTL_INTRADAY_BARS)

    def fundamentals(self, symbol: str) -> Fundamentals:
        """Fundamental snapshot from Yahoo quoteSummary."""
        sym = _norm_symbol(symbol)
        base = YAHOO_SUMMARY_URL.format(symbol=sym)
        params = {"modules": ",".join(FUNDAMENTAL_MODULES)}
        cache_key = f"{base}?{urllib.parse.urlencode(params)}"
        payload = self._cached(
            cache_key,
            TTL_FUNDAMENTALS,
            lambda: self._session.get_json(base, params, needs_crumb=True),
        )
        summary = payload.get("quoteSummary", {}).get("result")
        if not summary:
            raise DataUnavailable(f"Yahoo returned no fundamentals for {sym}")
        return _fundamentals_from_summary(
            summary[0], sym, datetime.fromtimestamp(_now_epoch(), UTC).date()
        )

    def nasdaq_chain(self, symbol: str, expiry: date) -> tuple[OptionQuote, ...]:
        """Nasdaq cross-check chain; see :func:`nasdaq_chain`."""
        return nasdaq_chain(
            symbol,
            expiry,
            cache_dir=self.cache_dir,
            ttl_seconds=TTL_NASDAQ,
            force_refresh=self.force_refresh,
        )


def default_market_data() -> MarketData:
    """A :class:`MarketData` using the default cache directory."""
    return MarketData()


# ---------------------------------------------------------------------------
# Nasdaq cross-check
# ---------------------------------------------------------------------------

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _occ_symbol(symbol: str, expiry: date, kind: str, strike: float) -> str:
    return (
        f"{symbol}{expiry.year % 100:02d}{expiry.month:02d}{expiry.day:02d}"
        f"{kind}{int(round(strike * 1000)):08d}"
    )


def _nasdaq_contract_symbol(drill_down: Any, fallback: str) -> str:
    """Nasdaq's ``drillDownURL`` ends in ``aapl--261214c00270000``."""
    if isinstance(drill_down, str) and drill_down:
        segment = drill_down.rsplit("/", 1)[-1]
        cleaned = segment.replace("--", "").upper()
        if cleaned:
            return cleaned
    return fallback


def _nasdaq_expiry_matches(label: Any, expiry: date) -> bool:
    """Nasdaq prints ``"Dec 14"`` with no year; match month/day only."""
    if not isinstance(label, str):
        return False
    parts = label.replace(",", " ").split()
    if len(parts) < 2:
        return False
    month = _MONTHS.get(parts[0][:3].lower())
    day = _to_int(parts[1])
    if month is None or day is None:
        return False
    return month == expiry.month and day == expiry.day


def _nasdaq_side(
    row: Mapping[str, Any],
    prefix: str,
    *,
    symbol: str,
    expiry: date,
    kind: str,
    strike: float,
) -> OptionQuote | None:
    """Build one side of a Nasdaq row, or ``None`` if it is not usable.

    ``"--"`` means "not supplied".  A missing bid becomes ``0.0`` (the
    contract's "no bid"), a missing ask drops the contract, and a crossed
    quote drops it too.
    """
    ask = _to_float(row.get(f"{prefix}_Ask"))
    if ask is None or ask <= 0:
        return None
    bid = _to_float(row.get(f"{prefix}_Bid"))
    bid = 0.0 if bid is None else bid
    if bid < 0 or bid > ask:
        return None
    last = _to_float(row.get(f"{prefix}_Last"))
    if last is not None and last <= 0:
        last = None
    volume = _to_int(row.get(f"{prefix}_Volume"))
    open_interest = _to_int(row.get(f"{prefix}_Openinterest"))
    fallback = _occ_symbol(symbol, expiry, kind, strike)
    return OptionQuote(
        symbol=symbol,
        expiry=expiry,
        kind=kind,
        strike=strike,
        bid=bid,
        ask=ask,
        last=last,
        volume=volume,
        open_interest=open_interest,
        implied_vol=None,  # Nasdaq supplies no IV and no greeks
        in_the_money=None,
        contract_symbol=_nasdaq_contract_symbol(row.get("drillDownURL"), fallback),
        source="nasdaq",
    )


def nasdaq_chain(
    symbol: str,
    expiry: date,
    *,
    cache_dir: str | Path | None = None,
    ttl_seconds: int = TTL_NASDAQ,
    force_refresh: bool = False,
) -> tuple[OptionQuote, ...]:
    """Nasdaq option chain for one expiry, normalized to :class:`OptionQuote`.

    Intended as an independent bid/ask cross-check against Yahoo.  Nasdaq
    supplies no implied volatility and no greeks, so those fields are ``None``
    and the caller must not infer them.  Raises :class:`DataUnavailable` if the
    response is truncated or has no usable rows.
    """
    sym = _norm_symbol(symbol)
    if not isinstance(expiry, date) or isinstance(expiry, datetime):
        raise ValueError("expiry must be a datetime.date")
    base = NASDAQ_CHAIN_URL.format(symbol=sym)
    params = {
        "assetclass": "stocks",
        "fromdate": expiry.isoformat(),
        "todate": expiry.isoformat(),
        "limit": 200,
    }
    cache_key = f"{base}?{urllib.parse.urlencode(params)}"
    cache = _DiskCache(cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR)

    def fetch() -> Any:
        url = f"{base}?{urllib.parse.urlencode(params)}"
        status, body = _http_get(
            url,
            headers={"Accept": "application/json", "Referer": "https://www.nasdaq.com/"},
        )
        if status == 429:
            raise RateLimited(f"Nasdaq throttled {base} (HTTP 429)")
        if status >= 500:
            raise SourceUnreachable(f"Nasdaq returned HTTP {status} for {base}")
        if status != 200:
            raise DataUnavailable(f"Nasdaq returned HTTP {status} for {base}")
        return _parse_json(body, base)

    payload = None if force_refresh else cache.get(cache_key)
    if payload is None:
        payload = fetch()
        cache.put(cache_key, payload, ttl_seconds)

    data = payload.get("data") if isinstance(payload, Mapping) else None
    table = data.get("table") if isinstance(data, Mapping) else None
    rows = table.get("rows") if isinstance(table, Mapping) else None
    if not isinstance(rows, list):
        raise DataUnavailable(f"Nasdaq returned no option chain for {sym}")

    total = _to_int(data.get("totalRecord"))
    limit = params["limit"]
    if total is not None and total > limit:
        raise DataUnavailable(
            f"Nasdaq chain for {sym} {expiry} needs {total} rows, over the {limit} "
            "row limit; refusing a truncated chain"
        )

    quotes: list[OptionQuote] = []
    skipped_header = 0
    mismatched = 0
    unusable = 0
    for row in rows:
        if not isinstance(row, Mapping):
            unusable += 1
            continue
        # Group-header row: a label in `expirygroup` and a null strike.
        if row.get("strike") is None or row.get("expirygroup"):
            skipped_header += 1
            continue
        strike = _to_float(row.get("strike"))
        if strike is None or strike <= 0:
            unusable += 1
            continue
        if not _nasdaq_expiry_matches(row.get("expiryDate"), expiry):
            mismatched += 1
            continue
        for prefix, kind in (("c", "C"), ("p", "P")):
            quote = _nasdaq_side(
                row, prefix, symbol=sym, expiry=expiry, kind=kind, strike=strike
            )
            if quote is None:
                unusable += 1
            else:
                quotes.append(quote)

    if skipped_header:
        LOGGER.debug("skipped %s Nasdaq group-header rows", skipped_header)
    if mismatched:
        LOGGER.warning("skipped %s Nasdaq rows for a different expiry", mismatched)
    if not quotes:
        raise DataUnavailable(f"Nasdaq returned no usable contracts for {sym} {expiry}")
    quotes.sort(key=lambda q: (q.kind, q.strike))
    return tuple(quotes)


# ---------------------------------------------------------------------------
# Self-test CLI
# ---------------------------------------------------------------------------


def _format_money(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.2f}"


def _main(argv: Sequence[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m data.feeds", description=__doc__)
    parser.add_argument("symbol", help="underlying ticker, e.g. AAPL")
    parser.add_argument("--expiry", help="YYYY-MM-DD; defaults to the nearest expiry")
    parser.add_argument(
        "--nasdaq", action="store_true", help="also cross-check bid/ask against Nasdaq"
    )
    parser.add_argument("--refresh", action="store_true", help="bypass the disk cache")
    args = parser.parse_args(list(argv))

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    market = default_market_data()
    market.force_refresh = args.refresh

    quote = market.quote(args.symbol)
    print(f"{quote.symbol}  last {_format_money(quote.last)}  "
          f"bid {_format_money(quote.bid)}  ask {_format_money(quote.ask)}  "
          f"state {quote.market_state}  asof {quote.asof.isoformat()}  [{quote.source}]")

    expirations = market.expirations(args.symbol)
    today = datetime.now(UTC).date()
    print(f"\nexpirations: {len(expirations)} listed")
    for day in expirations[:6]:
        sessions = sessions_between(today, day)
        print(f"  {day}  +{(day - today).days}d"
              f"  sessions={sessions if sessions is not None else 'unknown'}")

    expiry = date.fromisoformat(args.expiry) if args.expiry else expirations[0]
    chain = market.chain(args.symbol, expiry)
    print(f"\nchain {chain.symbol} {chain.expiry}  spot {_format_money(chain.spot)}  "
          f"asof {chain.asof.isoformat()}  delay {chain.delay_minutes}m  "
          f"source {chain.source}")
    print(f"  calls {len(chain.calls)}  puts {len(chain.puts)}")

    for label, side in (("puts", chain.puts), ("calls", chain.calls)):
        near = sorted(side, key=lambda q: abs(q.strike - chain.spot))[:5]
        print(f"  {label} nearest strikes:")
        for q in near:
            print(
                f"    {q.kind} {q.strike:>8,.2f}  bid {_format_money(q.bid):>8}  "
                f"ask {_format_money(q.ask):>8}  iv "
                f"{'n/a' if q.implied_vol is None else format(q.implied_vol, '.3f')}  "
                f"oi {q.open_interest}  {q.contract_symbol}"
            )

    no_bid = sum(1 for q in chain.calls + chain.puts if q.bid == 0.0)
    crossed = sum(1 for q in chain.calls + chain.puts if q.bid > q.ask)
    no_iv = sum(1 for q in chain.calls + chain.puts if q.implied_vol is None)
    print(f"\nquote sanity: no_bid={no_bid} crossed={crossed} no_iv={no_iv}")

    print("warnings:")
    for warning in chain.warnings:
        print(f"  - {warning}")

    if args.nasdaq:
        try:
            nasdaq = market.nasdaq_chain(args.symbol, expiry)
        except MarketDataError as exc:
            print(f"\nnasdaq cross-check failed: {exc}")
        else:
            by_key = {(q.kind, q.strike): q for q in nasdaq}
            disagreements = 0
            compared = 0
            for q in chain.calls + chain.puts:
                other = by_key.get((q.kind, q.strike))
                if other is None:
                    continue
                compared += 1
                if abs(q.bid - other.bid) > 0.05 or abs(q.ask - other.ask) > 0.05:
                    disagreements += 1
            print(f"\nnasdaq: {len(nasdaq)} contracts, compared {compared}, "
                  f"{disagreements} bid/ask disagreements > $0.05")
    return 0


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    raise SystemExit(_main(__import__("sys").argv[1:]))
