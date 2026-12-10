# Wheel Lab v2 — shared interface contract

Every module in this build MUST obey this file. It exists so that separately
written modules compose without drift. If something here is wrong or
insufficient, do not silently deviate — report it back.

## Project location and scope

Project root: the root of the GitHub checkout.

This is a **new engine added alongside the existing v1 files**. Do NOT modify,
rename, delete or reformat any of these existing v1 files — they have their own
tests that must keep passing:

    scanner.py  wheel.py  massive_feed.py  free_research.py  futu_probe.py
    cboe_audit.py  demo.json  scanner.html  snapshot.html  replay.html
    test_scanner.py  test_free.py  test_live.py  test_futu.py  README.md  HANDOFF.md
    docs/  browser-tests/

New code lives only in these new packages:

    data/      market data feeds, caching, normalization
    quant/     pricing, volatility, densities, risk  (owned by lead)
    strategy/  contract selection, wheel state valuation, local v2 workbench
    research/  qualitative / fundamental analysis
    backtest/  walk-forward validation
    engine.py  orchestration  (owned by lead)

## Hard product constraints (inherited from the owner's handoff)

1. **$0 data budget.** No paid feeds, paid subscriptions, or funding transfers.
   The owner may sign in to a provider for free, entitled market data.
2. **Read-only, local.** Quote-only OpenD access is allowed. No trading API, no order placement, no Robinhood
   integration, no deployment, no exposing the loopback server beyond
   `127.0.0.1`.
3. **Never silently relax a filter.** Returning "no trade" is a valid and
   correct output. A rejected candidate must always carry a machine-readable
   reason.
4. **No unsubstantiated performance claims.** Every output must be labeled with
   its data provenance. Delayed or end-of-day data must be labeled as such.
5. **Deterministic and reproducible.** Same inputs → same outputs. No hidden
   randomness without a fixed seed.

## Units and conventions (critical — do not deviate)

- **Money: float, US dollars.** Not cents. (v1 used integer cents; v2 does not.
  Do not mix the two.)
- **Prices and strikes: float, US dollars per share.** Contract multiplier is
  always 100 and is applied explicitly at the payoff layer, never baked into a
  price.
- **Volatility: annualized decimal.** 0.32 means 32% annualized.
- **Time: timezone-aware `datetime` in UTC** everywhere. Never naive datetimes.
  Expiry dates are `datetime.date`.
- **Rate/carry: annualized decimal** (0.045 = 4.5%).
- **Symbols: uppercase `str`**, e.g. `"AAPL"`.
- **Option kind: `'C'` or `'P'`** — single uppercase character, matching v1.
- **Time to expiry (`T`): year fraction, ACT/365** from the *valuation
  timestamp* to *expiry at 16:00 ET market close*, not to midnight UTC. A
  0-DTE option at 15:30 ET is NOT T=0.

## Required data structures

```python
from dataclasses import dataclass, field
from datetime import date, datetime

@dataclass(frozen=True)
class OptionQuote:
    symbol: str                 # underlying, uppercase
    expiry: date
    kind: str                   # 'C' or 'P'
    strike: float               # USD per share
    bid: float                  # USD per share; 0.0 means no bid
    ask: float                  # USD per share
    last: float | None
    volume: int | None
    open_interest: int | None
    implied_vol: float | None   # annualized decimal, provider-supplied
    in_the_money: bool | None
    contract_symbol: str        # provider's contract id, e.g. AAPL261211C00120000
    source: str                 # e.g. 'yahoo', 'nasdaq'
    bid_size: int | None = None # contracts at the bid
    quote_asof: datetime | None = None # older bid/ask event timestamp, UTC
    standard_deliverable: bool | None = None # verified physical 100-share deliverable

@dataclass(frozen=True)
class ChainSnapshot:
    symbol: str
    expiry: date
    asof: datetime              # UTC timestamp of the UNDERLYING quote
    spot: float                 # underlying mid/last price, USD
    calls: tuple[OptionQuote, ...]
    puts: tuple[OptionQuote, ...]
    source: str
    delay_minutes: int | None   # 15 for delayed feeds, None if unknown
    warnings: tuple[str, ...]   # human-readable caveats, never empty if degraded
    live_verified: bool = False # entitled consolidated live stock and option quotes

@dataclass(frozen=True)
class Bars:
    symbol: str
    interval: str               # '1d' or '5m'
    timestamps: tuple[datetime, ...]   # UTC, ascending
    open: tuple[float, ...]
    high: tuple[float, ...]
    low: tuple[float, ...]
    close: tuple[float, ...]
    volume: tuple[float, ...]
    adjusted: bool              # split/dividend adjusted
    source: str

@dataclass(frozen=True)
class Quote:
    symbol: str
    asof: datetime              # UTC
    last: float
    bid: float | None
    ask: float | None
    prev_close: float | None
    market_state: str | None    # 'REGULAR','POST','CLOSED',...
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
    next_earnings: datetime | None       # UTC, next scheduled earnings
    earnings_is_estimate: bool | None
    ex_dividend: date | None
    dividend_rate: float | None          # annual USD per share
    # analyst
    recommendation_mean: float | None    # 1=strong buy .. 5=sell
    number_of_analysts: int | None
    target_mean_price: float | None
    source: str
```

Anything a source cannot supply must be `None` — **never a fabricated default,
never 0.0 used to mean "unknown".**

Live scans require affirmative quote coverage and a zero-minute delay. The
underlying timestamp, a last trade, and the time at which a book was fetched
cannot establish the age of the option bid or ask. A provider flag or lot size
alone does not verify a physical deliverable. Report unverified live coverage
as an error and leave rankings empty.

## Local v2 workbench

From the checkout root, install the model and OpenD client dependencies and
launch the separate v2 workbench:

```sh
python -m pip install -r requirements-v2.txt -r requirements-futu.txt
python -m strategy.workbench
```

Open http://127.0.0.1:8766/. If using Futu or Moomoo, sign in privately in
OpenD and keep it on 127.0.0.1:11111. The workbench can read listed expirations
and report quote diagnostics. Live rankings require separately verified
entitlement, quote clocks, and contract deliverables. Account inputs stay in
the browser session and are submitted only to the local process.

## Required public API — `data/feeds.py`

```python
class MarketDataError(Exception): ...
class DataUnavailable(MarketDataError): ...     # source had nothing / not entitled
class RateLimited(MarketDataError): ...         # back off and retry later

class MarketData:
    def __init__(self, cache_dir: str | Path | None = None, ttl_seconds: int = 300): ...
    def quote(self, symbol: str) -> Quote: ...
    def expirations(self, symbol: str) -> list[date]: ...
    def chain(self, symbol: str, expiry: date) -> ChainSnapshot: ...
    def daily_bars(self, symbol: str, lookback_days: int = 800) -> Bars: ...
    def intraday_bars(self, symbol: str, lookback_days: int = 60) -> Bars: ...
    def fundamentals(self, symbol: str) -> Fundamentals: ...
```

Plus a module-level helper:

```python
def default_market_data() -> MarketData: ...
```

## Error handling contract

- Raise `DataUnavailable` when a source has no data or is not entitled.
- Raise `RateLimited` on HTTP 429 or provider throttling.
- Never return a partially-populated object that looks complete. If a chain is
  truncated or an underlying quote is missing, raise.
- Never silently substitute a stale cached value for a failed live fetch without
  recording it in `warnings` / `source`.

## Testing contract

- Every new module ships with a `test_<module>.py` using stdlib `unittest`.
- Tests must run offline. Use recorded fixtures (small JSON checked into
  `data/fixtures/`), never live network calls inside unit tests.
- Tests must pass via `python -m unittest discover -s . -p "test_*.py"` run
  from the project root, alongside the existing v1 tests.

## Style

- Python 3.11+ compatible (the machine runs 3.13).
- `numpy` and `scipy` are available and encouraged for math.
- Type hints on public functions. Docstrings that state assumptions.
- No print statements in library code; use `logging`.
- Keep dependency footprint to stdlib + numpy + scipy (+ already-installed
  `exchange-calendars`).
