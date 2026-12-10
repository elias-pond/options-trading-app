"""Qualitative / fundamental analysis for weekly wheel candidates.

This module answers one question for a 1-7 day cash-secured put or covered
call: **"would a rational investor be willing to own this business at the
strike price, and what could blow up the trade this week?"**

It consumes the shapes defined in ``CONTRACT.md`` (``Fundamentals``, ``Bars``,
``ChainSnapshot``, ``OptionQuote``) and returns a frozen
:class:`QualitativeReport`.  It performs **no network I/O** and adds no
dependencies beyond stdlib + numpy.

Design rules
------------
1. **Missing data is never a number.**  Every provider field may be ``None``.
   A missing input is excluded from its composite and reported in
   ``evidence['input_availability']``; if too little is known the composite
   itself is ``None`` (unknown), *not* zero (bad).  ``NaN`` from a provider is
   treated as unknown.
2. **Every score is derived, never black-box.**  All bands and weights are
   module-level constants below, are interpolated piecewise-linearly, and the
   per-input sub-scores are copied into ``evidence``.
3. **No forward-looking claims.**  The summary describes what the data says and
   what the risks are.  It never recommends buying or selling and never
   predicts a return.
4. **Calendar hazards are conservative.**  An *estimated* earnings date inside
   the window is a hazard, not an all-clear.  An unknown earnings date is
   reported as unknown (``EARNINGS_DATE_UNKNOWN``) rather than as "clear".

Scoring reference
-----------------
All sub-scores are 0-100.  Bands are ``(input_value, score)`` breakpoints,
interpolated linearly and clamped at the ends.

**Quality** (``quality_score``) - group weights renormalised over the groups
that have data:

===============  ======  ==================================================
group            weight  inputs (weight inside group)
===============  ======  ==================================================
profitability    0.40    ROE 0.30, ROA 0.20, profit margin 0.25,
                         operating margin 0.20, gross margin 0.05
balance sheet    0.35    debt/equity 0.35, current ratio 0.25,
                         quick ratio 0.15, net cash / market cap 0.25
cash generation  0.25    FCF yield 0.60, FCF / total debt 0.40
===============  ======  ==================================================

Requires >= 2 groups and >= 3 raw inputs, else ``None`` + ``LIMITED_DATA``.

**Valuation** (``valuation_score``) - 0.70 * multiples + 0.30 * growth,
renormalised over what is available.  Multiples are scored against
sector-agnostic sanity bands (cheaper -> higher score).  Non-positive
multiples (negative earnings, negative EBITDA) are *excluded*, never scored as
cheap.  Requires >= 1 multiple and >= 2 raw inputs, else ``None``.

**Valuation at the strike** (``valuation_at_strike_score``) - the same
composite with every price multiple restated as if the shares traded at
``strike`` instead of ``spot``.  This is what makes a lower put strike a
genuinely better assignment rather than a cosmetic number.  EV/EBITDA is
restated exactly when market cap and net debt are known (EBITDA is backed out
of EV), otherwise it is scaled linearly and marked approximate.

**Trend** (``trend_score``) - trend label 0.45, 20-day return 0.30, RSI(14)
0.25, renormalised; requires >= 2 of the 3.

**Leverage** (``leverage_score``) - 0-100 where **higher means more
balance-sheet risk** (the opposite polarity to the other scores; see
``evidence['leverage_polarity']``).  debt/equity 0.40, current ratio 0.25,
net cash / market cap 0.20, FCF / total debt 0.15.

**Ownership willingness** (``ownership_willingness``) - the headline:

===============  ======  ==================================================
component        weight  meaning
===============  ======  ==================================================
quality          0.40    is the business sound
entry value      0.35    put: cheapness **at the strike**;
                         call: richness **at the strike** (100 - cheapness)
trend            0.25    is the tape falling into the assignment
===============  ======  ==================================================

Renormalised over available components; requires >= 2 components including at
least one of quality / entry value, else ``None``.  Then:

* minus flat penalties for binary hazards: ``EARNINGS_IN_WINDOW`` -10,
  ``EX_DIV_IN_WINDOW`` on a call -5, ``CALL_EARLY_ASSIGNMENT_RISK`` -5,
  ``HIGH_SHORT_INTEREST`` -5, ``HIGH_LEVERAGE`` -5;
* multiplied by a coverage haircut ``0.75 + 0.25 * data_coverage`` so a
  thinly-covered name cannot score like a fully-covered one;
* clamped to 0-100.

IV rank / percentile
--------------------
A single chain snapshot carries no IV history, so ``iv_rank`` and
``iv_percentile`` are computed against a **realized-volatility proxy**: the
trailing 252-observation series of rolling 20-day annualized realized vol from
the daily bars.  This is disclosed by the ``IV_RANK_PROXY`` flag and by
``evidence['iv_rank_basis']``.  It is a proxy for where implied vol sits in its
own range, not a true historical-IV rank; the direction is what matters for a
seller (high rank = rich premium), the level is approximate.

Known limitations
-----------------
* IV rank uses a realized-vol proxy (see above).
* The trend label falls back to SMA20/SMA50 when fewer than 200 bars exist.
* Sector-agnostic valuation bands misprice structurally high-margin or
  asset-heavy businesses; that is why valuation is only 35% of ownership.
* Analyst target price and recommendation mean are recorded in ``evidence``
  but never scored - they are opinions, not data about the business.
* Early-assignment risk uses ``dividend_rate / 4`` as the upcoming dividend
  when only an annual rate is known; that is an approximation.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from data.feeds import Bars, ChainSnapshot, Fundamentals, OptionQuote

logger = logging.getLogger(__name__)

__all__ = ["QualitativeReport", "analyze", "ALL_FLAGS"]

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

TRADING_DAYS_PER_YEAR = 252.0
FIFTY_TWO_WEEK_BARS = 252
MIN_BARS_FOR_52W = 60
MIN_BARS_FOR_TREND = 60
MIN_BARS_FOR_FULL_TREND = 200
MIN_BARS_FOR_IV_RANK = 80
IV_PROXY_WINDOW = 20
IV_PROXY_LOOKBACK = 252
FLAT_PROXY_RANGE_EPS = 1e-9    # below this the proxy range is float noise only

# Flag thresholds
NEAR_52W_HIGH_PCT = 0.03          # within 3% of the 52-week high
NEAR_52W_LOW_PCT = 0.05           # within 5% of the 52-week low
OVERSOLD_RSI = 30.0
OVERBOUGHT_RSI = 70.0
HIGH_LEVERAGE_SCORE = 65.0
WEAK_LIQUIDITY_CURRENT_RATIO = 1.0
HIGH_SHORT_INTEREST_PCT = 0.10    # 10% of float
HIGH_BETA = 1.5
THIN_ANALYST_COVERAGE = 3         # fewer than 3 analysts
RICH_IV_RANK = 0.70
CHEAP_IV_RANK = 0.30
EXPENSIVE_MULTIPLES_SCORE = 30.0
CHEAP_MULTIPLES_SCORE = 70.0
LIMITED_DATA_COVERAGE = 0.60
IV_RANK_PROXY_FLAG = "IV_RANK_PROXY"

# Quality bands: (input value, score).  Higher score = better.
ROE_BANDS = ((-0.10, 0.0), (0.0, 20.0), (0.10, 50.0), (0.20, 75.0), (0.30, 100.0))
ROA_BANDS = ((-0.05, 0.0), (0.0, 25.0), (0.05, 55.0), (0.10, 80.0), (0.15, 100.0))
PROFIT_MARGIN_BANDS = ((-0.10, 0.0), (0.0, 20.0), (0.05, 45.0), (0.10, 65.0),
                       (0.20, 85.0), (0.30, 100.0))
OPERATING_MARGIN_BANDS = ((-0.10, 0.0), (0.0, 20.0), (0.08, 50.0), (0.15, 70.0),
                          (0.25, 90.0), (0.35, 100.0))
GROSS_MARGIN_BANDS = ((0.0, 10.0), (0.20, 35.0), (0.40, 60.0), (0.60, 80.0),
                      (0.80, 100.0))
DEBT_TO_EQUITY_BANDS = ((0.0, 100.0), (0.5, 80.0), (1.0, 60.0), (2.0, 30.0),
                        (3.0, 10.0), (5.0, 0.0))
CURRENT_RATIO_BANDS = ((0.5, 0.0), (1.0, 40.0), (1.5, 70.0), (2.0, 90.0), (3.0, 100.0))
QUICK_RATIO_BANDS = ((0.3, 0.0), (0.7, 40.0), (1.0, 70.0), (1.5, 90.0), (2.5, 100.0))
NET_CASH_TO_MCAP_BANDS = ((-0.50, 0.0), (-0.20, 30.0), (0.0, 55.0), (0.10, 80.0),
                          (0.25, 100.0))
FCF_YIELD_BANDS = ((-0.10, 0.0), (0.0, 25.0), (0.03, 55.0), (0.06, 80.0), (0.10, 100.0))
FCF_TO_DEBT_BANDS = ((0.0, 0.0), (0.10, 30.0), (0.25, 60.0), (0.50, 85.0), (1.0, 100.0))
FCF_SIGN_ONLY_SCORE = 60.0        # used when market cap is unknown

QUALITY_GROUP_WEIGHTS = {"profitability": 0.40, "balance_sheet": 0.35,
                         "cash_generation": 0.25}
QUALITY_INPUT_WEIGHTS = {
    "return_on_equity": ("profitability", 0.30),
    "return_on_assets": ("profitability", 0.20),
    "profit_margin": ("profitability", 0.25),
    "operating_margin": ("profitability", 0.20),
    "gross_margin": ("profitability", 0.05),
    "debt_to_equity": ("balance_sheet", 0.35),
    "current_ratio": ("balance_sheet", 0.25),
    "quick_ratio": ("balance_sheet", 0.15),
    "net_cash_to_market_cap": ("balance_sheet", 0.25),
    "fcf_yield": ("cash_generation", 0.60),
    "fcf_to_total_debt": ("cash_generation", 0.40),
}
QUALITY_BANDS = {
    "return_on_equity": ROE_BANDS,
    "return_on_assets": ROA_BANDS,
    "profit_margin": PROFIT_MARGIN_BANDS,
    "operating_margin": OPERATING_MARGIN_BANDS,
    "gross_margin": GROSS_MARGIN_BANDS,
    "debt_to_equity": DEBT_TO_EQUITY_BANDS,
    "current_ratio": CURRENT_RATIO_BANDS,
    "quick_ratio": QUICK_RATIO_BANDS,
    "net_cash_to_market_cap": NET_CASH_TO_MCAP_BANDS,
    "fcf_yield": FCF_YIELD_BANDS,
    "fcf_to_total_debt": FCF_TO_DEBT_BANDS,
}
MIN_QUALITY_GROUPS = 2
MIN_QUALITY_INPUTS = 3

# Valuation bands: higher score = cheaper / more reasonable.
TRAILING_PE_BANDS = ((5.0, 100.0), (12.0, 85.0), (20.0, 65.0), (30.0, 40.0),
                     (45.0, 20.0), (70.0, 0.0))
FORWARD_PE_BANDS = ((5.0, 100.0), (12.0, 88.0), (18.0, 70.0), (25.0, 48.0),
                    (35.0, 25.0), (60.0, 0.0))
PRICE_TO_BOOK_BANDS = ((0.5, 100.0), (1.0, 88.0), (2.0, 70.0), (4.0, 45.0),
                       (8.0, 20.0), (15.0, 0.0))
PRICE_TO_SALES_BANDS = ((0.3, 100.0), (1.0, 85.0), (2.0, 68.0), (4.0, 45.0),
                        (8.0, 20.0), (15.0, 0.0))
EV_TO_EBITDA_BANDS = ((4.0, 100.0), (8.0, 85.0), (12.0, 68.0), (18.0, 45.0),
                      (25.0, 25.0), (40.0, 0.0))
REVENUE_GROWTH_BANDS = ((-0.20, 0.0), (0.0, 35.0), (0.05, 50.0), (0.15, 70.0),
                        (0.30, 90.0), (0.50, 100.0))
EARNINGS_GROWTH_BANDS = ((-0.30, 0.0), (-0.10, 20.0), (0.0, 40.0), (0.10, 60.0),
                         (0.25, 80.0), (0.50, 100.0))

MULTIPLE_WEIGHTS = {"trailing_pe": 0.25, "forward_pe": 0.25, "price_to_book": 0.15,
                    "price_to_sales": 0.15, "enterprise_to_ebitda": 0.20}
GROWTH_WEIGHTS = {"revenue_growth": 0.50, "earnings_growth": 0.50}
VALUATION_BANDS = {
    "trailing_pe": TRAILING_PE_BANDS,
    "forward_pe": FORWARD_PE_BANDS,
    "price_to_book": PRICE_TO_BOOK_BANDS,
    "price_to_sales": PRICE_TO_SALES_BANDS,
    "enterprise_to_ebitda": EV_TO_EBITDA_BANDS,
    "revenue_growth": REVENUE_GROWTH_BANDS,
    "earnings_growth": EARNINGS_GROWTH_BANDS,
}
VALUATION_MULTIPLES_SHARE = 0.70
VALUATION_GROWTH_SHARE = 0.30
MIN_VALUATION_INPUTS = 2

# Leverage bands: higher score = MORE risk.
LEVERAGE_INPUT_WEIGHTS = {"debt_to_equity": 0.40, "current_ratio": 0.25,
                          "net_cash_to_market_cap": 0.20, "fcf_to_total_debt": 0.15}
LEVERAGE_BANDS = {
    "debt_to_equity": ((0.0, 0.0), (0.5, 20.0), (1.0, 40.0), (2.0, 70.0),
                       (3.0, 85.0), (5.0, 100.0)),
    "current_ratio": ((0.5, 100.0), (1.0, 70.0), (1.5, 45.0), (2.0, 25.0), (3.0, 10.0)),
    "net_cash_to_market_cap": ((-0.50, 100.0), (-0.20, 75.0), (0.0, 50.0),
                               (0.10, 25.0), (0.25, 0.0)),
    "fcf_to_total_debt": ((0.0, 100.0), (0.10, 75.0), (0.25, 50.0), (0.50, 25.0),
                          (1.0, 0.0)),
}

# Trend
TREND_LABEL_SCORES = {"uptrend": 70.0, "range": 50.0, "downtrend": 30.0}
RETURN_20D_BANDS = ((-0.15, 0.0), (0.0, 50.0), (0.15, 100.0))
RSI_CENTER = 55.0
RSI_PENALTY_PER_POINT = 1.5
TREND_INPUT_WEIGHTS = {"trend_label": 0.45, "return_20d": 0.30, "rsi_14": 0.25}
MIN_TREND_INPUTS = 2

# Ownership willingness
OWNERSHIP_WEIGHTS = {"quality": 0.40, "entry_value": 0.35, "trend": 0.25}
OWNERSHIP_PENALTIES = {
    "EARNINGS_IN_WINDOW": 10.0,
    "EX_DIV_IN_WINDOW_CALL": 5.0,
    "CALL_EARLY_ASSIGNMENT_RISK": 5.0,
    "HIGH_SHORT_INTEREST": 5.0,
    "HIGH_LEVERAGE": 5.0,
}
COVERAGE_HAIRCUT_FLOOR = 0.75      # ownership *= 0.75 + 0.25 * coverage
MIN_OWNERSHIP_COMPONENTS = 2

# Expected raw inputs, used for data_coverage.
QUALITY_INPUT_KEYS = tuple(QUALITY_INPUT_WEIGHTS)
VALUATION_INPUT_KEYS = tuple(MULTIPLE_WEIGHTS) + tuple(GROWTH_WEIGHTS)
TREND_INPUT_KEYS = tuple(TREND_INPUT_WEIGHTS)
EXPECTED_INPUT_KEYS = QUALITY_INPUT_KEYS + VALUATION_INPUT_KEYS + TREND_INPUT_KEYS

ALL_FLAGS = (
    # calendar
    "EARNINGS_IN_WINDOW",
    "EARNINGS_ESTIMATE_IN_WINDOW",
    "EARNINGS_DATE_UNKNOWN",
    "EARNINGS_DATE_STALE",
    "EX_DIV_IN_WINDOW",
    "EX_DIV_DATE_UNKNOWN",
    "CALL_EARLY_ASSIGNMENT_RISK",
    # volatility
    "RICH_IV",
    "CHEAP_IV",
    "IV_BELOW_RV",
    "IV_RANK_PROXY",
    # trend
    "UPTREND",
    "DOWNTREND",
    "OVERSOLD",
    "OVERBOUGHT",
    "NEAR_52W_HIGH",
    "NEAR_52W_LOW",
    # quality / risk
    "HIGH_LEVERAGE",
    "WEAK_LIQUIDITY",
    "NEGATIVE_FCF",
    "NEGATIVE_MARGIN",
    "HIGH_SHORT_INTEREST",
    "HIGH_BETA",
    "THIN_ANALYST_COVERAGE",
    # valuation
    "EXPENSIVE_MULTIPLES",
    "CHEAP_MULTIPLES",
    # data
    "LIMITED_DATA",
    "INSUFFICIENT_HISTORY",
)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class QualitativeReport:
    """Result of :func:`analyze`.  ``None`` always means *unknown*, never zero."""

    symbol: str
    side: str                      # 'P' or 'C'
    strike: float
    spot: float
    expiry: date
    asof: date                     # the `today` the analysis was run for

    # --- calendar hazards (highest priority for a weekly trade) ---
    earnings_in_window: bool
    earnings_is_estimate: bool | None
    days_to_earnings: int | None
    ex_dividend_in_window: bool
    days_to_ex_dividend: int | None

    # --- volatility context ---
    iv_current: float | None
    iv_rank: float | None
    iv_percentile: float | None
    realized_vol_20d: float | None
    realized_vol_60d: float | None
    iv_minus_rv: float | None

    # --- trend / technical context ---
    return_5d: float | None
    return_20d: float | None
    return_60d: float | None
    distance_from_52w_high: float | None
    distance_from_52w_low: float | None
    rsi_14: float | None
    trend_label: str | None        # 'uptrend' | 'downtrend' | 'range' | None

    # --- quality / valuation ---
    quality_score: float | None
    valuation_score: float | None
    valuation_at_strike_score: float | None
    leverage_score: float | None   # 0-100, HIGHER = more balance-sheet risk
    short_interest_flag: bool | None
    beta_flag: bool | None

    # --- headline ---
    ownership_willingness: float | None
    data_coverage: float           # fraction of expected inputs actually present

    flags: tuple[str, ...]
    evidence: dict[str, object]
    summary: str


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------

def _num(value: Any) -> float | None:
    """Coerce a provider value to a finite float, or ``None`` if unusable.

    ``None``, booleans, non-numeric values and ``NaN``/``inf`` all become
    ``None`` - i.e. *unknown*.  They are never coerced to 0.0.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        f = float(value)
        return f if math.isfinite(f) else None
    return None


def _field(obj: Any, name: str) -> Any:
    """Read an attribute defensively (a provider may omit an optional field)."""
    return getattr(obj, name, None)


def _interp(value: float, bands: Sequence[tuple[float, float]]) -> float:
    """Piecewise-linear interpolation over ``(x, score)`` bands, clamped."""
    xs = [b[0] for b in bands]
    ys = [b[1] for b in bands]
    if value <= xs[0]:
        return float(ys[0])
    if value >= xs[-1]:
        return float(ys[-1])
    for i in range(1, len(xs)):
        if value <= xs[i]:
            x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
            if x1 == x0:
                return float(y1)
            t = (value - x0) / (x1 - x0)
            return float(y0 + t * (y1 - y0))
    return float(ys[-1])  # pragma: no cover - unreachable


def _band_score(value: float | None, bands: Sequence[tuple[float, float]]) -> float | None:
    if value is None:
        return None
    return _interp(value, bands)


def _weighted(scores: Mapping[str, float | None],
              weights: Mapping[str, float]) -> tuple[float | None, float, dict[str, Any]]:
    """Weighted mean over the entries that are not ``None``.

    Returns ``(score, total_weight_used, detail)``.  Missing entries are
    excluded and their weight redistributed; they are never scored as zero.
    """
    detail: dict[str, Any] = {}
    total_w = 0.0
    acc = 0.0
    for name, w in weights.items():
        s = scores.get(name)
        if s is None:
            detail[name] = {"score": None, "weight": w, "included": False}
            continue
        detail[name] = {"score": round(float(s), 4), "weight": w, "included": True}
        total_w += w
        acc += w * float(s)
    if total_w <= 0.0:
        return None, 0.0, detail
    return acc / total_w, total_w, detail


def _r(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def _as_date(value: Any) -> date | None:
    """Accept a UTC-aware ``datetime`` or a ``date``; return a plain date."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value.date()
    if isinstance(value, date):
        return value
    return None


def _pct(value: float | None, digits: int = 1) -> str:
    return "unknown" if value is None else f"{value * 100:.{digits}f}%"


def _score_str(value: float | None) -> str:
    return "unscored" if value is None else f"{value:.0f}/100"


# --------------------------------------------------------------------------
# Price-series analytics
# --------------------------------------------------------------------------

def _closes(daily: Any) -> np.ndarray:
    raw = _field(daily, "close") or ()
    arr = np.asarray([float(x) for x in raw], dtype=float)
    return arr[np.isfinite(arr)]


def _highs_lows(daily: Any) -> tuple[np.ndarray, np.ndarray]:
    hi = np.asarray([float(x) for x in (_field(daily, "high") or ())], dtype=float)
    lo = np.asarray([float(x) for x in (_field(daily, "low") or ())], dtype=float)
    return hi, lo


def _log_returns(closes: np.ndarray) -> np.ndarray:
    if closes.size < 2:
        return np.empty(0, dtype=float)
    return np.diff(np.log(closes))


def _realized_vol(closes: np.ndarray, window: int) -> float | None:
    """Annualized stdev of the last ``window`` daily log returns."""
    rets = _log_returns(closes)
    if rets.size < window:
        return None
    seg = rets[-window:]
    return float(np.std(seg, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))


def _rolling_rv_series(closes: np.ndarray, window: int, lookback: int) -> np.ndarray:
    """Trailing series of rolling ``window``-day annualized realized vol."""
    rets = _log_returns(closes)
    if rets.size < window:
        return np.empty(0, dtype=float)
    c1 = np.concatenate(([0.0], np.cumsum(rets)))
    c2 = np.concatenate(([0.0], np.cumsum(rets ** 2)))
    means = (c1[window:] - c1[:-window]) / window
    var = (c2[window:] - c2[:-window]) / window - means ** 2
    var = np.maximum(var, 0.0) * (window / (window - 1))
    rv = np.sqrt(var) * math.sqrt(TRADING_DAYS_PER_YEAR)
    return rv[-lookback:]


def _rsi(closes: np.ndarray, period: int = 14) -> float | None:
    """Wilder's RSI.  Returns ``None`` with insufficient history."""
    if closes.size < period + 1:
        return None
    deltas = np.diff(closes)
    gains = np.clip(deltas, 0.0, None)
    losses = np.clip(-deltas, 0.0, None)
    avg_gain = float(gains[:period].mean())
    avg_loss = float(losses[:period].mean())
    for i in range(period, deltas.size):
        avg_gain = (avg_gain * (period - 1) + float(gains[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[i])) / period
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - 100.0 / (1.0 + rs))


def _sma(closes: np.ndarray, window: int) -> float | None:
    if closes.size < window:
        return None
    return float(closes[-window:].mean())


def _trailing_return(closes: np.ndarray, window: int, spot: float) -> float | None:
    if closes.size < window + 1 or spot <= 0:
        return None
    base = float(closes[-(window + 1)])
    if base <= 0:
        return None
    return float(spot / base - 1.0)


def _trend_label(closes: np.ndarray, spot: float,
                 return_20d: float | None) -> tuple[str | None, dict[str, Any]]:
    """Classify the tape.  ``None`` when there is not enough history."""
    detail: dict[str, Any] = {"bars": int(closes.size)}
    if closes.size < MIN_BARS_FOR_TREND:
        detail["basis"] = "insufficient_history"
        return None, detail
    if closes.size >= MIN_BARS_FOR_FULL_TREND:
        fast, slow, basis = _sma(closes, 50), _sma(closes, 200), "sma50_sma200"
    else:
        fast, slow, basis = _sma(closes, 20), _sma(closes, 50), "sma20_sma50"
    detail.update({"basis": basis, "sma_fast": _r(fast), "sma_slow": _r(slow),
                   "return_20d": _r(return_20d)})
    if fast is None or slow is None or return_20d is None:
        return None, detail
    if spot > fast > slow and return_20d > 0:
        return "uptrend", detail
    if spot < fast < slow and return_20d < 0:
        return "downtrend", detail
    return "range", detail


# --------------------------------------------------------------------------
# Implied volatility from the chain
# --------------------------------------------------------------------------

def _nearest_iv(quotes: Iterable[Any], target: float) -> tuple[float | None, Any]:
    """Return ``(iv, quote)`` of the quote whose strike is nearest ``target``."""
    best_q = None
    best_iv: float | None = None
    best_d = math.inf
    for q in quotes or ():
        iv = _num(_field(q, "implied_vol"))
        if iv is None or iv <= 0:
            continue
        k = _num(_field(q, "strike"))
        if k is None:
            continue
        d = abs(k - target)
        if d < best_d:
            best_d, best_q, best_iv = d, q, iv
    return best_iv, best_q


def _current_iv(chain: Any, side: str, strike: float, expiry: date,
                spot: float) -> tuple[float | None, dict[str, Any]]:
    """Implied vol for the trade, with provenance.

    Priority: the exact contract at ``strike``/``expiry`` on the trade side;
    then the nearest strike on the trade side; then the ATM straddle average.
    """
    detail: dict[str, Any] = {"iv_source": "no_chain"}
    if chain is None:
        return None, detail
    calls = _field(chain, "calls") or ()
    puts = _field(chain, "puts") or ()
    same_side = puts if side == "P" else calls
    chain_expiry = _as_date(_field(chain, "expiry"))
    detail["chain_expiry"] = None if chain_expiry is None else chain_expiry.isoformat()
    detail["chain_expiry_matches_trade"] = chain_expiry == expiry
    detail["chain_source"] = _field(chain, "source")
    detail["chain_delay_minutes"] = _field(chain, "delay_minutes")
    warnings = _field(chain, "warnings") or ()
    detail["chain_warnings"] = tuple(str(w) for w in warnings)

    # 1. exact contract
    for q in same_side:
        k = _num(_field(q, "strike"))
        qe = _as_date(_field(q, "expiry"))
        iv = _num(_field(q, "implied_vol"))
        if iv is not None and iv > 0 and k is not None and qe == expiry \
                and abs(k - strike) < 1e-9:
            detail.update({"iv_source": "trade_contract",
                           "iv_strike": k,
                           "iv_contract": _field(q, "contract_symbol")})
            return iv, detail

    # 2. nearest strike on the trade side
    iv, q = _nearest_iv(same_side, strike)
    if iv is not None:
        detail.update({"iv_source": "nearest_strike_same_side",
                       "iv_strike": _num(_field(q, "strike")),
                       "iv_contract": _field(q, "contract_symbol")})
        return iv, detail

    # 3. ATM straddle
    iv_c, qc = _nearest_iv(calls, spot)
    iv_p, qp = _nearest_iv(puts, spot)
    if iv_c is not None and iv_p is not None:
        detail.update({"iv_source": "atm_straddle_average",
                       "iv_call": _r(iv_c), "iv_put": _r(iv_p)})
        return (iv_c + iv_p) / 2.0, detail
    if iv_c is not None or iv_p is not None:
        detail.update({"iv_source": "atm_single_side"})
        return (iv_c if iv_c is not None else iv_p), detail
    detail["iv_source"] = "chain_has_no_implied_vol"
    return None, detail


def _put_call_skew(chain: Any, strike: float) -> float | None:
    """Put IV minus call IV at (or nearest to) the trade strike."""
    if chain is None:
        return None
    iv_p, _ = _nearest_iv(_field(chain, "puts") or (), strike)
    iv_c, _ = _nearest_iv(_field(chain, "calls") or (), strike)
    if iv_p is None or iv_c is None:
        return None
    return float(iv_p - iv_c)


def _call_extrinsic(chain: Any, strike: float, spot: float) -> float | None:
    """Mid-price extrinsic value of the call at ``strike`` (per share)."""
    if chain is None:
        return None
    best = None
    best_d = math.inf
    for q in _field(chain, "calls") or ():
        k = _num(_field(q, "strike"))
        if k is None:
            continue
        d = abs(k - strike)
        if d < best_d:
            best_d, best = d, q
    if best is None or best_d > 1e-9:
        return None
    bid = _num(_field(best, "bid"))
    ask = _num(_field(best, "ask"))
    if bid is None or ask is None or ask <= 0 or bid < 0:
        return None
    mid = (bid + ask) / 2.0
    return float(mid - max(0.0, spot - strike))


# --------------------------------------------------------------------------
# Fundamental input extraction
# --------------------------------------------------------------------------

def _fundamental_inputs(f: Any) -> dict[str, float | None]:
    """Raw (and safely derived) fundamental inputs.  ``None`` = unknown."""
    market_cap = _num(_field(f, "market_cap"))
    total_cash = _num(_field(f, "total_cash"))
    total_debt = _num(_field(f, "total_debt"))
    fcf = _num(_field(f, "free_cash_flow"))

    net_cash_to_mcap: float | None = None
    if total_cash is not None and total_debt is not None \
            and market_cap is not None and market_cap > 0:
        net_cash_to_mcap = (total_cash - total_debt) / market_cap

    fcf_yield: float | None = None
    fcf_basis = "unknown"
    if fcf is not None and market_cap is not None and market_cap > 0:
        fcf_yield = fcf / market_cap
        fcf_basis = "fcf_over_market_cap"
    elif fcf is not None:
        fcf_basis = "sign_only"

    fcf_to_debt: float | None = None
    if fcf is not None and total_debt is not None and total_debt > 0:
        fcf_to_debt = fcf / total_debt

    return {
        "return_on_equity": _num(_field(f, "return_on_equity")),
        "return_on_assets": _num(_field(f, "return_on_assets")),
        "profit_margin": _num(_field(f, "profit_margin")),
        "operating_margin": _num(_field(f, "operating_margin")),
        "gross_margin": _num(_field(f, "gross_margin")),
        "debt_to_equity": _num(_field(f, "debt_to_equity")),
        "current_ratio": _num(_field(f, "current_ratio")),
        "quick_ratio": _num(_field(f, "quick_ratio")),
        "net_cash_to_market_cap": net_cash_to_mcap,
        "fcf_yield": fcf_yield,
        "fcf_to_total_debt": fcf_to_debt,
        "trailing_pe": _num(_field(f, "trailing_pe")),
        "forward_pe": _num(_field(f, "forward_pe")),
        "price_to_book": _num(_field(f, "price_to_book")),
        "price_to_sales": _num(_field(f, "price_to_sales")),
        "enterprise_to_ebitda": _num(_field(f, "enterprise_to_ebitda")),
        "revenue_growth": _num(_field(f, "revenue_growth")),
        "earnings_growth": _num(_field(f, "earnings_growth")),
        "beta": _num(_field(f, "beta")),
        "short_percent_of_float": _num(_field(f, "short_percent_of_float")),
        "dividend_yield": _num(_field(f, "dividend_yield")),
        "payout_ratio": _num(_field(f, "payout_ratio")),
        # kept for evidence / derived ratios only
        "_market_cap": market_cap,
        "_total_cash": total_cash,
        "_total_debt": total_debt,
        "_fcf": fcf,
        "_fcf_basis": fcf_basis,
    }


# --------------------------------------------------------------------------
# Sub-scores
# --------------------------------------------------------------------------

def _quality_score(inputs: Mapping[str, float | None]) -> tuple[float | None, dict[str, Any]]:
    scores: dict[str, float | None] = {}
    for key in QUALITY_INPUT_KEYS:
        val = inputs.get(key)
        if key == "fcf_yield" and val is None:
            fcf = inputs.get("_fcf")
            if fcf is not None:
                scores[key] = FCF_SIGN_ONLY_SCORE if fcf > 0 else 0.0
            else:
                scores[key] = None
            continue
        scores[key] = _band_score(val, QUALITY_BANDS[key])

    groups: dict[str, dict[str, float | None]] = {g: {} for g in QUALITY_GROUP_WEIGHTS}
    for key, (group, _w) in QUALITY_INPUT_WEIGHTS.items():
        groups[group][key] = scores[key]

    group_scores: dict[str, float | None] = {}
    group_detail: dict[str, Any] = {}
    for group, member_scores in groups.items():
        weights = {k: QUALITY_INPUT_WEIGHTS[k][1] for k in member_scores}
        g_score, used_w, _d = _weighted(member_scores, weights)
        group_scores[group] = g_score
        group_detail[group] = {
            "score": _r(g_score, 4),
            "weight": QUALITY_GROUP_WEIGHTS[group],
            "inputs_available": sum(1 for v in member_scores.values() if v is not None),
            "inputs_total": len(member_scores),
            "weight_used": _r(used_w, 4),
        }

    score, _w, detail = _weighted(group_scores, QUALITY_GROUP_WEIGHTS)
    available_groups = sum(1 for v in group_scores.values() if v is not None)
    available_inputs = sum(1 for k in QUALITY_INPUT_KEYS if scores[k] is not None)

    per_input: dict[str, Any] = {}
    for key in QUALITY_INPUT_KEYS:
        per_input[key] = {
            "raw": _r(inputs.get(key)),
            "score": _r(scores[key], 4),
            "group": QUALITY_INPUT_WEIGHTS[key][0],
            "weight_in_group": QUALITY_INPUT_WEIGHTS[key][1],
        }

    evidence = {
        "quality_inputs": per_input,
        "quality_groups": group_detail,
        "quality_group_weights": dict(QUALITY_GROUP_WEIGHTS),
        "quality_inputs_available": available_inputs,
        "quality_inputs_total": len(QUALITY_INPUT_KEYS),
        "quality_groups_available": available_groups,
        "quality_bands": {k: list(map(list, QUALITY_BANDS[k])) for k in QUALITY_INPUT_KEYS},
    }
    if available_groups < MIN_QUALITY_GROUPS or available_inputs < MIN_QUALITY_INPUTS:
        evidence["quality_unscored_reason"] = (
            f"need >={MIN_QUALITY_GROUPS} groups and >={MIN_QUALITY_INPUTS} inputs; "
            f"have {available_groups} and {available_inputs}"
        )
        return None, evidence
    return score, evidence


def _valuation_from_inputs(vals: Mapping[str, float | None]
                           ) -> tuple[float | None, dict[str, Any]]:
    """Multiples + growth composite.  Non-positive multiples are excluded."""
    excluded: dict[str, str] = {}
    multiple_scores: dict[str, float | None] = {}
    for key in MULTIPLE_WEIGHTS:
        v = vals.get(key)
        if v is None:
            multiple_scores[key] = None
            continue
        if v <= 0:
            multiple_scores[key] = None
            excluded[key] = f"non-positive ({v:.4g}); not scored as cheap"
            continue
        multiple_scores[key] = _interp(v, VALUATION_BANDS[key])

    growth_scores = {k: _band_score(vals.get(k), VALUATION_BANDS[k])
                     for k in GROWTH_WEIGHTS}

    m_score, m_w, m_detail = _weighted(multiple_scores, MULTIPLE_WEIGHTS)
    g_score, g_w, g_detail = _weighted(growth_scores, GROWTH_WEIGHTS)

    parts: dict[str, float | None] = {}
    parts_w: dict[str, float] = {}
    if m_score is not None:
        parts["multiples"] = m_score
        parts_w["multiples"] = VALUATION_MULTIPLES_SHARE
    if g_score is not None:
        parts["growth"] = g_score
        parts_w["growth"] = VALUATION_GROWTH_SHARE
    score, _w, part_detail = _weighted(parts, parts_w)

    available = sum(1 for k in MULTIPLE_WEIGHTS if multiple_scores[k] is not None) \
        + sum(1 for k in GROWTH_WEIGHTS if growth_scores[k] is not None)
    n_multiples = sum(1 for k in MULTIPLE_WEIGHTS if multiple_scores[k] is not None)

    evidence = {
        "valuation_inputs": {k: {"raw": _r(vals.get(k)),
                                 "score": _r(multiple_scores.get(k, growth_scores.get(k)), 4)}
                             for k in VALUATION_INPUT_KEYS},
        "valuation_multiples": m_detail,
        "valuation_growth": g_detail,
        "valuation_parts": part_detail,
        "valuation_excluded": excluded,
        "valuation_inputs_available": available,
        "valuation_inputs_total": len(VALUATION_INPUT_KEYS),
        "valuation_bands": {k: list(map(list, VALUATION_BANDS[k])) for k in VALUATION_INPUT_KEYS},
    }
    if n_multiples < 1 or available < MIN_VALUATION_INPUTS:
        evidence["valuation_unscored_reason"] = (
            f"need >=1 multiple and >={MIN_VALUATION_INPUTS} inputs; "
            f"have {n_multiples} multiples and {available} inputs"
        )
        return None, evidence
    return score, evidence


def _valuation_at_strike(inputs: Mapping[str, float | None], spot: float,
                         strike: float) -> tuple[float | None, dict[str, Any]]:
    """Restate the price multiples as if the shares traded at ``strike``."""
    if spot <= 0 or strike <= 0:
        return None, {"valuation_at_strike_unscored_reason": "non-positive price"}
    ratio = strike / spot
    vals: dict[str, float | None] = {}
    for key in ("trailing_pe", "forward_pe", "price_to_book", "price_to_sales"):
        v = inputs.get(key)
        vals[key] = None if v is None else v * ratio

    ev_ebitda = inputs.get("enterprise_to_ebitda")
    mcap = inputs.get("_market_cap")
    cash = inputs.get("_total_cash")
    debt = inputs.get("_total_debt")
    ev_basis = "unavailable"
    if ev_ebitda is not None and ev_ebitda > 0 and mcap is not None and mcap > 0 \
            and cash is not None and debt is not None:
        net_debt = debt - cash
        ebitda = (mcap + net_debt) / ev_ebitda
        if ebitda > 0:
            vals["enterprise_to_ebitda"] = (mcap * ratio + net_debt) / ebitda
            ev_basis = "exact_ev_rebuilt_from_net_debt"
        else:
            vals["enterprise_to_ebitda"] = ev_ebitda * ratio
            ev_basis = "linear_scaling_approximate"
    elif ev_ebitda is not None:
        vals["enterprise_to_ebitda"] = ev_ebitda * ratio
        ev_basis = "linear_scaling_approximate"

    for key in GROWTH_WEIGHTS:
        vals[key] = inputs.get(key)

    score, evidence = _valuation_from_inputs(vals)
    evidence["valuation_at_strike_price_ratio"] = _r(ratio)
    evidence["valuation_at_strike_ev_ebitda_basis"] = ev_basis
    evidence["valuation_at_strike_inputs"] = {
        k: _r(vals.get(k)) for k in ("trailing_pe", "forward_pe", "price_to_book",
                                     "price_to_sales", "enterprise_to_ebitda")
    }
    return score, evidence


def _leverage_score(inputs: Mapping[str, float | None]) -> tuple[float | None, dict[str, Any]]:
    scores = {k: _band_score(inputs.get(k), LEVERAGE_BANDS[k]) for k in LEVERAGE_INPUT_WEIGHTS}
    score, _w, detail = _weighted(scores, LEVERAGE_INPUT_WEIGHTS)
    available = sum(1 for v in scores.values() if v is not None)
    evidence = {
        "leverage_polarity": "higher_score_means_more_balance_sheet_risk",
        "leverage_inputs": {k: {"raw": _r(inputs.get(k)), "score": _r(scores[k], 4)}
                            for k in LEVERAGE_INPUT_WEIGHTS},
        "leverage_detail": detail,
        "leverage_inputs_available": available,
        "leverage_inputs_total": len(LEVERAGE_INPUT_WEIGHTS),
        "leverage_bands": {k: list(map(list, LEVERAGE_BANDS[k])) for k in LEVERAGE_INPUT_WEIGHTS},
    }
    return score, evidence


def _trend_score(trend_label: str | None, return_20d: float | None,
                 rsi_14: float | None) -> tuple[float | None, dict[str, Any]]:
    label_score = None if trend_label is None else TREND_LABEL_SCORES[trend_label]
    ret_score = _band_score(return_20d, RETURN_20D_BANDS)
    rsi_score = None
    if rsi_14 is not None:
        rsi_score = max(0.0, min(100.0,
                                 100.0 - RSI_PENALTY_PER_POINT * abs(rsi_14 - RSI_CENTER)))
    scores = {"trend_label": label_score, "return_20d": ret_score, "rsi_14": rsi_score}
    score, _w, detail = _weighted(scores, TREND_INPUT_WEIGHTS)
    available = sum(1 for v in scores.values() if v is not None)
    evidence = {
        "trend_inputs": {"trend_label": trend_label,
                         "return_20d": _r(return_20d),
                         "rsi_14": _r(rsi_14),
                         "label_score": _r(label_score, 4),
                         "return_score": _r(ret_score, 4),
                         "rsi_score": _r(rsi_score, 4)},
        "trend_detail": detail,
        "trend_inputs_available": available,
        "trend_label_scores": dict(TREND_LABEL_SCORES),
    }
    if available < MIN_TREND_INPUTS:
        evidence["trend_unscored_reason"] = (
            f"need >={MIN_TREND_INPUTS} of 3 trend inputs; have {available}")
        return None, evidence
    return score, evidence


# --------------------------------------------------------------------------
# Calendar
# --------------------------------------------------------------------------

def _calendar(f: Any, today: date, expiry: date, side: str, strike: float,
              spot: float, chain: Any) -> tuple[dict[str, Any], list[str]]:
    """Earnings / ex-dividend hazards inside ``today..expiry`` (inclusive)."""
    flags: list[str] = []
    evidence: dict[str, Any] = {"window_days": (expiry - today).days}

    # --- earnings ---
    raw_earn = _field(f, "next_earnings")
    earn_date = _as_date(raw_earn)
    is_estimate = _field(f, "earnings_is_estimate")
    is_estimate = None if is_estimate is None else bool(is_estimate)
    evidence["earnings_date"] = None if earn_date is None else earn_date.isoformat()
    evidence["earnings_is_estimate"] = is_estimate
    days_to_earnings: int | None = None
    earnings_in_window = False
    if earn_date is None:
        flags.append("EARNINGS_DATE_UNKNOWN")
        evidence["earnings_status"] = "unknown_date"
    elif earn_date < today:
        flags.append("EARNINGS_DATE_STALE")
        evidence["earnings_status"] = "date_is_in_the_past"
    else:
        days_to_earnings = (earn_date - today).days
        earnings_in_window = today <= earn_date <= expiry
        evidence["earnings_status"] = "in_window" if earnings_in_window else "outside_window"
        if earnings_in_window:
            flags.append("EARNINGS_IN_WINDOW")
            # Conservative: an unknown estimate flag is treated as an estimate.
            if is_estimate is not False:
                flags.append("EARNINGS_ESTIMATE_IN_WINDOW")

    # --- ex-dividend ---
    ex_date = _as_date(_field(f, "ex_dividend"))
    evidence["ex_dividend_date"] = None if ex_date is None else ex_date.isoformat()
    days_to_ex: int | None = None
    ex_in_window = False
    if ex_date is None:
        flags.append("EX_DIV_DATE_UNKNOWN")
        evidence["ex_dividend_status"] = "unknown_date"
    else:
        days_to_ex = (ex_date - today).days
        ex_in_window = today <= ex_date <= expiry
        evidence["ex_dividend_status"] = "in_window" if ex_in_window else "outside_window"
        if ex_in_window:
            flags.append("EX_DIV_IN_WINDOW")

    # --- early assignment on a short call ---
    early_assignment = False
    if side == "C" and ex_in_window:
        div_rate = _num(_field(f, "dividend_rate"))
        est_dividend = None if div_rate is None else div_rate / 4.0
        extrinsic = _call_extrinsic(chain, strike, spot)
        itm = strike <= spot
        div_beats_extrinsic = None
        if est_dividend is not None and extrinsic is not None:
            div_beats_extrinsic = bool(est_dividend > extrinsic)
        evidence["early_assignment"] = {
            "call_in_the_money_at_spot": itm,
            "estimated_next_dividend_per_share": _r(est_dividend),
            "call_extrinsic_per_share": _r(extrinsic),
            "dividend_exceeds_extrinsic": div_beats_extrinsic,
            "basis": "annual dividend_rate / 4 approximates the next dividend",
        }
        # Conservative: ITM, or a dividend larger than the remaining extrinsic.
        if itm or div_beats_extrinsic is True:
            early_assignment = True
            flags.append("CALL_EARLY_ASSIGNMENT_RISK")
    evidence["early_assignment_risk"] = early_assignment

    result = {
        "earnings_in_window": earnings_in_window,
        "earnings_is_estimate": is_estimate,
        "days_to_earnings": days_to_earnings,
        "ex_dividend_in_window": ex_in_window,
        "days_to_ex_dividend": days_to_ex,
    }
    return {**result, "evidence": evidence}, flags


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def _build_summary(symbol: str, side: str, strike: float, spot: float, today: date,
                   expiry: date, quality: float | None, val_at_strike: float | None,
                   entry_value: float | None, trend_label: str | None,
                   dist_high: float | None, rsi: float | None, iv: float | None,
                   iv_rank: float | None, rv20: float | None,
                   days_to_earnings: int | None, earnings_in_window: bool,
                   earnings_known: bool, ex_in_window: bool, ex_known: bool,
                   ownership: float | None, flags: Sequence[str],
                   quality_inputs: int) -> str:
    """2-4 descriptive sentences.  No recommendations, no return predictions."""
    window_days = (expiry - today).days
    entry_word = "assignment value" if side == "P" else "call-away value"

    if quality is None:
        s1 = (f"{symbol} quality could not be scored from the available data "
              f"({quality_inputs} of {len(QUALITY_INPUT_KEYS)} quality inputs present); "
              f"{entry_word} at the {strike:.2f} strike is "
              f"{_score_str(entry_value)}.")
    else:
        s1 = (f"{symbol} scores {_score_str(quality)} on quality from "
              f"{quality_inputs} of {len(QUALITY_INPUT_KEYS)} inputs, and "
              f"{_score_str(val_at_strike)} on valuation restated at the "
              f"{strike:.2f} strike ({entry_word} {_score_str(entry_value)}).")

    if trend_label is None:
        s2 = "Trend could not be determined from the available price history"
    else:
        s2 = (f"The tape is classified as {trend_label}, with spot "
              f"{_pct(dist_high)} from the 52-week high and RSI(14) at "
              f"{'unknown' if rsi is None else f'{rsi:.0f}'}")
    if iv is not None and iv_rank is not None:
        s2 += (f"; implied vol {_pct(iv)} sits at the {iv_rank * 100:.0f}th "
               f"percentile of its trailing realized-vol proxy range, against "
               f"{_pct(rv20)} 20-day realized")
    elif iv is not None and rv20 is not None:
        s2 += f"; implied vol is {_pct(iv)} against {_pct(rv20)} 20-day realized"
    s2 += "."

    if not earnings_known:
        earn_txt = "The next earnings date is unknown"
    elif earnings_in_window:
        earn_txt = (f"Earnings fall inside the {window_days}-day window "
                    f"({days_to_earnings} days out), which is binary event risk")
    else:
        earn_txt = (f"The next earnings date is {days_to_earnings} days out, "
                    f"outside the {window_days}-day window")
    if not ex_known:
        ex_txt = "the ex-dividend date is unknown"
    elif ex_in_window:
        ex_txt = ("an ex-dividend date falls inside the window, which creates "
                  "early-assignment risk on a short call")
    else:
        ex_txt = "no ex-dividend date falls inside the window"
    s3 = f"{earn_txt}; {ex_txt}."

    flag_txt = ", ".join(flags) if flags else "none"
    if ownership is None:
        s4 = (f"Ownership willingness at the strike is unscored because too "
              f"little is known about the business. Flags: {flag_txt}.")
    else:
        s4 = (f"Ownership willingness at the strike is {ownership:.0f}/100. "
              f"Flags: {flag_txt}.")
    return " ".join((s1, s2, s3, s4))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def analyze(
    symbol: str,
    *,
    spot: float,
    expiry: date,
    today: date,
    side: str,
    strike: float,
    fundamentals: Any,
    daily: Any,
    chain: Any | None = None,
) -> QualitativeReport:
    """Analyze one weekly wheel candidate.

    Parameters
    ----------
    symbol:
        Underlying, uppercase.
    spot:
        Current underlying price, USD per share.
    expiry:
        Option expiry date.
    today:
        Analysis date; the hazard window is ``today..expiry`` inclusive.
    side:
        ``'P'`` for a cash-secured put, ``'C'`` for a covered call.
    strike:
        Strike price, USD per share.  Assignment happens here, not at spot.
    fundamentals:
        A ``Fundamentals`` (CONTRACT.md).  ``None`` fields mean unknown.
    daily:
        Long split-adjusted daily ``Bars``.
    chain:
        Optional ``ChainSnapshot`` for IV context.

    Returns
    -------
    QualitativeReport
        Frozen dataclass; ``None`` fields mean *unknown*, never zero.

    Raises
    ------
    ValueError
        On invalid ``side``, non-positive ``spot``/``strike``, or ``expiry``
        before ``today``.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a non-empty string")
    symbol = symbol.strip().upper()
    if side not in ("P", "C"):
        raise ValueError(f"side must be 'P' or 'C', got {side!r}")
    spot = float(spot)
    strike = float(strike)
    if not (math.isfinite(spot) and spot > 0):
        raise ValueError(f"spot must be a positive finite number, got {spot!r}")
    if not (math.isfinite(strike) and strike > 0):
        raise ValueError(f"strike must be a positive finite number, got {strike!r}")
    if not isinstance(today, date) or isinstance(today, datetime):
        raise ValueError("today must be a datetime.date")
    if not isinstance(expiry, date) or isinstance(expiry, datetime):
        raise ValueError("expiry must be a datetime.date")
    if expiry < today:
        raise ValueError(f"expiry {expiry} is before today {today}")
    if fundamentals is None:
        raise ValueError("fundamentals is required (use an all-None Fundamentals if unknown)")

    flags: list[str] = []
    evidence: dict[str, Any] = {}

    # ---------------- calendar ----------------
    cal, cal_flags = _calendar(fundamentals, today, expiry, side, strike, spot, chain)
    flags.extend(cal_flags)
    evidence["calendar"] = cal["evidence"]

    # ---------------- price series ----------------
    closes = _closes(daily)
    highs, lows = _highs_lows(daily)
    evidence["bars_available"] = int(closes.size)
    evidence["bars_adjusted"] = bool(_field(daily, "adjusted"))
    evidence["bars_source"] = _field(daily, "source")
    evidence["bars_interval"] = _field(daily, "interval")
    if closes.size < MIN_BARS_FOR_52W:
        flags.append("INSUFFICIENT_HISTORY")

    rv20 = _realized_vol(closes, 20)
    rv60 = _realized_vol(closes, 60)
    return_5d = _trailing_return(closes, 5, spot)
    return_20d = _trailing_return(closes, 20, spot)
    return_60d = _trailing_return(closes, 60, spot)
    rsi_14 = _rsi(closes, 14)

    dist_high: float | None = None
    dist_low: float | None = None
    if closes.size >= MIN_BARS_FOR_52W and highs.size and lows.size:
        window = min(FIFTY_TWO_WEEK_BARS, highs.size, lows.size)
        hi = float(np.max(highs[-window:]))
        lo = float(np.min(lows[-window:]))
        if hi > 0:
            dist_high = spot / hi - 1.0
        if lo > 0:
            dist_low = spot / lo - 1.0
        evidence["fifty_two_week"] = {"window_bars": window, "high": _r(hi), "low": _r(lo)}
    else:
        evidence["fifty_two_week"] = {"window_bars": 0, "high": None, "low": None,
                                      "reason": f"need >={MIN_BARS_FOR_52W} bars"}

    trend_label, trend_label_detail = _trend_label(closes, spot, return_20d)
    evidence["trend_label_detail"] = trend_label_detail

    # ---------------- implied vol ----------------
    iv, iv_detail = _current_iv(chain, side, strike, expiry, spot)
    evidence["iv_selection"] = iv_detail
    iv_rank: float | None = None
    iv_percentile: float | None = None
    iv_rank_basis = "unavailable"
    if iv is not None:
        proxy = _rolling_rv_series(closes, IV_PROXY_WINDOW, IV_PROXY_LOOKBACK)
        if proxy.size >= MIN_BARS_FOR_IV_RANK:
            lo_v, hi_v = float(proxy.min()), float(proxy.max())
            # A range that is only floating-point noise (e.g. a perfectly
            # constant return series) carries no information about where IV
            # sits, so it is reported as unavailable rather than as 0 or 1.
            if hi_v - lo_v > FLAT_PROXY_RANGE_EPS:
                iv_rank = (iv - lo_v) / (hi_v - lo_v)
                iv_rank = max(0.0, min(1.0, iv_rank))
                iv_percentile = float(np.mean(proxy < iv))
                iv_rank_basis = "rolling_20d_realized_vol_proxy"
                flags.append(IV_RANK_PROXY_FLAG)
                evidence["iv_rank_proxy"] = {
                    "observations": int(proxy.size), "min": _r(lo_v), "max": _r(hi_v),
                    "median": _r(float(np.median(proxy))),
                }
            else:
                iv_rank_basis = "proxy_range_is_flat"
        else:
            iv_rank_basis = f"insufficient_bars_for_proxy (need >={MIN_BARS_FOR_IV_RANK})"
    evidence["iv_rank_basis"] = iv_rank_basis
    evidence["put_call_iv_skew_at_strike"] = _r(_put_call_skew(chain, strike))
    iv_minus_rv = None if (iv is None or rv20 is None) else float(iv - rv20)

    # ---------------- fundamentals ----------------
    inputs = _fundamental_inputs(fundamentals)
    evidence["fundamental_inputs"] = {k: (_r(v) if isinstance(v, (int, float)) else v)
                                      for k, v in inputs.items()}
    evidence["fundamentals_source"] = _field(fundamentals, "source")
    evidence["fundamentals_asof"] = (
        None if _field(fundamentals, "asof") is None
        else _as_date(_field(fundamentals, "asof")).isoformat()
    )
    evidence["sector"] = _field(fundamentals, "sector")
    evidence["industry"] = _field(fundamentals, "industry")
    evidence["analyst"] = {
        "recommendation_mean": _r(_num(_field(fundamentals, "recommendation_mean"))),
        "number_of_analysts": _field(fundamentals, "number_of_analysts"),
        "target_mean_price": _r(_num(_field(fundamentals, "target_mean_price"))),
        "note": "recorded for context only; never scored",
    }

    quality, q_ev = _quality_score(inputs)
    valuation, v_ev = _valuation_from_inputs(inputs)
    val_at_strike, vs_ev = _valuation_at_strike(inputs, spot, strike)
    leverage, l_ev = _leverage_score(inputs)
    trend_score, t_ev = _trend_score(trend_label, return_20d, rsi_14)

    evidence["quality"] = q_ev
    evidence["valuation"] = v_ev
    evidence["valuation_at_strike"] = vs_ev
    evidence["leverage"] = l_ev
    evidence["trend"] = t_ev

    # ---------------- risk flags ----------------
    short_pct = inputs.get("short_percent_of_float")
    short_flag = None if short_pct is None else bool(short_pct >= HIGH_SHORT_INTEREST_PCT)
    if short_flag:
        flags.append("HIGH_SHORT_INTEREST")

    beta = inputs.get("beta")
    beta_flag = None if beta is None else bool(beta >= HIGH_BETA)
    if beta_flag:
        flags.append("HIGH_BETA")

    if leverage is not None and leverage >= HIGH_LEVERAGE_SCORE:
        flags.append("HIGH_LEVERAGE")
    cr = inputs.get("current_ratio")
    if cr is not None and cr < WEAK_LIQUIDITY_CURRENT_RATIO:
        flags.append("WEAK_LIQUIDITY")
    fcf = inputs.get("_fcf")
    if fcf is not None and fcf < 0:
        flags.append("NEGATIVE_FCF")
    pm = inputs.get("profit_margin")
    om = inputs.get("operating_margin")
    if (pm is not None and pm < 0) or (om is not None and om < 0):
        flags.append("NEGATIVE_MARGIN")
    n_analysts = _field(fundamentals, "number_of_analysts")
    if isinstance(n_analysts, int) and not isinstance(n_analysts, bool) \
            and n_analysts < THIN_ANALYST_COVERAGE:
        flags.append("THIN_ANALYST_COVERAGE")

    if valuation is not None:
        if valuation <= EXPENSIVE_MULTIPLES_SCORE:
            flags.append("EXPENSIVE_MULTIPLES")
        elif valuation >= CHEAP_MULTIPLES_SCORE:
            flags.append("CHEAP_MULTIPLES")

    if trend_label == "uptrend":
        flags.append("UPTREND")
    elif trend_label == "downtrend":
        flags.append("DOWNTREND")
    if rsi_14 is not None:
        if rsi_14 < OVERSOLD_RSI:
            flags.append("OVERSOLD")
        elif rsi_14 > OVERBOUGHT_RSI:
            flags.append("OVERBOUGHT")
    if dist_high is not None and dist_high >= -NEAR_52W_HIGH_PCT:
        flags.append("NEAR_52W_HIGH")
    if dist_low is not None and dist_low <= NEAR_52W_LOW_PCT:
        flags.append("NEAR_52W_LOW")

    if iv_rank is not None:
        if iv_rank >= RICH_IV_RANK:
            flags.append("RICH_IV")
        elif iv_rank <= CHEAP_IV_RANK:
            flags.append("CHEAP_IV")
    if iv_minus_rv is not None and iv_minus_rv < 0:
        flags.append("IV_BELOW_RV")

    # ---------------- data coverage ----------------
    availability: dict[str, bool] = {}
    for key in QUALITY_INPUT_KEYS:
        availability[key] = q_ev["quality_inputs"][key]["score"] is not None
    for key in VALUATION_INPUT_KEYS:
        raw = inputs.get(key)
        availability[key] = raw is not None and (key in GROWTH_WEIGHTS or raw > 0)
    availability["trend_label"] = trend_label is not None
    availability["return_20d"] = return_20d is not None
    availability["rsi_14"] = rsi_14 is not None
    coverage = sum(1 for v in availability.values() if v) / float(len(EXPECTED_INPUT_KEYS))
    evidence["input_availability"] = availability
    evidence["inputs_available"] = sum(1 for v in availability.values() if v)
    evidence["inputs_expected"] = len(EXPECTED_INPUT_KEYS)
    evidence["data_coverage"] = round(coverage, 6)

    if quality is None or valuation is None or trend_label is None \
            or coverage < LIMITED_DATA_COVERAGE:
        flags.append("LIMITED_DATA")

    # ---------------- ownership willingness ----------------
    entry_value: float | None = None
    if val_at_strike is not None:
        entry_value = val_at_strike if side == "P" else 100.0 - val_at_strike
    ownership: float | None = None
    own_ev: dict[str, Any] = {
        "weights": dict(OWNERSHIP_WEIGHTS),
        "entry_value_basis": ("cheapness_at_strike" if side == "P"
                              else "richness_at_strike (100 - cheapness)"),
    }
    components = {"quality": quality, "entry_value": entry_value, "trend": trend_score}
    base, used_w, comp_detail = _weighted(components, OWNERSHIP_WEIGHTS)
    own_ev["components"] = comp_detail
    n_components = sum(1 for v in components.values() if v is not None)
    own_ev["components_available"] = n_components
    if base is None or n_components < MIN_OWNERSHIP_COMPONENTS \
            or (quality is None and entry_value is None):
        own_ev["unscored_reason"] = (
            "need >={} components including quality or entry value; have {}".format(
                MIN_OWNERSHIP_COMPONENTS, n_components))
    else:
        penalties: dict[str, float] = {}
        if "EARNINGS_IN_WINDOW" in flags:
            penalties["EARNINGS_IN_WINDOW"] = OWNERSHIP_PENALTIES["EARNINGS_IN_WINDOW"]
        if "EX_DIV_IN_WINDOW" in flags and side == "C":
            penalties["EX_DIV_IN_WINDOW_CALL"] = OWNERSHIP_PENALTIES["EX_DIV_IN_WINDOW_CALL"]
        if "CALL_EARLY_ASSIGNMENT_RISK" in flags:
            penalties["CALL_EARLY_ASSIGNMENT_RISK"] = \
                OWNERSHIP_PENALTIES["CALL_EARLY_ASSIGNMENT_RISK"]
        if "HIGH_SHORT_INTEREST" in flags:
            penalties["HIGH_SHORT_INTEREST"] = OWNERSHIP_PENALTIES["HIGH_SHORT_INTEREST"]
        if "HIGH_LEVERAGE" in flags:
            penalties["HIGH_LEVERAGE"] = OWNERSHIP_PENALTIES["HIGH_LEVERAGE"]
        haircut = COVERAGE_HAIRCUT_FLOOR + (1.0 - COVERAGE_HAIRCUT_FLOOR) * coverage
        adjusted = base * haircut - sum(penalties.values())
        ownership = max(0.0, min(100.0, adjusted))
        own_ev.update({
            "base": _r(base, 4),
            "coverage_haircut_factor": _r(haircut, 6),
            "penalties": penalties,
            "total_penalty": _r(sum(penalties.values()), 4),
            "final": _r(ownership, 4),
        })
    evidence["ownership_willingness"] = own_ev

    # ---------------- assemble ----------------
    ordered_flags = tuple(sorted(set(flags)))
    unknown_flags = [f for f in ordered_flags if f not in ALL_FLAGS]
    if unknown_flags:  # pragma: no cover - guards against registry drift
        logger.warning("emitted flags missing from ALL_FLAGS: %s", unknown_flags)

    summary = _build_summary(
        symbol=symbol, side=side, strike=strike, spot=spot, today=today, expiry=expiry,
        quality=quality, val_at_strike=val_at_strike, entry_value=entry_value,
        trend_label=trend_label, dist_high=dist_high, rsi=rsi_14, iv=iv,
        iv_rank=iv_rank, rv20=rv20, days_to_earnings=cal["days_to_earnings"],
        earnings_in_window=cal["earnings_in_window"],
        earnings_known="EARNINGS_DATE_UNKNOWN" not in flags
        and "EARNINGS_DATE_STALE" not in flags,
        ex_in_window=cal["ex_dividend_in_window"],
        ex_known="EX_DIV_DATE_UNKNOWN" not in flags,
        ownership=ownership, flags=ordered_flags,
        quality_inputs=q_ev["quality_inputs_available"],
    )

    return QualitativeReport(
        symbol=symbol,
        side=side,
        strike=strike,
        spot=spot,
        expiry=expiry,
        asof=today,
        earnings_in_window=cal["earnings_in_window"],
        earnings_is_estimate=cal["earnings_is_estimate"],
        days_to_earnings=cal["days_to_earnings"],
        ex_dividend_in_window=cal["ex_dividend_in_window"],
        days_to_ex_dividend=cal["days_to_ex_dividend"],
        iv_current=_r(iv),
        iv_rank=_r(iv_rank),
        iv_percentile=_r(iv_percentile),
        realized_vol_20d=_r(rv20),
        realized_vol_60d=_r(rv60),
        iv_minus_rv=_r(iv_minus_rv),
        return_5d=_r(return_5d),
        return_20d=_r(return_20d),
        return_60d=_r(return_60d),
        distance_from_52w_high=_r(dist_high),
        distance_from_52w_low=_r(dist_low),
        rsi_14=_r(rsi_14),
        trend_label=trend_label,
        quality_score=_r(quality, 4),
        valuation_score=_r(valuation, 4),
        valuation_at_strike_score=_r(val_at_strike, 4),
        leverage_score=_r(leverage, 4),
        short_interest_flag=short_flag,
        beta_flag=beta_flag,
        ownership_willingness=_r(ownership, 4),
        data_coverage=round(coverage, 6),
        flags=ordered_flags,
        evidence=evidence,
        summary=summary,
    )
