"""Deterministic, read-only orchestration for one listed expiration."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timezone
import math

from data.feeds import MarketDataError, _xnys_calendar, sessions_between

MAX_QUOTE_AGE_SECONDS = 15


def _wire(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    return value


@dataclass(frozen=True)
class ScanResult:
    symbol: str
    expiry: date
    kind: str
    asof: datetime
    status: str
    source: str | None = None
    error_code: str | None = None
    message: str = ""
    warnings: tuple[str, ...] = ()
    rate: float = 0.0
    carry: float = 0.0
    candidates: tuple[dict, ...] = ()
    rejected: tuple[dict, ...] = ()

    def to_dict(self) -> dict:
        return _wire(asdict(self))


def _fresh(timestamp, asof: datetime) -> bool:
    return (isinstance(timestamp, datetime) and timestamp.utcoffset() is not None
            and 0 <= (asof - timestamp).total_seconds() <= MAX_QUOTE_AGE_SECONDS)


def _quote_rejections(quote, symbol: str, expiry: date, asof: datetime, side: str) -> tuple[str, ...]:
    reasons = []
    if quote.symbol != symbol or quote.expiry != expiry or quote.kind != side:
        reasons.append("MISMATCHED_CONTRACT")
    latest = getattr(quote, "quote_latest_asof", None)
    if (not _fresh(getattr(quote, "quote_asof", None), asof)
            or (latest is not None and not _fresh(latest, asof))):
        reasons.append("OPTION_QUOTE_TIME_UNVERIFIED_OR_STALE")
    size = getattr(quote, "bid_size", None)
    if type(size) is not int or size < 0:
        reasons.append("BID_SIZE_UNAVAILABLE")
    if getattr(quote, "standard_deliverable", None) is not True:
        reasons.append("DELIVERABLE_UNVERIFIED")
    if (not all(type(x) in (int, float) and math.isfinite(x) for x in (quote.strike, quote.bid, quote.ask))
            or not (quote.strike > 0 and quote.ask >= quote.bid >= 0)):
        reasons.append("INVALID_QUOTE")
    return tuple(reasons)


def _row(quote, reasons: tuple[str, ...]) -> dict:
    return {
        "contract_symbol": quote.contract_symbol, "symbol": quote.symbol,
        "strike": quote.strike, "bid": quote.bid, "ask": quote.ask,
        "kind": quote.kind, "expiry": quote.expiry, "source": quote.source,
        "rejections": reasons,
    }


def scan(data, *, symbol: str, expiry: date, kind: str, nav: float, cash: float,
         shares: float = 0.0, asof: datetime, rate: float = 0.0,
         carry: float = 0.0, limits=None,
         clock: Callable[[], datetime] | None = None) -> ScanResult:
    """Rank verified quotes at fixed asof or call clock after live acquisition."""
    symbol = symbol.strip().upper()
    kind = kind.upper()
    if not isinstance(asof, datetime) or asof.utcoffset() is None:
        raise ValueError("asof must be timezone-aware")
    asof = asof.astimezone(timezone.utc)
    result = ScanResult(symbol, expiry, kind, asof, "error",
                        source=getattr(data, "source", None), rate=rate, carry=carry)

    def fail(code: str, message: str) -> ScanResult:
        return replace(result, error_code=code, message=message)

    if not symbol or kind not in ("P", "C") or type(expiry) is not date:
        return fail("INVALID_REQUEST", "Enter a symbol, listed expiration and strategy.")
    if not all(math.isfinite(x) for x in (nav, cash, shares, rate, carry)) or nav <= 0 or min(cash, shares) < 0:
        return fail("INVALID_ACCOUNT_INPUT", "Enter valid account and model inputs.")

    try:
        if expiry not in data.expirations(symbol):
            return fail("EXPIRY_NOT_LISTED", "Choose a listed expiration for this symbol.")
        prepare_scan = getattr(data, "prepare_scan", None)
        if callable(prepare_scan):
            prepare_scan(symbol, expiry)
        chain = data.chain(symbol, expiry)
    except MarketDataError as exc:
        message = getattr(exc, "public_message", None)
        return fail("LIVE_DATA_UNAVAILABLE", message or "Verified live coverage is unavailable for this scan.")

    if clock is not None:
        cutoff = clock()
        if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
            raise ValueError("clock must return a timezone-aware datetime")
        asof = cutoff.astimezone(timezone.utc)
        result = replace(result, asof=asof)
    result = replace(result, source=chain.source, warnings=tuple(chain.warnings))
    tagged = [(q, _quote_rejections(q, symbol, expiry, asof, side), side)
              for side, quotes in (("C", chain.calls), ("P", chain.puts)) for q in quotes]
    counts = Counter((side, q.strike) for q, reasons, side in tagged if not reasons)
    tagged = [
        (q, ("DUPLICATE_CONTRACT_STRIKE",) if not reasons and counts[side, q.strike] > 1 else reasons, side)
        for q, reasons, side in tagged
    ]
    if (getattr(chain, "live_verified", None) is not True or chain.delay_minutes != 0
            or chain.symbol != symbol or chain.expiry != expiry
            or not _fresh(chain.asof, asof)
            or (getattr(chain, "latest_asof", None) is not None
                and not _fresh(chain.latest_asof, asof))):
        rejected = tuple(_row(q, ("LIVE_COVERAGE_UNVERIFIED_OR_STALE", *reasons))
                         for q, reasons, side in tagged if side == kind)
        result = replace(result, rejected=rejected)
        return fail("LIVE_COVERAGE_UNVERIFIED_OR_STALE", "Live stock and option coverage could not be verified.")

    selected = [q for q, reasons, side in tagged if side == kind and not reasons]
    rejected = tuple(_row(q, reasons) for q, reasons, side in tagged if side == kind and reasons)
    result = replace(result, rejected=rejected)
    if not selected:
        return fail("LIVE_CONTRACT_COVERAGE_UNAVAILABLE", "No contracts of this type have verified live quotes.")

    calendar = _xnys_calendar()
    if calendar is None:
        code = "MARKET_SESSION_UNVERIFIED"
        result = replace(result, rejected=(*rejected, *(_row(q, (code,)) for q in selected)))
        return fail(code, "Install the exchange calendar to verify regular trading hours.")
    day = asof.astimezone(calendar.tz).date()
    if (not calendar.is_session(day)
            or not calendar.session_open(day) <= asof < calendar.session_close(day)):
        code = "OUTSIDE_REGULAR_SESSION"
        result = replace(result, rejected=(*rejected, *(_row(q, (code,)) for q in selected)))
        return fail(code, "Verified scanning runs during the regular trading session.")
    try:
        from quant.pricing import ET, years_to_expiry
        from quant.rv import forecast_volatility
        from quant.surface import build_surface
        from quant.density import (physical_from_surface, physical_from_history,
                                   blend_distributions, distribution_disagreement)
        from research.qualitative import analyze
        from strategy.selector import RiskLimits, evaluate_candidate, rank_candidates
    except ImportError:
        code = "MODEL_DEPENDENCY_UNAVAILABLE"
        result = replace(result, rejected=(*rejected, *(_row(q, (code,)) for q in selected)))
        return fail(code, "Install requirements-v2.txt to run the models.")

    limits = limits if limits is not None else RiskLimits()
    today = asof.astimezone(ET).date()
    sessions = sessions_between(today, expiry)
    if not calendar.is_session(expiry):
        code = "EXPIRY_SESSION_UNVERIFIED"
        result = replace(result, rejected=(*rejected, *(_row(q, (code,)) for q in selected)))
        return fail(code, "The listed expiration does not match an available trading session.")
    T = years_to_expiry(asof, expiry)
    try:
        daily = data.daily_bars(symbol)
    except MarketDataError as exc:
        code = "DAILY_HISTORY_UNAVAILABLE"
        result = replace(result, rejected=(*rejected, *(_row(q, (code,)) for q in selected)))
        return fail(code, getattr(exc, "public_message", None) or "Daily price history is unavailable.")
    try:
        fundamentals = data.fundamentals(symbol)
    except MarketDataError as exc:
        code = "EVENT_DATA_UNAVAILABLE"
        result = replace(result, rejected=(*rejected, *(_row(q, (code,)) for q in selected)))
        return fail(code, getattr(exc, "public_message", None) or "Earnings and dividend information is unavailable.")
    try:
        if T <= 0 or sessions is None or not math.isfinite(chain.spot) or chain.spot <= 0:
            raise ValueError("Invalid expiry, market calendar or underlying price")
        completed = [i for i, timestamp in enumerate(daily.timestamps)
                     if timestamp.utcoffset() is not None and timestamp.astimezone(ET).date() < today]
        daily = replace(daily, **{field: tuple(getattr(daily, field)[i] for i in completed)
                                 for field in ("timestamps", "open", "high", "low", "close", "volume")})
        input_warnings = [f"Daily price history source: {daily.source}."]
        if not daily.adjusted:
            input_warnings.append("Daily price history is unadjusted; corporate actions may distort volatility estimates.")
        fundamental_source = getattr(fundamentals, "source", None)
        if fundamental_source:
            input_warnings.append(f"Fundamental and event data source: {fundamental_source}.")
        result = replace(result, warnings=(*result.warnings, *input_warnings))
        forecast = forecast_volatility(symbol, asof=asof, expiry=expiry, daily_bars=daily,
                                       trading_days_to_expiry=sessions)
        fit_quotes = [q for q, reasons, _ in tagged if not reasons]
        surface = build_surface(
            symbol, spot=chain.spot, expiry_T=T, rate=rate, carry=carry,
            strikes=[q.strike for q in fit_quotes], kinds=[q.kind for q in fit_quotes],
            bids=[q.bid for q in fit_quotes], asks=[q.ask for q in fit_quotes],
        )
        market = physical_from_surface(surface, forecast)
        historical = physical_from_history(symbol, daily, forecast, spot=chain.spot)
        distribution = blend_distributions(market, historical)
    except (MarketDataError, ValueError, ArithmeticError):
        code = "MODEL_INPUT_UNAVAILABLE"
        result = replace(result, rejected=(*rejected, *(_row(q, (code,)) for q in selected)))
        return fail(code, "The model could not fit the verified quotes or obtain required inputs.")

    evaluated = []
    model_errors = []
    quote_by_strike = {}
    for q in selected:
        quote_by_strike[q.strike] = q
        try:
            report = analyze(symbol, spot=chain.spot, expiry=expiry, today=today, side=kind,
                             strike=q.strike, fundamentals=fundamentals, daily=daily, chain=chain)
            candidate = evaluate_candidate(
                symbol=symbol, expiry=expiry, kind=kind, strike=q.strike, bid=q.bid, ask=q.ask,
                bid_size=q.bid_size, open_interest=q.open_interest, surface=surface,
                distribution=distribution, secondary_distribution=None, spot=chain.spot,
                rate=rate, carry=carry, nav=nav, cash=cash, limits=limits,
                held_symbol=symbol if kind == "C" else None, qualitative=report, shares_held=shares,
            )
            reasons = list(candidate.rejections)
            earnings = getattr(fundamentals, "next_earnings", None)
            if limits.block_earnings_in_window and (not isinstance(earnings, datetime)
                    or earnings.utcoffset() is None or earnings.astimezone(ET).date() < today
                    or getattr(fundamentals, "earnings_is_estimate", None) is not False):
                reasons.append("EARNINGS_STATUS_UNVERIFIED")
            dividend = getattr(fundamentals, "ex_dividend", None)
            if (kind == "C" and limits.block_ex_dividend_calls
                    and (type(dividend) is not date or dividend < today)
                    and getattr(fundamentals, "dividend_rate", None) != 0):
                reasons.append("EX_DIVIDEND_STATUS_UNVERIFIED")
            disagreement = distribution_disagreement(
                market, historical, kind=kind, strike=q.strike, credit=candidate.credit_net / 100.0,
            )
            if (disagreement["edge_spread_pct_of_mean"] > limits.max_model_disagreement
                    and disagreement["edge_mean"] > 0):
                reasons.append("MODELS_DISAGREE_TOO_MUCH")
            if not math.isfinite(candidate.score):
                reasons.append("MODEL_SCORE_UNAVAILABLE")
            evaluated.append(replace(candidate, disagreement=disagreement, rejections=tuple(reasons)))
        except (ValueError, ArithmeticError):
            model_errors.append(_row(q, ("CONTRACT_MODEL_ERROR",)))

    result = replace(result, warnings=tuple(dict.fromkeys(
        (*result.warnings, *forecast.warnings, *surface.warnings, *distribution.warnings)
    )), rejected=(*rejected, *model_errors))
    if not evaluated:
        return fail("CONTRACT_MODELS_UNAVAILABLE", "No contract could be scored by the models.")

    def scored_row(candidate) -> dict:
        quote = quote_by_strike[candidate.strike]
        row = {**asdict(candidate), **_row(quote, candidate.rejections)}
        if kind == "C":
            row["stock_plus_call_max_loss"] = max(0.0, chain.spot * 100.0 - candidate.credit_net)
        return row

    ranked, excluded = rank_candidates(evaluated)
    return replace(result, status="ok" if ranked else "no_trade",
                   message="" if ranked else "No contract passed every selection rule.",
                   candidates=tuple(scored_row(c) for c in ranked),
                   rejected=(*result.rejected, *(scored_row(c) for c in excluded)))
