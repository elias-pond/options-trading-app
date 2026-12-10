"""Read-only option-chain research using transparent cash and premium math."""
from __future__ import annotations

from datetime import date, datetime, time, timezone
import math
import re
from zoneinfo import ZoneInfo

from data.feeds import MarketDataError, _xnys_calendar
from engine import MAX_QUOTE_AGE_SECONDS
from strategy.selector import RiskLimits

MULTIPLIER = 100


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _quote_age(timestamp, asof):
    if not isinstance(timestamp, datetime) or timestamp.utcoffset() is None:
        return None
    return (asof - timestamp.astimezone(timezone.utc)).total_seconds()


def _two_sided_age_valid(older, newer, asof):
    older_age = _quote_age(older, asof)
    newer_age = _quote_age(newer, asof)
    return (older_age is not None and newer_age is not None
            and 0 <= newer_age <= older_age <= MAX_QUOTE_AGE_SECONDS)


def scan(provider, *, symbol, expiry, kind, nav, cash, shares, asof, clock=None):
    """Return a provisional contract preview, not model-ranked recommendations."""
    symbol = symbol.strip().upper()
    if (not re.fullmatch(r"[A-Z]{1,6}", symbol) or type(expiry) is not date
            or kind not in ("P", "C")):
        raise ValueError("Enter a valid symbol, expiration and strategy.")
    if (not all(_finite(value) for value in (nav, cash, shares))
            or nav <= 0 or cash < 0 or shares < 0 or not float(shares).is_integer()):
        raise ValueError("Enter valid account and share quantities.")
    if not isinstance(asof, datetime) or asof.utcoffset() is None:
        raise ValueError("The valuation time must include a timezone.")

    result = {
        "status": "error", "mode": "research", "symbol": symbol,
        "expiry": expiry.isoformat(), "kind": kind, "source": getattr(provider, "source", None),
        "asof": asof.astimezone(timezone.utc).isoformat(), "contracts": [], "rejected": [],
        "warnings": [],
    }
    try:
        if expiry not in provider.expirations(symbol):
            result.update(error_code="EXPIRY_NOT_LISTED", message="Choose a listed expiration for this symbol.")
            return result
        chain = provider.chain(symbol, expiry)
    except MarketDataError as error:
        result.update(error_code=getattr(error, "code", "MARKET_DATA_UNAVAILABLE"),
                      message=getattr(error, "public_message", None) or "Market data is unavailable.")
        return result

    if clock is not None:
        asof = clock()
        if not isinstance(asof, datetime) or asof.utcoffset() is None:
            raise ValueError("The valuation clock must include a timezone.")
    asof = asof.astimezone(timezone.utc)
    if chain.symbol != symbol or chain.expiry != expiry or not _finite(chain.spot) or chain.spot <= 0:
        result.update(error_code="INVALID_UNDERLYING_DATA", message="The underlying quote could not be verified.")
        return result

    limits = RiskLimits()
    result.update(
        asof=asof.isoformat(), source=chain.source, spot=chain.spot,
        stock_quote_asof=chain.asof.isoformat() if isinstance(chain.asof, datetime) else None,
        stock_quote_age_seconds=_quote_age(chain.asof, asof),
        stock_quote_latest_asof=chain.latest_asof.isoformat() if isinstance(chain.latest_asof, datetime) else None,
        limits={"max_collateral_pct": limits.max_collateral_pct,
                "cash_reserve_pct": limits.cash_reserve_pct,
                "fee_per_contract": limits.fee_per_contract,
                "max_spread_abs": limits.max_spread_abs,
                "max_spread_pct": limits.max_spread_pct,
                "max_quote_age_seconds": MAX_QUOTE_AGE_SECONDS},
        warnings=[*chain.warnings,
                  "Research preview only. Quote entitlement, contract deliverables, earnings and dividend dates remain unverified.",
                  "Premium and collateral assume a standard 100-share contract and are not model-ranked recommendations.",
                  "The model's risk, delta, earnings, dividend and expected-edge gates have not been applied.",
                  "Quotes may change before an order is placed. The fee is an estimate; actual brokerage charges may differ."],
    )
    global_reasons = []
    if not _two_sided_age_valid(chain.asof, chain.latest_asof, asof):
        global_reasons.append("UNDERLYING_QUOTE_UNVERIFIED_OR_STALE")
    calendar = _xnys_calendar()
    if calendar is None:
        global_reasons.append("MARKET_SESSION_UNVERIFIED")
    else:
        today = asof.astimezone(calendar.tz).date()
        if (not calendar.is_session(today)
                or not calendar.session_open(today) <= asof < calendar.session_close(today)):
            global_reasons.append("OUTSIDE_REGULAR_SESSION")
    if datetime.combine(expiry, time(16), ZoneInfo("America/New_York")) <= asof:
        global_reasons.append("EXPIRATION_PASSED")

    for quote in chain.puts if kind == "P" else chain.calls:
        reasons = list(global_reasons)
        age = _quote_age(quote.quote_asof, asof)
        strike = quote.strike if _finite(quote.strike) else None
        bid = quote.bid if _finite(quote.bid) else None
        ask = quote.ask if _finite(quote.ask) else None
        row = {
            "symbol": symbol, "expiry": expiry.isoformat(), "kind": kind,
            "contract_symbol": quote.contract_symbol, "strike": strike, "bid": bid, "ask": ask,
            "bid_size": quote.bid_size, "open_interest": quote.open_interest,
            "quote_asof": quote.quote_asof.isoformat() if isinstance(quote.quote_asof, datetime) else None,
            "quote_latest_asof": quote.quote_latest_asof.isoformat() if isinstance(quote.quote_latest_asof, datetime) else None,
            "quote_age_seconds": age, "rejections": reasons,
            "limitations": ["DELIVERABLE_UNVERIFIED", "LIVE_ENTITLEMENT_UNVERIFIED",
                            "EARNINGS_UNVERIFIED", "DIVIDEND_UNVERIFIED",
                            "MODEL_FILTERS_NOT_APPLIED", "HYPOTHETICAL_100_SHARE_SIZING"],
            "premium_at_bid": None, "premium_after_fee": None,
            "fee_per_contract": limits.fee_per_contract, "collateral": None,
            "return_on_collateral": None,
        }
        if quote.symbol != symbol or quote.expiry != expiry or quote.kind != kind:
            reasons.append("MISMATCHED_CONTRACT")
        if not re.fullmatch(re.escape(symbol) + expiry.strftime("%y%m%d") + kind + r"\d{8}", quote.contract_symbol):
            reasons.append("NONSTANDARD_CONTRACT_ROOT")
        if not _two_sided_age_valid(quote.quote_asof, quote.quote_latest_asof, asof):
            reasons.append("OPTION_QUOTE_UNVERIFIED_OR_STALE")
        valid_quote = (strike is not None and strike > 0 and bid is not None and ask is not None
                       and bid > 0 and ask >= bid)
        if not valid_quote:
            reasons.append("NO_VALID_TWO_SIDED_QUOTE")
        if type(quote.bid_size) is not int or quote.bid_size < limits.min_bid_size:
            reasons.append("BID_SIZE_TOO_SMALL_OR_UNAVAILABLE")
        if valid_quote:
            spread = ask - bid
            if spread > limits.max_spread_abs or spread / ((bid + ask) / 2) > limits.max_spread_pct:
                reasons.append("SPREAD_TOO_WIDE")
            if "NONSTANDARD_CONTRACT_ROOT" not in reasons:
                gross = MULTIPLIER * bid
                net = gross - limits.fee_per_contract
                row.update(premium_at_bid=gross, premium_after_fee=net)
                if net <= 0:
                    reasons.append("FEE_CONSUMES_CREDIT")
                if kind == "P":
                    collateral = MULTIPLIER * strike
                    row.update(collateral=collateral, return_on_collateral=net / collateral)
                    if collateral > limits.max_collateral_pct * nav:
                        reasons.append("COLLATERAL_EXCEEDS_CAP")
                    if collateral + limits.fee_per_contract + limits.cash_reserve_pct * nav > cash:
                        reasons.append("INSUFFICIENT_CASH_AFTER_RESERVE")
                else:
                    if shares < MULTIPLIER:
                        reasons.append("INSUFFICIENT_SHARES_TO_COVER")
                    if cash < limits.fee_per_contract:
                        reasons.append("INSUFFICIENT_CASH_FOR_FEE")
        (result["rejected"] if reasons else result["contracts"]).append(row)

    result["contracts"].sort(key=lambda row: (row["strike"], row["contract_symbol"]))
    result["rejected"].sort(key=lambda row: (row["strike"] is None, row["strike"] or 0, row["contract_symbol"]))
    if not result["contracts"] and not result["rejected"]:
        result.update(error_code="NO_CONTRACTS_RETURNED", message="The provider returned no contracts for this strategy.")
        return result
    result.update(status="research", message="Provisional option-chain preview. No contract has passed the full model and verification gates.")
    if global_reasons:
        result.update(status="error", error_code=global_reasons[0],
                      message="Fresh market quotes or a regular trading session could not be verified.")
    elif result["rejected"] and not result["contracts"] and all(
            "OPTION_QUOTE_UNVERIFIED_OR_STALE" in row["rejections"] for row in result["rejected"]):
        result.update(status="error", error_code="OPTION_QUOTES_UNVERIFIED_OR_STALE",
                      message="Fresh option quotes could not be verified for this strategy.")
    return result
