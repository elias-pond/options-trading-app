"""One-contract research results on a shared physical terminal distribution."""
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from quant.risk import evaluate_trade_risk
from ranker_fees import option_fee
from ranker_types import Chain, Contract, FeedUnavailable, ticker


ET = ZoneInfo("America/New_York")
CONFIG = json.loads(Path(__file__).with_name("ranker_config.json").read_text(encoding="utf-8"))
STRATEGIES = {"put", "owned", "buy-write"}
UNTESTED = "UNTESTED · Terminal-expiry model. Early assignment is excluded. Figures are pre-tax."


def _timestamp_is_fresh(timestamp, asof):
    if not isinstance(timestamp, datetime) or timestamp.utcoffset() is None:
        return False
    return 0 <= (asof - timestamp).total_seconds() <= CONFIG["max_quote_age_seconds"]


def _positive(value):
    return value is not None and math.isfinite(value) and value > 0


def _number(value, name, *, allow_zero=False):
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < 0 or (value == 0 and not allow_zero)):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} number.")
    return float(value)


def _market_ready(chain, asof, demo):
    if chain.status != ("demo" if demo else "verified"):
        return False
    if not _positive(chain.spot) or not _timestamp_is_fresh(chain.stock_quote_time, asof):
        return False
    return demo or all(_timestamp_is_fresh(side, asof) for side in (chain.stock_bid_time, chain.stock_ask_time))


def _regular_hours(asof):
    local = asof.astimezone(ET)
    return local.weekday() < 5 and time(9, 30) <= local.time() < time(16)


def _quote_issue(contract, asof, *, delta=True, require_side_times=False):
    if contract.standard is not True:
        return "Standard deliverable unverified"
    if not _timestamp_is_fresh(contract.quote_time, asof):
        return "Stale or missing option quote time"
    if require_side_times or contract.bid_time is not None or contract.ask_time is not None:
        if not all(_timestamp_is_fresh(side, asof) for side in (contract.bid_time, contract.ask_time)):
            return "Stale or missing option quote time"
    if not _positive(contract.bid) or not _positive(contract.bid_size):
        return "No displayed bid"
    if not _positive(contract.ask) or not _positive(contract.ask_size) or contract.ask < contract.bid:
        return "Invalid or missing ask"
    mid = (contract.bid + contract.ask) / 2
    if (contract.ask - contract.bid) / mid > CONFIG["max_relative_spread"]:
        return "Spread above 25% of midpoint"
    if contract.open_interest is None or contract.open_interest < CONFIG["min_open_interest"]:
        return "Open interest below 100 or unavailable"
    if delta and (contract.delta is None or not math.isfinite(contract.delta)
                  or abs(contract.delta) > CONFIG["max_abs_delta"]):
        return "Absolute delta above 0.45 or unavailable"
    return None


def _capital(chain, contract, strategy):
    if strategy == "put":
        return contract.strike * 100
    return 100 * (chain.stock_ask if strategy == "buy-write" else chain.spot)


def _event_warnings(chain, expiry, asof):
    if chain.events is None:
        return ["Earnings and ex-dividend coverage unverified."]
    warnings = []
    for event in chain.events:
        if (event.available_at is not None and event.available_at.utcoffset() is not None
                and event.available_at <= asof and asof.astimezone(ET).date() <= event.day <= expiry):
            labels = {"earnings": "EARNINGS", "ex_dividend": "EX-DIVIDEND · early-assignment risk"}
            if event.kind in labels:
                warnings.append(f"{labels[event.kind]} {event.day.isoformat()} ({event.source}).")
    return warnings


def evaluate(chain: Chain, contract: Contract, strategy: str, distribution, asof: datetime):
    capital = _capital(chain, contract, strategy)
    premium = contract.bid * 100
    fees = option_fee(contract.bid, sell=True, asof=asof.astimezone(ET).date())
    net_credit = premium - fees
    option_payoff = distribution.payoff(contract.kind, contract.strike) * 100
    pnl = net_credit - option_payoff
    if strategy == "put":
        breakeven = contract.strike - net_credit / 100
        worst = max(0.0, capital - net_credit)
    elif strategy == "owned":
        breakeven = contract.strike + net_credit / 100
        worst = None  # Opportunity loss relative to holding is unbounded.
    else:
        pnl = pnl + (distribution.prices - chain.stock_ask) * 100
        breakeven = chain.stock_ask - net_credit / 100
        if breakeven > contract.strike:
            breakeven = None
        worst = max(0.0, capital - net_credit)
    risk = evaluate_trade_risk(pnl, distribution.weights, nav=capital, collateral=capital)
    days = max(1, (contract.expiry - asof.astimezone(ET).date()).days)
    warnings = list(dict.fromkeys([*chain.warnings, *_event_warnings(chain, contract.expiry, asof),
                                   *distribution.warnings]))
    if contract.expiry == asof.astimezone(ET).date():
        warnings.append("Same-day outcome model UNTESTED. Annualization uses a one-day floor.")
    if strategy == "owned":
        warnings.append("Worst-case opportunity loss versus holding shares is unbounded.")
    if strategy == "buy-write":
        warnings.append("Buy-write estimates exclude cash dividends and early call assignment.")
    if risk.cvar_95 <= 1e-12 and risk.expected_pnl > 0:
        warnings.append("The scenario sample contains no average loss in its worst 5%.")
    return {
        "symbol": chain.symbol, "code": contract.code, "strategy": strategy, "spot": chain.spot,
        "strike": contract.strike, "expiry": contract.expiry.isoformat(), "premium": premium,
        "return_on_capital": risk.return_on_collateral,
        "annualized_return": risk.return_on_collateral * 365 / days,
        "premium_annualized": premium / capital * 365 / days,
        "breakeven": breakeven, "itm_probability": distribution.breach_probability(contract.kind, contract.strike),
        "expected_profit": risk.expected_pnl, "cvar95": risk.cvar_95, "worst_loss": worst,
        "quote_time": contract.quote_time.isoformat(), "warnings": warnings, "source": contract.source,
        "bid_time": contract.bid_time.isoformat() if contract.bid_time else None,
        "ask_time": contract.ask_time.isoformat() if contract.ask_time else None,
        "capital": capital, "opening_fees": fees, "premium_yield_per_day": premium / capital / days,
        "model": distribution.method,
    }


def _percentiles(values):
    if len(values) == 1:
        return [1.0]
    ordered = sorted(range(len(values)), key=values.__getitem__)
    percentiles = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[start]] == values[ordered[end]]:
            end += 1
        percentile = (start + end - 1) / (2 * (len(values) - 1))
        for index in ordered[start:end]:
            percentiles[index] = percentile
        start = end
    return percentiles


def rank(rows):
    eligible = [row for row in rows if math.isfinite(row["expected_profit"]) and row["expected_profit"] > 1e-9]
    edge = [row["expected_profit"] / row["cvar95"] if row["cvar95"] > 1e-12 else math.inf for row in eligible]
    income = [row["premium_yield_per_day"] for row in eligible]
    ranked = []
    for row, edge_pct, income_pct in zip(eligible, _percentiles(edge), _percentiles(income)):
        score = CONFIG["edge_risk_weight"] * edge_pct + CONFIG["premium_yield_weight"] * income_pct
        why = f"Net profit per dollar of tail loss ranked at the {edge_pct:.0%} percentile. Daily premium yield ranked at the {income_pct:.0%} percentile."
        ranked.append({**row, "score": score, "why": why})
    return sorted(ranked, key=lambda row: (-row["score"], row["symbol"], row["expiry"], row["strike"], row["code"]))


def _forecast(chain, bars, expiry, asof):
    from ranker_math.forecast import forecast

    return forecast(chain, bars, expiry, asof)


def scan(feed, request, *, clock=lambda: datetime.now(timezone.utc), forecast=_forecast):
    raw = request.get("tickers")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Enter at least one ticker.")
    symbols = list(dict.fromkeys(ticker(value) for value in raw.split(",") if value.strip()))
    if not 1 <= len(symbols) <= 20:
        raise ValueError("Enter between 1 and 20 tickers per scan.")
    strategy = request.get("strategy", "put")
    if not isinstance(strategy, str) or strategy not in STRATEGIES:
        raise ValueError("Choose a strategy.")
    demo = request.get("demo", False) is True
    horizon = request.get("max_dte", CONFIG["default_max_dte"])
    if type(horizon) is not int or not 0 <= horizon <= 90:
        raise ValueError("Maximum expiration must be an integer between 0 and 90 days.")
    max_strike = _number(request.get("max_strike"), "Maximum strike")
    capital_available = _number(request.get("capital_available"), "Capital available", allow_zero=True)
    max_per_stock = _number(request.get("max_per_stock"), "Maximum capital per stock", allow_zero=True)
    shares = request.get("shares") or {}
    if not isinstance(shares, dict) or any(type(value) is not int or value < 0 for value in shares.values()):
        raise ValueError("Owned shares must be a whole nonnegative number per ticker.")

    rows, messages, coverage = [], [], []
    stock_times = {}
    rejections = Counter()
    usable = set()
    for symbol in symbols:
        if strategy == "owned" and shares.get(symbol, 0) < 100:
            rejections["Fewer than 100 owned shares"] += 1
            messages.append(f"{symbol}: enter at least 100 owned shares to scan covered calls.")
            continue
        try:
            today = clock().astimezone(ET).date()
            end = today + timedelta(days=horizon)
            chain = feed.fetch(symbol, today, end)
            asof = clock()
            ready = _market_ready(chain, asof, demo)
            quote_state = chain.status if chain.status != "verified" or ready else "unverified"
            coverage.append({"symbol": symbol, "state": quote_state,
                             "calls": sum(contract.kind == "C" for contract in chain.contracts),
                             "puts": sum(contract.kind == "P" for contract in chain.contracts),
                             "source": chain.source})
            if not ready:
                detail = {"delayed": "DELAYED feed. Live rankings are unavailable.",
                          "closed": "Market closed. Live rankings are UNVERIFIED."}
                raise FeedUnavailable(detail.get(quote_state, "UNVERIFIED feed or stale underlying quote.")
                                      + " " + " ".join(chain.warnings))
            stock_times[symbol] = (chain.stock_bid_time, chain.stock_ask_time)
            if strategy == "buy-write" and not _positive(chain.stock_ask):
                raise FeedUnavailable("A current stock ask is needed for a buy-write.")
            if not chain.contracts:
                usable.add(symbol)
                messages.append(f"{symbol}: no contracts returned within the requested window.")
                continue
            bars = feed.history(symbol, asof)
        except FeedUnavailable as exc:
            messages.append(f"{symbol}: {exc}")
            continue

        usable.add(symbol)
        distributions = {}
        diagnostics = {}
        for contract in chain.contracts:
            if contract.kind != ("P" if strategy == "put" else "C") or not today <= contract.expiry <= end:
                continue
            issue = _quote_issue(contract, asof, require_side_times=not demo)
            if not _positive(contract.strike):
                issue = "Invalid strike"
            elif max_strike is not None and contract.strike > max_strike:
                issue = "Strike exceeds limit"
            elif any(limit is not None and _capital(chain, contract, strategy) > limit
                     for limit in (capital_available if strategy != "owned" else None, max_per_stock)):
                issue = "Capital exceeds limit"
            if issue is not None:
                rejections[issue] += 1
                continue
            if contract.expiry not in distributions:
                try:
                    distributions[contract.expiry] = forecast(chain, bars, contract.expiry, asof)
                    from ranker_math.surface import surface_warnings

                    diagnostics[contract.expiry] = surface_warnings(chain, contract.expiry)
                except ValueError as exc:
                    distributions[contract.expiry] = None
                    messages.append(f"{symbol} {contract.expiry}: {exc}")
            distribution = distributions[contract.expiry]
            if distribution is None:
                rejections["Distribution unavailable"] += 1
                continue
            row = evaluate(chain, contract, strategy, distribution, asof)
            row["warnings"].extend(diagnostics.get(contract.expiry, ()))
            if row["expected_profit"] <= 1e-9:
                rejections["No positive expected profit after costs"] += 1
            rows.append(row)

    if not demo and stock_times:
        finished = clock()
        in_session = _regular_hours(finished)
        current = {symbol for symbol, sides in stock_times.items()
                   if in_session and all(_timestamp_is_fresh(stamp, finished) for stamp in sides)}
        for entry in coverage:
            if entry["state"] == "verified" and entry["symbol"] not in current:
                entry["state"] = "unverified" if in_session else "closed"
                messages.append(f"{entry['symbol']}: market closed or stock quote aged out while the scan ran.")
        still_current = [row for row in rows if row["symbol"] in current
                         and all(_timestamp_is_fresh(datetime.fromisoformat(row[side]), finished)
                                 for side in ("bid_time", "ask_time"))]
        if len(still_current) < len(rows):
            rejections["Market closed or quote aged out during scan"] += len(rows) - len(still_current)
        rows = still_current
        usable.intersection_update(current)

    ranked = rank(rows)
    cannot_model = not rows and rejections["Distribution unavailable"] > 0
    quote_status = "demo" if demo else "unverified"
    if not demo:
        states = {entry["state"] for entry in coverage}
        if "delayed" in states:
            quote_status = "delayed"
        elif states == {"closed"}:
            quote_status = "closed"
        elif states == {"verified"} and len(coverage) == len(symbols):
            quote_status = "verified"
    return {"status": "ok" if usable and not cannot_model else "unavailable", "results": ranked[:5],
            "rejections": dict(rejections), "messages": messages, "status_label": UNTESTED,
            "total_eligible": len(ranked), "demo": demo, "premium_goal": CONFIG["premium_yield_goal"],
            "quote_status": quote_status, "market_data": coverage}


def review_position(feed, request, *, clock=lambda: datetime.now(timezone.utc), forecast=_forecast):
    symbol = ticker(str(request.get("symbol", "")))
    strategy = request.get("strategy", "put")
    if not isinstance(strategy, str) or strategy not in STRATEGIES:
        raise ValueError("Choose a strategy.")
    expiry = date.fromisoformat(str(request.get("expiry", "")))
    strike = _number(request.get("strike"), "Strike")
    premium = _number(request.get("premium"), "Premium collected per contract")
    if strike is None or premium is None:
        raise ValueError("Enter strike and total premium collected.")
    demo = request.get("demo", False) is True
    today = clock().astimezone(ET).date()
    if not today <= expiry <= today + timedelta(days=365):
        raise ValueError("Enter a listed expiration within the next year.")
    chain = feed.fetch(symbol, expiry, expiry)
    asof = clock()
    if not _market_ready(chain, asof, demo):
        state = {"delayed": "DELAYED feed", "closed": "Market closed"}.get(chain.status, "UNVERIFIED feed")
        raise FeedUnavailable(f"{state}. Current quotes are unavailable for this position.")
    kind = "P" if strategy == "put" else "C"
    current = next((c for c in chain.contracts if c.kind == kind and c.expiry == expiry and c.strike == strike), None)
    if current is None or _quote_issue(current, asof, delta=False, require_side_times=not demo):
        raise FeedUnavailable("A current, liquid two-sided quote is required for this position.")
    distribution = forecast(chain, feed.history(symbol, asof), expiry, asof)
    close_cost = current.ask * 100 + option_fee(current.ask, sell=False, asof=today)
    initial_fee = option_fee(premium / 100, sell=True, asof=today)
    expected_liability = distribution.expected_payoff(kind, strike) * 100
    hold_vs_close = close_cost - expected_liability
    events = _event_warnings(chain, expiry, asof)
    payoffs = -distribution.payoff(kind, strike) * 100
    capital = _capital(chain, current, "put" if kind == "P" else "owned")
    held_risk = evaluate_trade_risk(payoffs, distribution.weights, nav=capital, collateral=capital)
    action = "Hold" if hold_vs_close > 0 else "Close"
    detail = (f"Modelled expiry liability is ${expected_liability:.2f}. Buying back at the ask costs ${close_cost:.2f}. "
              f"Holding has ${held_risk.cvar_95:.2f} in modelled remaining tail liability.")
    replacements = []
    for other in chain.contracts:
        if (other.code == current.code or other.expiry != expiry or other.kind != kind
                or _quote_issue(other, asof, require_side_times=not demo) or (kind == "P" and other.strike > strike)):
            continue
        row = evaluate(chain, other, "put" if kind == "P" else "owned", distribution, asof)
        if row["expected_profit"] > max(0.0, hold_vs_close) and row["cvar95"] + close_cost < held_risk.cvar_95:
            replacements.append(row)
    if replacements:
        best = rank(replacements)[0]
        action = "Roll"
        detail += (f" A same-expiration move to strike ${best['strike']:.2f} improves modelled expected P&L "
                   "after the close cost and lowers tail loss on the shared horizon.")
    if not demo:
        finished = clock()
        if (not _regular_hours(finished) or not _market_ready(chain, finished, False)
                or _quote_issue(current, finished, delta=False, require_side_times=True)
                or (replacements and not all(_timestamp_is_fresh(datetime.fromisoformat(best[side]), finished)
                                             for side in ("bid_time", "ask_time")))):
            raise FeedUnavailable("Quotes aged out or the market closed during the review. Rankings are UNVERIFIED.")
    return {"action": action, "explanation": detail, "premium": premium,
            "net_close": premium - initial_fee - close_cost, "hold_vs_close_delta": hold_vs_close,
            "source": current.source, "quote_time": current.quote_time.isoformat(),
            "warnings": [*events, "Calculated for the option leg. Existing shares are held in each comparison.",
                         "Historical opening fee estimated using the current rate."], "status_label": UNTESTED}
