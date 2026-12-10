"""Offline, illustrative option scenarios for testing the workbench."""

from datetime import date


def preview(symbols: list[str], expiry: date, kind: str, nav: float,
            cash: float, shares: float) -> dict:
    """Return fixed hypothetical contract outcomes with no market data."""
    results = []
    for symbol in symbols:
        spot = 10.0
        strike = 9.0 if kind == "P" else 11.0
        credit = 20.0
        collateral = strike * 100 if kind == "P" else spot * 100
        terminal_prices = (7.0, 9.0, 10.0, 11.0, 13.0)
        payoffs = [
            credit - 100 * max(strike - price, 0)
            if kind == "P" else credit - 100 * max(price - strike, 0)
            for price in terminal_prices
        ]
        loss_tail = max(0.0, -min(payoffs))
        probability = sum(
            price < strike if kind == "P" else price > strike
            for price in terminal_prices
        ) / len(terminal_prices)
        reasons = []
        if kind == "P" and collateral > nav * 0.25:
            reasons.append("COLLATERAL_EXCEEDS_CAP")
        if kind == "P" and collateral + nav * 0.10 > cash:
            reasons.append("INSUFFICIENT_CASH_AFTER_RESERVE")
        if kind == "C" and shares < 100:
            reasons.append("INSUFFICIENT_SHARES_TO_COVER")
        candidate = {
            "symbol": symbol,
            "contract_symbol": f"{symbol} synthetic {kind} {strike:g}",
            "expiry": expiry.isoformat(),
            "kind": kind,
            "strike": strike,
            "credit_net": credit,
            "collateral": collateral,
            "stock_plus_call_max_loss": spot * 100 - credit if kind == "C" else None,
            "risk": {
                "expected_pnl": sum(payoffs) / len(payoffs),
                "prob_assign": probability,
                "cvar_95": loss_tail,
            },
            "rejections": reasons,
        }
        results.append({
            "symbol": symbol,
            "expiry": expiry.isoformat(),
            "kind": kind,
            "source": "Synthetic example - fictional prices and scenarios",
            "status": "no_trade" if reasons else "ok",
            "message": "Offline example using fictional prices and equally weighted scenarios.",
            "warnings": [
                "Synthetic example. Prices are fictional and the scenarios assume zero fees.",
                "Each result assumes the full account independently.",
            ],
            "candidates": [] if reasons else [candidate],
            "rejected": [candidate] if reasons else [],
        })
    return {"status": "ok", "mode": "synthetic", "results": results}
