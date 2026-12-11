"""Robinhood U.S. nonprofessional equity-option fee estimates, pre-tax."""
from datetime import date
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP


CENT = Decimal("0.01")
SEC_RATE = Decimal("0.00002060")  # Effective April 4, 2026.
TAF_PAUSE_START = date(2026, 10, 1)
TAF_PAUSE_END = date(2026, 12, 31)


def option_fee(price_per_share: float, *, sell: bool, asof: date) -> float:
    """One opening or closing execution for one 100-share contract."""
    fee = Decimal("0.04")  # Per-contract combined options fees.
    if sell:
        notional = Decimal(str(price_per_share)) * 100
        fee += (notional * SEC_RATE).quantize(CENT, rounding=ROUND_CEILING)
        if not TAF_PAUSE_START <= asof <= TAF_PAUSE_END:
            fee += Decimal("0.00329").quantize(CENT, rounding=ROUND_HALF_UP)
    return float(fee)
