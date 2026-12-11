"""Predeclared held-out promotion gate; never fits or selects a model."""
from dataclasses import dataclass
from datetime import date
import math


@dataclass(frozen=True)
class YearResult:
    year: int
    count: int
    gross_return: float
    trading_costs: float
    max_drawdown: float
    brier: float
    calibration_error: float

    @property
    def net_return(self):
        return self.gross_return - self.trading_costs


def champion_gate(champion, challenger, *, holdout_start, holdout_end,
                  required_years, min_count_per_year, max_brier,
                  max_calibration_error, max_drawdown, min_net_improvement=0.0):
    """Compare same-universe, held-out annual evaluations after costs.

    Caller must independently attest point-in-time splits, matched observations,
    probability calibration, return normalization and cost provenance. Gate
    checks metrics, not those upstream facts. No promotion on missing evidence.
    Returns (passes, reasons).
    """
    reasons = []
    if (not isinstance(holdout_start, date) or not isinstance(holdout_end, date)
        or holdout_start > holdout_end or not required_years or min_count_per_year < 1
        or not all(math.isfinite(x) and x >= 0 for x in
                   (max_brier, max_calibration_error, max_drawdown, min_net_improvement))):
        raise ValueError("invalid gate configuration")
    years = set(required_years)
    if len(years) != len(required_years) or any(y < holdout_start.year or y > holdout_end.year for y in years):
        raise ValueError("required years must be unique and inside holdout")
    def index(rows):
        result = {}
        for row in rows:
            if row.year in result:
                raise ValueError("duplicate year")
            result[row.year] = row
        return result
    a, b = index(champion), index(challenger)
    if set(a) != years or set(b) != years:
        return False, ("missing or unexpected holdout years",)
    for year in sorted(years):
        base, test = a[year], b[year]
        if base.count < min_count_per_year or test.count != base.count:
            reasons.append(f"{year}: insufficient or unmatched sample count")
        for row in (base, test):
            metrics = (row.gross_return, row.trading_costs, row.max_drawdown, row.brier, row.calibration_error)
            if not all(math.isfinite(v) for v in metrics) or row.trading_costs < 0 or not 0 <= row.max_drawdown <= 1 or not 0 <= row.brier <= 1 or not 0 <= row.calibration_error <= 1:
                reasons.append(f"{year}: invalid metrics")
                break
        if test.brier > max_brier or test.calibration_error > max_calibration_error:
            reasons.append(f"{year}: probability calibration threshold failed")
        if test.brier > base.brier or test.calibration_error > base.calibration_error:
            reasons.append(f"{year}: probability performance is weaker than the benchmark")
        if test.max_drawdown > max_drawdown or test.max_drawdown > base.max_drawdown:
            reasons.append(f"{year}: drawdown threshold failed")
        if test.net_return <= base.net_return + min_net_improvement:
            reasons.append(f"{year}: net improvement threshold failed")
    return not reasons, tuple(reasons)
