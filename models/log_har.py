"""Point-in-time Log-HAR forecasts for daily variance observations.

This module is research-only. Inputs are observations known at each origin, not
vendor-adjusted histories reconstructed after the fact. Variance must include
all intended trading and overnight periods and remain in consistent units.
"""
from dataclasses import dataclass
from datetime import date
import math


@dataclass(frozen=True)
class VarianceObservation:
    day: date
    available: date
    variance: float


def _validate(rows):
    rows = tuple(rows)
    if any(not isinstance(r.day, date) or not isinstance(r.available, date)
           or r.available < r.day or not math.isfinite(r.variance) or r.variance <= 0
           for r in rows):
        raise ValueError("observations require positive finite variance and valid dates")
    if any(a.day >= b.day for a, b in zip(rows, rows[1:])):
        raise ValueError("observation days must be strictly increasing")
    return rows


def _features(values):
    return [1.0, math.log(values[-1]),
            math.log(sum(values[-5:]) / 5),
            math.log(sum(values[-22:]) / 22)]


def _solve(a, b):
    a = [row[:] + [value] for row, value in zip(a, b)]
    for col in range(len(b)):
        pivot = max(range(col, len(b)), key=lambda i: abs(a[i][col]))
        if abs(a[pivot][col]) < 1e-14:
            raise ValueError("singular design; use a positive ridge penalty")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [v / scale for v in a[col]]
        for i in range(len(b)):
            if i != col:
                scale = a[i][col]
                a[i] = [x - scale * y for x, y in zip(a[i], a[col])]
    return [row[-1] for row in a]


@dataclass(frozen=True)
class LogHAR:
    coefficients: tuple
    smear: float
    cutoff: date
    horizon: int
    training_rows: int

    @classmethod
    def fit(cls, observations, cutoff, horizon=5, ridge=1e-6, min_rows=30):
        """Fit log mean next-horizon variance using only matured labels.

        Each historical feature row is constructed with observations available
        by its own origin. Its target uses the next `horizon` trading observations
        only when all were available by cutoff. Returns use in-sample Duan
        smearing; out-of-sample recalibration must be separately walk-forward.
        """
        rows = _validate(observations)
        if not isinstance(cutoff, date) or not isinstance(horizon, int) or horizon < 1 or ridge <= 0 or min_rows < 1:
            raise ValueError("invalid model settings")
        examples = []
        for i in range(21, len(rows) - horizon):
            origin = rows[i].day
            future = rows[i + 1:i + 1 + horizon]
            if origin > cutoff or any(r.available > cutoff for r in future):
                continue
            known = [r.variance for r in rows[:i + 1] if r.available <= origin]
            if len(known) < 22:
                continue
            examples.append((_features(known), math.log(sum(r.variance for r in future) / horizon)))
        if len(examples) < min_rows:
            raise ValueError("insufficient matured training rows")
        p = 4
        a = [[sum(x[i] * x[j] for x, _ in examples) + (ridge if i == j and i else 0)
              for j in range(p)] for i in range(p)]
        b = [sum(x[i] * y for x, y in examples) for i in range(p)]
        beta = _solve(a, b)
        smear = sum(math.exp(y - sum(v * c for v, c in zip(x, beta)))
                    for x, y in examples) / len(examples)
        return cls(tuple(beta), smear, cutoff, horizon, len(examples))

    def predict(self, observations, origin):
        rows = _validate(observations)
        if origin < self.cutoff:
            raise ValueError("cannot use model before its fit cutoff")
        known = [r.variance for r in rows if r.day <= origin and r.available <= origin]
        if len(known) < 22:
            raise ValueError("at least 22 available observations are required")
        x = _features(known)
        return math.exp(sum(v * c for v, c in zip(x, self.coefficients))) * self.smear
