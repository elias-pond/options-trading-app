"""Trade-level risk and utility metrics.

Ranking by expected edge alone is wrong for an option seller. A short put with
$60 of expected edge and a $2,000 tail loss is a worse trade than one with $40
of edge and a $300 tail loss, even though the first looks better on a
spreadsheet. This module supplies the risk-adjusted view.

The objective we optimize is **expected log growth**:

    g = E[ log(1 + PnL / NAV) ]

which is the Kelly criterion for a repeated bet. It is the correct objective for
an account that compounds weekly, and it has the property we want: it is
maximized by a trade that balances edge against the chance of ruin, and it goes
to minus infinity as a loss approaches the whole account. A ranking by mean
edge has no such discipline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["TradeRisk", "evaluate_trade_risk", "kelly_fraction"]


@dataclass(frozen=True)
class TradeRisk:
    """Risk profile of selling one option contract."""
    expected_pnl: float          # dollars, mean under the physical measure
    std_pnl: float
    prob_loss: float             # P(P&L < 0)
    prob_assign: float           # P(finishes in the money); NOT P(early assignment)
    var_95: float                # loss at the 95th percentile, positive number
    var_99: float
    cvar_95: float               # mean loss beyond the 95th percentile
    cvar_99: float
    max_loss: float              # worst scenario on the grid (not a true bound)
    expected_log_growth: float   # E[log(1 + PnL/NAV)]
    log_growth_std: float
    return_on_collateral: float  # expected PnL / collateral committed
    edge_per_cvar: float         # expected PnL / CVaR95; NaN if CVaR is ~0


def _weighted_quantile_loss(pnl: np.ndarray, w: np.ndarray, alpha: float) -> float:
    """Loss (positive) at the ``alpha`` quantile of the P&L distribution."""
    order = np.argsort(pnl)
    p, ww = pnl[order], w[order]
    cdf = np.cumsum(ww) / ww.sum()
    q = float(np.interp(1.0 - alpha, cdf, p))
    return float(max(0.0, -q))


def _weighted_cvar_loss(pnl: np.ndarray, w: np.ndarray, alpha: float) -> float:
    """Mean loss beyond the ``alpha`` quantile, splitting the boundary scenario."""
    tail = 1.0 - alpha
    order = np.argsort(pnl)
    p, ww = pnl[order], w[order]
    ww = ww / ww.sum()
    cum = np.cumsum(ww)
    full = cum <= tail
    acc = float(np.dot(p[full], ww[full])) if np.any(full) else 0.0
    mass = float(ww[full].sum()) if np.any(full) else 0.0
    nxt = int(np.count_nonzero(full))
    if nxt < p.size and mass < tail:
        take = tail - mass
        acc += float(p[nxt]) * take
        mass += take
    if mass <= 0:
        return 0.0
    return float(max(0.0, -(acc / mass)))


def evaluate_trade_risk(pnl: np.ndarray, weights: np.ndarray, *, nav: float,
                        collateral: float) -> TradeRisk:
    """Compute the risk profile of a P&L distribution.

    Parameters
    ----------
    pnl : per-scenario P&L in dollars for one contract.
    weights : probability weights (need not be normalized).
    nav : current account value in dollars, used for the log-growth objective.
    collateral : capital committed by the trade, used for return-on-capital.
    """
    pnl = np.asarray(pnl, dtype=float)
    w = np.asarray(weights, dtype=float)
    if pnl.size != w.size or pnl.size == 0:
        raise ValueError("pnl and weights must be equal-length and non-empty")
    if nav <= 0:
        raise ValueError("nav must be positive")
    w = w / w.sum()

    mean = float(np.dot(w, pnl))
    var = float(np.dot(w, (pnl - mean) ** 2))
    std = math.sqrt(max(var, 0.0))

    # Log growth. Floor the wealth ratio at a small positive number so a total
    # loss is catastrophic (large negative) rather than -inf, which would make
    # the mean undefined.
    ratio = np.maximum(1.0 + pnl / nav, 1e-6)
    lg = np.log(ratio)
    lg_mean = float(np.dot(w, lg))
    lg_std = math.sqrt(max(float(np.dot(w, (lg - lg_mean) ** 2)), 0.0))

    cvar95 = _weighted_cvar_loss(pnl, w, 0.95)
    return TradeRisk(
        expected_pnl=mean,
        std_pnl=std,
        prob_loss=float(np.dot(w, pnl < 0)),
        prob_assign=float("nan"),   # filled in by the caller, which knows the strike
        var_95=_weighted_quantile_loss(pnl, w, 0.95),
        var_99=_weighted_quantile_loss(pnl, w, 0.99),
        cvar_95=cvar95,
        cvar_99=_weighted_cvar_loss(pnl, w, 0.99),
        max_loss=float(max(0.0, -pnl.min())),
        expected_log_growth=lg_mean,
        log_growth_std=lg_std,
        return_on_collateral=mean / collateral if collateral > 0 else float("nan"),
        edge_per_cvar=mean / cvar95 if cvar95 > 1e-9 else float("nan"),
    )


def kelly_fraction(pnl: np.ndarray, weights: np.ndarray, *, nav: float,
                   max_fraction: float = 1.0) -> float:
    """Growth-optimal fraction of NAV to commit to this trade.

    For a binary bet this reduces to the familiar ``edge / odds``. For a general
    P&L distribution we scale the trade by ``f`` and find the ``f`` that
    maximizes ``E[log(1 + f * PnL / NAV)]``, which is concave in ``f`` and
    therefore has a unique maximum.

    Returns a fraction in ``[0, max_fraction]``. A return of 0.0 means the
    trade has no positive growth-optimal size — i.e. it should not be taken at
    any size, which is a stronger statement than "small edge".
    """
    pnl = np.asarray(pnl, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    if nav <= 0:
        raise ValueError("nav must be positive")
    x = pnl / nav

    def growth(f: float) -> float:
        return float(np.dot(w, np.log(np.maximum(1.0 + f * x, 1e-9))))

    # Golden-section search on a concave objective.
    lo, hi = 0.0, float(max_fraction)
    if growth(hi) <= growth(0.0):
        # Even full size is worse than not trading; check for an interior peak.
        if growth(1e-4) <= growth(0.0):
            return 0.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = growth(c), growth(d)
    for _ in range(60):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = growth(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = growth(d)
        if abs(b - a) < 1e-7:
            break
    f_star = 0.5 * (a + b)
    return float(max(0.0, min(max_fraction, f_star))) if growth(f_star) > growth(0.0) else 0.0

