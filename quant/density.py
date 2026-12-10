"""The physical (real-world) terminal price distribution.

This is the module that decides whether a trade has positive expected value.

The market prices options under the risk-neutral measure Q. The payoff a short
option seller actually suffers happens under the physical measure P. The
difference between the two is the risk premium, and it is the entire source of
edge for an option seller. So the selector needs E^P[payoff], not E^Q[payoff],
and this module builds P.

Two independent constructions, deliberately kept separate
---------------------------------------------------------
1. **Volatility-scaled risk-neutral density** (market shape, physical level).
   We take the risk-neutral density extracted from the fitted SVI surface and
   rescale its log-return dispersion from the market's implied variance to our
   HAR-RV forecast variance:

       x_P = mu_P + (x_Q - mu_Q) * sqrt(V_P / V_Q)

   This keeps the market's *shape* — its skew, its wing fatness, its forward
   looking event risk — while correcting the *level* to our physical forecast.
   It is the cleanest expression of the variance risk premium.

2. **Filtered historical simulation** (historical shape, physical level).
   Standardized historical residuals are resampled in blocks and rescaled to
   the forecast variance. This keeps the *historical* tail, including the jumps
   the market may not be pricing.

Why both: construction 1 inherits the market's risk premia embedded in the
shape, which can make the left tail look thinner than it is. Construction 2 is
backward-looking and can miss a known upcoming event. Neither is trustworthy
alone, so we compute both, blend them for the central estimate, and report the
disagreement as **model uncertainty**. A candidate whose two distributions
disagree materially about the left tail is not a candidate we want to sell.

Drift
-----
At a 1-7 day horizon, drift is not forecastable. We default the physical drift
to **zero**, so every dollar of estimated edge is attributable to the variance
risk premium and skew rather than to a directional bet. Note the direction of
this choice: for a short put, a higher drift would *increase* apparent edge, so
zero is the conservative assumption.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "TerminalDistribution",
    "physical_from_surface",
    "physical_from_history",
    "blend_distributions",
    "distribution_disagreement",
]

TRADING_DAYS = 252.0
MIN_SIGMA = 1e-6


@dataclass(frozen=True)
class TerminalDistribution:
    """A weighted sample of terminal underlying prices at expiry.

    Stored as a weighted sample rather than a parametric form so that expected
    payoffs, breach probabilities and tail losses are all plain integrals with
    no distributional assumption leaking into the risk numbers.
    """
    symbol: str
    spot: float
    prices: np.ndarray           # terminal price per scenario
    weights: np.ndarray          # probability weights, sum to 1
    method: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        w = np.asarray(self.weights, dtype=float)
        if w.size != np.asarray(self.prices).size:
            raise ValueError("prices and weights must be the same length")
        if w.size == 0:
            raise ValueError("distribution is empty")
        if np.any(w < -1e-12):
            raise ValueError("negative probability weight")
        total = float(w.sum())
        if not math.isfinite(total) or total <= 0:
            raise ValueError("weights do not sum to a positive finite value")

    # -- basic moments ---------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.prices.size)

    @property
    def mean(self) -> float:
        return float(np.dot(self.weights, self.prices) / self.weights.sum())

    @property
    def variance(self) -> float:
        w = self.weights / self.weights.sum()
        m = float(np.dot(w, self.prices))
        return float(np.dot(w, (self.prices - m) ** 2))

    @property
    def std(self) -> float:
        return math.sqrt(max(self.variance, 0.0))

    def log_return_variance(self) -> float:
        """Variance of ln(S_T / S_0) — the quantity the vol forecast targets."""
        w = self.weights / self.weights.sum()
        x = np.log(np.maximum(self.prices, 1e-12) / self.spot)
        m = float(np.dot(w, x))
        return float(np.dot(w, (x - m) ** 2))

    # -- contract-level queries -----------------------------------------
    def payoff(self, kind: str, strike: float) -> np.ndarray:
        """Per-share option payoff at expiry for each scenario."""
        s = self.prices
        if kind == "P":
            return np.maximum(0.0, strike - s)
        if kind == "C":
            return np.maximum(0.0, s - strike)
        raise ValueError(f"kind must be 'C' or 'P', got {kind!r}")

    def expected_payoff(self, kind: str, strike: float) -> float:
        """E^P[per-share payoff]. Multiply by 100 for one contract."""
        w = self.weights / self.weights.sum()
        return float(np.dot(w, self.payoff(kind, strike)))

    def breach_probability(self, kind: str, strike: float) -> float:
        """P^P(option finishes in the money). *Not* P(early assignment)."""
        w = self.weights / self.weights.sum()
        itm = self.payoff(kind, strike) > 0
        return float(np.dot(w, itm))

    def quantile(self, q: float) -> float:
        """Weighted quantile of the terminal price."""
        if not 0.0 <= q <= 1.0:
            raise ValueError("quantile must be in [0,1]")
        order = np.argsort(self.prices)
        p = self.prices[order]
        w = self.weights[order]
        cdf = np.cumsum(w) / w.sum()
        return float(np.interp(q, cdf, p))

    def pnl_distribution(self, kind: str, strike: float, credit: float,
                         *, shares: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
        """Return (pnl, weights) for selling one contract at ``credit`` per share.

        ``credit`` is the net premium received per share after fees.
        """
        pnl = shares * (credit - self.payoff(kind, strike))
        return pnl, self.weights / self.weights.sum()

    def cvar(self, kind: str, strike: float, credit: float, *, alpha: float = 0.95,
             shares: float = 100.0) -> float:
        """Expected shortfall of the short position's P&L.

        Returns a **positive number equal to the average loss** in the worst
        ``1-alpha`` of outcomes (so 0.0 means no loss in the tail). Callers
        should compare it against a loss budget.

        The boundary scenario is split proportionally so the tail mass is
        exactly ``1-alpha`` rather than snapping to whichever scenario happens
        to straddle the cutoff — that snapping makes CVaR discontinuous in the
        strike, which would make ranking unstable.
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0,1)")
        pnl, w = self.pnl_distribution(kind, strike, credit, shares=shares)
        order = np.argsort(pnl)
        p = pnl[order]
        ww = w[order]

        tail_mass = 1.0 - alpha
        cum = np.cumsum(ww)
        full = cum <= tail_mass
        acc_pnl = float(np.dot(p[full], ww[full])) if np.any(full) else 0.0
        acc_mass = float(ww[full].sum()) if np.any(full) else 0.0

        # Proportional share of the scenario straddling the cutoff.
        nxt = int(np.count_nonzero(full))
        if nxt < p.size and acc_mass < tail_mass:
            take = tail_mass - acc_mass
            acc_pnl += float(p[nxt]) * take
            acc_mass += take

        if acc_mass <= 0:
            return 0.0
        avg = acc_pnl / acc_mass
        return float(max(0.0, -avg))


# --------------------------------------------------------------------------
# construction 1: volatility-scaled risk-neutral density
# --------------------------------------------------------------------------
def physical_from_surface(surface, forecast, *, drift: float = 0.0,
                          n_grid: int = 1201, tail_sigma: float = 6.0
                          ) -> TerminalDistribution:
    """Rescale the surface's risk-neutral density to the physical vol forecast.

    ``drift`` is the annualized physical drift; the default of 0.0 attributes
    all edge to the variance risk premium (see the module docstring).
    """
    T = float(surface.expiry_T)
    spot = float(surface.forward) / math.exp((surface.rate - surface.carry) * T)

    v_q = float(surface.total_variance(surface.forward))
    if not math.isfinite(v_q) or v_q <= 0:
        raise ValueError(f"{surface.symbol}: non-positive implied variance")
    v_p = float(forecast.total_variance)
    if not math.isfinite(v_p) or v_p <= 0:
        raise ValueError(f"{surface.symbol}: non-positive forecast variance")

    scale = math.sqrt(v_p / v_q)
    warnings = list(forecast.warnings)

    # Work in log-return space on a wide grid so the tails are represented.
    sigma_q = math.sqrt(v_q)
    lo, hi = -tail_sigma * sigma_q, tail_sigma * sigma_q
    x = np.linspace(lo, hi, n_grid)
    strikes = spot * np.exp(x)
    dens, area = surface.risk_neutral_density(strikes)
    if area <= 0 or not math.isfinite(area):
        raise ValueError(f"{surface.symbol}: risk-neutral density is degenerate")

    # Breeden-Litzenberger returns a density in *price* space (per unit K).
    # We are reweighting onto a log-return grid, so the change-of-variable
    # Jacobian dK/dx = K must be applied. Without it the moments are wrong:
    # the distribution is systematically shifted toward high prices and its
    # variance is overstated.
    w_q = dens * strikes
    w_q = w_q / w_q.sum()

    # Moments of Q in log-return space, measured on the actual density rather
    # than assumed from the ATM quote. The integrated variance across a skewed
    # smile exceeds the ATM variance, so scaling by the ATM number would leave
    # the physical distribution too wide.
    mu_q = float(np.dot(w_q, x))
    var_q = float(np.dot(w_q, (x - mu_q) ** 2))
    if var_q <= 0 or not math.isfinite(var_q):
        raise ValueError(f"{surface.symbol}: degenerate risk-neutral variance")

    scale = math.sqrt(v_p / var_q)
    mu_p = drift * T
    x_p = mu_p + (x - mu_q) * scale
    prices_p = spot * np.exp(x_p)

    if abs(scale - 1.0) > 0.35:
        warnings.append(
            f"Physical/implied variance ratio {v_p / var_q:.2f} is far from 1; "
            "the historical and implied vol estimates disagree strongly."
        )

    return TerminalDistribution(symbol=surface.symbol, spot=spot,
                                prices=prices_p, weights=w_q,
                                method="surface-scaled",
                                warnings=tuple(warnings))


# --------------------------------------------------------------------------
# construction 2: filtered historical simulation
# --------------------------------------------------------------------------
def _block_bootstrap(z: np.ndarray, n_scen: int, horizon: int,
                     block: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap of ``horizon`` standardized residuals per scenario."""
    n = z.size
    if n < block * 2:
        raise ValueError("Not enough residuals for the requested block length")
    n_blocks = int(math.ceil(horizon / block))
    starts = rng.integers(0, n - block + 1, size=(n_scen, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_scen, -1)
    idx = idx[:, :horizon]
    return z[idx].sum(axis=1)


def physical_from_history(symbol: str, daily_bars, forecast, *, spot: float,
                          drift: float = 0.0, n_scen: int = 20000, block: int = 2,
                          seed: int = 20261209) -> TerminalDistribution:
    """Filtered historical simulation scaled to the forecast variance.

    Standardizes historical daily log returns by a rolling local volatility,
    block-resamples the residuals to preserve serial dependence, then rescales
    the resulting horizon return to the HAR forecast variance. The historical
    tail shape (including jumps) is preserved; only the scale is forward-looking.

    ``spot`` is the current underlying price and must be supplied explicitly so
    that this distribution and the surface-derived one are anchored to the same
    reference price. Anchoring to the last bar close instead would silently
    compare two distributions about different starting points whenever the
    quote and the daily series disagree.
    """
    closes = np.asarray(daily_bars.close, dtype=float)
    if closes.size < 80:
        raise ValueError(f"{symbol}: need >=80 daily closes for FHS, got {closes.size}")
    logs = np.log(closes)
    rets = np.diff(logs)
    rets = rets[np.isfinite(rets)]

    # Rolling local vol, strictly backward-looking.
    win = 20
    if rets.size <= win + 5:
        raise ValueError(f"{symbol}: insufficient returns for local volatility")
    csum = np.concatenate([[0.0], np.cumsum(rets)])
    csum2 = np.concatenate([[0.0], np.cumsum(rets ** 2)])
    idx = np.arange(win, rets.size)
    mean = (csum[idx] - csum[idx - win]) / win
    var = (csum2[idx] - csum2[idx - win]) / win - mean ** 2
    local = np.sqrt(np.maximum(var, 1e-12))
    z = (rets[idx] - mean) / local
    z = z[np.isfinite(z)]
    if z.size < 40:
        raise ValueError(f"{symbol}: too few usable standardized residuals")

    horizon = max(1, int(round(forecast.trading_days)))
    rng = np.random.default_rng(seed)
    agg = _block_bootstrap(z, n_scen, horizon, block, rng)
    # Standardize the resampled aggregate so it has unit variance before
    # scaling to the forecast (the raw sum's variance is not exactly `horizon`).
    agg_std = float(np.std(agg))
    if agg_std <= 0:
        raise ValueError(f"{symbol}: degenerate residual bootstrap")
    agg = agg / agg_std

    v_p = float(forecast.total_variance)
    x = drift * forecast.horizon_days / 365.0 + math.sqrt(v_p) * agg
    prices = float(spot) * np.exp(x)

    warnings = list(forecast.warnings)
    warnings.append(
        f"FHS used {z.size} standardized residuals over a {horizon}-session "
        f"horizon with block length {block}."
    )
    return TerminalDistribution(symbol=symbol, spot=float(spot),
                                prices=prices, weights=np.full(n_scen, 1.0 / n_scen),
                                method="filtered-historical",
                                warnings=tuple(warnings))


# --------------------------------------------------------------------------
# blending and disagreement
# --------------------------------------------------------------------------
def blend_distributions(a: TerminalDistribution, b: TerminalDistribution,
                        *, weight_a: float = 0.5) -> TerminalDistribution:
    """Mix two distributions on a common price grid.

    Uses a histogram onto a shared log-price grid so that the mixture is a
    proper distribution rather than a concatenation of unequal supports.
    """
    if not 0.0 <= weight_a <= 1.0:
        raise ValueError("weight_a must be in [0,1]")
    if a.symbol != b.symbol:
        raise ValueError(f"cannot blend {a.symbol} with {b.symbol}")
    if abs(a.spot - b.spot) > 1e-6 * max(a.spot, b.spot):
        raise ValueError(
            f"cannot blend distributions anchored at different spots "
            f"({a.spot:.4f} vs {b.spot:.4f}); they are not the same trade"
        )
    lo = min(float(a.prices.min()), float(b.prices.min()))
    hi = max(float(a.prices.max()), float(b.prices.max()))
    if not (lo > 0 and hi > lo):
        raise ValueError("cannot blend distributions with non-positive prices")
    grid = np.exp(np.linspace(math.log(lo), math.log(hi), 2001))

    def onto(d: TerminalDistribution) -> np.ndarray:
        hist, _ = np.histogram(np.log(d.prices), bins=np.log(grid), weights=d.weights)
        total = hist.sum()
        return hist / total if total > 0 else np.full(hist.size, 1.0 / hist.size)

    mixed = weight_a * onto(a) + (1.0 - weight_a) * onto(b)
    centers = np.sqrt(grid[:-1] * grid[1:])
    total = mixed.sum()
    if total <= 0:
        raise ValueError("blend produced no mass")
    return TerminalDistribution(
        symbol=a.symbol, spot=a.spot, prices=centers, weights=mixed / total,
        method=f"blend({a.method} {weight_a:.0%}, {b.method} {1 - weight_a:.0%})",
        warnings=tuple(dict.fromkeys(a.warnings + b.warnings)),
    )


def distribution_disagreement(a: TerminalDistribution, b: TerminalDistribution,
                              *, kind: str, strike: float,
                              credit: float) -> dict:
    """Quantify how much two constructions disagree about a specific trade.

    Returned values are the two edge estimates and the spread between them.
    A large ``edge_spread`` relative to ``edge_mean`` means the trade's
    profitability is a modeling artifact rather than a robust signal.
    """
    ea = credit - a.expected_payoff(kind, strike)
    eb = credit - b.expected_payoff(kind, strike)
    pa = a.breach_probability(kind, strike)
    pb = b.breach_probability(kind, strike)
    ca = a.cvar(kind, strike, credit)
    cb = b.cvar(kind, strike, credit)
    mean = 0.5 * (ea + eb)
    return {
        "edge_a": float(ea), "edge_b": float(eb),
        "edge_mean": float(mean),
        "edge_spread": float(abs(ea - eb)),
        "edge_spread_pct_of_mean": float(abs(ea - eb) / max(abs(mean), 1e-9)),
        "breach_a": float(pa), "breach_b": float(pb),
        "breach_spread": float(abs(pa - pb)),
        "cvar_a": float(ca), "cvar_b": float(cb),
        "cvar_worst": float(max(ca, cb)),
        "edge_worst": float(min(ea, eb)),
    }
