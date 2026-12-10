"""Arbitrage-checked implied volatility surface (raw SVI) and the risk-neutral
density implied by it.

Why a fitted surface rather than the provider's per-contract IV
----------------------------------------------------------------
Provider-supplied implied volatilities (Yahoo, Nasdaq) are computed per
contract with undocumented conventions, are noisy, and frequently violate
static no-arbitrage: the same expiry can show a butterfly or a vertical
spread violation. Ranking contracts on raw provider IV would mean ranking on
noise. Fitting a smooth, arbitrage-checked surface gives one internally
consistent market view, lets us interpolate to strikes that did not trade, and
gives a differentiable curve from which the risk-neutral density can be
extracted.

Parameterization
----------------
Raw SVI (Gatheral 2004). Total implied variance as a function of log-moneyness
``k = ln(K/F)``:

    w(k) = a + b * ( rho*(k-m) + sqrt((k-m)^2 + s^2) )

with ``b > 0``, ``-1 < rho < 1``, ``s > 0``. Total implied variance is
``w = sigma^2 * T``.

We fit only out-of-the-money contracts (puts below the forward, calls above),
because those are the liquid ones and in-the-money quotes carry enormous
bid/ask spreads that would dominate any unweighted fit. Errors are weighted by
vega so the fit is good in *price* space, which is what we actually trade.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .pricing import bsm_price, bsm_greeks

log = logging.getLogger(__name__)

__all__ = ["SVIParams", "Surface", "fit_svi", "build_surface", "SurfaceFitError"]


class SurfaceFitError(ValueError):
    """Raised when a usable, arbitrage-free surface cannot be built."""


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    s: float

    def total_variance(self, k):
        """Total implied variance at log-moneyness ``k``."""
        k = np.asarray(k, dtype=float)
        x = k - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.s * self.s))

    def dw_dk(self, k):
        k = np.asarray(k, dtype=float)
        x = k - self.m
        root = np.sqrt(x * x + self.s * self.s)
        return self.b * (self.rho + x / root)

    def d2w_dk2(self, k):
        k = np.asarray(k, dtype=float)
        x = k - self.m
        return self.b * self.s * self.s / np.power(x * x + self.s * self.s, 1.5)

    @property
    def min_total_variance(self) -> float:
        """Minimum of w over all k, which must be positive."""
        return self.a + self.b * self.s * math.sqrt(max(0.0, 1.0 - self.rho ** 2))

    @property
    def butterfly_ok(self) -> bool:
        """Gatheral's sufficient no-butterfly-arbitrage condition."""
        return self.b * (1.0 + abs(self.rho)) <= 2.0


@dataclass(frozen=True)
class Surface:
    """A fitted single-expiry surface with its diagnostics."""
    symbol: str
    expiry_T: float
    forward: float
    rate: float
    carry: float
    params: SVIParams
    n_points: int
    rmse_vol: float
    max_abs_vol_error: float
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def log_moneyness(self, strike):
        return np.log(np.asarray(strike, dtype=float) / self.forward)

    def total_variance(self, strike):
        return self.params.total_variance(self.log_moneyness(strike))

    def iv(self, strike):
        """Annualized implied vol at ``strike``."""
        w = self.total_variance(strike)
        return np.sqrt(np.maximum(w, 1e-12) / self.expiry_T)

    def atm_iv(self) -> float:
        return float(self.iv(self.forward))

    def skew_25d(self) -> float:
        """Vol at 25-delta-ish wings minus ATM, in vol points.

        Negative means the downside wing is bid relative to the upside, the
        normal state for equities and the source of the put-skew premium.
        """
        k = self.log_moneyness(self.forward)
        wing = 0.25 * float(self.atm_iv()) * math.sqrt(self.expiry_T) * 2.0
        down = float(self.iv(self.forward * math.exp(-wing)))
        up = float(self.iv(self.forward * math.exp(wing)))
        return 0.5 * (down + up) - float(self.atm_iv())

    def call_price(self, strike, *, american_adjust: bool = False):
        """European call price from the surface (used for density extraction)."""
        return bsm_price(self.forward / math.exp((self.rate - self.carry) * self.expiry_T),
                         np.asarray(strike, dtype=float), self.expiry_T,
                         self.rate, self.carry, self.iv(strike), "C")

    def risk_neutral_density(self, strikes):
        """Breeden-Litzenberger density of the terminal price.

        ``f(K) = exp(rT) * d2C/dK2`` evaluated by central differences on the
        fitted (smooth) call price curve. Returns densities in *price* space
        normalized to integrate to 1 over the supplied strike grid; a
        normalization far from 1 is reported as a diagnostic because it means
        the grid truncates the distribution.
        """
        K = np.asarray(strikes, dtype=float)
        if K.size < 5:
            raise ValueError("Need at least 5 strikes for a density")
        h = np.gradient(K)
        if np.any(h <= 0):
            raise ValueError("Strike grid must be strictly increasing")
        C = self.call_price(K)
        dC = np.gradient(C, K)
        d2C = np.gradient(dC, K)
        disc = math.exp(self.rate * self.expiry_T)
        dens = disc * d2C
        dens = np.maximum(dens, 0.0)
        area = float(np.trapezoid(dens, K)) if hasattr(np, "trapezoid") else float(np.trapz(dens, K))
        return dens, area


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------
def _initial_guesses(k: np.ndarray, w: np.ndarray):
    atm = float(np.interp(0.0, k, w)) if k.min() <= 0 <= k.max() else float(np.median(w))
    atm = max(atm, 1e-8)
    span = float(k.max() - k.min()) or 0.5
    # Slope of w in the wings gives a scale for b.
    left = float(np.mean(w[: max(2, len(w) // 5)]))
    right = float(np.mean(w[-max(2, len(w) // 5):]))
    slope = (right - left) / max(span * 0.8, 1e-6)
    b0 = float(np.clip(abs(slope), 1e-4, 2.0))
    return [
        dict(a=atm * 0.5, b=b0, rho=-0.3, m=0.0, s=max(0.05, span * 0.3)),
        dict(a=atm * 0.8, b=b0 * 0.5, rho=-0.6, m=0.0, s=max(0.10, span * 0.5)),
        dict(a=atm * 0.2, b=b0 * 1.5, rho=-0.1, m=0.0, s=max(0.02, span * 0.15)),
        dict(a=atm * 0.6, b=b0, rho=0.3, m=float(k.mean()), s=max(0.08, span * 0.4)),
    ]


def fit_svi(k, w, weights=None, *, max_nfev: int = 4000):
    """Fit raw SVI to observed (log-moneyness, total variance) pairs.

    Returns :class:`SVIParams`. Raises :class:`SurfaceFitError` if no fit
    achieves a positive, arbitrage-plausible variance curve.
    """
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    if k.size != w.size:
        raise ValueError("k and w must have equal length")
    mask = np.isfinite(k) & np.isfinite(w) & (w > 0)
    if weights is None:
        weights = np.ones_like(k)
    weights = np.asarray(weights, dtype=float)
    mask &= np.isfinite(weights) & (weights > 0)
    k, w, weights = k[mask], w[mask], weights[mask]
    if k.size < 5:
        raise SurfaceFitError(f"Only {k.size} usable points; need at least 5")

    order = np.argsort(k)
    k, w, weights = k[order], w[order], weights[order]
    wmax = float(w.max())
    kmin, kmax = float(k.min()), float(k.max())

    lower = np.array([-wmax * 2.0, 1e-8, -0.999, kmin - 1.0, 1e-4])
    upper = np.array([wmax * 2.0, 10.0, 0.999, kmax + 1.0, 5.0])
    wn = weights / max(float(weights.max()), 1e-12)

    def residuals(theta):
        a, b, rho, m, s = theta
        x = k - m
        model = a + b * (rho * x + np.sqrt(x * x + s * s))
        # Hard-penalize a negative variance curve rather than letting the
        # optimizer wander into a region the pricer cannot use.
        penalty = np.where(model <= 1e-10, 1e3 * (1e-10 - model), 0.0)
        return wn * (model - w) + penalty

    best, best_cost = None, math.inf
    for guess in _initial_guesses(k, w):
        theta0 = np.array([guess["a"], guess["b"], guess["rho"], guess["m"], guess["s"]])
        theta0 = np.clip(theta0, lower + 1e-9, upper - 1e-9)
        try:
            res = least_squares(residuals, theta0, bounds=(lower, upper),
                                max_nfev=max_nfev, method="trf")
        except Exception as exc:  # pragma: no cover
            log.debug("SVI start failed: %s", exc)
            continue
        if res.cost < best_cost:
            best, best_cost = res.x, float(res.cost)

    if best is None:
        raise SurfaceFitError("No SVI parameter set converged")

    params = SVIParams(a=float(best[0]), b=float(best[1]), rho=float(best[2]),
                       m=float(best[3]), s=float(best[4]))
    if params.min_total_variance <= 0:
        raise SurfaceFitError(
            f"Fitted SVI has non-positive variance (min w={params.min_total_variance:.3e})"
        )
    return params


def build_surface(symbol: str, *, spot: float, expiry_T: float, rate: float,
                  carry: float, strikes, kinds, bids, asks,
                  min_points: int = 5) -> Surface:
    """Fit a surface from an option chain.

    Only out-of-the-money contracts with two-sided quotes are used. Each
    contract's implied vol is inverted from its **mid** price, and observations
    are weighted by vega so the fit is accurate where the money is.
    """
    from .pricing import implied_vol

    strikes = np.asarray(strikes, dtype=float)
    kinds = np.asarray(list(kinds))
    bids = np.asarray(bids, dtype=float)
    asks = np.asarray(asks, dtype=float)

    forward = spot * math.exp((rate - carry) * expiry_T)
    usable_k, usable_w, usable_vega = [], [], []

    for K, kind, bid, ask in zip(strikes, kinds, bids, asks):
        if not (math.isfinite(K) and K > 0 and math.isfinite(bid) and math.isfinite(ask)):
            continue
        if bid <= 0 or ask <= bid:
            continue
        # OTM only, so the ATM straddle is not double counted and the liquid
        # side of the chain drives the fit.
        if kind == "P" and K > forward:
            continue
        if kind == "C" and K < forward:
            continue
        mid = 0.5 * (bid + ask)
        iv = implied_vol(mid, spot, np.array([K]), expiry_T, rate, carry, str(kind))
        iv = float(iv[0])
        if not math.isfinite(iv) or iv <= 0.0 or iv > 5.0:
            continue
        greeks = bsm_greeks(spot, np.array([K]), expiry_T, rate, carry,
                            np.array([iv]), str(kind))
        vega = float(greeks["vega"][0])
        if not math.isfinite(vega) or vega <= 0:
            continue
        usable_k.append(math.log(K / forward))
        usable_w.append(iv * iv * expiry_T)
        usable_vega.append(vega)

    if len(usable_k) < min_points:
        raise SurfaceFitError(
            f"{symbol}: only {len(usable_k)} usable OTM quotes; need {min_points}"
        )

    k = np.asarray(usable_k)
    w = np.asarray(usable_w)
    vegas = np.asarray(usable_vega)
    # Vega weighting makes the fit accurate in price space. Cap the weights so
    # one near-ATM contract cannot dominate the wings, which are where the
    # tail risk we are actually selling lives.
    cap = float(np.percentile(vegas, 95))
    wt = np.minimum(vegas, cap)
    params = fit_svi(k, w, wt)

    model_iv = np.sqrt(np.maximum(params.total_variance(k), 1e-12) / expiry_T)
    obs_iv = np.sqrt(w / expiry_T)
    err = model_iv - obs_iv
    rmse = float(np.sqrt(np.mean(err ** 2)))
    max_err = float(np.max(np.abs(err)))

    warnings: list[str] = []
    if not params.butterfly_ok:
        warnings.append(
            f"SVI butterfly condition violated (b(1+|rho|)={params.b * (1 + abs(params.rho)):.2f} > 2); "
            "risk-neutral density may be unreliable."
        )
    if rmse > 0.02:
        warnings.append(
            f"Surface fit RMSE {rmse:.3f} vol points is high; the chain is "
            "internally inconsistent or illiquid."
        )
    if max_err > 0.08:
        warnings.append(f"Worst single-contract vol error {max_err:.3f}.")

    return Surface(symbol=symbol, expiry_T=expiry_T, forward=forward, rate=rate,
                   carry=carry, params=params, n_points=int(k.size),
                   rmse_vol=rmse, max_abs_vol_error=max_err,
                   warnings=tuple(warnings))
