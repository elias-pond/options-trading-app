"""Option pricing, greeks and implied volatility inversion.

Design notes
------------
* All prices/strikes are USD **per share**; the 100x multiplier is applied by
  callers at the payoff layer, never here.
* Volatility is annualized decimal. Rates are annualized decimal.
* ``T`` is a year fraction, ACT/365, measured to the expiry's 16:00 ET close.
* Vectorized over strikes: ``S`` is a scalar, ``K`` may be an ndarray. This is
  the efficient layout because one underlying has many strikes per expiry.

Model choice
------------
Short-dated (1-7 DTE) out-of-the-money options are the whole universe here.
For those, the European/American gap is tiny *except* in two situations we care
about: short calls into an ex-dividend date (early assignment), and deep
in-the-money puts. We therefore provide both an analytic European price (fast,
used for surface fitting) and a binomial American price (used for the actual
trade economics and for early-exercise diagnostics).

Discrete dividends are handled with the escrowed-dividend adjustment
(spot reduced by the PV of dividends inside the option's life), which is the
standard treatment for short-dated options and is accurate when the dividend is
small relative to spot.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import ndtr

__all__ = [
    "ET",
    "MULTIPLIER",
    "years_to_expiry",
    "bsm_price",
    "bsm_greeks",
    "binomial_price",
    "american_price",
    "implied_vol",
    "intrinsic",
    "early_exercise_premium",
]

ET = ZoneInfo("America/New_York")
MULTIPLIER = 100.0
_SQRT_2PI = math.sqrt(2.0 * math.pi)

# Smallest year fraction we will price at. Below this an option is effectively
# at expiry and pricing degenerates; callers should treat it as expiring.
MIN_T = 1e-8


# --------------------------------------------------------------------------
# time
# --------------------------------------------------------------------------
def expiry_close(expiry: date) -> datetime:
    """UTC instant of the 16:00 ET equity-options close on ``expiry``."""
    local = datetime.combine(expiry, time(16, 0), tzinfo=ET)
    return local.astimezone(timezone.utc)


def years_to_expiry(now: datetime, expiry: date) -> float:
    """ACT/365 year fraction from ``now`` to the expiry close.

    ``now`` must be timezone-aware. Returns 0.0 if the expiry close has passed,
    so a 0-DTE option at 16:05 ET is T=0 rather than a negative number.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    delta = expiry_close(expiry) - now.astimezone(timezone.utc)
    return max(0.0, delta.total_seconds() / (365.0 * 24.0 * 3600.0))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _kind_sign(kind: str) -> float:
    """+1 for a call, -1 for a put."""
    if kind == "C":
        return 1.0
    if kind == "P":
        return -1.0
    raise ValueError(f"kind must be 'C' or 'P', got {kind!r}")


def intrinsic(S, K, kind: str):
    """Per-share intrinsic value at terminal price ``S`` for strike ``K``."""
    S = _as_array(S)
    K = _as_array(K)
    return np.maximum(0.0, _kind_sign(kind) * (S - K))


# --------------------------------------------------------------------------
# Black-Scholes-Merton (European)
# --------------------------------------------------------------------------
def _d1_d2(S, K, T, r, q, sigma):
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bsm_price(S, K, T, r, q, sigma, kind: str):
    """European BSM price per share. Vectorized over ``K``.

    Degenerate inputs (T<=0, sigma<=0) fall back to discounted intrinsic rather
    than raising, so a chain can be priced in one pass without masking.
    """
    sign = _kind_sign(kind)
    S = float(S)
    K = _as_array(K)
    T = float(T)
    sigma = _as_array(sigma)
    r = float(r)
    q = float(q)

    if T <= MIN_T:
        return intrinsic(S, K, kind)
    if S <= 0.0:
        return np.zeros_like(K)

    sigma_safe = np.where(sigma > 1e-12, sigma, 1e-12)
    d1, d2 = _d1_d2(S, K, T, r, q, sigma_safe)
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)

    call = S * disc_q * ndtr(d1) - K * disc_r * ndtr(d2)
    put = K * disc_r * ndtr(-d2) - S * disc_q * ndtr(-d1)
    out = np.where(sign > 0, call, put)

    # sigma ~ 0 -> deterministic forward, price is discounted intrinsic
    fwd_intrinsic = disc_r * intrinsic(S * math.exp((r - q) * T), K, kind)
    return np.where(sigma > 1e-12, out, fwd_intrinsic)


def bsm_greeks(S, K, T, r, q, sigma, kind: str) -> dict:
    """Return delta, gamma, vega, theta, rho for a European option.

    Conventions: ``vega`` is per 1.00 (100 vol points) of vol, ``theta`` is per
    calendar year, ``rho`` per 1.00 of rate. Callers converting to per-1%-vol or
    per-day must scale explicitly.
    """
    sign = _kind_sign(kind)
    S = float(S)
    K = _as_array(K)
    T = float(T)
    sigma = _as_array(sigma)
    if T <= MIN_T or S <= 0:
        z = np.zeros_like(K)
        itm = (sign * (S - K)) > 0
        return {
            "delta": np.where(itm, sign * 1.0, 0.0),
            "gamma": z, "vega": z, "theta": z, "rho": z,
        }

    sigma_safe = np.where(sigma > 1e-12, sigma, 1e-12)
    sqrt_t = math.sqrt(T)
    d1, d2 = _d1_d2(S, K, T, r, q, sigma_safe)
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    pdf_d1 = np.exp(-0.5 * d1 * d1) / _SQRT_2PI

    delta = sign * disc_q * (ndtr(sign * d1))
    gamma = disc_q * pdf_d1 / (S * sigma_safe * sqrt_t)
    vega = S * disc_q * pdf_d1 * sqrt_t

    theta_common = -(S * disc_q * pdf_d1 * sigma_safe) / (2.0 * sqrt_t)
    theta = theta_common - sign * r * K * disc_r * ndtr(sign * d2) \
        + sign * q * S * disc_q * ndtr(sign * d1)
    rho = sign * K * T * disc_r * ndtr(sign * d2)

    zero = np.zeros_like(K)
    return {
        "delta": np.where(sigma > 1e-12, delta, np.where(sign * (S - K) > 0, sign, 0.0)),
        "gamma": np.where(sigma > 1e-12, gamma, zero),
        "vega": np.where(sigma > 1e-12, vega, zero),
        "theta": np.where(sigma > 1e-12, theta, zero),
        "rho": np.where(sigma > 1e-12, rho, zero),
    }


# --------------------------------------------------------------------------
# American (binomial)
# --------------------------------------------------------------------------
def _crr(S, K, T, r, q, sigma, kind: str, n: int, american: bool) -> np.ndarray:
    """Single CRR tree, vectorized over ``K``. Internal; see :func:`binomial_price`."""
    sign = _kind_sign(kind)
    K = _as_array(K)
    sigma = _as_array(sigma)
    if sigma.ndim == 0:
        sigma = np.full(K.shape, float(sigma))
    sigma_safe = np.maximum(sigma, 1e-8)

    dt = T / n
    # A per-strike vol forces a tree per strike; uniform vol shares one tree.
    uniform = bool(np.all(sigma_safe == sigma_safe[0]))
    if not uniform:
        out = np.empty(K.shape, dtype=float)
        flat_sigma = sigma_safe.ravel()
        flat_out = out.ravel()
        flat_K = K.ravel()
        for idx in range(K.size):
            flat_out[idx] = _crr(S, float(flat_K[idx]), T, r, q,
                                 float(flat_sigma[idx]), kind, n, american).item()
        return out

    sig = float(sigma_safe[0])
    u = math.exp(sig * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not (0.0 < p < 1.0):
        # Tree too coarse for this drift/vol ratio; use a drift-matched
        # (Jarrow-Rudd style) parameterization so the probabilities stay valid.
        drift = math.exp((r - q) * dt)
        u = drift * math.exp(sig * math.sqrt(dt))
        d = drift * math.exp(-sig * math.sqrt(dt))
        p = 0.5
    disc = math.exp(-r * dt)

    # Index 0 must be the LOWEST terminal node so that, when stepping back
    # from step i+1 to step i, index k+1 is the up-child and index k is the
    # down-child. Reversing this silently swaps the branch probabilities.
    j = np.arange(n + 1)
    spot_t = S * (u ** (2 * j - n))
    if sign > 0:
        V = np.maximum(spot_t[:, None] - K[None, :], 0.0)
    else:
        V = np.maximum(K[None, :] - spot_t[:, None], 0.0)

    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:i + 2] + (1.0 - p) * V[0:i + 1])
        if american:
            j = np.arange(i + 1)
            spot_i = S * (u ** (2 * j - i))
            if sign > 0:
                ex = np.maximum(spot_i[:, None] - K[None, :], 0.0)
            else:
                ex = np.maximum(K[None, :] - spot_i[:, None], 0.0)
            V = np.maximum(V, ex)
    return V[0]


def binomial_price(S, K, T, r, q, sigma, kind: str, *, steps: int = 120,
                   american: bool = True, dividend_pv: float = 0.0,
                   richardson: bool = True):
    """Cox-Ross-Rubinstein binomial, vectorized over ``K``.

    ``dividend_pv`` is the present value of discrete dividends with ex-dates
    inside the option's life; it is subtracted from spot (escrowed-dividend
    model). Set ``american=False`` to obtain the European limit, which is used
    to validate the lattice against the analytic BSM price.

    ``richardson=True`` prices at ``steps`` and ``2*steps`` and returns
    ``2*P(2n) - P(n)``. Plain CRR carries a leading O(1/n) error whose sign
    oscillates with the step count; at the 1-7 DTE horizons traded here that
    term is comparable to the option's own value (a $0.10 option can be off by
    a cent), which is unacceptable for ranking contracts by a few cents of
    edge. Richardson extrapolation cancels the leading term and leaves O(1/n^2).

    The European American-inequality is enforced by construction: the result is
    never allowed below the European BSM value.
    """
    S = float(S) - float(dividend_pv)
    K = _as_array(K)
    T = float(T)
    if S <= 0.0:
        return np.zeros_like(K)
    if T <= MIN_T:
        return intrinsic(S, K, kind)

    n = int(max(20, steps))
    p1 = _crr(S, K, T, r, q, sigma, kind, n, american)
    if not richardson:
        return p1
    p2 = _crr(S, K, T, r, q, sigma, kind, 2 * n, american)
    out = 2.0 * p2 - p1
    if american:
        out = np.maximum(out, bsm_price(S, K, T, r, q, sigma, kind))
    return out


def american_price(S, K, T, r, q, sigma, kind: str, *, steps: int = 120,
                   dividend_pv: float = 0.0):
    """American price per share. Thin wrapper over :func:`binomial_price`."""
    return binomial_price(S, K, T, r, q, sigma, kind, steps=steps,
                          american=True, dividend_pv=dividend_pv)


def early_exercise_premium(S, K, T, r, q, sigma, kind: str, *, steps: int = 120,
                           dividend_pv: float = 0.0):
    """American minus European price.

    This is the value the short seller gives away to the long holder's optional
    early exercise. For weekly OTM options it should be ~0; a materially
    positive value on a candidate is a warning sign (typically a call into an
    ex-dividend date).
    """
    am = binomial_price(S, K, T, r, q, sigma, kind, steps=steps, american=True,
                        dividend_pv=dividend_pv)
    eu = binomial_price(S, K, T, r, q, sigma, kind, steps=steps, american=False,
                        dividend_pv=dividend_pv)
    return am - eu


# --------------------------------------------------------------------------
# implied volatility
# --------------------------------------------------------------------------
def implied_vol(price, S, K, T, r, q, kind: str, *, lo: float = 1e-4,
                hi: float = 6.0, iters: int = 64):
    """Invert BSM for implied vol by vectorized bisection.

    Bisection rather than Newton: it is unconditionally convergent, needs no
    vega guard, and at these array sizes costs nothing. Returns ``nan`` where
    the quoted price is not bracketed by the model (below discounted intrinsic
    or above the no-arbitrage ceiling) rather than returning a boundary value
    that would silently corrupt a surface fit.
    """
    price = _as_array(price)
    K = _as_array(K)
    if price.shape != K.shape:
        price, K = np.broadcast_arrays(price, K)
    T = float(T)
    if T <= MIN_T:
        return np.full(K.shape, np.nan)

    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    sign = _kind_sign(kind)
    # No-arbitrage bounds for a European option.
    lower = np.maximum(0.0, sign * (S * disc_q - K * disc_r))
    upper = np.where(sign > 0, S * disc_q, K * disc_r)

    valid = (price > lower + 1e-10) & (price < upper - 1e-10)

    a = np.full(K.shape, lo)
    b = np.full(K.shape, hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        model = bsm_price(S, K, T, r, q, mid, kind)
        too_low = model < price
        a = np.where(too_low, mid, a)
        b = np.where(too_low, b, mid)
    vol = 0.5 * (a + b)

    # A price above the model at vol=hi is unbracketed.
    at_hi = bsm_price(S, K, T, r, q, np.full(K.shape, hi), kind)
    valid &= price <= at_hi + 1e-10
    return np.where(valid, vol, np.nan)
