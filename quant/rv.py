"""Realized variance measurement and HAR-RV forecasting.

This module builds the *physical* (real-world) volatility forecast that the
selector uses to price the true expected payoff of a short option. The market's
implied volatility is a risk-neutral quantity; the gap between the two is the
variance risk premium, which is the actual source of edge for an option seller.
Getting the physical forecast right is therefore the whole game.

Methods
-------
**Realized variance (RV)** — sum of squared intraday log returns, which
converges to the integrated variance as sampling frequency rises. We use 5-minute
bars, the standard compromise between accuracy and microstructure noise, and we
include the overnight return as one extra observation (the "close-to-open" move
is real variance and ignoring it systematically understates RV).

**Bipower variation (BV)** — Barndorff-Nielsen & Shephard (2004). BV is robust
to jumps and estimates only the *diffusive* part of variance:

    BV = (pi/2) * sum |r_i| * |r_{i-1}|

The difference ``RV - BV`` (floored at zero) isolates the jump contribution.
Separating the two matters because a jump-dominated name has a fat left tail
that a Gaussian forecast will badly underprice — exactly the tail a short put
seller is exposed to.

**HAR-RV** — Corsi (2009), heterogeneous autoregressive. Daily, weekly and
monthly RV components capture the long-memory persistence of volatility:

    RV_t = b0 + b_d*RV_{t-1} + b_w*mean(RV_{t-5..t-1}) + b_m*mean(RV_{t-22..t-1})

Fitted by non-negative least squares (Corsi notes the coefficients should be
non-negative; NNLS also stops a short sample from producing an explosive fit).

Annualization
-------------
We never annualize a daily variance by multiplying by 252 and then re-deriving
the horizon. Instead we accumulate the *total variance* over the actual horizon
and convert once: ``sigma = sqrt(V_h / T)`` where ``T`` is the option's ACT/365
year fraction. This keeps calendar days, trading days, weekends and holidays
consistent, and it makes the variance plugged into the pricer exactly equal to
the variance we forecast.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
from scipy.optimize import nnls

log = logging.getLogger(__name__)

__all__ = [
    "RealizedVarianceSeries",
    "HARFit",
    "VolForecast",
    "realized_variance_from_intraday",
    "realized_variance_from_daily",
    "fit_har",
    "forecast_har",
    "build_series",
    "forecast_volatility",
]

TRADING_DAYS = 252.0
_BIPOWER_SCALE = math.pi / 2.0
MIN_OBS_HAR = 60          # need enough history for the 22-day component
MAX_RV_MULTIPLE = 9.0     # guard against a single absurd print dominating


# --------------------------------------------------------------------------
# containers
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RealizedVarianceSeries:
    """Daily realized variance with the diffusive/jump decomposition."""
    dates: tuple[date, ...]
    rv: np.ndarray            # total realized variance per session
    bipower: np.ndarray       # diffusive component
    jump: np.ndarray          # max(rv - bipower, 0)
    intervals: np.ndarray     # number of intraday returns used per session
    method: str               # 'intraday' | 'daily_proxy' | 'blended'
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class HARFit:
    """Fitted HAR-RV model. Coefficients are non-negative by construction."""
    b0: float
    b_daily: float
    b_weekly: float
    b_monthly: float
    r_squared: float
    n_obs: int
    residual_std: float
    converged: bool

    @property
    def persistence(self) -> float:
        """Sum of the autoregressive coefficients.

        Values near 1 mean the fitted process is close to a unit root: the
        forecast will barely move away from the current level, and a shock
        persists. Values above 1 indicate an explosive fit, which we reject.
        """
        return self.b_daily + self.b_weekly + self.b_monthly


@dataclass(frozen=True)
class VolForecast:
    """Physical-measure volatility forecast for a specific horizon."""
    symbol: str
    asof: datetime
    horizon_days: float             # calendar days to expiry
    trading_days: float             # expected sessions in the horizon
    total_variance: float           # cumulative variance over the horizon
    sigma: float                    # annualized vol to plug into the pricer
    diffusive_variance: float
    jump_variance: float
    jump_share: float               # jump_variance / total_variance
    latest_rv: float
    har: HARFit | None
    method: str
    warnings: tuple[str, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------
# realized variance
# --------------------------------------------------------------------------
def _session_key(ts: datetime, tz) -> date:
    return ts.astimezone(tz).date()


def realized_variance_from_intraday(bars, *, tz=None) -> RealizedVarianceSeries:
    """Daily RV and bipower variation from intraday bars.

    Bars must be ascending and carry timezone-aware timestamps. Returns one row
    per session that has at least two intraday observations plus a usable
    prior close, so the overnight return can be included.
    """
    from .pricing import ET as DEFAULT_ET
    tz = tz or DEFAULT_ET

    ts = list(bars.timestamps)
    closes = np.asarray(bars.close, dtype=float)
    if len(ts) != len(closes):
        raise ValueError("bars timestamps and closes differ in length")
    if not ts:
        return RealizedVarianceSeries((), np.array([]), np.array([]),
                                      np.array([]), np.array([]), "intraday",
                                      ("No intraday bars supplied",))

    dates = [_session_key(t, tz) for t in ts]
    order = np.argsort(np.asarray([t.timestamp() for t in ts]))
    dates = [dates[i] for i in order]
    closes = closes[order]

    sessions: dict[date, list[float]] = {}
    for d, c in zip(dates, closes):
        if c > 0 and math.isfinite(c):
            sessions.setdefault(d, []).append(float(c))

    out_dates, out_rv, out_bv, out_n = [], [], [], []
    prev_close = None
    for d in sorted(sessions):
        seq = sessions[d]
        if len(seq) < 2 or prev_close is None:
            prev_close = seq[-1] if seq else prev_close
            continue
        # Overnight return first, then the intraday chain.
        rets = [math.log(seq[0] / prev_close)]
        rets.extend(math.log(b / a) for a, b in zip(seq, seq[1:]))
        r = np.asarray(rets, dtype=float)
        rv = float(np.dot(r, r))
        absr = np.abs(r)
        # Bipower needs adjacent pairs; with n returns we get n-1 terms.
        bv = float(_BIPOWER_SCALE * np.sum(absr[1:] * absr[:-1])) if len(r) > 1 else 0.0
        out_dates.append(d)
        out_rv.append(rv)
        out_bv.append(bv)
        out_n.append(len(r))
        prev_close = seq[-1]

    rv_arr = np.asarray(out_rv, dtype=float)
    bv_arr = np.asarray(out_bv, dtype=float)
    jump_arr = np.maximum(rv_arr - bv_arr, 0.0)
    notes = []
    if len(out_dates) and np.median(out_n) < 30:
        notes.append(
            f"Median {int(np.median(out_n))} intraday returns per session is low; "
            "RV will understate variance."
        )
    return RealizedVarianceSeries(tuple(out_dates), rv_arr, bv_arr, jump_arr,
                                  np.asarray(out_n, dtype=float), "intraday",
                                  tuple(notes))


def realized_variance_from_daily(bars) -> RealizedVarianceSeries:
    """Daily close-to-close squared returns as a noisy RV proxy.

    Only used to extend the series backward where intraday history is
    unavailable. Squared daily returns are a much noisier variance estimator
    than intraday RV (one observation per day instead of ~79), so callers
    should rescale it onto the intraday level before splicing.
    """
    closes = np.asarray(bars.close, dtype=float)
    ts = list(bars.timestamps)
    if len(closes) < 3:
        return RealizedVarianceSeries((), np.array([]), np.array([]),
                                      np.array([]), np.array([]), "daily_proxy",
                                      ("Insufficient daily history",))
    logs = np.log(closes)
    rets = np.diff(logs)
    keep = np.isfinite(rets)
    rets = rets[keep]
    dates = [ts[i + 1].date() for i in range(len(logs) - 1)]
    dates = [d for d, k in zip(dates, keep) if k]
    rv = rets * rets
    # Bipower is not meaningful from one return per day; leave it zero and let
    # the caller treat the whole series as diffusive.
    return RealizedVarianceSeries(tuple(dates), rv, np.zeros_like(rv),
                                  np.zeros_like(rv), np.ones_like(rv),
                                  "daily_proxy",
                                  ("Daily squared returns are a noisy RV proxy",))


def build_series(daily_bars, intraday_bars=None) -> RealizedVarianceSeries:
    """Build the longest usable RV series, splicing intraday over daily proxy.

    Yahoo only serves ~60 days of 5-minute bars, which is too short to fit a
    HAR model with a 22-day monthly component. We therefore use intraday RV
    where available and a *rescaled* daily-squared-return proxy before that,
    so the series is long enough to fit and homogeneous in level.
    """
    proxy = realized_variance_from_daily(daily_bars)
    if intraday_bars is None or len(getattr(intraday_bars, "timestamps", ())) < 50:
        return proxy

    intra = realized_variance_from_intraday(intraday_bars)
    if len(intra.dates) < 5:
        return proxy

    intra_dates = set(intra.dates)
    overlap_rv, overlap_proxy = [], []
    for d, rv in zip(proxy.dates, proxy.rv):
        if d in intra_dates:
            idx = intra.dates.index(d)
            overlap_rv.append(intra.rv[idx])
            overlap_proxy.append(rv)

    notes = list(intra.notes)
    if len(overlap_rv) >= 5:
        # Match levels on the overlap so the splice does not introduce a step.
        level = float(np.median(np.asarray(overlap_rv)) / max(np.median(np.asarray(overlap_proxy)), 1e-12))
        level = float(np.clip(level, 0.25, 4.0))
        notes.append(f"Daily proxy rescaled x{level:.2f} onto intraday RV level")
    else:
        level = 1.0
        notes.append("Insufficient overlap to rescale daily proxy; levels may step")

    first_intra = intra.dates[0]
    dates, rv, bv, jump, n = [], [], [], [], []
    for d, v in zip(proxy.dates, proxy.rv):
        if d >= first_intra:
            continue
        dates.append(d)
        rv.append(v * level)
        bv.append(v * level)
        jump.append(0.0)
        n.append(1.0)
    dates.extend(intra.dates)
    rv.extend(intra.rv.tolist())
    bv.extend(intra.bipower.tolist())
    jump.extend(intra.jump.tolist())
    n.extend(intra.intervals.tolist())

    order = np.argsort(np.asarray([d.toordinal() for d in dates]))
    return RealizedVarianceSeries(
        tuple(dates[i] for i in order),
        np.asarray(rv, dtype=float)[order],
        np.asarray(bv, dtype=float)[order],
        np.asarray(jump, dtype=float)[order],
        np.asarray(n, dtype=float)[order],
        "blended",
        tuple(notes),
    )


# --------------------------------------------------------------------------
# HAR-RV
# --------------------------------------------------------------------------
def _har_design(rv: np.ndarray, lag: int = 22):
    """Build (y, X) for the HAR regression. X = [1, daily, weekly, monthly]."""
    n = len(rv)
    if n <= lag + 1:
        return None, None
    rows, y = [], []
    for t in range(lag, n):
        window = rv[t - lag:t]
        rows.append([
            1.0,
            rv[t - 1],
            float(np.mean(window[-5:])),
            float(np.mean(window)),
        ])
        y.append(rv[t])
    return np.asarray(y, dtype=float), np.asarray(rows, dtype=float)


def fit_har(rv: np.ndarray, *, min_obs: int = MIN_OBS_HAR) -> HARFit | None:
    """Fit HAR-RV by non-negative least squares.

    Returns ``None`` when the sample is too short, which is a real outcome for
    a recently listed name and must not be papered over with a guess.
    """
    rv = np.asarray(rv, dtype=float)
    rv = rv[np.isfinite(rv)]
    if len(rv) < min_obs:
        return None
    y, X = _har_design(rv)
    if y is None or len(y) < 20:
        return None

    # Winsorize the target so one crash day cannot dominate the whole fit.
    cap = float(np.median(rv) * MAX_RV_MULTIPLE)
    if cap > 0:
        y = np.minimum(y, cap)

    try:
        coef, _ = nnls(X, y)
    except Exception as exc:  # pragma: no cover - numerical failure
        log.warning("HAR fit failed: %s", exc)
        return None

    pred = X @ coef
    resid = y - pred
    ss_res = float(np.dot(resid, resid))
    ss_tot = float(np.dot(y - y.mean(), y - y.mean()))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    fit = HARFit(
        b0=float(coef[0]), b_daily=float(coef[1]),
        b_weekly=float(coef[2]), b_monthly=float(coef[3]),
        r_squared=float(r2), n_obs=int(len(y)),
        residual_std=float(np.sqrt(ss_res / max(len(y) - 1, 1))),
        converged=True,
    )
    if fit.persistence > 1.05:
        log.warning("HAR persistence %.3f exceeds 1; forecast may be explosive",
                    fit.persistence)
    return fit


def forecast_har(fit: HARFit, rv: np.ndarray, horizon_days: int) -> float:
    """Iterate the fitted HAR forward ``horizon_days`` sessions.

    Returns cumulative variance over the horizon. Iteration (rather than a
    direct h-step regression) keeps one fitted model usable at any horizon,
    which matters because the scanner runs at 1-7 DTE.
    """
    rv = np.asarray(rv, dtype=float)
    if len(rv) < 22:
        raise ValueError("Need at least 22 RV observations to forecast")
    hist = list(rv[-22:])
    total = 0.0
    for _ in range(max(1, int(horizon_days))):
        window = np.asarray(hist[-22:], dtype=float)
        nxt = (fit.b0
               + fit.b_daily * hist[-1]
               + fit.b_weekly * float(np.mean(window[-5:]))
               + fit.b_monthly * float(np.mean(window)))
        nxt = max(0.0, float(nxt))
        total += nxt
        hist.append(nxt)
    return total


# --------------------------------------------------------------------------
# top level
# --------------------------------------------------------------------------
def forecast_volatility(symbol: str, *, asof: datetime, expiry: date,
                        daily_bars, intraday_bars=None,
                        trading_days_to_expiry: float | None = None,
                        series: RealizedVarianceSeries | None = None) -> VolForecast:
    """Physical-measure vol forecast for the horizon to ``expiry``.

    Falls back to a simple exponentially-weighted realized variance when a HAR
    model cannot be fitted, and always says which method it used.
    """
    from .pricing import years_to_expiry

    warnings: list[str] = []
    if series is None:
        series = build_series(daily_bars, intraday_bars)
    warnings.extend(series.notes)

    rv = np.asarray(series.rv, dtype=float)
    rv = rv[np.isfinite(rv)]
    if len(rv) < 10:
        raise ValueError(f"{symbol}: insufficient realized-variance history "
                         f"({len(rv)} observations)")

    T = years_to_expiry(asof, expiry)
    if T <= 0:
        raise ValueError(f"{symbol}: expiry {expiry} has already passed")

    if trading_days_to_expiry is None:
        trading_days_to_expiry = max(1.0, round(T * TRADING_DAYS))
    sessions = max(1.0, float(trading_days_to_expiry))

    fit = fit_har(rv)
    if fit is not None and fit.persistence <= 1.05:
        total_var = forecast_har(fit, rv, int(round(sessions)))
        method = "HAR-RV"
        if fit.r_squared < 0.10:
            warnings.append(
                f"HAR fit is weak (R^2={fit.r_squared:.2f}); forecast is close "
                "to a long-run average."
            )
    else:
        # EWMA fallback (RiskMetrics lambda=0.94) when HAR is unusable.
        lam = 0.94
        var = float(rv[0])
        for v in rv[1:]:
            var = lam * var + (1.0 - lam) * float(v)
        total_var = var * sessions
        method = "EWMA-fallback"
        if fit is not None:
            warnings.append(
                f"HAR persistence {fit.persistence:.2f} is unstable; used EWMA."
            )
        else:
            warnings.append("History too short for HAR; used EWMA fallback.")

    # Split diffusive vs jump using the recent realized decomposition.
    recent = min(len(rv), 60)
    rv_recent = np.asarray(series.rv[-recent:], dtype=float)
    jump_recent = np.asarray(series.jump[-recent:], dtype=float)
    jump_share = float(np.sum(jump_recent) / max(np.sum(rv_recent), 1e-12))
    jump_share = float(np.clip(jump_share, 0.0, 1.0))
    jump_var = total_var * jump_share
    diff_var = total_var - jump_var

    sigma = math.sqrt(total_var / T) if T > 0 else float("nan")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"{symbol}: non-finite volatility forecast")

    if jump_share > 0.25:
        warnings.append(
            f"{jump_share:.0%} of recent realized variance came from jumps; "
            "a Gaussian price model will understate the left tail."
        )

    return VolForecast(
        symbol=symbol, asof=asof, horizon_days=T * 365.0,
        trading_days=sessions, total_variance=float(total_var),
        sigma=float(sigma), diffusive_variance=float(diff_var),
        jump_variance=float(jump_var), jump_share=float(jump_share),
        latest_rv=float(rv[-1]), har=fit, method=method,
        warnings=tuple(warnings),
    )
