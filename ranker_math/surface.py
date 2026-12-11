"""Optional quote-based SVI-shaped skew diagnostic; never used in forecasting."""
import math

import numpy as np

from quant.surface import fit_svi


def surface_warnings(chain, expiry):
    """Fit provider IV squared against log(strike/spot), with no rate assumption.

    The expiry factor is a constant for this single slice, so this raw SVI shape
    is a diagnostic of supplied IVs only, not a calibrated pricing surface.
    """
    spot = chain.spot
    if spot is None or not math.isfinite(spot) or spot <= 0:
        return ('SVI diagnostic unavailable: invalid spot.',)
    strikes = {}
    for c in chain.contracts:
        if (c.expiry == expiry and c.iv is not None and math.isfinite(c.iv)
                and 0 < c.iv <= 6 and math.isfinite(c.strike) and c.strike > 0):
            strikes.setdefault(c.strike, []).append(c.iv)
    if len(strikes) < 6:
        return ('SVI diagnostic unavailable: fewer than six distinct valid IV strikes.',)
    ks = np.array(sorted(strikes), dtype=float)
    iv = np.array([np.median(strikes[k]) for k in ks])
    x = np.log(ks / spot)
    try:
        fit = fit_svi(x, iv * iv)
        fitted = np.sqrt(np.maximum(fit.total_variance(x), 0))
        rmse = float(np.sqrt(np.mean((iv - fitted) ** 2)))
        if not math.isfinite(rmse):
            raise ValueError('nonfinite fit')
    except (ValueError, RuntimeError, FloatingPointError, ArithmeticError):
        return ('SVI diagnostic unavailable: quote IV fit failed.',)
    quality = 'high error' if rmse > .05 else 'fit'
    return (f'SVI-shaped quote IV diagnostic ({len(ks)} strikes): {quality}, '
            f'RMSE {rmse:.3f} volatility. Not a calibrated pricing or physical distribution.',)
