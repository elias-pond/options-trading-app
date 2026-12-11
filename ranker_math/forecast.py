"""Deterministic point-in-time physical distribution, based on completed daily bars."""
from dataclasses import replace
from datetime import datetime, date
import math

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from data.feeds import Bars
from quant.density import TerminalDistribution, physical_from_history
from quant.rv import forecast_volatility
from ranker_types import Chain


def forecast(chain: Chain, bars: Bars, expiry: date, asof: datetime) -> TerminalDistribution:
    """Forecast terminal prices; daily dates represent exchange session labels.

    Same-day variance is scaled by the remaining session fraction. This approximation is UNTESTED.
    """
    if asof.tzinfo is None or asof.utcoffset() is None:
        raise ValueError('asof must be timezone-aware')
    if chain.observed_at.tzinfo is None or chain.observed_at > asof:
        raise ValueError('chain was not available as of forecast time')
    if bars.interval != '1d' or bars.symbol != chain.symbol:
        raise ValueError('forecast requires matching daily bars')
    if chain.spot is None or not math.isfinite(chain.spot) or chain.spot <= 0:
        raise ValueError('valid spot required')
    cal = xcals.get_calendar('XNYS')
    expiry_label = pd.Timestamp(expiry)
    if not cal.is_session(expiry_label):
        raise ValueError('expiry is not an exchange session')
    if asof >= cal.session_close(expiry_label).to_pydatetime():
        raise ValueError('expiry has passed')
    same_day = asof.astimezone(cal.tz).date() == expiry
    fraction = 1.0
    if same_day:
        session_open = cal.session_open(expiry_label).to_pydatetime()
        session_close = cal.session_close(expiry_label).to_pydatetime()
        if asof < session_open:
            raise ValueError('0DTE requires an open regular session')
        fraction = (session_close - asof).total_seconds() / (session_close - session_open).total_seconds()
    lengths = [len(getattr(bars, name)) for name in ('timestamps', 'open', 'high', 'low', 'close', 'volume')]
    if len(set(lengths)) != 1:
        raise ValueError('bar fields differ in length')
    keep = []
    for i, ts in enumerate(bars.timestamps):
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError('bar timestamps must be timezone-aware')
        # Daily provider timestamps encode session dates, not publication times.
        label = pd.Timestamp(ts.date())
        if cal.first_session <= label <= cal.last_session and cal.is_session(label) and cal.session_close(label) <= asof:
            keep.append(i)
    keep.sort(key=lambda i: bars.timestamps[i])
    if len({bars.timestamps[i].date() for i in keep}) != len(keep):
        raise ValueError('duplicate session bars')
    if any(not math.isfinite(bars.close[i]) or bars.close[i] <= 0 for i in keep):
        raise ValueError('invalid daily close')
    latest = cal.date_to_session(pd.Timestamp(asof.astimezone(cal.tz).date()), direction='previous')
    if cal.session_close(latest) > asof:
        latest = cal.previous_session(latest)
    by_session = {pd.Timestamp(bars.timestamps[i].date()): i for i in keep}
    if latest not in by_session:
        raise ValueError('daily history is missing the latest completed session')
    contiguous = []
    for session in reversed(cal.sessions_in_range(min(by_session), latest)):
        if session not in by_session:
            break
        contiguous.append(by_session[session])
    history_warnings = bars.warnings
    if not bars.adjusted:
        history_warnings += ('The historical price adjustment basis is unverified.',)
    if len(contiguous) < len(keep):
        history_warnings += ('Used the latest contiguous daily closes because earlier sessions are missing.',)
    keep = contiguous[::-1]
    filtered = replace(bars, **{name: tuple(getattr(bars, name)[i] for i in keep)
                                for name in ('timestamps', 'open', 'high', 'low', 'close', 'volume')})
    today = asof.astimezone(cal.tz).date()
    start = pd.Timestamp(today)
    sessions = cal.sessions_in_range(start, expiry_label)
    remaining = sum(cal.session_close(s).to_pydatetime() > asof for s in sessions)
    if remaining < 1:
        raise ValueError('no remaining exchange sessions')
    vol = forecast_volatility(chain.symbol, asof=asof, expiry=expiry,
                              daily_bars=filtered, trading_days_to_expiry=remaining)
    if same_day:
        vol = replace(vol, total_variance=vol.total_variance * fraction)
    result = physical_from_history(chain.symbol, filtered, vol, spot=chain.spot)
    # Flat expected spot: remove sample and exponentiation drift without altering
    # the distribution's log-return variance.
    mean_price = float(np.average(result.prices, weights=result.weights))
    result = replace(result, prices=result.prices * (chain.spot / mean_price))
    return replace(result, warnings=result.warnings + history_warnings + (
        'Physical scenarios assume flat expected terminal spot; no directional forecast.',
        'Daily HAR/FHS forecast is unvalidated; non-0DTE remaining sessions count as full sessions.',
        ('0DTE UNTESTED: full-day variance scaled by remaining regular-session fraction; '+
         'intraday volatility is not uniform.' if same_day else
         'No SVI surface is used in the physical forecast.'),
    ))
