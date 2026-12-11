from dataclasses import replace
from datetime import date, datetime, timezone

import exchange_calendars as xcals
import numpy as np
import unittest

from data.feeds import Bars
from quant.pricing import bsm_price, binomial_price, implied_vol
from quant.risk import evaluate_trade_risk
from ranker_math.forecast import forecast
from ranker_types import Chain


class ForecastTests(unittest.TestCase):
    def test_pricing_parity_convergence_and_iv(self):
        s, k, t, r, q, vol = 100., np.array([90., 100., 110.]), .25, .04, .01, .3
        call = bsm_price(s, k, t, r, q, vol, 'C')
        put = bsm_price(s, k, t, r, q, vol, 'P')
        np.testing.assert_allclose(call - put, s*np.exp(-q*t)-k*np.exp(-r*t), atol=1e-10)
        tree = binomial_price(s, k, t, r, q, vol, 'C', steps=1000, american=False, richardson=False)
        np.testing.assert_allclose(tree, call, atol=.01)
        np.testing.assert_allclose(implied_vol(call, s, k, t, r, q, 'C'), vol, atol=1e-8)


    def test_var_uses_lower_pnl_tail(self):
        risk = evaluate_trade_risk(np.array([-10., 1.]), np.array([.1, .9]), nav=100., collateral=100.)
        assert risk.var_95 == 10
        assert abs(risk.cvar_95 - 10) < 1e-9


    def test_future_and_incomplete_bars_do_not_change_forecast(self):
        cal = xcals.get_calendar('XNYS')
        labels = cal.sessions_in_range('2023-01-03', '2024-01-12')
        stamps = tuple(x.to_pydatetime().replace(tzinfo=timezone.utc) for x in labels)
        closes = tuple(100 * np.exp(.0001*i + .015*np.sin(i*.73)) for i in range(len(stamps)))
        bars = Bars('ABC', '1d', stamps, closes, closes, closes, closes, tuple(1. for _ in closes), True, 'fixture')
        asof = datetime(2024, 1, 10, 16, tzinfo=timezone.utc)
        chain = Chain('ABC', 100., 100., asof, asof, 'fixture', 'demo', ())
        trimmed = tuple(i for i,t in enumerate(stamps) if cal.session_close(labels[i]).to_pydatetime() <= asof)
        earlier = replace(bars, **{name: tuple(getattr(bars, name)[i] for i in trimmed)
                                    for name in ('timestamps', 'open', 'high', 'low', 'close', 'volume')})
        a = forecast(chain, bars, date(2024, 1, 12), asof)
        b = forecast(chain, earlier, date(2024, 1, 12), asof)
        np.testing.assert_array_equal(a.prices, b.prices)
        self.assertAlmostEqual(a.mean, chain.spot, places=9)
        intraday = forecast(chain, bars, date(2024, 1, 10), asof)
        assert any('0DTE UNTESTED' in w for w in intraday.warnings)

    def test_daily_model_does_not_compute_returns_across_missing_sessions(self):
        cal = xcals.get_calendar('XNYS')
        labels = cal.sessions_in_range('2023-01-03', '2024-01-09')
        asof = datetime(2024, 1, 10, 16, tzinfo=timezone.utc)
        chain = Chain('ABC', 100., 100., asof, asof, 'fixture', 'demo', ())
        prices = tuple(float(100 + np.sin(i / 4)) for i in range(len(labels)))

        def sample(indices):
            stamps = tuple(cal.session_close(labels[i]).to_pydatetime() for i in indices)
            closes = tuple(prices[i] for i in indices)
            return Bars('ABC', '1d', stamps, closes, closes, closes, closes, (None,) * len(closes), False, 'fixture')

        tail = list(range(57, len(labels)))
        repaired = forecast(chain, sample(list(range(56)) + tail), date(2024, 1, 12), asof)
        comparison = forecast(chain, sample(tail), date(2024, 1, 12), asof)
        np.testing.assert_array_equal(repaired.prices, comparison.prices)
        self.assertTrue(any('contiguous' in warning for warning in repaired.warnings))
        with self.assertRaisesRegex(ValueError, 'latest completed session'):
            forecast(chain, sample(tail[:-1]), date(2024, 1, 12), asof)

