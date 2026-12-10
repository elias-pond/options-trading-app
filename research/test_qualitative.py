"""Offline unit tests for :mod:`research.qualitative`.

No network, no fixtures on disk: every input is hand-built here.

The dataclasses below mirror ``CONTRACT.md`` field-for-field.  If the real
``data.feeds`` module is importable, its types are used instead so the tests
exercise the production shapes; otherwise the local mirror is used.  Either
way the shapes are identical, which is the point of the contract.
"""
from __future__ import annotations

import math
import unittest
from dataclasses import FrozenInstanceError, dataclass, replace
from datetime import date, datetime, timedelta, timezone

import numpy as np

try:  # prefer the production types when the feed agent has landed them
    from data.feeds import (  # type: ignore
        Bars,
        ChainSnapshot,
        Fundamentals,
        OptionQuote,
    )
except Exception:  # pragma: no cover - fallback mirror of CONTRACT.md
    @dataclass(frozen=True)
    class OptionQuote:
        symbol: str
        expiry: date
        kind: str
        strike: float
        bid: float
        ask: float
        last: float | None
        volume: int | None
        open_interest: int | None
        implied_vol: float | None
        in_the_money: bool | None
        contract_symbol: str
        source: str

    @dataclass(frozen=True)
    class ChainSnapshot:
        symbol: str
        expiry: date
        asof: datetime
        spot: float
        calls: tuple[OptionQuote, ...]
        puts: tuple[OptionQuote, ...]
        source: str
        delay_minutes: int | None
        warnings: tuple[str, ...]

    @dataclass(frozen=True)
    class Bars:
        symbol: str
        interval: str
        timestamps: tuple[datetime, ...]
        open: tuple[float, ...]
        high: tuple[float, ...]
        low: tuple[float, ...]
        close: tuple[float, ...]
        volume: tuple[float, ...]
        adjusted: bool
        source: str

    @dataclass(frozen=True)
    class Fundamentals:
        symbol: str
        asof: date | None
        sector: str | None
        industry: str | None
        market_cap: float | None
        return_on_equity: float | None
        return_on_assets: float | None
        profit_margin: float | None
        operating_margin: float | None
        gross_margin: float | None
        debt_to_equity: float | None
        current_ratio: float | None
        quick_ratio: float | None
        total_cash: float | None
        total_debt: float | None
        free_cash_flow: float | None
        trailing_pe: float | None
        forward_pe: float | None
        price_to_book: float | None
        price_to_sales: float | None
        enterprise_to_ebitda: float | None
        revenue_growth: float | None
        earnings_growth: float | None
        beta: float | None
        short_percent_of_float: float | None
        dividend_yield: float | None
        payout_ratio: float | None
        next_earnings: datetime | None
        earnings_is_estimate: bool | None
        ex_dividend: date | None
        dividend_rate: float | None
        recommendation_mean: float | None
        number_of_analysts: int | None
        target_mean_price: float | None
        source: str


from research.qualitative import ALL_FLAGS, QualitativeReport, analyze

UTC = timezone.utc
SYMBOL = "TEST"
TODAY = date(2026, 12, 10)
EXPIRY = date(2026, 12, 17)          # 7-day window
SPOT = 100.0


# --------------------------------------------------------------------------
# Fixture builders
# --------------------------------------------------------------------------

def make_bars(closes, *, symbol: str = SYMBOL, highs=None, lows=None) -> Bars:
    closes = [float(c) for c in closes]
    n = len(closes)
    start = datetime(2025, 1, 1, 21, 0, tzinfo=UTC)
    stamps = tuple(start + timedelta(days=i) for i in range(n))
    highs = [c * 1.01 for c in closes] if highs is None else [float(h) for h in highs]
    lows = [c * 0.99 for c in closes] if lows is None else [float(l) for l in lows]
    return Bars(
        symbol=symbol,
        interval="1d",
        timestamps=stamps,
        open=tuple(closes),
        high=tuple(highs),
        low=tuple(lows),
        close=tuple(closes),
        volume=tuple(1_000_000.0 for _ in range(n)),
        adjusted=True,
        source="fixture",
    )


def rising_closes(n: int = 400, start: float = 50.0, step: float = 0.0015) -> list[float]:
    return [start * math.exp(step * i) for i in range(n)]


def falling_closes(n: int = 400, start: float = 200.0, step: float = -0.0015) -> list[float]:
    return [start * math.exp(step * i) for i in range(n)]


def choppy_closes(n: int = 400, start: float = 100.0) -> list[float]:
    out = []
    price = start
    for i in range(n):
        price *= math.exp(0.004 if i % 2 == 0 else -0.004)
        out.append(price)
    return out


def two_regime_closes(n_calm: int = 300, n_wild: int = 100, seed: int = 1234):
    """Calm history then a volatile stretch, so the RV proxy has a real range."""
    rng = np.random.default_rng(seed)
    calm = rng.normal(0.0, 0.008, n_calm)
    wild = rng.normal(0.0, 0.030, n_wild)
    rets = np.concatenate([calm, wild])
    return list(100.0 * np.exp(np.cumsum(rets)))


def make_quote(*, kind: str, strike: float, iv: float | None, expiry: date = EXPIRY,
               bid: float = 1.00, ask: float = 1.20) -> OptionQuote:
    return OptionQuote(
        symbol=SYMBOL,
        expiry=expiry,
        kind=kind,
        strike=strike,
        bid=bid,
        ask=ask,
        last=1.10,
        volume=500,
        open_interest=2000,
        implied_vol=iv,
        in_the_money=False,
        contract_symbol=f"{SYMBOL}{expiry:%y%m%d}{kind}{int(strike * 1000):08d}",
        source="fixture",
    )


def make_chain(*, spot: float = SPOT, strike: float = 95.0, iv: float | None = 0.30,
               expiry: date = EXPIRY, call_iv: float | None = None) -> ChainSnapshot:
    puts = (make_quote(kind="P", strike=strike, iv=iv, expiry=expiry),
            make_quote(kind="P", strike=strike * 0.9, iv=iv, expiry=expiry))
    calls = (make_quote(kind="C", strike=strike, iv=iv if call_iv is None else call_iv,
                        expiry=expiry),
             make_quote(kind="C", strike=strike * 1.1,
                        iv=iv if call_iv is None else call_iv, expiry=expiry))
    return ChainSnapshot(
        symbol=SYMBOL,
        expiry=expiry,
        asof=datetime(2026, 12, 10, 15, 0, tzinfo=UTC),
        spot=spot,
        calls=calls,
        puts=puts,
        source="fixture",
        delay_minutes=15,
        warnings=(),
    )


def empty_fundamentals(**overrides) -> Fundamentals:
    """Every provider field ``None`` - the "we know nothing" case."""
    base = dict(
        symbol=SYMBOL, asof=None, sector=None, industry=None, market_cap=None,
        return_on_equity=None, return_on_assets=None, profit_margin=None,
        operating_margin=None, gross_margin=None, debt_to_equity=None,
        current_ratio=None, quick_ratio=None, total_cash=None, total_debt=None,
        free_cash_flow=None, trailing_pe=None, forward_pe=None, price_to_book=None,
        price_to_sales=None, enterprise_to_ebitda=None, revenue_growth=None,
        earnings_growth=None, beta=None, short_percent_of_float=None,
        dividend_yield=None, payout_ratio=None, next_earnings=None,
        earnings_is_estimate=None, ex_dividend=None, dividend_rate=None,
        recommendation_mean=None, number_of_analysts=None, target_mean_price=None,
        source="fixture",
    )
    base.update(overrides)
    return Fundamentals(**base)


def strong_fundamentals(**overrides) -> Fundamentals:
    """Profitable, unlevered, cash-generative, reasonably priced."""
    base = dict(
        asof=date(2026, 9, 30), sector="Technology", industry="Software",
        market_cap=50e9,
        return_on_equity=0.25, return_on_assets=0.12, profit_margin=0.20,
        operating_margin=0.25, gross_margin=0.55,
        debt_to_equity=0.20, current_ratio=2.5, quick_ratio=2.0,
        total_cash=5e9, total_debt=1e9, free_cash_flow=4e9,
        trailing_pe=18.0, forward_pe=15.0, price_to_book=3.0, price_to_sales=2.5,
        enterprise_to_ebitda=11.0, revenue_growth=0.15, earnings_growth=0.18,
        beta=1.0, short_percent_of_float=0.02, dividend_yield=0.01,
        payout_ratio=0.25,
        next_earnings=datetime(2027, 1, 28, 21, 30, tzinfo=UTC),
        earnings_is_estimate=False,
        ex_dividend=date(2027, 2, 5), dividend_rate=1.00,
        recommendation_mean=2.1, number_of_analysts=18, target_mean_price=120.0,
    )
    base.update(overrides)
    return empty_fundamentals(**base)


def levered_fundamentals(**overrides) -> Fundamentals:
    """Same operating business, wrecked balance sheet."""
    base = dict(
        debt_to_equity=4.0, current_ratio=0.6, quick_ratio=0.4,
        total_cash=0.5e9, total_debt=20e9, free_cash_flow=4e9,
    )
    base.update(overrides)
    return strong_fundamentals(**base)


def cheap_fundamentals(**overrides) -> Fundamentals:
    base = dict(trailing_pe=6.0, forward_pe=7.0, price_to_book=0.6,
                price_to_sales=0.4, enterprise_to_ebitda=5.0,
                revenue_growth=0.50, earnings_growth=0.50)
    base.update(overrides)
    return strong_fundamentals(**base)


def expensive_fundamentals(**overrides) -> Fundamentals:
    base = dict(trailing_pe=60.0, forward_pe=55.0, price_to_book=12.0,
                price_to_sales=12.0, enterprise_to_ebitda=35.0,
                revenue_growth=-0.20, earnings_growth=-0.30)
    base.update(overrides)
    return strong_fundamentals(**base)


NO_CHAIN = object()   # sentinel: distinguishes "no chain" from "default chain"


def run(*, side: str = "P", strike: float = 95.0, spot: float = SPOT,
        fundamentals: Fundamentals | None = None, closes=None, chain=NO_CHAIN,
        today: date = TODAY, expiry: date = EXPIRY) -> QualitativeReport:
    if fundamentals is None:
        fundamentals = strong_fundamentals()
    if closes is None:
        closes = rising_closes()
    if chain is NO_CHAIN:
        chain = make_chain(spot=spot, strike=strike, iv=0.28)
    return analyze(
        SYMBOL,
        spot=spot,
        expiry=expiry,
        today=today,
        side=side,
        strike=strike,
        fundamentals=fundamentals,
        daily=make_bars(closes),
        chain=chain,
    )


# --------------------------------------------------------------------------
# Calendar hazards
# --------------------------------------------------------------------------

class EarningsWindowTests(unittest.TestCase):
    def test_earnings_inside_window_is_flagged(self):
        f = strong_fundamentals(
            next_earnings=datetime(2026, 12, 14, 21, 30, tzinfo=UTC),
            earnings_is_estimate=False)
        r = run(fundamentals=f)
        self.assertTrue(r.earnings_in_window)
        self.assertEqual(r.days_to_earnings, 4)
        self.assertIn("EARNINGS_IN_WINDOW", r.flags)
        self.assertNotIn("EARNINGS_ESTIMATE_IN_WINDOW", r.flags)

    def test_earnings_outside_window_is_not_flagged(self):
        f = strong_fundamentals(
            next_earnings=datetime(2027, 1, 28, 21, 30, tzinfo=UTC))
        r = run(fundamentals=f)
        self.assertFalse(r.earnings_in_window)
        self.assertEqual(r.days_to_earnings, 49)
        self.assertNotIn("EARNINGS_IN_WINDOW", r.flags)

    def test_earnings_on_expiry_day_is_inside_window(self):
        f = strong_fundamentals(
            next_earnings=datetime(2026, 12, 17, 21, 30, tzinfo=UTC))
        r = run(fundamentals=f)
        self.assertTrue(r.earnings_in_window)
        self.assertEqual(r.days_to_earnings, 7)

    def test_earnings_today_is_inside_window(self):
        f = strong_fundamentals(
            next_earnings=datetime(2026, 12, 10, 21, 30, tzinfo=UTC))
        r = run(fundamentals=f)
        self.assertTrue(r.earnings_in_window)
        self.assertEqual(r.days_to_earnings, 0)

    def test_estimated_earnings_inside_window_is_still_a_hazard(self):
        f = strong_fundamentals(
            next_earnings=datetime(2026, 12, 15, 21, 30, tzinfo=UTC),
            earnings_is_estimate=True)
        r = run(fundamentals=f)
        self.assertTrue(r.earnings_in_window)
        self.assertTrue(r.earnings_is_estimate)
        self.assertIn("EARNINGS_IN_WINDOW", r.flags)
        self.assertIn("EARNINGS_ESTIMATE_IN_WINDOW", r.flags)

    def test_unknown_estimate_flag_is_treated_conservatively(self):
        f = strong_fundamentals(
            next_earnings=datetime(2026, 12, 15, 21, 30, tzinfo=UTC),
            earnings_is_estimate=None)
        r = run(fundamentals=f)
        self.assertIn("EARNINGS_IN_WINDOW", r.flags)
        self.assertIn("EARNINGS_ESTIMATE_IN_WINDOW", r.flags)

    def test_unknown_earnings_date_is_not_an_all_clear(self):
        r = run(fundamentals=strong_fundamentals(next_earnings=None))
        self.assertFalse(r.earnings_in_window)
        self.assertIsNone(r.days_to_earnings)
        self.assertIn("EARNINGS_DATE_UNKNOWN", r.flags)
        self.assertNotIn("EARNINGS_IN_WINDOW", r.flags)

    def test_stale_earnings_date_is_reported_not_trusted(self):
        f = strong_fundamentals(
            next_earnings=datetime(2026, 11, 1, 21, 30, tzinfo=UTC))
        r = run(fundamentals=f)
        self.assertFalse(r.earnings_in_window)
        self.assertIsNone(r.days_to_earnings)
        self.assertIn("EARNINGS_DATE_STALE", r.flags)

    def test_earnings_in_window_lowers_ownership_willingness(self):
        clean = run(fundamentals=strong_fundamentals())
        hazard = run(fundamentals=strong_fundamentals(
            next_earnings=datetime(2026, 12, 14, 21, 30, tzinfo=UTC)))
        self.assertLess(hazard.ownership_willingness, clean.ownership_willingness)
        self.assertIn("EARNINGS_IN_WINDOW",
                      hazard.evidence["ownership_willingness"]["penalties"])


class ExDividendTests(unittest.TestCase):
    def test_ex_dividend_inside_window_flagged_for_put(self):
        f = strong_fundamentals(ex_dividend=date(2026, 12, 14))
        r = run(side="P", fundamentals=f)
        self.assertTrue(r.ex_dividend_in_window)
        self.assertEqual(r.days_to_ex_dividend, 4)
        self.assertIn("EX_DIV_IN_WINDOW", r.flags)
        self.assertNotIn("CALL_EARLY_ASSIGNMENT_RISK", r.flags)

    def test_ex_dividend_inside_window_creates_early_assignment_risk_on_calls(self):
        f = strong_fundamentals(ex_dividend=date(2026, 12, 14), dividend_rate=2.00)
        r = run(side="C", strike=95.0, spot=SPOT, fundamentals=f)
        self.assertTrue(r.ex_dividend_in_window)
        self.assertIn("EX_DIV_IN_WINDOW", r.flags)
        self.assertIn("CALL_EARLY_ASSIGNMENT_RISK", r.flags)
        ea = r.evidence["calendar"]["early_assignment"]
        self.assertTrue(ea["call_in_the_money_at_spot"])
        self.assertEqual(ea["estimated_next_dividend_per_share"], 0.5)

    def test_otm_call_with_dividend_below_extrinsic_has_no_early_assignment(self):
        f = strong_fundamentals(ex_dividend=date(2026, 12, 14), dividend_rate=0.40)
        # strike well above spot -> OTM; mid 1.10 with ~0 intrinsic -> extrinsic 1.10
        r = run(side="C", strike=120.0, spot=SPOT, fundamentals=f,
                chain=make_chain(spot=SPOT, strike=120.0, iv=0.28))
        self.assertIn("EX_DIV_IN_WINDOW", r.flags)
        self.assertNotIn("CALL_EARLY_ASSIGNMENT_RISK", r.flags)
        ea = r.evidence["calendar"]["early_assignment"]
        self.assertFalse(ea["call_in_the_money_at_spot"])
        self.assertFalse(ea["dividend_exceeds_extrinsic"])

    def test_otm_call_with_dividend_above_extrinsic_flags_early_assignment(self):
        f = strong_fundamentals(ex_dividend=date(2026, 12, 14), dividend_rate=8.00)
        r = run(side="C", strike=120.0, spot=SPOT, fundamentals=f,
                chain=make_chain(spot=SPOT, strike=120.0, iv=0.28))
        self.assertIn("CALL_EARLY_ASSIGNMENT_RISK", r.flags)

    def test_ex_dividend_outside_window_is_not_flagged(self):
        r = run(fundamentals=strong_fundamentals(ex_dividend=date(2027, 2, 5)))
        self.assertFalse(r.ex_dividend_in_window)
        self.assertEqual(r.days_to_ex_dividend, 57)
        self.assertNotIn("EX_DIV_IN_WINDOW", r.flags)

    def test_unknown_ex_dividend_date_is_reported(self):
        r = run(fundamentals=strong_fundamentals(ex_dividend=None))
        self.assertFalse(r.ex_dividend_in_window)
        self.assertIsNone(r.days_to_ex_dividend)
        self.assertIn("EX_DIV_DATE_UNKNOWN", r.flags)


# --------------------------------------------------------------------------
# Missing data must never become a fabricated number
# --------------------------------------------------------------------------

class MissingDataTests(unittest.TestCase):
    def test_all_none_fundamentals_degrade_to_unknown_not_zero(self):
        r = run(fundamentals=empty_fundamentals())
        self.assertIsNone(r.quality_score)
        self.assertIsNone(r.valuation_score)
        self.assertIsNone(r.valuation_at_strike_score)
        self.assertIsNone(r.leverage_score)
        self.assertIsNone(r.short_interest_flag)
        self.assertIsNone(r.beta_flag)
        self.assertIsNone(r.ownership_willingness)
        self.assertIn("LIMITED_DATA", r.flags)
        self.assertEqual(r.evidence["quality"]["quality_inputs_available"], 0)
        self.assertEqual(r.evidence["valuation"]["valuation_inputs_available"], 0)
        self.assertIn("quality_unscored_reason", r.evidence["quality"])
        self.assertIn("valuation_unscored_reason", r.evidence["valuation"])

    def test_all_none_is_not_scored_like_bad_data(self):
        unknown = run(fundamentals=empty_fundamentals())
        bad = run(fundamentals=strong_fundamentals(
            return_on_equity=-0.20, return_on_assets=-0.10, profit_margin=-0.15,
            operating_margin=-0.15, gross_margin=0.05, debt_to_equity=5.0,
            current_ratio=0.4, quick_ratio=0.3, total_cash=0.0, total_debt=30e9,
            free_cash_flow=-2e9, trailing_pe=-5.0, forward_pe=-4.0,
            price_to_book=20.0, price_to_sales=15.0, enterprise_to_ebitda=-3.0,
            revenue_growth=-0.25, earnings_growth=-0.35))
        self.assertIsNone(unknown.quality_score)
        self.assertIsNotNone(bad.quality_score)
        self.assertLess(bad.quality_score, 30.0)
        self.assertIsNone(unknown.ownership_willingness)

    def test_missing_input_is_excluded_not_scored_as_zero(self):
        good = strong_fundamentals()
        missing = strong_fundamentals(current_ratio=None)
        wrecked = strong_fundamentals(current_ratio=0.2)
        r_missing = run(fundamentals=missing)
        r_wrecked = run(fundamentals=wrecked)
        # unknown must NOT collapse onto the same score as "bad"
        self.assertGreater(r_missing.quality_score, r_wrecked.quality_score)
        self.assertFalse(r_missing.evidence["input_availability"]["current_ratio"])
        self.assertTrue(r_wrecked.evidence["input_availability"]["current_ratio"])
        self.assertIsNotNone(good.current_ratio)

    def test_nan_from_provider_is_treated_as_unknown(self):
        r = run(fundamentals=strong_fundamentals(
            return_on_equity=float("nan"), profit_margin=float("inf")))
        self.assertIsNone(r.evidence["quality"]["quality_inputs"]["return_on_equity"]["raw"])
        self.assertIsNone(r.evidence["quality"]["quality_inputs"]["profit_margin"]["raw"])
        self.assertFalse(r.evidence["input_availability"]["return_on_equity"])
        self.assertFalse(r.evidence["input_availability"]["profit_margin"])

    def test_partial_data_still_scores_when_enough_is_known(self):
        # Two quality groups + one multiple + growth: enough to score, but
        # only 9 of 21 expected inputs, so coverage stays under the 0.60 floor.
        f = empty_fundamentals(
            return_on_equity=0.22, profit_margin=0.18,
            debt_to_equity=0.3, current_ratio=2.2,
            trailing_pe=16.0, revenue_growth=0.12)
        r = run(fundamentals=f)
        self.assertIsNotNone(r.quality_score)
        self.assertIsNotNone(r.valuation_score)
        self.assertIsNotNone(r.ownership_willingness)
        self.assertIn("LIMITED_DATA", r.flags)
        self.assertLess(r.data_coverage, 0.60)
        self.assertGreater(r.data_coverage, 0.0)

    def test_coverage_haircut_formula(self):
        r = run(fundamentals=strong_fundamentals())
        own = r.evidence["ownership_willingness"]
        expected = 0.75 + 0.25 * r.data_coverage
        self.assertAlmostEqual(own["coverage_haircut_factor"], expected, places=5)

    def test_thin_coverage_scores_below_full_coverage(self):
        full = run(fundamentals=strong_fundamentals())
        thin = run(fundamentals=strong_fundamentals(
            gross_margin=None, quick_ratio=None, price_to_book=None,
            price_to_sales=None, earnings_growth=None))
        self.assertLess(thin.data_coverage, full.data_coverage)
        self.assertLess(thin.ownership_willingness, full.ownership_willingness)

    def test_short_interest_and_beta_flags_are_none_when_unknown(self):
        r = run(fundamentals=empty_fundamentals())
        self.assertIsNone(r.short_interest_flag)
        self.assertIsNone(r.beta_flag)
        self.assertNotIn("HIGH_SHORT_INTEREST", r.flags)
        self.assertNotIn("HIGH_BETA", r.flags)


# --------------------------------------------------------------------------
# Volatility context
# --------------------------------------------------------------------------

class VolatilityTests(unittest.TestCase):
    def test_iv_rank_at_the_top_of_its_range(self):
        r = run(closes=two_regime_closes(),
                chain=make_chain(iv=0.95))
        self.assertEqual(r.iv_rank, 1.0)
        self.assertEqual(r.iv_percentile, 1.0)
        self.assertIn("RICH_IV", r.flags)
        self.assertIn("IV_RANK_PROXY", r.flags)

    def test_iv_rank_at_the_bottom_of_its_range(self):
        r = run(closes=two_regime_closes(), chain=make_chain(iv=0.02))
        self.assertEqual(r.iv_rank, 0.0)
        self.assertEqual(r.iv_percentile, 0.0)
        self.assertIn("CHEAP_IV", r.flags)

    def test_iv_rank_in_the_middle_of_its_range(self):
        r = run(closes=two_regime_closes(), chain=make_chain(iv=0.28))
        self.assertIsNotNone(r.iv_rank)
        self.assertGreater(r.iv_rank, 0.05)
        self.assertLess(r.iv_rank, 0.95)
        self.assertNotIn("RICH_IV", r.flags)
        self.assertNotIn("CHEAP_IV", r.flags)

    def test_iv_rank_is_monotonic_in_iv(self):
        closes = two_regime_closes()
        ranks = [run(closes=closes, chain=make_chain(iv=iv)).iv_rank
                 for iv in (0.05, 0.15, 0.25, 0.35, 0.60)]
        self.assertEqual(ranks, sorted(ranks))
        self.assertEqual(len(set(ranks)), len(ranks))

    def test_iv_rank_none_without_a_chain(self):
        r = run(chain=None)
        self.assertIsNone(r.iv_current)
        self.assertIsNone(r.iv_rank)
        self.assertIsNone(r.iv_percentile)
        self.assertIsNone(r.iv_minus_rv)
        self.assertNotIn("IV_RANK_PROXY", r.flags)

    def test_iv_rank_none_when_proxy_range_is_flat(self):
        # constant log returns -> zero realized vol everywhere -> no range
        closes = [100.0 * math.exp(0.001 * i) for i in range(400)]
        r = run(closes=closes, chain=make_chain(iv=0.30))
        self.assertIsNone(r.iv_rank)
        self.assertEqual(r.realized_vol_20d, 0.0)
        self.assertEqual(r.evidence["iv_rank_basis"], "proxy_range_is_flat")

    def test_iv_rank_none_when_history_too_short(self):
        r = run(closes=rising_closes(n=70), chain=make_chain(iv=0.30))
        self.assertIsNone(r.iv_rank)
        self.assertIn("insufficient_bars", r.evidence["iv_rank_basis"])

    def test_iv_below_realized_is_flagged(self):
        r = run(closes=two_regime_closes(), chain=make_chain(iv=0.02))
        self.assertLess(r.iv_minus_rv, 0.0)
        self.assertIn("IV_BELOW_RV", r.flags)

    def test_iv_above_realized_is_not_flagged(self):
        r = run(closes=two_regime_closes(), chain=make_chain(iv=0.60))
        self.assertGreater(r.iv_minus_rv, 0.0)
        self.assertNotIn("IV_BELOW_RV", r.flags)

    def test_realized_vol_matches_direct_computation(self):
        closes = two_regime_closes()
        rets = np.diff(np.log(np.asarray(closes)))
        expected20 = float(np.std(rets[-20:], ddof=1) * math.sqrt(252))
        expected60 = float(np.std(rets[-60:], ddof=1) * math.sqrt(252))
        r = run(closes=closes, chain=None)
        self.assertAlmostEqual(r.realized_vol_20d, expected20, places=5)
        self.assertAlmostEqual(r.realized_vol_60d, expected60, places=5)

    def test_iv_selection_prefers_the_exact_trade_contract(self):
        r = run(strike=95.0, chain=make_chain(strike=95.0, iv=0.33))
        self.assertAlmostEqual(r.iv_current, 0.33)
        self.assertEqual(r.evidence["iv_selection"]["iv_source"], "trade_contract")

    def test_iv_selection_falls_back_to_nearest_strike(self):
        chain = make_chain(strike=80.0, iv=0.41)
        r = run(strike=95.0, chain=chain)
        self.assertEqual(r.evidence["iv_selection"]["iv_source"],
                         "nearest_strike_same_side")
        self.assertAlmostEqual(r.iv_current, 0.41)

    def test_put_call_skew_recorded_in_evidence(self):
        chain = make_chain(strike=95.0, iv=0.40, call_iv=0.25)
        r = run(strike=95.0, chain=chain)
        self.assertAlmostEqual(r.evidence["put_call_iv_skew_at_strike"], 0.15,
                               places=5)


# --------------------------------------------------------------------------
# Trend / technical context
# --------------------------------------------------------------------------

class TrendTests(unittest.TestCase):
    def test_uptrend(self):
        r = run(closes=rising_closes(), chain=None)
        self.assertEqual(r.trend_label, "uptrend")
        self.assertIn("UPTREND", r.flags)
        self.assertGreater(r.return_20d, 0)
        self.assertGreater(r.return_60d, 0)

    def test_downtrend(self):
        closes = falling_closes()
        r = run(closes=closes, spot=closes[-1], chain=None)
        self.assertEqual(r.trend_label, "downtrend")
        self.assertIn("DOWNTREND", r.flags)
        self.assertLess(r.return_20d, 0)

    def test_range(self):
        closes = choppy_closes()
        r = run(closes=closes, spot=closes[-1], chain=None)
        self.assertEqual(r.trend_label, "range")
        self.assertNotIn("UPTREND", r.flags)
        self.assertNotIn("DOWNTREND", r.flags)

    def test_trend_label_none_when_history_too_short(self):
        r = run(closes=rising_closes(n=30), chain=None)
        self.assertIsNone(r.trend_label)
        self.assertIn("INSUFFICIENT_HISTORY", r.flags)

    def test_trend_uses_sma20_sma50_when_under_200_bars(self):
        r = run(closes=rising_closes(n=150), chain=None)
        self.assertEqual(r.evidence["trend_label_detail"]["basis"], "sma20_sma50")
        self.assertEqual(r.trend_label, "uptrend")

    def test_trend_uses_sma50_sma200_when_200_plus_bars(self):
        r = run(closes=rising_closes(n=400), chain=None)
        self.assertEqual(r.evidence["trend_label_detail"]["basis"], "sma50_sma200")

    def test_oversold(self):
        closes = rising_closes(n=400)
        for i in range(30):
            closes.append(closes[-1] * 0.97)
        r = run(closes=closes, spot=closes[-1], chain=None)
        self.assertLess(r.rsi_14, 30.0)
        self.assertIn("OVERSOLD", r.flags)

    def test_overbought(self):
        r = run(closes=rising_closes(), chain=None)
        self.assertGreater(r.rsi_14, 70.0)
        self.assertIn("OVERBOUGHT", r.flags)

    def test_near_52w_high(self):
        closes = rising_closes()
        r = run(closes=closes, spot=closes[-1], chain=None)
        self.assertIn("NEAR_52W_HIGH", r.flags)
        self.assertNotIn("NEAR_52W_LOW", r.flags)
        self.assertGreaterEqual(r.distance_from_52w_high, -0.03)
        self.assertLessEqual(r.distance_from_52w_high, 0.0)

    def test_near_52w_low(self):
        closes = falling_closes()
        r = run(closes=closes, spot=closes[-1], chain=None)
        self.assertIn("NEAR_52W_LOW", r.flags)
        self.assertNotIn("NEAR_52W_HIGH", r.flags)
        self.assertGreaterEqual(r.distance_from_52w_low, 0.0)
        self.assertLessEqual(r.distance_from_52w_low, 0.05)

    def test_52w_distances_none_when_history_too_short(self):
        r = run(closes=rising_closes(n=40), chain=None)
        self.assertIsNone(r.distance_from_52w_high)
        self.assertIsNone(r.distance_from_52w_low)
        self.assertNotIn("NEAR_52W_HIGH", r.flags)

    def test_returns_none_when_history_too_short(self):
        r = run(closes=rising_closes(n=5), chain=None)
        self.assertIsNone(r.return_5d)
        self.assertIsNone(r.return_20d)
        self.assertIsNone(r.return_60d)
        self.assertIsNone(r.realized_vol_20d)
        self.assertIsNone(r.realized_vol_60d)
        self.assertIsNone(r.rsi_14)

    def test_return_5d_matches_direct_computation(self):
        closes = two_regime_closes()
        r = run(closes=closes, spot=closes[-1], chain=None)
        self.assertAlmostEqual(r.return_5d, closes[-1] / closes[-6] - 1.0, places=5)
        self.assertAlmostEqual(r.return_20d, closes[-1] / closes[-21] - 1.0, places=5)


# --------------------------------------------------------------------------
# Quality scoring
# --------------------------------------------------------------------------

class QualityTests(unittest.TestCase):
    def test_strong_balance_sheet_outscores_levered_one(self):
        strong = run(fundamentals=strong_fundamentals())
        levered = run(fundamentals=levered_fundamentals())
        self.assertGreater(strong.quality_score, levered.quality_score)
        self.assertGreater(levered.leverage_score, strong.leverage_score)
        self.assertIn("HIGH_LEVERAGE", levered.flags)
        self.assertNotIn("HIGH_LEVERAGE", strong.flags)

    def test_profitability_direction(self):
        profitable = run(fundamentals=strong_fundamentals())
        unprofitable = run(fundamentals=strong_fundamentals(
            return_on_equity=-0.05, return_on_assets=-0.02, profit_margin=-0.05,
            operating_margin=-0.05))
        self.assertGreater(profitable.quality_score, unprofitable.quality_score)
        self.assertIn("NEGATIVE_MARGIN", unprofitable.flags)

    def test_cash_generation_direction(self):
        positive = run(fundamentals=strong_fundamentals())
        negative = run(fundamentals=strong_fundamentals(free_cash_flow=-1e9))
        self.assertGreater(positive.quality_score, negative.quality_score)
        self.assertIn("NEGATIVE_FCF", negative.flags)
        self.assertNotIn("NEGATIVE_FCF", positive.flags)

    def test_quality_score_is_bounded(self):
        best = run(fundamentals=strong_fundamentals(
            return_on_equity=0.60, return_on_assets=0.40, profit_margin=0.60,
            operating_margin=0.60, gross_margin=0.95, debt_to_equity=0.0,
            current_ratio=10.0, quick_ratio=10.0, total_cash=40e9,
            total_debt=0.0, free_cash_flow=20e9))
        worst = run(fundamentals=strong_fundamentals(
            return_on_equity=-0.90, return_on_assets=-0.90, profit_margin=-0.90,
            operating_margin=-0.90, gross_margin=0.0, debt_to_equity=50.0,
            current_ratio=0.1, quick_ratio=0.1, total_cash=0.0,
            total_debt=90e9, free_cash_flow=-20e9))
        for r in (best, worst):
            self.assertGreaterEqual(r.quality_score, 0.0)
            self.assertLessEqual(r.quality_score, 100.0)
        self.assertGreater(best.quality_score, 90.0)
        self.assertLess(worst.quality_score, 10.0)

    def test_leverage_polarity_is_documented_in_evidence(self):
        r = run(fundamentals=strong_fundamentals())
        self.assertEqual(r.evidence["leverage"]["leverage_polarity"],
                         "higher_score_means_more_balance_sheet_risk")

    def test_quality_components_are_exposed(self):
        r = run(fundamentals=strong_fundamentals())
        q = r.evidence["quality"]
        self.assertEqual(q["quality_inputs_available"], 11)
        self.assertEqual(q["quality_groups_available"], 3)
        for key in ("return_on_equity", "debt_to_equity", "fcf_yield"):
            self.assertIn("raw", q["quality_inputs"][key])
            self.assertIn("score", q["quality_inputs"][key])
        self.assertIn("quality_bands", q)
        self.assertEqual(q["quality_group_weights"],
                         {"profitability": 0.40, "balance_sheet": 0.35,
                          "cash_generation": 0.25})


# --------------------------------------------------------------------------
# Valuation scoring
# --------------------------------------------------------------------------

class ValuationTests(unittest.TestCase):
    def test_cheap_multiples_outscore_expensive_ones(self):
        cheap = run(fundamentals=cheap_fundamentals())
        expensive = run(fundamentals=expensive_fundamentals())
        self.assertGreater(cheap.valuation_score, expensive.valuation_score)
        self.assertIn("CHEAP_MULTIPLES", cheap.flags)
        self.assertIn("EXPENSIVE_MULTIPLES", expensive.flags)

    def test_non_positive_multiples_are_excluded_not_scored_as_cheap(self):
        r = run(fundamentals=strong_fundamentals(
            trailing_pe=-12.0, enterprise_to_ebitda=-4.0))
        excluded = r.evidence["valuation"]["valuation_excluded"]
        self.assertIn("trailing_pe", excluded)
        self.assertIn("enterprise_to_ebitda", excluded)
        self.assertFalse(r.evidence["input_availability"]["trailing_pe"])
        self.assertFalse(r.evidence["input_availability"]["enterprise_to_ebitda"])

    def test_negative_pe_does_not_beat_a_fair_pe(self):
        fair = run(fundamentals=strong_fundamentals(trailing_pe=18.0))
        negative = run(fundamentals=strong_fundamentals(trailing_pe=-18.0))
        self.assertGreaterEqual(fair.valuation_score, negative.valuation_score)

    def test_growth_lifts_valuation_at_equal_multiples(self):
        slow = run(fundamentals=strong_fundamentals(
            revenue_growth=-0.15, earnings_growth=-0.25))
        fast = run(fundamentals=strong_fundamentals(
            revenue_growth=0.35, earnings_growth=0.40))
        self.assertGreater(fast.valuation_score, slow.valuation_score)

    def test_valuation_score_is_bounded(self):
        for f in (cheap_fundamentals(), expensive_fundamentals()):
            r = run(fundamentals=f)
            self.assertGreaterEqual(r.valuation_score, 0.0)
            self.assertLessEqual(r.valuation_score, 100.0)

    def test_valuation_components_are_exposed(self):
        r = run(fundamentals=strong_fundamentals())
        v = r.evidence["valuation"]
        self.assertEqual(v["valuation_inputs_available"], 7)
        self.assertIn("valuation_bands", v)
        self.assertIn("valuation_parts", v)
        self.assertIn("multiples", v["valuation_parts"])
        self.assertIn("growth", v["valuation_parts"])

    def test_valuation_at_strike_is_cheaper_for_a_lower_put_strike(self):
        f = strong_fundamentals()
        low = run(fundamentals=f, strike=80.0, spot=SPOT)
        high = run(fundamentals=f, strike=100.0, spot=SPOT)
        self.assertGreater(low.valuation_at_strike_score,
                           high.valuation_at_strike_score)

    def test_valuation_at_strike_equals_spot_valuation_at_the_money(self):
        f = strong_fundamentals()
        atm = run(fundamentals=f, strike=SPOT, spot=SPOT)
        self.assertAlmostEqual(atm.valuation_at_strike_score, atm.valuation_score,
                               places=3)

    def test_ev_ebitda_at_strike_is_rebuilt_exactly_when_net_debt_known(self):
        r = run(fundamentals=strong_fundamentals(), strike=90.0, spot=SPOT)
        self.assertEqual(r.evidence["valuation_at_strike"]
                         ["valuation_at_strike_ev_ebitda_basis"],
                         "exact_ev_rebuilt_from_net_debt")

    def test_ev_ebitda_at_strike_is_marked_approximate_without_net_debt(self):
        f = strong_fundamentals(total_cash=None, total_debt=None)
        r = run(fundamentals=f, strike=90.0, spot=SPOT)
        self.assertEqual(r.evidence["valuation_at_strike"]
                         ["valuation_at_strike_ev_ebitda_basis"],
                         "linear_scaling_approximate")


# --------------------------------------------------------------------------
# Ownership willingness
# --------------------------------------------------------------------------

class OwnershipWillingnessTests(unittest.TestCase):
    def test_responds_to_strike_level_on_the_put_side(self):
        f = strong_fundamentals()
        scores = [run(fundamentals=f, strike=k, spot=SPOT).ownership_willingness
                  for k in (70.0, 80.0, 90.0, 95.0, 100.0)]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreater(scores[0], scores[-1])

    def test_responds_to_strike_level_on_the_call_side(self):
        f = strong_fundamentals()
        low = run(side="C", fundamentals=f, strike=90.0, spot=SPOT)
        high = run(side="C", fundamentals=f, strike=115.0, spot=SPOT)
        self.assertGreater(high.ownership_willingness, low.ownership_willingness)

    def test_judges_the_company_at_the_strike_not_at_spot(self):
        f = strong_fundamentals()
        deep = run(fundamentals=f, strike=60.0, spot=SPOT)
        shallow = run(fundamentals=f, strike=99.0, spot=SPOT)
        self.assertGreater(deep.valuation_at_strike_score,
                           shallow.valuation_at_strike_score)
        self.assertGreater(deep.ownership_willingness, shallow.ownership_willingness)

    def test_quality_drives_ownership(self):
        strong = run(fundamentals=strong_fundamentals())
        levered = run(fundamentals=levered_fundamentals())
        self.assertGreater(strong.ownership_willingness, levered.ownership_willingness)

    def test_valuation_drives_ownership(self):
        cheap = run(fundamentals=cheap_fundamentals())
        expensive = run(fundamentals=expensive_fundamentals())
        self.assertGreater(cheap.ownership_willingness, expensive.ownership_willingness)

    def test_trend_drives_ownership(self):
        up = run(closes=rising_closes(), chain=None)
        down_closes = falling_closes()
        down = run(closes=down_closes, spot=down_closes[-1], chain=None)
        self.assertGreater(up.ownership_willingness, down.ownership_willingness)

    def test_ownership_is_bounded(self):
        for f in (cheap_fundamentals(), expensive_fundamentals(),
                  levered_fundamentals(), empty_fundamentals()):
            r = run(fundamentals=f)
            if r.ownership_willingness is not None:
                self.assertGreaterEqual(r.ownership_willingness, 0.0)
                self.assertLessEqual(r.ownership_willingness, 100.0)

    def test_ownership_derivation_is_exposed(self):
        r = run(fundamentals=strong_fundamentals())
        own = r.evidence["ownership_willingness"]
        self.assertEqual(own["weights"],
                         {"quality": 0.40, "entry_value": 0.35, "trend": 0.25})
        self.assertEqual(own["components_available"], 3)
        self.assertIn("base", own)
        self.assertIn("coverage_haircut_factor", own)
        self.assertIn("penalties", own)
        self.assertIn("final", own)
        recomputed = own["base"] * own["coverage_haircut_factor"] \
            - own["total_penalty"]
        self.assertAlmostEqual(max(0.0, min(100.0, recomputed)), own["final"],
                               places=3)

    def test_entry_value_polarity_differs_by_side(self):
        f = strong_fundamentals()
        put = run(side="P", fundamentals=f, strike=90.0, spot=SPOT)
        call = run(side="C", fundamentals=f, strike=90.0, spot=SPOT)
        self.assertEqual(put.evidence["ownership_willingness"]["entry_value_basis"],
                         "cheapness_at_strike")
        self.assertIn("richness", call.evidence["ownership_willingness"]
                      ["entry_value_basis"])

    def test_unscored_when_nothing_known_about_the_business(self):
        r = run(fundamentals=empty_fundamentals())
        self.assertIsNone(r.ownership_willingness)
        self.assertIn("unscored_reason", r.evidence["ownership_willingness"])


# --------------------------------------------------------------------------
# Risk flags
# --------------------------------------------------------------------------

class RiskFlagTests(unittest.TestCase):
    def test_high_leverage(self):
        self.assertIn("HIGH_LEVERAGE", run(fundamentals=levered_fundamentals()).flags)

    def test_weak_liquidity(self):
        f = strong_fundamentals(current_ratio=0.7)
        self.assertIn("WEAK_LIQUIDITY", run(fundamentals=f).flags)

    def test_negative_fcf(self):
        f = strong_fundamentals(free_cash_flow=-5e8)
        self.assertIn("NEGATIVE_FCF", run(fundamentals=f).flags)

    def test_negative_margin(self):
        f = strong_fundamentals(profit_margin=-0.04)
        self.assertIn("NEGATIVE_MARGIN", run(fundamentals=f).flags)

    def test_high_short_interest(self):
        f = strong_fundamentals(short_percent_of_float=0.25)
        r = run(fundamentals=f)
        self.assertTrue(r.short_interest_flag)
        self.assertIn("HIGH_SHORT_INTEREST", r.flags)

    def test_low_short_interest_is_not_flagged(self):
        r = run(fundamentals=strong_fundamentals(short_percent_of_float=0.02))
        self.assertFalse(r.short_interest_flag)
        self.assertNotIn("HIGH_SHORT_INTEREST", r.flags)

    def test_high_beta(self):
        r = run(fundamentals=strong_fundamentals(beta=2.2))
        self.assertTrue(r.beta_flag)
        self.assertIn("HIGH_BETA", r.flags)

    def test_normal_beta_is_not_flagged(self):
        r = run(fundamentals=strong_fundamentals(beta=1.0))
        self.assertFalse(r.beta_flag)
        self.assertNotIn("HIGH_BETA", r.flags)

    def test_thin_analyst_coverage(self):
        r = run(fundamentals=strong_fundamentals(number_of_analysts=2))
        self.assertIn("THIN_ANALYST_COVERAGE", r.flags)

    def test_adequate_analyst_coverage_is_not_flagged(self):
        r = run(fundamentals=strong_fundamentals(number_of_analysts=18))
        self.assertNotIn("THIN_ANALYST_COVERAGE", r.flags)

    def test_limited_data(self):
        self.assertIn("LIMITED_DATA", run(fundamentals=empty_fundamentals()).flags)

    def test_insufficient_history(self):
        self.assertIn("INSUFFICIENT_HISTORY",
                      run(closes=rising_closes(n=20)).flags)

    def test_expensive_multiples(self):
        self.assertIn("EXPENSIVE_MULTIPLES",
                      run(fundamentals=expensive_fundamentals()).flags)

    def test_cheap_multiples(self):
        self.assertIn("CHEAP_MULTIPLES",
                      run(fundamentals=cheap_fundamentals()).flags)

    def test_iv_rank_proxy_disclosure(self):
        r = run(closes=two_regime_closes(), chain=make_chain(iv=0.30))
        self.assertIn("IV_RANK_PROXY", r.flags)
        self.assertEqual(r.evidence["iv_rank_basis"],
                         "rolling_20d_realized_vol_proxy")

    def test_every_declared_flag_is_triggered_by_some_scenario(self):
        scenarios = {
            "earnings_in_window": run(fundamentals=strong_fundamentals(
                next_earnings=datetime(2026, 12, 14, 21, 30, tzinfo=UTC))),
            "earnings_estimate": run(fundamentals=strong_fundamentals(
                next_earnings=datetime(2026, 12, 14, 21, 30, tzinfo=UTC),
                earnings_is_estimate=True)),
            "earnings_unknown": run(fundamentals=strong_fundamentals(
                next_earnings=None)),
            "earnings_stale": run(fundamentals=strong_fundamentals(
                next_earnings=datetime(2026, 10, 1, 21, 30, tzinfo=UTC))),
            "ex_div_put": run(side="P", fundamentals=strong_fundamentals(
                ex_dividend=date(2026, 12, 14))),
            "ex_div_unknown": run(fundamentals=strong_fundamentals(
                ex_dividend=None)),
            "ex_div_call": run(side="C", strike=95.0,
                               fundamentals=strong_fundamentals(
                                   ex_dividend=date(2026, 12, 14))),
            "rich_iv": run(closes=two_regime_closes(), chain=make_chain(iv=0.95)),
            "cheap_iv": run(closes=two_regime_closes(), chain=make_chain(iv=0.02)),
            "uptrend": run(closes=rising_closes(), chain=None),
            "downtrend": run(closes=falling_closes(), spot=falling_closes()[-1],
                             chain=None),
            "near_high": run(closes=rising_closes(), chain=None),
            "near_low": run(closes=falling_closes(), spot=falling_closes()[-1],
                            chain=None),
            "levered": run(fundamentals=levered_fundamentals()),
            "weak_liquidity": run(fundamentals=strong_fundamentals(current_ratio=0.7)),
            "negative_fcf": run(fundamentals=strong_fundamentals(free_cash_flow=-1e8)),
            "negative_margin": run(fundamentals=strong_fundamentals(profit_margin=-0.04)),
            "high_short": run(fundamentals=strong_fundamentals(short_percent_of_float=0.25)),
            "high_beta": run(fundamentals=strong_fundamentals(beta=2.2)),
            "thin_analysts": run(fundamentals=strong_fundamentals(number_of_analysts=1)),
            "expensive": run(fundamentals=expensive_fundamentals()),
            "cheap": run(fundamentals=cheap_fundamentals()),
            "limited": run(fundamentals=empty_fundamentals()),
            "short_history": run(closes=rising_closes(n=20), chain=None),
        }
        # oversold / overbought need their own shaped series
        oversold_closes = rising_closes(n=400)
        for _ in range(30):
            oversold_closes.append(oversold_closes[-1] * 0.97)
        scenarios["oversold"] = run(closes=oversold_closes,
                                    spot=oversold_closes[-1], chain=None)
        scenarios["overbought"] = run(closes=rising_closes(), chain=None)

        seen = set()
        for report in scenarios.values():
            seen.update(report.flags)
        missing = set(ALL_FLAGS) - seen
        self.assertEqual(missing, set(), f"flags never triggered by any scenario: {missing}")

    def test_no_undeclared_flag_is_ever_emitted(self):
        r = run(fundamentals=empty_fundamentals())
        for flag in r.flags:
            self.assertIn(flag, ALL_FLAGS)


# --------------------------------------------------------------------------
# Contract, determinism, provenance
# --------------------------------------------------------------------------

class ContractTests(unittest.TestCase):
    def test_report_is_frozen(self):
        r = run()
        with self.assertRaises(FrozenInstanceError):
            r.symbol = "OTHER"  # type: ignore[misc]

    def test_report_field_list(self):
        from dataclasses import fields
        names = [f.name for f in fields(QualitativeReport)]
        for required in (
            "symbol", "side", "strike", "spot", "expiry",
            "earnings_in_window", "days_to_earnings",
            "ex_dividend_in_window", "days_to_ex_dividend",
            "iv_rank", "iv_percentile", "realized_vol_20d", "realized_vol_60d",
            "iv_minus_rv", "return_5d", "return_20d", "return_60d",
            "distance_from_52w_high", "distance_from_52w_low", "rsi_14",
            "trend_label", "quality_score", "valuation_score", "leverage_score",
            "short_interest_flag", "beta_flag", "ownership_willingness",
            "flags", "evidence", "summary",
        ):
            self.assertIn(required, names)

    def test_flags_is_a_tuple_of_strings(self):
        r = run()
        self.assertIsInstance(r.flags, tuple)
        for flag in r.flags:
            self.assertIsInstance(flag, str)

    def test_evidence_is_a_dict_with_provenance(self):
        r = run()
        self.assertIsInstance(r.evidence, dict)
        for key in ("calendar", "quality", "valuation", "valuation_at_strike",
                    "leverage", "trend", "ownership_willingness",
                    "input_availability", "fundamentals_source",
                    "bars_source", "iv_selection", "analyst"):
            self.assertIn(key, r.evidence)
        self.assertEqual(r.evidence["bars_source"], "fixture")
        self.assertEqual(r.evidence["fundamentals_source"], "fixture")
        self.assertEqual(r.evidence["bars_interval"], "1d")

    def test_analyst_opinions_are_recorded_but_never_scored(self):
        with_target = run(fundamentals=strong_fundamentals(target_mean_price=500.0,
                                                           recommendation_mean=1.0))
        without = run(fundamentals=strong_fundamentals(target_mean_price=None,
                                                       recommendation_mean=None))
        self.assertEqual(with_target.quality_score, without.quality_score)
        self.assertEqual(with_target.valuation_score, without.valuation_score)
        self.assertEqual(with_target.ownership_willingness,
                         without.ownership_willingness)
        self.assertEqual(with_target.evidence["analyst"]["target_mean_price"], 500.0)

    def test_deterministic_same_inputs_same_outputs(self):
        a = run(fundamentals=strong_fundamentals(), closes=two_regime_closes())
        b = run(fundamentals=strong_fundamentals(), closes=two_regime_closes())
        self.assertEqual(a, b)
        self.assertEqual(a.summary, b.summary)
        self.assertEqual(a.evidence, b.evidence)

    def test_symbol_is_normalized_to_uppercase(self):
        r = analyze("test", spot=SPOT, expiry=EXPIRY, today=TODAY, side="P",
                    strike=95.0, fundamentals=strong_fundamentals(),
                    daily=make_bars(rising_closes()), chain=None)
        self.assertEqual(r.symbol, "TEST")

    def test_invalid_side_raises(self):
        with self.assertRaises(ValueError):
            run(side="X")

    def test_non_positive_spot_raises(self):
        with self.assertRaises(ValueError):
            run(spot=0.0)
        with self.assertRaises(ValueError):
            run(spot=-5.0)

    def test_non_positive_strike_raises(self):
        with self.assertRaises(ValueError):
            run(strike=0.0)

    def test_expiry_before_today_raises(self):
        with self.assertRaises(ValueError):
            run(expiry=date(2026, 12, 1))

    def test_missing_fundamentals_raises(self):
        with self.assertRaises(ValueError):
            analyze(SYMBOL, spot=SPOT, expiry=EXPIRY, today=TODAY, side="P",
                    strike=95.0, fundamentals=None, daily=make_bars(rising_closes()))

    def test_empty_bars_do_not_crash(self):
        r = analyze(SYMBOL, spot=SPOT, expiry=EXPIRY, today=TODAY, side="P",
                    strike=95.0, fundamentals=strong_fundamentals(),
                    daily=make_bars([]), chain=None)
        self.assertIsNone(r.trend_label)
        self.assertIsNone(r.rsi_14)
        self.assertIsNone(r.realized_vol_20d)
        self.assertIn("INSUFFICIENT_HISTORY", r.flags)

    def test_zero_dte_window_is_valid(self):
        r = run(today=EXPIRY, expiry=EXPIRY)
        self.assertEqual(r.evidence["calendar"]["window_days"], 0)


class SummaryTests(unittest.TestCase):
    BANNED = ("buy", "sell", "recommend", "should", "expect", "will ", "forecast",
              "undervalued", "overvalued", "guaranteed")

    def test_summary_is_two_to_four_sentences(self):
        r = run(fundamentals=strong_fundamentals())
        self.assertIsInstance(r.summary, str)
        self.assertGreaterEqual(r.summary.count(". "), 1)
        self.assertLessEqual(r.summary.count(". "), 4)
        self.assertTrue(r.summary.endswith("."))

    def test_summary_makes_no_recommendation_or_prediction(self):
        for f in (strong_fundamentals(), empty_fundamentals(),
                  cheap_fundamentals(), expensive_fundamentals(),
                  levered_fundamentals()):
            r = run(fundamentals=f)
            lowered = r.summary.lower()
            for word in self.BANNED:
                self.assertNotIn(word, lowered, f"banned word {word!r} in: {r.summary}")

    def test_summary_names_the_symbol_and_strike(self):
        r = run(fundamentals=strong_fundamentals(), strike=95.0)
        self.assertIn("TEST", r.summary)
        self.assertIn("95.00", r.summary)

    def test_summary_states_the_earnings_hazard(self):
        r = run(fundamentals=strong_fundamentals(
            next_earnings=datetime(2026, 12, 14, 21, 30, tzinfo=UTC)))
        self.assertIn("Earnings fall inside", r.summary)

    def test_summary_states_the_ex_dividend_hazard_on_calls(self):
        r = run(side="C", strike=95.0,
                fundamentals=strong_fundamentals(ex_dividend=date(2026, 12, 14)))
        self.assertIn("early-assignment risk", r.summary)

    def test_summary_says_unknown_rather_than_clear(self):
        r = run(fundamentals=strong_fundamentals(next_earnings=None, ex_dividend=None))
        self.assertIn("unknown", r.summary.lower())

    def test_summary_reports_unscored_quality(self):
        r = run(fundamentals=empty_fundamentals())
        self.assertIn("could not be scored", r.summary)

    def test_summary_lists_flags(self):
        r = run(fundamentals=levered_fundamentals())
        self.assertIn("HIGH_LEVERAGE", r.summary)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
