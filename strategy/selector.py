"""Contract selection: gates, scoring and the wheel-state valuation.

Selection is a two-stage process, deliberately separated:

1. **Gates** — hard, binary, and never relaxed silently. A contract that fails
   any gate is excluded and carries the machine-readable reason. Returning no
   trade is a correct outcome.
2. **Scoring** — among contracts that pass, rank by expected log growth
   adjusted for the value of the wheel continuation state.

Why the wheel state matters
---------------------------
A cash-secured put is not a standalone bet. If it is assigned, the account ends
up holding 100 shares and the *next* trade is a covered call. That continuation
has value — or cost, if the company is one you would not want to own. A
selector that ignores it will happily sell puts on businesses the owner would
never hold, and the "profit" is then an artifact of ignoring the state you land
in. The :class:`WheelValuation` below prices that state explicitly, and the
qualitative ownership score is a direct input to it.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace

import numpy as np

from quant.pricing import MULTIPLIER, bsm_greeks
from quant.risk import TradeRisk, evaluate_trade_risk

log = logging.getLogger(__name__)

__all__ = [
    "RiskLimits",
    "WheelValuation",
    "Candidate",
    "SelectionResult",
    "evaluate_candidate",
    "rank_candidates",
]


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskLimits:
    """Editable account and risk limits.

    These are *test defaults*, not claims about safety or expected return. The
    25% collateral cap on a $6,500 account caps a standard 100-share put strike
    at about $16.25 before any other check applies, which is the single biggest
    constraint on what this account can actually trade.
    """
    max_collateral_pct: float = 0.25      # of NAV, per contract
    cash_reserve_pct: float = 0.10        # of NAV, must stay unencumbered
    cvar_budget_pct: float = 0.05         # CVaR95 loss budget, of NAV
    max_spread_pct: float = 0.20          # (ask-bid)/mid
    max_spread_abs: float = 0.10          # dollars per share
    min_bid_size: int = 1
    fee_per_contract: float = 0.10        # dollars
    min_edge_dollars: float = 1.00        # per contract, after fees
    max_breach_prob: float = 0.35         # P(finish ITM) under the physical measure
    max_model_disagreement: float = 0.60  # edge spread / |mean edge|
    delta_band: tuple[float, float] = (0.05, 0.45)
    block_earnings_in_window: bool = True
    block_ex_dividend_calls: bool = True
    # Wheel valuation
    expected_holding_days: float = 28.0
    cc_delta_target: float = 0.25
    ownership_swing_pct: float = 0.02     # +/- of collateral at willingness 0/100

    def validate(self) -> None:
        for name in ("max_collateral_pct", "cash_reserve_pct", "cvar_budget_pct"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0,1], got {v}")
        if self.fee_per_contract < 0:
            raise ValueError("fee_per_contract must be non-negative")
        if not 0.0 <= self.delta_band[0] <= self.delta_band[1] <= 1.0:
            raise ValueError("delta_band must be an ordered pair in [0,1]")


# --------------------------------------------------------------------------
# wheel state valuation
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class WheelValuation:
    """Value of landing in the assigned (share-holding) state."""
    assignment_prob: float
    expected_holding_days: float
    gross_cc_premium: float        # PV of expected future covered-call income
    capital_cost: float            # opportunity cost of the tied-up capital
    ownership_adjustment: float    # qualitative contribution, signed
    net_value: float               # signed dollars, already probability-weighted
    notes: tuple[str, ...] = field(default_factory=tuple)


def value_wheel_state(*, kind: str, strike: float, spot: float, assignment_prob: float,
                      surface, rate: float, carry: float, limits: RiskLimits,
                      ownership_willingness: float | None,
                      dividend_yield: float | None = None) -> WheelValuation:
    """Price the continuation state reached by assignment.

    For a put, assignment means paying ``100 * strike`` for shares that are then
    worth less. For a call, assignment means shares are called away at
    ``strike`` and the account returns to cash — so a covered call's
    continuation is the *cash* state, and the relevant cost is the upside
    forgone rather than a holding period.

    Every term is exposed so the owner can see exactly what the number is made
    of; there is no hidden adjustment.
    """
    notes: list[str] = []
    hold = limits.expected_holding_days
    hold_years = hold / 365.0

    if kind == "C":
        # Called away: we return to cash. The continuation has no holding
        # period, so there is no premium stream to credit. The value of the
        # state is the capital released, which is already in the payoff.
        return WheelValuation(
            assignment_prob=assignment_prob, expected_holding_days=0.0,
            gross_cc_premium=0.0, capital_cost=0.0, ownership_adjustment=0.0,
            net_value=0.0,
            notes=("Covered call: assignment returns the account to cash; no "
                   "continuation premium stream to value.",),
        )

    # Expected covered-call income while holding the shares.
    gross = 0.0
    if surface is not None:
        T = float(surface.expiry_T)
        if T > 0:
            # Premium from selling a call at the target delta, annualized.
            iv_atm = float(surface.atm_iv())
            tgt_strike = spot * math.exp(limits.cc_delta_target * iv_atm * math.sqrt(T) * 1.6)
            tgt_iv = float(surface.iv(tgt_strike))
            greeks = bsm_greeks(spot, np.array([tgt_strike]), T, rate, carry,
                                np.array([tgt_iv]), "C")
            cands = np.linspace(spot * 1.02, spot * 1.35, 25)
            ivs = surface.iv(cands)
            from quant.pricing import bsm_price
            prices = bsm_price(spot, cands, T, rate, carry, ivs, "C")
            deltas = bsm_greeks(spot, cands, T, rate, carry, ivs, "C")["delta"]
            pick = int(np.argmin(np.abs(deltas - limits.cc_delta_target)))
            premium_per_share = float(prices[pick])
            cycles = hold / max(T * 365.0, 1.0)
            # Assignment is not guaranteed on the first cycle; decay the stream.
            gross = MULTIPLIER * premium_per_share * cycles * 0.6
            notes.append(
                f"CC stream: {cycles:.1f} cycles at ~{limits.cc_delta_target:.0%} delta, "
                f"${premium_per_share:.2f}/share, 0.6 assignment decay."
            )

    div = dividend_yield if dividend_yield is not None else carry
    capital_cost = MULTIPLIER * strike * max(0.0, rate - div) * hold_years
    if div:
        notes.append(f"Capital cost uses rate {rate:.2%} less dividend yield {div:.2%}.")

    ownership_adj = 0.0
    if ownership_willingness is not None and math.isfinite(ownership_willingness):
        centered = (float(ownership_willingness) - 50.0) / 50.0
        ownership_adj = centered * limits.ownership_swing_pct * MULTIPLIER * strike
        notes.append(
            f"Ownership adjustment {ownership_adj:+.2f} from willingness "
            f"{ownership_willingness:.0f}/100."
        )
    else:
        notes.append("No ownership score available; wheel state valued without it.")

    per_state = gross - capital_cost + ownership_adj
    return WheelValuation(
        assignment_prob=assignment_prob, expected_holding_days=hold,
        gross_cc_premium=gross, capital_cost=capital_cost,
        ownership_adjustment=ownership_adj,
        net_value=assignment_prob * per_state,
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------
# candidate
# --------------------------------------------------------------------------
@dataclass
class Candidate:
    symbol: str
    expiry: object
    kind: str
    strike: float
    bid: float
    ask: float
    bid_size: int
    open_interest: int | None
    implied_vol: float
    delta: float
    credit_gross: float          # dollars per contract, before fees
    credit_net: float            # after fees
    collateral: float            # dollars
    expected_payoff: float       # dollars, physical measure
    edge: float                  # credit_net - expected_payoff
    breach_prob: float
    risk: TradeRisk | None
    disagreement: dict
    wheel: WheelValuation | None
    qualitative: object | None
    score: float
    rejections: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return not self.rejections

    def identity(self) -> str:
        return f"{self.symbol} {self.expiry} {self.kind} {self.strike:.2f}"


@dataclass(frozen=True)
class SelectionResult:
    ranked: tuple[Candidate, ...]
    rejected: tuple[Candidate, ...]
    coverage: tuple[dict, ...]
    state: str


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def evaluate_candidate(*, symbol: str, expiry, kind: str, strike: float, bid: float,
                       ask: float, bid_size: int, open_interest: int | None,
                       surface, distribution, secondary_distribution, spot: float,
                       rate: float, carry: float, nav: float, cash: float,
                       limits: RiskLimits, held_symbol: str | None = None,
                       qualitative=None, shares_held: float = 0.0) -> Candidate:
    """Score one contract. Never raises for a merely unattractive trade."""
    limits.validate()
    rejections: list[str] = []
    warnings: list[str] = []

    mid = 0.5 * (bid + ask)
    spread = ask - bid
    iv = float(surface.iv(strike)) if surface is not None else float("nan")
    delta = float("nan")
    if surface is not None and math.isfinite(iv):
        delta = float(bsm_greeks(spot, np.array([strike]), float(surface.expiry_T),
                                 rate, carry, np.array([iv]), kind)["delta"][0])

    # ---- structural gates ------------------------------------------------
    if held_symbol is not None and kind != "C":
        rejections.append("NOT_A_CALL_ON_HELD_STOCK")
    if held_symbol is not None and symbol != held_symbol:
        rejections.append("NOT_A_CALL_ON_HELD_STOCK")
    if held_symbol is None and kind != "P":
        rejections.append("FLAT_ACCOUNT_REQUIRES_PUT")
    if (kind == "P" and strike >= spot) or (kind == "C" and strike <= spot):
        rejections.append("NOT_OUT_OF_THE_MONEY")
    if not (bid > 0 and ask >= bid):
        rejections.append("NO_VALID_TWO_SIDED_QUOTE")
    if bid_size < limits.min_bid_size:
        rejections.append("BID_SIZE_TOO_SMALL")
    if spread > limits.max_spread_abs or (mid > 0 and spread / mid > limits.max_spread_pct):
        rejections.append("SPREAD_TOO_WIDE")
    if math.isfinite(delta):
        ad = abs(delta)
        if not limits.delta_band[0] <= ad <= limits.delta_band[1]:
            rejections.append("OUTSIDE_DELTA_BAND")
    else:
        rejections.append("DELTA_UNAVAILABLE")

    credit_gross = MULTIPLIER * bid
    credit_net = credit_gross - limits.fee_per_contract
    if credit_net <= 0:
        rejections.append("FEE_CONSUMES_CREDIT")

    collateral = MULTIPLIER * strike if kind == "P" else MULTIPLIER * spot
    if kind == "P":
        if collateral > limits.max_collateral_pct * nav:
            rejections.append("COLLATERAL_EXCEEDS_CAP")
        if collateral + limits.fee_per_contract + limits.cash_reserve_pct * nav > cash:
            rejections.append("INSUFFICIENT_CASH_AFTER_RESERVE")
    else:
        if shares_held < MULTIPLIER:
            rejections.append("INSUFFICIENT_SHARES_TO_COVER")
        if cash < limits.fee_per_contract:
            rejections.append("INSUFFICIENT_CASH_FOR_FEE")

    # ---- model gates -----------------------------------------------------
    expected_payoff = float("nan")
    breach = float("nan")
    risk = None
    disagreement: dict = {}
    if distribution is not None:
        expected_payoff = MULTIPLIER * distribution.expected_payoff(kind, strike)
        breach = distribution.breach_probability(kind, strike)
        edge = credit_net - expected_payoff
        pnl, w = distribution.pnl_distribution(kind, strike, credit_net / MULTIPLIER)
        risk = evaluate_trade_risk(pnl, w, nav=nav, collateral=max(collateral, 1.0))
        risk = replace(risk, prob_assign=breach)

        if edge < limits.min_edge_dollars:
            rejections.append("NEGATIVE_OR_TRIVIAL_EDGE")
        if breach > limits.max_breach_prob:
            rejections.append("BREACH_PROBABILITY_TOO_HIGH")
        if risk.cvar_95 > limits.cvar_budget_pct * nav:
            rejections.append("CVAR_EXCEEDS_BUDGET")
        if risk.expected_log_growth <= 0:
            rejections.append("NONPOSITIVE_EXPECTED_LOG_GROWTH")

        if secondary_distribution is not None:
            disagreement = _disagreement(distribution, secondary_distribution,
                                         kind, strike, credit_net / MULTIPLIER)
            if (disagreement["edge_spread_pct_of_mean"] > limits.max_model_disagreement
                    and disagreement["edge_mean"] > 0):
                rejections.append("MODELS_DISAGREE_TOO_MUCH")
    else:
        edge = float("nan")
        rejections.append("NO_TERMINAL_DISTRIBUTION")

    # ---- calendar gates --------------------------------------------------
    if qualitative is not None:
        if getattr(qualitative, "earnings_in_window", False) and limits.block_earnings_in_window:
            rejections.append("EARNINGS_IN_WINDOW")
        if (getattr(qualitative, "ex_dividend_in_window", False)
                and kind == "C" and limits.block_ex_dividend_calls):
            rejections.append("EX_DIVIDEND_IN_WINDOW_CALL")

    # ---- wheel state -----------------------------------------------------
    wheel = None
    if distribution is not None and math.isfinite(breach):
        will = getattr(qualitative, "ownership_willingness", None) if qualitative else None
        div_yield = getattr(qualitative, "dividend_yield", None) if qualitative else None
        wheel = value_wheel_state(
            kind=kind, strike=strike, spot=spot, assignment_prob=breach,
            surface=surface, rate=rate, carry=carry, limits=limits,
            ownership_willingness=will, dividend_yield=div_yield,
        )

    # ---- score -----------------------------------------------------------
    # Expected log growth is the compounding objective; the wheel term adds the
    # value of the state we land in, expressed in the same dollars-per-NAV units
    # so the two are commensurable.
    score = float("nan")
    if risk is not None and nav > 0:
        score = risk.expected_log_growth
        if wheel is not None and math.isfinite(wheel.net_value):
            score += wheel.net_value / nav
        if qualitative is not None:
            will = getattr(qualitative, "ownership_willingness", None)
            if will is not None and math.isfinite(float(will)) and kind == "P":
                warnings.append(f"Ownership willingness {float(will):.0f}/100")

    return Candidate(
        symbol=symbol, expiry=expiry, kind=kind, strike=strike, bid=bid, ask=ask,
        bid_size=bid_size, open_interest=open_interest, implied_vol=iv, delta=delta,
        credit_gross=credit_gross, credit_net=credit_net, collateral=collateral,
        expected_payoff=expected_payoff, edge=edge if math.isfinite(edge) else float("nan"),
        breach_prob=breach, risk=risk, disagreement=disagreement, wheel=wheel,
        qualitative=qualitative, score=score, rejections=tuple(dict.fromkeys(rejections)),
        warnings=tuple(warnings),
    )


def _disagreement(a, b, kind: str, strike: float, credit_per_share: float) -> dict:
    from quant.density import distribution_disagreement
    return distribution_disagreement(a, b, kind=kind, strike=strike,
                                     credit=credit_per_share)


def rank_candidates(candidates, *, require_positive_score: bool = True
                    ) -> tuple[tuple[Candidate, ...], tuple[Candidate, ...]]:
    """Split into (ranked eligible, rejected) with deterministic ordering."""
    eligible, rejected = [], []
    for c in candidates:
        if c.eligible and math.isfinite(c.score):
            if require_positive_score and c.score <= 0:
                rejected.append(replace(c, rejections=c.rejections + ("NONPOSITIVE_SCORE",)))
                continue
            eligible.append(c)
        else:
            rejected.append(c)

    # Descending score; ties broken by lower CVaR then contract identity so the
    # ordering is fully deterministic and reproducible.
    def key(c: Candidate):
        cvar = c.risk.cvar_95 if c.risk else float("inf")
        return (-c.score, cvar, c.identity())

    eligible.sort(key=key)
    rejected.sort(key=lambda c: (len(c.rejections) > 0, c.identity()))
    return tuple(eligible), tuple(rejected)
