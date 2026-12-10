"""Paper-only weekly wheel. Python 3.10+, no dependencies. Run: python wheel.py
All prices and account balances are integer cents. One standard 100-share lot.
Call choose at signal time, then recheck that same contract on a later snapshot
before calling open. The replay below demonstrates this two-step sequence.
"""
from dataclasses import dataclass
from datetime import datetime, date, timedelta, timezone
from fractions import Fraction as F
import unittest

LOT = 100

@dataclass(frozen=True)
class Quote:
    symbol: str
    kind: str
    expiry: date
    strike: int
    bid: int
    ask: int
    size: int
    delta_bp: int
    timestamp: datetime
    standard: bool = True  # Caller must verify actual deliverable.

    @property
    def key(self):
        return self.symbol, self.kind, self.expiry, self.strike

    def intrinsic(self, spot):
        return LOT * max(0, self.strike - spot if self.kind == 'P' else spot - self.strike)

class Ledger:
    def __init__(self, cash=650_000):
        self.cash, self.stock, self.short = cash, None, None
        self.events = []

    @property
    def collateral(self):
        return LOT * self.short.strike if self.short and self.short.kind == 'P' else 0

    def nav(self, spots, ask=None):
        if self.short and (ask is None or ask < 0):
            raise ValueError('Supply current ask for open short liquidation mark')
        return self.cash + (LOT * spots[self.stock] if self.stock else 0) - (LOT * ask if self.short else 0)

    def open(self, q, fee):
        credit = LOT * q.bid - fee
        if (self.short or not q.standard or credit <= 0 or fee < 0 or q.strike <= 0
                or q.kind not in ('P', 'C')
                or (q.kind == 'P' and (self.stock or LOT * q.strike > self.cash))
                or (q.kind == 'C' and self.stock != q.symbol)):
            raise ValueError('Invalid or unsecured sale')
        self.cash += credit
        self.short = q
        self.events.append(('sell', q.kind, q.symbol, self.cash, self.stock))

    def settle(self, day, spot, *, early=False, override=None):
        """Optional exercise override for explicit stress scenarios, including pin risk."""
        q = self.short
        if (not q or spot < 0 or (early and (day < q.timestamp.date() or day >= q.expiry))
                or (not early and day != q.expiry)):
            raise ValueError('Invalid settlement event')
        assigned = q.intrinsic(spot) > 0 if override is None else override
        if assigned:
            amount = LOT * q.strike
            self.cash += -amount if q.kind == 'P' else amount
            self.stock = q.symbol if q.kind == 'P' else None
        self.short = None
        self.events.append(('assign' if assigned else 'expire', q.kind, q.symbol, self.cash, self.stock))


def choose(book, quotes, spots, now, expiry, *, mode='delta', scenarios=None,
           fee=10, cap=F(1,4), reserve=F(1,10), gap_budget=F(1,20), only=None):
    """Rank by distance to 20 delta or by scenario net edge in account cents.
    scenarios maps symbols to equal-weight, point-in-time terminal price samples.
    Returns (quote, modeled edge or None), or None. No fitting is performed.
    """
    if mode not in ('delta', 'edge') or fee < 0 or not all(0 <= x <= 1 for x in (cap, reserve, gap_budget)):
        raise ValueError('Invalid settings')
    if book.short or not 1 <= (expiry - now.date()).days <= 7:
        return None
    nav = book.nav(spots)
    candidates = []
    for q in quotes:
        s = spots.get(q.symbol, 0)
        if (only is not None and q.key != only) or not q.standard or q.expiry != expiry or s <= 0:
            continue
        if book.stock:
            if (q.kind, q.symbol) != ('C', book.stock) or not (q.strike > s and 1000 <= q.delta_bp <= 3000):
                continue
        elif q.kind != 'P' or not (0 < q.strike < s and -3000 <= q.delta_bp <= -1000):
            continue
        if not (0 < q.bid <= q.ask and q.size >= 1 and timedelta(0) <= now-q.timestamp <= timedelta(seconds=30)):
            continue
        spread = q.ask - q.bid
        if spread > 10 or 10 * spread > q.ask + q.bid:
            continue
        credit = LOT * q.bid - fee
        if credit <= 0:
            continue
        if q.kind == 'P':
            collateral = LOT * q.strike
            if (collateral > nav * cap or collateral + fee + nav * reserve > book.cash
                    or q.intrinsic(F(3,4) * s) - credit > nav * gap_budget):
                continue
        edge = None
        rank = abs(abs(q.delta_bp)-2000)
        if mode == 'edge':
            prices = (scenarios or {}).get(q.symbol, ())
            if not prices or any(type(p) is not int or p < 0 for p in prices):
                continue
            payoffs = [q.intrinsic(p) for p in prices]
            edge = credit - F(sum(payoffs), len(payoffs))
            if edge <= 0 or 5 * sum(p > 0 for p in payoffs) > len(payoffs):
                continue
            rank = -edge
        candidates.append(((rank, q.strike, q.symbol, -q.bid), (q, edge)))
    return min(candidates, key=lambda x: x[0])[1] if candidates else None


def demo(mode='delta'):
    t = datetime(2026, 1, 5, 20, 30, tzinfo=timezone.utc)
    b = Ledger()
    marks = [b.cash]
    weeks = [('P', 1600, 1700, 1500, [1650,1700,1750,1800,1590]),
             ('C', 1700, 1550, 1750, [1500,1550,1600,1650,1710])]
    for kind, strike, spot, terminal, prices in weeks:
        expiry = t.date() + timedelta(days=4)
        delta = -2000 if kind == 'P' else 2000
        opts = dict(mode=mode, scenarios={'SYN': prices})
        signal = Quote('SYN', kind, expiry, strike, 25, 29, 1, delta, t)
        picked = choose(b, [signal], {'SYN':spot}, t, expiry, **opts)
        fill_time = t + timedelta(minutes=1)
        fill = Quote('SYN', kind, expiry, strike, 24, 28, 1, delta, fill_time)
        checked = choose(b, [fill], {'SYN':spot}, fill_time, expiry, only=picked[0].key, **opts) if picked else None
        if checked:
            b.open(checked[0], 10)
            b.settle(expiry, terminal)
        marks.append(b.nav({'SYN':terminal}))
        t += timedelta(days=7)
    return b, marks


class Tests(unittest.TestCase):
    def setUp(self):
        self.t = datetime(2026, 1, 5, 20, 30, tzinfo=timezone.utc)
        self.exp = self.t.date() + timedelta(days=3)  # supplied Thursday expiry
        self.q = Quote('SYN','P', self.exp,1600,25,29,1,-2000,self.t)
        self.b = Ledger()

    def pick(self, **changes):
        from dataclasses import replace
        return choose(self.b,[replace(self.q,**changes)],{'SYN':1700},self.t,self.exp)

    def test_full_cycle_both_modes(self):
        for mode in ('delta','edge'):
            b, marks = demo(mode)
            self.assertEqual(marks,[650000,642390,664780])
            self.assertEqual([e[0] for e in b.events], ['sell','assign','sell','assign'])
            self.assertIsNone(b.stock)

    def test_bad_quotes(self):
        for kwargs in (dict(size=0),dict(ask=50),dict(standard=False),dict(timestamp=self.t-timedelta(seconds=31)),dict(timestamp=self.t+timedelta(seconds=1)),dict(expiry=self.exp+timedelta(days=1))):
            self.assertIsNone(self.pick(**kwargs))
        self.assertIsNotNone(self.pick())

    def test_cash_and_concentration(self):
        self.assertIsNone(self.pick(strike=1626))
        self.b.cash = 159999
        self.assertIsNone(self.pick())
        with self.assertRaises(ValueError): self.b.open(self.q,10)

    def test_mark_and_expire(self):
        self.b.open(self.q,10)
        self.assertEqual(self.b.collateral,160000)
        self.assertEqual(self.b.nav({},ask=29),649590)
        self.assertIsNone(self.pick())
        self.b.settle(self.exp,1600)
        self.assertEqual(self.b.cash,652490)
        self.assertEqual(self.b.collateral,0)
        self.assertIsNone(self.b.stock)

    def test_early_assignment_and_no_naked_call(self):
        call = Quote('SYN','C',self.exp,1700,25,29,1,2000,self.t)
        with self.assertRaises(ValueError): self.b.open(call,10)
        self.b.open(self.q,10)
        self.b.settle(self.exp-timedelta(days=1),1500,early=True)
        self.assertEqual(self.b.stock,'SYN')
        self.b.open(call,10)
        self.b.settle(self.exp-timedelta(days=1),1800,early=True)
        self.assertIsNone(self.b.stock)
        self.assertEqual(self.b.cash,664980)

    def test_negative_edge_and_breach(self):
        for prices in ([1000,1700,1700,1700,1700],[1599,1599,1700,1700,1700],[]):
            self.assertIsNone(choose(self.b,[self.q],{'SYN':1700},self.t,self.exp,mode='edge',scenarios={'SYN':prices}))

    def test_gap_filter(self):
        self.assertIsNone(choose(self.b,[self.q],{'SYN':1650},self.t,self.exp,gap_budget=F(1,100)))


def dollars(cents):
    return f'${cents//100:,}.{cents%100:02d}'

if __name__ == '__main__':
    import sys
    if '--test' in sys.argv:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    else:
        for mode in ('delta','edge'):
            b, marks = demo(mode)
            print(f'{mode}: ' + ' -> '.join(map(dollars, marks)))
            for action, kind, symbol, cash, stock in b.events:
                print(f'  {action} {kind} {symbol}: {dollars(cash)} cash, {LOT if stock else 0} shares')
