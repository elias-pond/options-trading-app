"""Offline, deliberately conservative research replay of candidate CSV rows.

Dates are observations, not quote timestamps. Outputs never claim validated results.
"""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from ranker_fees import option_fee


def year_before(d):
    return d.replace(year=d.year - 1, day=min(d.day, calendar.monthrange(d.year - 1, d.month)[1]))


def number(row, key):
    try:
        value = float(row[key])
        return value if math.isfinite(value) else None
    except (ValueError, KeyError, TypeError):
        return None


def audit(rows):
    dates = sorted({date.fromisoformat(r['date']) for r in rows})
    symbols = sorted({r['act_symbol'] for r in rows})
    dte = defaultdict(int)
    expirations = set()
    for r in rows:
        days = (date.fromisoformat(r['expiration']) - date.fromisoformat(r['date'])).days
        dte[str(days)] += 1
        expirations.add(r['expiration'])
    return {'first_date': str(dates[0]) if dates else None, 'last_date': str(dates[-1]) if dates else None,
            'observation_dates': len(dates), 'symbols': symbols, 'expiration_count': len(expirations),
            'rows_by_calendar_dte': dict(sorted(dte.items(), key=lambda x: int(x[0]))),
            'caveat': 'Input rows only; dates do not establish trading-calendar completeness or quote time.'}


def evaluate(rows, fee, capital, *, phases=('development', 'holdout'), fee_asof=None):
    if not rows:
        raise ValueError('empty input')
    if (fee is not None and (not math.isfinite(fee) or fee < 0)) or not math.isfinite(capital) or capital <= 0:
        raise ValueError('fee must be nonnegative and capital positive')
    fee_asof = fee_asof or date.today()
    end = max(date.fromisoformat(r['date']) for r in rows)
    holdout = year_before(end)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['date'], r['act_symbol'])].append(r)
    report = {}
    for phase in phases:
        for method in ('ranker', 'delta_030'):
            pnls, premiums, weekly, forecasts, buy_hold = [], [], defaultdict(float), [], []
            skipped = defaultdict(int)
            unavailable_outcomes = 0
            selections = []
            previous_expiry = None
            for (ds, symbol), candidates in sorted(groups.items()):
                day = date.fromisoformat(ds)
                if (day >= holdout) != (phase == 'holdout'):
                    continue
                valid = []
                for r in candidates:
                    expiry = date.fromisoformat(r['expiration'])
                    if phase == 'development' and expiry >= holdout - timedelta(days=7):
                        continue
                    bid, ask, strike, delta = (number(r, k) for k in ('bid', 'ask', 'strike', 'delta'))
                    close, spot = number(r, 'expiry_close'), number(r, 'spot')
                    if (r.get('call_put') != 'P' or not 1 <= (expiry-day).days <= 7 or
                        None in (bid, ask, strike, delta, spot) or bid <= 0 or ask < bid or
                        strike <= 0 or spot <= 0 or strike * 100 > capital):
                        continue
                    # Exercise/assignment cannot be inferred from a date-only feed.
                    if r.get('dividend_status') != 'none_through_expiry':
                        continue
                    if method == 'ranker' and r.get('selected') != '1':
                        continue
                    valid.append((r, expiry, bid, strike, delta, close, spot))
                if not valid:
                    skipped['no_eligible_complete_candidate'] += 1
                    continue
                if method == 'ranker' and len(valid) != 1:
                    skipped['ambiguous_selection'] += 1
                    continue
                row, expiry, bid, strike, delta, close, spot = min(valid, key=lambda x: (abs(abs(x[4])-.30), x[1], x[3]))
                if previous_expiry is not None and day <= previous_expiry:
                    skipped['overlapping_position'] += 1
                    continue
                previous_expiry = expiry
                selections.append({'date': ds, 'symbol': symbol, 'expiration': str(expiry), 'strike': strike})
                premium = bid * 100
                premiums.append(premium)
                exit_ask = number(row, 'exit_ask')
                if exit_ask is not None:
                    exit_day = date.fromisoformat(row['exit_date'])
                    if exit_ask <= 0 or not day < exit_day <= expiry:
                        raise ValueError('A buyback requires a positive ask and a valid exit date.')
                    previous_expiry = exit_day
                    if fee is None:
                        costs = option_fee(bid, sell=True, asof=fee_asof) + option_fee(exit_ask, sell=False, asof=fee_asof)
                    else:
                        costs = fee * 2
                    pnl = premium - exit_ask * 100 - costs
                    pnls.append(pnl)
                    weekly[exit_day.isocalendar()[:2]] += pnl
                    continue
                if close is None or close <= 0:
                    unavailable_outcomes += 1
                    continue
                costs = fee * 2 if fee is not None else option_fee(bid, sell=True, asof=fee_asof)
                pnl = premium - max(strike - close, 0) * 100 - costs
                pnls.append(pnl)
                buy_hold.append((close - spot) * 100)
                weekly[expiry.isocalendar()[:2]] += pnl
                probability = number(row, 'expiry_itm_probability')
                if probability is not None and 0 <= probability <= 1:
                    forecasts.append((probability, float(close < strike)))
            equity = peak = capital
            drawdown = 0.0
            for pnl in pnls:
                equity += pnl; peak = max(peak, equity)
                drawdown = max(drawdown, (peak-equity)/peak)
            report[f'{phase}_{method}'] = {'trades': len(selections), 'observed_outcomes': len(pnls),
                'unavailable_outcomes': unavailable_outcomes, 'selections': selections, 'no_trade': sum(skipped.values()),
                'outcome_metrics_incomplete': unavailable_outcomes > 0,
                'no_trade_reasons': dict(skipped), 'net_pnl': sum(pnls), 'gross_premium': sum(premiums),
                'observed_net_return': sum(pnls) / capital,
                'max_drawdown_on_closed_trades': drawdown, 'worst_week_pnl': min(weekly.values()) if weekly else None,
                'brier_expiry_itm': sum((p-o)**2 for p,o in forecasts)/len(forecasts) if forecasts else None,
                'calibration_count': len(forecasts), 'matched_100_share_buy_hold_pnl': sum(buy_hold) if buy_hold else None}
    return {'status': 'UNTESTED', 'holdout_start': str(holdout), 'audit': audit(rows), 'results': report,
            'limitations': ['Date-only quotes cannot establish execution time or bid executability.',
              'Expiry intrinsic settlement proxy assumes no early assignment; rows require affirmative no-dividend evidence.',
              'No intraday drawdown, taxes, exercise fees or share ownership are modeled.',
              'Matched buy-hold is 100 shares over each selected holding window, not continuous buy-and-hold; no stock costs or dividends.',
              'The default uses the current Robinhood opening fee and an expiry settlement proxy. An explicit flat fee override is applied twice.',
              'Coverage, quote provenance, calendar completeness, and out-of-sample performance are not established.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--fee-per-contract', type=float)
    parser.add_argument('--capital', type=float, default=100000)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--final-holdout', action='store_true')
    args = parser.parse_args()
    content = args.csv.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    rows = list(csv.DictReader(content.decode('utf-8-sig').splitlines()))
    if args.final_holdout:
        if args.audit_only or not args.output or not rows or args.output.exists():
            parser.error('The final holdout requires input rows and a new output file.')
        ledger = Path(__file__).resolve().parents[1] / 'data' / '.cache' / 'holdouts'
        ledger.mkdir(parents=True, exist_ok=True)
        try:
            with (ledger / f'{fingerprint}.json').open('x', encoding='utf-8') as entry:
                json.dump({'input_sha256': fingerprint, 'output': str(args.output.resolve())}, entry)
        except FileExistsError:
            parser.error('The final holdout has already been opened for this input snapshot.')
    phase = 'holdout' if args.final_holdout else 'development'
    output = ({'status': 'UNTESTED', 'audit': audit(rows)} if args.audit_only else
              evaluate(rows, args.fee_per_contract, args.capital, phases=(phase,)))
    output['experiment'] = {'input_sha256': fingerprint, 'fee_per_contract': args.fee_per_contract,
                            'capital': args.capital, 'mode': 'audit' if args.audit_only else phase,
                            'recorded_at': datetime.now(timezone.utc).isoformat()}
    result = json.dumps(output, indent=2, sort_keys=True)
    log = Path(__file__).resolve().parents[1] / 'data' / '.cache' / 'experiments'
    log.mkdir(parents=True, exist_ok=True)
    (log / f'{uuid4().hex}.json').write_text(result + '\n', encoding='utf-8')
    if args.output:
        args.output.write_text(result + '\n', encoding='utf-8')
    else:
        print(result)


if __name__ == '__main__':
    main()
