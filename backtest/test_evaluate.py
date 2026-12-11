import unittest
from backtest.evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def test_missing_future_close_does_not_change_selection(self):
        common = dict(date='2025-01-06', act_symbol='SPY', expiration='2025-01-10',
                      call_put='P', bid='2', ask='2.1', spot='101', selected='1',
                      dividend_status='none_through_expiry')
        rows = [dict(common, strike='100', delta='-.30', expiry_close='99'),
                dict(common, strike='95', delta='-.20', expiry_close='99', selected='0')]
        before = evaluate(rows, .65, 100000)['results']['holdout_delta_030']
        rows[0]['expiry_close'] = ''
        after = evaluate(rows, .65, 100000)['results']['holdout_delta_030']
        self.assertEqual(before['selections'], after['selections'])
        self.assertEqual(after['unavailable_outcomes'], 1)
        self.assertEqual(after['no_trade'], 0)
        self.assertTrue(after['outcome_metrics_incomplete'])

    def test_incomplete_and_dividend_unknown_are_no_trade(self):
        base = dict(date='2025-01-06', act_symbol='SPY', expiration='2025-01-10', strike='100',
                    call_put='P', bid='2', ask='2.1', delta='-0.30', spot='101', expiry_close='99', selected='1')
        result = evaluate([base], 0.65, 100000)
        self.assertEqual(result['status'], 'UNTESTED')
        self.assertEqual(result['results']['holdout_ranker']['trades'], 0)
        self.assertEqual(result['results']['holdout_ranker']['no_trade'], 1)
        base['dividend_status'] = 'none_through_expiry'
        result = evaluate([base], 0.65, 100000)
        self.assertAlmostEqual(result['results']['holdout_ranker']['net_pnl'], 98.7)
        self.assertAlmostEqual(result['results']['holdout_delta_030']['matched_100_share_buy_hold_pnl'], -200)

    def test_holdout_boundary_purges_development_labels(self):
        rows = [dict(date='2024-12-30', act_symbol='X', expiration='2025-01-03', strike='100', call_put='P',
                     bid='2', ask='3', delta='-.3', spot='100', expiry_close='100', selected='1',
                     dividend_status='none_through_expiry'),
                dict(date='2026-01-01', act_symbol='X', expiration='2026-01-02', strike='100', call_put='P',
                     bid='2', ask='3', delta='-.3', spot='100', expiry_close='100', selected='1',
                     dividend_status='none_through_expiry')]
        r = evaluate(rows, .65, 100000)
        self.assertEqual(r['holdout_start'], '2025-01-01')
        self.assertEqual(r['results']['development_ranker']['trades'], 0)
        self.assertEqual(r['results']['holdout_ranker']['trades'], 1)

    def test_buyback_pays_ask_and_current_costs(self):
        row = dict(date='2025-01-06', act_symbol='SPY', expiration='2025-01-10', strike='100',
                   call_put='P', bid='2', ask='2.1', delta='-.30', spot='101', selected='1',
                   dividend_status='none_through_expiry', exit_date='2025-01-09', exit_ask='.80')
        report = evaluate([row], None, 100000)['results']['holdout_ranker']
        self.assertAlmostEqual(report['net_pnl'], 119.91)
        self.assertEqual(report['gross_premium'], 200)


if __name__ == '__main__':
    unittest.main()
