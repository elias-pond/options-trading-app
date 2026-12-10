from copy import deepcopy
import unittest
from scanner import demo, scan

class ScannerTests(unittest.TestCase):
    def test_selectors_disagree_and_cap(self):
        result=scan(demo())
        self.assertEqual(result['counts'],{'quotes':3,'delta_eligible':2,'edge_eligible':2})
        self.assertTrue(result['picks']['delta'].endswith('16.00'))
        self.assertTrue(result['picks']['edge'].endswith('15.75'))
        self.assertIn('collateral',result['contracts'][2]['delta_status'])

    def test_no_lookahead(self):
        p=demo(); normal=scan(p)
        p['closes_cents']['SYN'] += [['2026-01-05',1],['2026-01-09',100000]]
        self.assertEqual(scan(p),normal)

    def test_interval_never_ranked(self):
        p=demo();p['quote_clock']='interval'
        for q in p['quotes']:del q['quote_at']
        result=scan(p)
        self.assertEqual(result['picks'],{'delta':None,'edge':None})
        self.assertIn('does not establish quote age',result['contracts'][0]['delta_status'])

    def test_validation_and_staleness(self):
        p=demo();p['quotes'][0]['quote_at']='2026-01-05T20:29:29Z'
        self.assertIn('Stale',scan(p)['contracts'][0]['delta_status'])
        p['quotes'].append(deepcopy(p['quotes'][0]))
        with self.assertRaisesRegex(ValueError,'Duplicate'):scan(p)

    def test_no_history_blocks_only_edge(self):
        p=demo();p['closes_cents']={}
        result=scan(p)
        self.assertIsNotNone(result['picks']['delta']);self.assertIsNone(result['picks']['edge'])

    def test_covered_stock_only(self):
        p=demo();p['portfolio']={'position':{'symbol':'SYN','shares':100}}
        call=dict(p['quotes'][0],kind='C',strike_cents=1775,delta_bp=2000)
        p['quotes'].append(call)
        r=scan(p);self.assertTrue(r['picks']['delta'].endswith('C 17.75'))
        self.assertIn('held stock',r['contracts'][0]['delta_status'])
