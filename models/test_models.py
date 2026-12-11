import math
import unittest
from datetime import date, timedelta
from models.log_har import LogHAR, VarianceObservation
from models.gate import YearResult, champion_gate


class LogHARTests(unittest.TestCase):
    def setUp(self):
        start = date(2020, 1, 1)
        self.rows = [VarianceObservation(start + timedelta(days=i), start + timedelta(days=i),
                      .0004 * math.exp(.3 * math.sin(i / 13))) for i in range(130)]

    def test_fit_predict_and_ignore_future(self):
        cutoff = self.rows[99].day
        a = LogHAR.fit(self.rows, cutoff)
        b = LogHAR.fit(self.rows[:100], cutoff)
        self.assertEqual(a, b)
        self.assertGreater(a.predict(self.rows, cutoff), 0)
        self.assertEqual(a.predict(self.rows, cutoff), a.predict(self.rows[:100], cutoff))
        with self.assertRaises(ValueError):
            a.predict(self.rows, cutoff - timedelta(days=1))

    def test_delayed_labels_excluded(self):
        cutoff = self.rows[99].day
        delayed = self.rows[:]
        r = delayed[95]
        delayed[95] = VarianceObservation(r.day, cutoff + timedelta(days=1), r.variance)
        self.assertLess(LogHAR.fit(delayed, cutoff).training_rows, LogHAR.fit(self.rows, cutoff).training_rows)

    def test_invalid_input_and_insufficient_history(self):
        with self.assertRaises(ValueError):
            LogHAR.fit(self.rows[:30], self.rows[29].day)
        with self.assertRaises(ValueError):
            LogHAR.fit(self.rows[::-1], self.rows[-1].day)


class GateTests(unittest.TestCase):
    def test_gate_requires_every_year_and_costs(self):
        base = [YearResult(y, 100, .2, .02, .2, .15, .03) for y in (2022, 2023)]
        test = [YearResult(y, 100, .25, .02, .19, .14, .02) for y in (2022, 2023)]
        kwargs = dict(holdout_start=date(2022,1,1), holdout_end=date(2023,12,31),
                      required_years=[2022,2023], min_count_per_year=50,
                      max_brier=.2, max_calibration_error=.05, max_drawdown=.3)
        self.assertTrue(champion_gate(base, test, **kwargs)[0])
        self.assertFalse(champion_gate(base, test[:1], **kwargs)[0])
        test[1] = YearResult(2023, 100, .25, .1, .19, .14, .02)
        self.assertFalse(champion_gate(base, test, **kwargs)[0])


if __name__ == '__main__':
    unittest.main()

class ChallengerTests(unittest.TestCase):
    def test_point_in_time_and_losses(self):
        from models.challengers import TrainingRow, training_matrix, pinball_loss, equal_weight_blend
        start = date(2023, 1, 1)
        rows = [TrainingRow(start, start, start + timedelta(days=5), (1., 2.), .3),
                TrainingRow(start + timedelta(days=1), start + timedelta(days=1), start + timedelta(days=6), (3., 4.), .4)]
        self.assertEqual(training_matrix(rows, start + timedelta(days=5)), ([[1., 2.]], [.3]))
        self.assertAlmostEqual(pinball_loss(2, 1, .9), .9)
        self.assertAlmostEqual(pinball_loss(1, 2, .9), .1)
        self.assertEqual(equal_weight_blend(.2, .4), .30000000000000004)
        with self.assertRaises(ValueError):
            training_matrix([TrainingRow(start, start + timedelta(days=1), start + timedelta(days=5), (1.,), .2)], start + timedelta(days=10))
