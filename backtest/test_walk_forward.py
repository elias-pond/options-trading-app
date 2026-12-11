"""Offline tests of the fold boundaries and label purge."""
from datetime import datetime, timedelta, timezone
import unittest

from backtest.walk_forward import DatedSample, walk_forward


START = datetime(2026, 1, 5, 20, tzinfo=timezone.utc)


def sample(day: int, label_end: int, payload: str) -> DatedSample[str]:
    return DatedSample(
        START + timedelta(days=day * 10),
        START + timedelta(days=label_end * 10),
        payload,
    )


class WalkForwardTests(unittest.TestCase):
    def test_seven_day_embargo_is_mandatory(self) -> None:
        with self.assertRaises(ValueError):
            list(walk_forward([], min_train_periods=1, test_periods=1, embargo_days=6))
        rows = [DatedSample(START, START + timedelta(days=4), 'train'),
                DatedSample(START + timedelta(days=10), START + timedelta(days=10), 'test')]
        self.assertEqual(list(walk_forward(rows, min_train_periods=1, test_periods=1)), [])

    def test_excludes_labels_ending_at_or_after_test_start(self) -> None:
        data = [
            sample(0, 0, "available"),
            sample(0, 2, "boundary"),
            sample(1, 1, "available too"),
            sample(1, 3, "overlapping"),
            sample(2, 3, "test"),
        ]
        folds = list(walk_forward(data, min_train_periods=2, test_periods=2))
        self.assertEqual(len(folds), 1)
        self.assertEqual(folds[0].train, (data[0], data[2]))
        self.assertEqual(folds[0].test, (data[4],))

    def test_sorts_groups_and_keeps_test_windows_disjoint(self) -> None:
        data = [sample(day, day, str(day)) for day in (4, 0, 2, 1, 3, 5)]
        same_time = sample(2, 2, "same time")
        data.append(same_time)
        folds = list(walk_forward(iter(data), min_train_periods=1, test_periods=2))
        self.assertEqual(folds, list(walk_forward(data, min_train_periods=1, test_periods=2)))
        self.assertEqual(
            [[row.payload for row in fold.test] for fold in folds],
            [["1", "2", "same time"], ["3", "4"], ["5"]],
        )
        for fold in folds:
            self.assertTrue(all(row.label_end < fold.test[0].asof for row in fold.train))

    def test_minimum_training_periods_applies_after_purge(self) -> None:
        data = [sample(0, 2, "a"), sample(1, 1, "b"), sample(2, 2, "c"), sample(3, 3, "d")]
        folds = list(walk_forward(data, min_train_periods=2, test_periods=1))
        self.assertEqual(len(folds), 1)
        self.assertEqual(folds[0].test, (data[3],))

    def test_rejects_invalid_window_sizes(self) -> None:
        for args in ((0, 1), (1, -1), (True, 1), (1, 1.5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                list(walk_forward([], min_train_periods=args[0], test_periods=args[1]))

    def test_rejects_naive_non_utc_and_backward_timestamps(self) -> None:
        with self.assertRaises(ValueError):
            DatedSample(START.replace(tzinfo=None), START, "naive")
        with self.assertRaises(ValueError):
            DatedSample(START, START.astimezone(timezone(timedelta(hours=-5))), "non-UTC")
        with self.assertRaises(ValueError):
            sample(1, 0, "backward")


if __name__ == "__main__":
    unittest.main()
