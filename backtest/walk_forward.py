"""Chronological validation folds for already-loaded observations."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby
from typing import Generic, Iterable, Iterator, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class DatedSample(Generic[T]):
    """One observation and the instant its outcome becomes available."""

    asof: datetime
    label_end: datetime
    payload: T

    def __post_init__(self) -> None:
        for timestamp in (self.asof, self.label_end):
            if not isinstance(timestamp, datetime) or timestamp.utcoffset() != timedelta(0):
                raise ValueError("sample timestamps must be timezone-aware UTC")
        if self.label_end < self.asof:
            raise ValueError("label_end cannot precede asof")


@dataclass(frozen=True)
class WalkForwardFold(Generic[T]):
    """An expanding training set paired with the next test window."""

    train: tuple[DatedSample[T], ...]
    test: tuple[DatedSample[T], ...]


def walk_forward(
    samples: Iterable[DatedSample[T]],
    *,
    min_train_periods: int,
    test_periods: int,
    embargo_days: int = 7,
) -> Iterator[WalkForwardFold[T]]:
    """Yield disjoint test windows measured in distinct observation timestamps.

    Samples sharing an asof timestamp stay together when assigning test windows.
    Training labels must end strictly before the first test timestamp. Omit
    folds with fewer than min_train_periods distinct training timestamps after
    purging. The final test window may contain fewer than test_periods groups.
    Equal-time samples retain their original relative order.
    """
    for name, value in (
        ("min_train_periods", min_train_periods),
        ("test_periods", test_periods),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    if isinstance(embargo_days, bool) or not isinstance(embargo_days, int) or embargo_days < 7:
        raise ValueError("embargo_days must be at least 7")
    ordered = sorted(samples, key=lambda sample: sample.asof)
    groups = [
        (timestamp, tuple(group))
        for timestamp, group in groupby(ordered, key=lambda sample: sample.asof)
    ]
    for start in range(min_train_periods, len(groups), test_periods):
        cutoff = groups[start][0]
        train = tuple(
            sample
            for _, group in groups[:start]
            for sample in group
            if sample.label_end < cutoff - timedelta(days=embargo_days)
        )
        if len({sample.asof for sample in train}) < min_train_periods:
            continue
        test = tuple(
            sample for _, group in groups[start:start + test_periods] for sample in group
        )
        yield WalkForwardFold(train, test)
