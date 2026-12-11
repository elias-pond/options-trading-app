"""Local, provider-neutral snapshots. No network access or inferred coverage."""
from dataclasses import dataclass
from datetime import date, datetime
import json
import math
from pathlib import Path

from ranker_types import Event, ticker

KINDS = ("earnings", "ex_dividend")


def _timestamp(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("timestamps must include a UTC offset")
    return result


@dataclass(frozen=True)
class CalendarSnapshot:
    symbol: str
    kind: str
    source: str
    available_at: datetime
    coverage_start: date
    coverage_end: date
    events: tuple[Event, ...]


@dataclass(frozen=True)
class CalendarResult:
    events: tuple[Event, ...]
    # Each missing kind has unverified coverage for at least part of the requested window.
    unknown: tuple[str, ...]
    warnings: tuple[str, ...]


def load_calendar(path: str | Path) -> tuple[CalendarSnapshot, ...]:
    """Load JSON snapshots; fail closed on malformed or ambiguous data.

    Each snapshot asserts complete coverage for a symbol, kind, and date range,
    captured no earlier than available_at. Empty events therefore means known empty
    only within that range and only from that timestamp onward.
    """
    with Path(path).open(encoding="utf-8-sig") as handle:
        obj = json.load(handle)
    if not isinstance(obj, dict) or obj.get("version") != 1 or not isinstance(obj.get("snapshots"), list):
        raise ValueError("expected version 1 and a snapshots array")
    result = []
    seen = set()
    for row in obj["snapshots"]:
        symbol = ticker(row["symbol"])
        kind = row["kind"]
        if kind not in KINDS:
            raise ValueError("unsupported calendar kind")
        source = row["source"].strip()
        if not source:
            raise ValueError("source is required")
        available = _timestamp(row["available_at"])
        start, end = date.fromisoformat(row["coverage_start"]), date.fromisoformat(row["coverage_end"])
        if start > end:
            raise ValueError("invalid coverage range")
        key = (symbol, kind, available)
        if key in seen:
            raise ValueError("ambiguous snapshots at the same time")
        seen.add(key)
        if not isinstance(row["events"], list):
            raise ValueError("events must be an array")
        events = []
        for item in row["events"]:
            day = date.fromisoformat(item["day"])
            if not start <= day <= end:
                raise ValueError("event outside snapshot coverage")
            amount = item.get("amount")
            if amount is not None and (isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0 or kind != "ex_dividend"):
                raise ValueError("invalid dividend amount")
            events.append(Event(kind, day, source, available, amount))
        result.append(CalendarSnapshot(symbol, kind, source, available, start, end, tuple(events)))
    return tuple(result)


def calendar_at(snapshots: tuple[CalendarSnapshot, ...], symbol: str, asof: datetime,
                start: date, end: date) -> CalendarResult:
    """Return events and coverage warnings known at asof, for an inclusive window.

    Latest snapshot per kind replaces older ones, avoiding stale cancelled events.
    A more recent narrower snapshot intentionally renders the uncovered portion unknown.
    """
    symbol = ticker(symbol)
    if asof.tzinfo is None or asof.utcoffset() is None:
        raise ValueError("asof must include a UTC offset")
    if start > end:
        raise ValueError("invalid requested range")
    found, unknown, warnings = [], [], []
    for kind in KINDS:
        candidates = [s for s in snapshots if s.symbol == symbol and s.kind == kind and s.available_at <= asof]
        if not candidates:
            unknown.append(kind)
            warnings.append(f"{kind} calendar coverage is unknown for {symbol}.")
            continue
        latest = max(candidates, key=lambda s: s.available_at)
        if latest.coverage_start > start or latest.coverage_end < end:
            unknown.append(kind)
            warnings.append(f"{kind} calendar coverage is incomplete for {symbol}.")
        for event in latest.events:
            if start <= event.day <= end:
                found.append(event)
                warnings.append(f"{symbol} {kind} on {event.day.isoformat()} (source: {event.source}; available: {event.available_at.isoformat()}).")
    return CalendarResult(tuple(sorted(found, key=lambda e: (e.day, e.kind))), tuple(unknown), tuple(warnings))
