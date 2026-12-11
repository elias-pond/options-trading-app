"""Audit daily stock coverage and qualify an optional older Stooq CSV prefix."""
from calendar import monthrange
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import exchange_calendars

from data.feeds import Bars
from ranker_types import ticker


ET = ZoneInfo("America/New_York")
UTC = timezone.utc
PRICE_FIELDS = ("open", "high", "low", "close")
FIELDS = (*PRICE_FIELDS, "volume")
MIN_OVERLAP = 20
MAX_PRICE_DISAGREEMENT = 0.004
MAX_RETURN_DISAGREEMENT = 0.004


@dataclass(frozen=True)
class HistoryAudit:
    bars: Bars
    start: date
    end: date
    primary_first: date | None
    primary_last: date | None
    primary_count: int
    missing_sessions: int
    evidence: str

    def report(self):
        return {
            "symbol": self.bars.symbol,
            "source": self.bars.source,
            "requested_start": self.start.isoformat(),
            "requested_end": self.end.isoformat(),
            "tradier_first": self.primary_first.isoformat() if self.primary_first else None,
            "tradier_last": self.primary_last.isoformat() if self.primary_last else None,
            "tradier_observations": self.primary_count,
            "observations": len(self.bars.timestamps),
            "missing_sessions": self.missing_sessions,
            "status": "INCOMPLETE" if self.missing_sessions else "COVERED",
            "evidence": self.evidence,
            "warnings": list(self.bars.warnings),
        }


def _session_window(asof):
    if not isinstance(asof, datetime) or asof.utcoffset() is None:
        raise ValueError("Use a timezone-aware stock history audit time.")
    today = asof.astimezone(ET).date()
    first = today.replace(year=today.year - 20, day=min(today.day, monthrange(today.year - 20, today.month)[1]))
    calendar = exchange_calendars.get_calendar("XNYS", start=first - timedelta(days=7), end=today + timedelta(days=7))
    schedule = calendar.schedule.loc[first.isoformat():today.isoformat()]
    completed = schedule.index[schedule["close"] <= asof]
    return first, list(completed.date)


def _complete_prices(row):
    opening, high, low, close = row[:4]
    return (all(price is not None and math.isfinite(price) and price > 0 for price in row[:4])
            and low <= min(opening, close) <= max(opening, close) <= high)


def _native_rows(bars, symbol, sessions):
    if bars.symbol != symbol or bars.interval != "1d":
        raise ValueError("Stock history must contain matching daily bars.")
    values = [getattr(bars, field) for field in FIELDS]
    if any(len(series) != len(bars.timestamps) for series in values):
        raise ValueError("Stock history has mismatched price and date lengths.")
    rows = {}
    seen = set()
    for stamp, *row in zip(bars.timestamps, *values):
        if stamp.utcoffset() is None:
            raise ValueError("Stock history contains a date without a timezone.")
        day = stamp.astimezone(UTC).date()
        if day in seen:
            raise ValueError("Stock history contains duplicate dates.")
        seen.add(day)
        if day in sessions and _complete_prices(row):
            rows[day] = tuple(row)
    return rows


def _stooq_rows(path, sessions):
    rows = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("The Stooq CSV has no header.")
        keys = {key.strip().lower(): key for key in reader.fieldnames}
        if any(name not in keys for name in ("date", *PRICE_FIELDS)):
            raise ValueError("The Stooq CSV requires Date, Open, High, Low and Close columns.")
        for raw in reader:
            try:
                day = date.fromisoformat(raw[keys["date"]].strip())
            except (AttributeError, ValueError):
                raise ValueError("The Stooq CSV contains an invalid date.") from None
            if day not in sessions:
                continue
            if day in rows:
                raise ValueError("The Stooq CSV contains duplicate dates.")
            try:
                prices = tuple(float(raw[keys[field]]) for field in PRICE_FIELDS)
                raw_volume = (raw.get(keys.get("volume")) or "").strip()
                volume = float(raw_volume) if raw_volume else None
            except (TypeError, ValueError):
                raise ValueError("The Stooq CSV contains invalid price or volume values.") from None
            if not _complete_prices(prices):
                raise ValueError("The Stooq CSV contains incomplete or invalid prices.")
            if volume is not None and (not math.isfinite(volume) or volume < 0):
                raise ValueError("The Stooq CSV contains invalid volume.")
            rows[day] = (*prices, volume)
    return rows


def _qualify_overlap(native, stooq, sessions, first):
    overlap = [day for day in sessions if day in native and day in stooq]
    if len(overlap) < MIN_OVERLAP or overlap[0] != first:
        raise ValueError(f"The histories need at least {MIN_OVERLAP} shared sessions spanning the splice.")
    if overlap != [day for day in sessions if first <= day <= overlap[-1]]:
        raise ValueError("The histories have gaps in the overlap.")
    scale = median(native[day][3] / stooq[day][3] for day in overlap)
    max_price_error = max(abs(stooq[day][index] * scale / native[day][index] - 1)
                          for day in overlap for index in range(4))
    max_return_error = max(abs(native[right][3] / native[left][3] - stooq[right][3] / stooq[left][3])
                           for left, right in zip(overlap, overlap[1:]))
    if max_price_error > MAX_PRICE_DISAGREEMENT or max_return_error > MAX_RETURN_DISAGREEMENT:
        raise ValueError("OHLC levels or daily returns disagree across the overlap. Check split and dividend adjustments.")
    # A common large discontinuity can still be an unadjusted split. A matching
    # jump alone cannot establish which adjustment each provider made.
    split_ratios = (1 / 5, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 1.5, 2, 3, 4, 5)
    for left, right in zip(overlap, overlap[1:]):
        ratio = native[right][3] / native[left][3]
        if any(abs(ratio / split - 1) < 0.01 for split in split_ratios):
            raise ValueError("A split-like price discontinuity needs independent corporate-action evidence.")
    evidence = (f"{len(overlap)} overlapping sessions agreed on one price scale. "
                f"Maximum relative OHLC difference {max_price_error:.2%}, daily return difference {max_return_error:.2%}. "
                "The check covers the overlap. Earlier corporate actions and point-in-time availability remain unverified.")
    return scale, evidence


def audit_history(feed, symbol, asof, *, stooq_csv=None):
    """Check approximately 20 years through the last completed exchange session."""
    symbol = ticker(symbol)
    start, sessions = _session_window(asof)
    end = sessions[-1]
    primary = feed.history_range(symbol, start, end)
    session_set = set(sessions)
    native = _native_rows(primary, symbol, session_set)
    first = min(native, default=None)
    last = max(native, default=None)
    missing = session_set - native.keys()
    result = HistoryAudit(primary, start, end, first, last, len(native), len(missing),
                          "Coverage measures dated daily bars. Split, dividend and point-in-time adjustment history requires separate evidence.")
    if not missing or stooq_csv is None:
        return result
    try:
        if first is None or max(missing) >= first:
            raise ValueError("The fallback can fill an older prefix only. Tradier has missing sessions inside or after its available history.")
        stooq = _stooq_rows(stooq_csv, session_set)
        if not missing <= stooq.keys():
            raise ValueError("The Stooq CSV does not cover every missing session in the requested prefix.")
        scale, evidence = _qualify_overlap(native, stooq, sessions, first)
    except (OSError, ValueError, TypeError) as exc:
        return HistoryAudit(primary, start, end, first, last, len(native), len(missing), f"Fallback unavailable. {exc}")
    rows = [native[day] if day in native else (*[value * scale for value in stooq[day][:4]], stooq[day][4])
            for day in sessions]
    merged = Bars(symbol, "1d", tuple(datetime.combine(day, datetime.min.time(), UTC) for day in sessions),
                  *[tuple(row[index] for row in rows) for index in range(len(FIELDS))],
                  adjusted=False, source=f"{primary.source} + Stooq CSV (older prefix)", warnings=primary.warnings)
    return HistoryAudit(merged, start, end, first, last, len(native), 0, evidence)
