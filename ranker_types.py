"""Provider-neutral contract between the ranker, data sources and dashboard."""
from dataclasses import dataclass
from datetime import date, datetime
import re
from typing import Protocol

from data.feeds import Bars


class FeedUnavailable(RuntimeError):
    """Data missing or could not be qualified. Message is safe for the dashboard."""


def ticker(value: str) -> str:
    clean = value.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]{0,7}(?:[.-][A-Z0-9]{1,3})?", clean):
        raise ValueError(f"Invalid U.S. ticker {value!r}.")
    return clean


@dataclass(frozen=True)
class Event:
    kind: str
    day: date
    source: str
    available_at: datetime | None
    amount: float | None = None


@dataclass(frozen=True)
class Contract:
    code: str
    expiry: date
    kind: str  # P or C
    strike: float
    bid: float | None
    ask: float | None
    bid_size: int | None
    ask_size: int | None
    open_interest: int | None
    delta: float | None
    iv: float | None  # annualized fraction
    quote_time: datetime | None  # older timestamp of the two book sides
    standard: bool | None  # verified standard 100-share deliverable
    source: str
    bid_time: datetime | None = None
    ask_time: datetime | None = None


@dataclass(frozen=True)
class Chain:
    symbol: str
    spot: float | None
    stock_ask: float | None
    stock_quote_time: datetime | None
    observed_at: datetime  # When this snapshot became available to the app.
    source: str
    status: str  # verified, unverified, delayed, closed, or demo
    contracts: tuple[Contract, ...]
    events: tuple[Event, ...] | None = None  # None means unverified coverage.
    warnings: tuple[str, ...] = ()
    stock_bid_time: datetime | None = None
    stock_ask_time: datetime | None = None


class MarketFeed(Protocol):
    def fetch(self, symbol: str, start: date, end: date) -> Chain: ...
    def history(self, symbol: str, asof: datetime) -> Bars: ...
