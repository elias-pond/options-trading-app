"""Combine Tradier quotes with a public Yahoo fundamentals snapshot."""
from dataclasses import replace
import os

from data.alpaca_contracts import standard_deliverables
from data.feeds import MarketData, MarketDataError
from data.tradier import TradierMarketData


class EnrichedMarketData:
    """Keep market quotes and calendar data attributed to their sources."""

    def __init__(self, primary=None, fundamentals_provider=None, deliverables_provider=None):
        self.primary = primary if primary is not None else TradierMarketData()
        self.fundamentals_provider = (
            fundamentals_provider if fundamentals_provider is not None else MarketData()
        )
        # Earnings and dividend calendars can change during the trading day.
        # The Yahoo adapter's ordinary fundamentals cache lasts a full day.
        if isinstance(self.fundamentals_provider, MarketData):
            self.fundamentals_provider.force_refresh = True
        self.deliverables_provider = deliverables_provider
        if self.deliverables_provider is None and os.environ.get("APCA_API_KEY_ID") and os.environ.get("APCA_API_SECRET_KEY"):
            self.deliverables_provider = standard_deliverables
        self.source = self.primary.source
        self._prepared_symbol = None
        self._prepared_expiry = None
        self._daily = None
        self._fundamentals = None
        self._deliverables = None

    def prepare_scan(self, symbol, expiry):
        """Acquire slower model inputs before the final live quote snapshot."""
        self._prepared_symbol, self._prepared_expiry = symbol, expiry
        for attribute, fetch in (("_daily", self.primary.daily_bars),
                                 ("_fundamentals", self.fundamentals_provider.fundamentals)):
            try:
                value = fetch(symbol)
            except MarketDataError as error:
                value = error
            setattr(self, attribute, value)
        self._deliverables = self._lookup_deliverables(symbol, expiry)

    def _lookup_deliverables(self, symbol, expiry):
        if self.deliverables_provider is not None:
            try:
                return self.deliverables_provider(symbol, expiry)
            except MarketDataError:
                pass
        return None

    def expirations(self, symbol):
        return self.primary.expirations(symbol)

    def chain(self, symbol, expiry):
        if (symbol, expiry) == (self._prepared_symbol, self._prepared_expiry):
            deliverables = self._deliverables
        else:
            deliverables = self._lookup_deliverables(symbol, expiry)
        chain = self.primary.chain(symbol, expiry)
        if deliverables is None:
            return replace(chain, warnings=(*chain.warnings,
                "Alpaca paper deliverables are unavailable. Check APCA_API_KEY_ID and APCA_API_SECRET_KEY."))
        return replace(
            chain,
            calls=tuple(replace(quote, standard_deliverable=deliverables.get(quote.contract_symbol))
                        for quote in chain.calls),
            puts=tuple(replace(quote, standard_deliverable=deliverables.get(quote.contract_symbol))
                       for quote in chain.puts),
            warnings=(*chain.warnings, "Contract deliverable metadata: Alpaca paper API."),
        )

    def daily_bars(self, symbol):
        if symbol == self._prepared_symbol:
            if isinstance(self._daily, MarketDataError):
                raise self._daily
            return self._daily
        return self.primary.daily_bars(symbol)

    def fundamentals(self, symbol):
        if symbol == self._prepared_symbol:
            if isinstance(self._fundamentals, MarketDataError):
                raise self._fundamentals
            return self._fundamentals
        return self.fundamentals_provider.fundamentals(symbol)
