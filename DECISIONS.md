# Decisions

- Started from `f631d43`, which already includes a research engine, walk-forward split utility and 288 passing offline tests. The prior workbench remains available during the transition.
- The new entry point uses an explicit read-only local server, a provider interface and a quote-only OpenD adapter. The synthetic demonstration is selectable and carries its own data status.
- Contracts compete in one pool across the tickers and expirations in a request. Owned calls measure P&L versus holding the shares, using their current value as capital. Buy-writes measure total position P&L starting at the stock ask. Put capital is the gross secured strike amount. All figures are pre-tax.
- A trade's positive expected P&L must come from the selected strategy payoff. The former continuation credit is excluded. Same-day model output and all live edge estimates remain UNTESTED pending evidence.
- Future-data barriers are based on when data could have been known. Date-only historical sources can support daily experiments with conservative timing. Intraday validation requires timestamped quotes with compatible fields.
- Optional cash availability limits puts and buy-writes. A limit per ticker also applies to the market value of owned shares. Candidate rows each describe one contract and are alternatives.
- Liquidity requires 100 open interest, valid displayed size, a spread at most 25% of the midpoint, and fresh two-sided quote times. The OpenD provider further qualifies each book within 30 seconds and currently checks up to 60 contracts per ticker.
- Gross premium yield and net expected return use linear calendar-day annualization, with a one-day floor for same-day scans. Early assignment and cash dividends are omitted from terminal P&L. Rolls compare only strikes at the same expiry on a common forecast horizon.
- Live ranking qualifies both stock and option clocks, explicit entitlement and contract deliverables. The live portfolio of source fields and market-hours behaviour still needs verification on a licensed feed.
