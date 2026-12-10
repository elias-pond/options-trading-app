# Wheel Lab: production roadmap

Build a read-only scanner that ranks contracts and can return **no trade**. Live data makes it current; historical testing and forward paper trading tell us whether the ranking adds value. Keep order execution out of scope for the first release.

## 1. Prove the data feed before buying it

- Start with a small historical export from [Cboe Option Quote Intervals](https://datashop.cboe.com/option-quote-intervals) or an equivalent source. Cboe lists NBBO and sizes, with optional calculations such as Greeks. Test whether we can reconstruct the signal and later fill without using information that was not yet available. Interval timestamps are not necessarily quote update timestamps.
- For live scanning, [Massive's options quote stream](https://massive.com/docs/websocket/options/quotes) is one candidate. Its docs list bid/ask prices and sizes, timestamps, and individual real-time Options Advanced at **$199/month** when checked. Verify subscription limits, quote timestamp semantics, equity feed entitlements and whether the use is personal or requires display/redistribution rights before paying. That is an options plan price, not an all-in cost estimate.
- Require live underlying quotes as well as options, contract deliverables, expiration calendars, corporate actions and dividends. Record exchange/source timestamp and receipt time separately. Rebuild a coherent quote state after disconnects; never issue an actionable candidate on delayed, missing or stale data. Start with a user-selected watchlist, not the whole market.

## 2. Build a scanner behind the existing UI

Use a Python service for the data adapter, selector and replay. Keep provider credentials on the backend, never in the HTML. Store timestamped snapshots, configuration, candidate rejections and model versions so every decision is reproducible. In the UI, show quote age, strike, expiry, bid and spread, net credit, collateral, hypothetical assignment exposure, and the reason a candidate was selected or rejected. Show separate broker-independent portfolio inputs for settled cash and shares; do not infer actual holdings from the paper ledger.

At $6,500 with the current 25% test cap, a standard 100-share put has a starting strike ceiling of $16.25 before the other checks. Validate how often the watchlist actually has eligible, liquid contracts. Do not solve a lack of candidates by silently increasing the cap or screening on premium alone.

## 3. Earn the right to use a more complex model

Keep the filtered 20-delta wheel as a baseline. Start with a physical expiration-price distribution from historical returns scaled by recent realized volatility. Then test whether adding option-implied downside skew and term structure improves the distribution on unseen weeks. Option delta and option-implied probabilities are not real-world assignment probabilities.

For each eligible contract, estimate **net bid credit − expected incremental option payoff**. A short put subtracts E[100 × max(K − Sₜ, 0)]; a covered call subtracts E[100 × max(Sₜ − K, 0)] relative to holding the shares uncovered. Apply collateral and concentration limits, spread and liquidity filters, downside stress and a tail-loss budget before ranking. The choice is among eligible contracts and doing nothing. Use estimated portfolio-level downside and upside given up alongside the edge, not annualized premium as the objective.

## 4. Decide what counts as production-ready

- **Historical gate:** Train and tune on earlier weeks, reserve a final chronological holdout, and compare on the same quotes with identical risk rules. Track quote coverage, skip rate, net return, assignment, sampled drawdown and worst-tail losses. Stress fees, missed fills, wider spreads, gaps and early assignment, including before ex-dividend dates. Include cash and an exposure-aware benchmark so avoiding exposure is not mistaken for better selection.
- **Model gate:** Require better out-of-sample downside calibration and a worthwhile after-cost improvement over the baseline at comparable exposure without unacceptable tail deterioration. If the evidence is weak, ship the baseline or no recommendation; don't promote the more complex model.
- **Operations gate:** Run the scanner live in paper mode. Verify that stale feeds and reconnects block signals, check replay against recorded live decisions, monitor quote lag and data gaps, and make it easy to disable ranking or roll back a model. Passing synthetic tests alone is not enough.

**First deliverable:** A historical one-week ingestion and quote-quality report plus one replayed decision from a small sample. That answers whether the data is usable and what the provider needs to supply before any subscription or model investment. Neither a broker connection nor MCP is required for that step.
