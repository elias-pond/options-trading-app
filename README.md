# Options Selling Ranker

Double-click **Setup-Ranker.cmd**, then **Start-Ranker.cmd** on Windows. The dashboard opens at `http://127.0.0.1:8767/`. For an offline check, select **Use demo data**, enter `AAPL, SPY, QQQ, MSFT, NVDA` and click **Run scan**. The demo uses synthetic data dated December 9, 2026. Use a ticker, strike, expiration and premium from the results to check the Positions tab.

Live ranking requires moomoo OpenD running on port 11111 and verified quote coverage. See [DATA_AUDIT.md](DATA_AUDIT.md) for permissions, costs and history gaps. See [DECISIONS.md](DECISIONS.md) for model assumptions and [RESEARCH.md](RESEARCH.md) for validation status. Run offline tests with `.venv\Scripts\python.exe -m unittest discover`.

After verifying both quote permissions in OpenD, set `OPEND_REALTIME_STOCK_AND_OPTIONS=confirmed` and `OPEND_DELIVERABLES_FILE=data/.cache/deliverables.json` in the local `.env`. The deliverables file maps each option code to an object with `standard_100_shares: true`, `checked_at` as an ISO date and independent `evidence`. The quote adapter preserves the order-book receipt times from OpenD and requires an explicit offset or epoch for both sides. Run the live check during the U.S. options session. Keep market-data captures under `data/.cache/`. A [local calendar](ranker_signals/README.md) supports sourced earnings and dividend warnings.

## Legacy Wheel Lab scanner

A local, read-only browser app. The Futu check tests the local quote connection and samples order-book availability. It does not rank Futu quotes yet. The worksheet uses Massive Basic end-of-day stock bars and contract reference data. Neither workflow connects to Robinhood or places orders. **Run synthetic fixture** works offline without credentials.

## Start on Windows

Extract the ZIP. Open PowerShell in the extracted `Wheel Lab Scanner` folder. If needed, install Python with `winget install --exact --id Python.Python.3.13`, then reopen PowerShell. Use `python` below (or `py` if that is your Python launcher).

```powershell
python -m pip install -r requirements.txt
python scanner.py
```

Your browser should open to `http://127.0.0.1:8765/`. Try **Run synthetic fixture** without a key. Stop the server with Ctrl+C. The historic snapshot and replay tools from the previous version remain under **Legacy snapshot diagnostics**; they are not part of live scanning.

## Sign in to Futu and check the quote feed

1. Open the official [Futu visual OpenD setup page](https://openapi.futunn.com/futu-api-doc/en/quick/opend-base.html). Download its Windows GUI version (or the version for your platform), launch it, and **sign in inside OpenD**, not on a webpage or in this chat. Complete the official questionnaire and agreements if prompted. Use the OpenD build appropriate to your account brand if the Futu build does not accept it. Don't send account info, passwords, or codes. Leave OpenD's API listener on `127.0.0.1:11111`. Do not expose it on your network.
2. Look at **quote rights** in OpenD for U.S. stocks and U.S. stock options (OPRA). Futu's [U.S. entitlement table](https://openapi.futunn.com/futu-api-doc/en/intro/authority.html) says free options Level 1 requires total assets greater than $3,000; it lists an OPRA subscription otherwise. Your actual account rights govern. Do not pay, transfer funds, or enable paid data for this project.
3. On that same computer, run `python -m pip install -r requirements.txt -r requirements-futu.txt`, then `python scanner.py`. During regular U.S. trading hours, enter one ticker and one listed expiration, then click **Check Futu OpenD**. The check uses only the local quote gateway, queries quote-server sign-in status and the chain, and samples one stock and one option book if available. It doesn't request balances, retrieve orders, or call trading APIs. Closing the SDK connection lets OpenD release the temporary subscriptions according to Futu's documented behavior.
4. The output explicitly says **no trade candidates**. Report the three status lines (quote server, stock, option) if you'd like help with the next check. Do not share credentials or account screenshots. A populated book is not proof of entitlement, consolidated NBBO, or executable freshness. Futu's [order-book documentation](https://openapi.futunn.com/futu-api-doc/en/quote/get-order-book.html) describes receipt at its servers, not exchange event time. Its Python U.S. example gives strings with no UTC offset. The pinned Python SDK exposes those strings rather than raw numeric receipt timestamps. Wheel Lab refuses to infer a time zone or substitute poll time. Futu [option-chain metadata](https://openapi.futunn.com/futu-api-doc/en/quote/get-option-chain.html) is not sufficient on its own to establish the exact physical deliverable. An entitled in-session sample, verified quote clock/coverage, and corroborating contract deliverables are still needed before Futu can drive ranked trade candidates.

## Run the $0 worksheet with real end-of-day data

1. Use a key with **Stocks Basic** and **Options Basic** access. [Massive Stocks](https://massive.com/stocks) and [Massive Options](https://massive.com/options) list those tiers at $0/month. Confirm that your key covers both [daily stock bars](https://massive.com/docs/rest/stocks/aggregates/custom-bars) and [options reference](https://massive.com/docs/rest/options/contracts/all-contracts); do not upgrade. These are personal-use tiers; check the [applicable terms](https://massive.com/terms). This is private local software, not a hosted data service.
2. In PowerShell on your computer, enter the key at a masked local prompt. Do not paste it into chat, a config file, or a screenshot. The environment variable is scoped to this session and removed when the process exits normally:

   ```powershell
   $secret = Read-Host 'Massive API key' -AsSecureString
   $env:MASSIVE_API_KEY = [pscredential]::new('Massive', $secret).GetNetworkCredential().Password
   try { python scanner.py } finally { Remove-Item Env:MASSIVE_API_KEY -ErrorAction SilentlyContinue; Remove-Variable secret }
   ```

   The server binds only to loopback and sends the key in the HTTPS Authorization header to `api.massive.com`, never to the browser. Do not expose this development server to a network. No MCP is needed.
3. Enter one ticker, one listed expiration 1–7 calendar days ahead, and your cash or held lot. Click **Run $0 end-of-day research**. The worksheet displays the most recent usable prior-session close, verified reference IDs, cash collateral, expiry breach estimates, and the hypothetical per-share bid required to pass the model's after-fee edge and gap screens. It makes two requests per completed lookup. Basic lists five requests per minute, so avoid repeated clicks. Missing closes, incomplete chains and unavailable entitlements stop the lookup rather than producing a partial worksheet.
4. The worksheet doesn't fetch option bids, asks, sizes, or delta. It doesn't rank live candidates. The hypothetical minimum bid is not a quoted or recommended price. It uses `floor((estimated fees + modeled payoff) / 100) + 1` cents per share for strictly positive edge and also requires the modeled gap-loss budget to pass. A threshold can be far above what a market would quote.

## Optional: existing entitled live feed

No $0 executable real-time path was verified. Alpaca's [free indicative options feed](https://docs.alpaca.markets/us/docs/historical-option-data) modifies quotes and is not a substitute for live OPRA. Tradier includes production data API access with its brokerage account, but [lists an inactivity fee](https://tradier.com/pricing), so this app does not recommend opening an account for data on a strict $0 budget. No broker credentials are used.

If you **already** have entitled real-time Massive stock and options quotes, expand **Already have real-time data?** and click **Scan Massive quotes**. During a regular U.S. equity session, enter up to five plain equity/ETF tickers (letters only) and one listed trading-day expiration 1–7 calendar days ahead. Enter actual settled, unreserved cash. For calls, enter the held ticker from the watchlist and confirm you have exactly 100 available, unencumbered shares and no open short options. The app does not verify brokerage balances. It considers alternative one-contract trades, not a batch of trades to open together.
Inspect **Coverage** first. A skipped ticker, stale stock snapshot, or missing entitlement is not an exhaustive no-trade result. Recheck the exact contract ID, deliverables, live quote, account cash/shares, and relevant earnings or dividend dates in your broker. No bid is a guaranteed fill. If the shortlist is empty, the app does not relax its filters.

## What the model ranks

For each valid out-of-the-money contract, it estimates dollar edge as `100 × option bid − estimated fees − mean expiry payoff`. Calls are incremental versus holding the shares uncovered, not a total equity-position return. The forecast reuses overlapping split-adjusted historical close-to-close returns, scales by recent versus longer-run daily volatility (clipped to 0.5–2×), then applies those returns to the current stock midpoint. It uses at least 121 prior closes. The expiry approximation counts the current trading session plus future sessions and is not an intraday volatility forecast.

Only positive-edge contracts with at most a 20% modeled expiry strike-breach rate survive the forecast filter. Ranking is by descending dollar edge, then lower breach rate, lower 25% gap loss, and contract label. The base screens include signed 10–30 delta, bid size of at least one, regular-session quote age up to 30 seconds, stock/option timestamp difference up to 10 seconds, and spread no wider than both $0.10 and 20% of the option midpoint. Snapshot quote timestamps are used, not scan time or a bar timestamp. The stock snapshot has no per-quote real-time flag in the documented sample, so the app requires current timestamps rather than inferring the stock plan from a flag. Option quotes must explicitly say `REAL-TIME`. Older pages are rechecked at scan completion; oversized or incomplete pagination skips that ticker.

The $6,500 default is entered cash with no shares; for calls, modeled equity is entered cash **plus** current share-lot value. Default limits: 25% position cap, 10% cash reserve for puts, 5% of modeled equity gap-loss budget, and $0.10 estimated fee per contract. Put collateral is `100 × strike`, before credit. Covered-call downside includes the held stock in the down-gap case, while the edge score is incremental versus holding. Adjusting these defaults is not evidence they are safe. The 25% stress is an expiry scenario, not maximum loss. Puts and shares can lose much more. American options can be assigned early; the breach estimate does not predict assignment. No early-exercise, dividend, earnings, fill, or liquidity forecast is included. This model has not been validated for out-of-sample returns.

Contract screening requires matching snapshot and reference metadata, a matching contract ID/root/side/strike/expiry, American exercise, 100 shares, the standard physical stock-option CFI signature, and no reported additional deliverables or nonzero correction. This is conservative provider-based screening, not independent confirmation by OCC. Missing or mismatched data rejects the contract.

## Validation and next step

```powershell
python -m unittest -v test_futu test_free test_live test_scanner
python wheel.py --test
```

The live adapter tests use synthetic API-shaped responses. They exercise pagination, regular-session restrictions, stale/future/delayed quotes, excluded adjusted contracts, coverage failures, missing credentials, call coverage, cash and risk limits, and ranked results. The Basic adapter was tested with synthetic daily bars and reference records, including the fixed two-request path, stale close rejection, unavailable credentials and incomplete reference rejection. A loopback Chromium check exercised the research worksheet, mode isolation, optional live path, mobile layout, explicit fixture result, missing-key state, and blocked cross-origin requests. No Basic or entitled live key was available in the test workspace. No live data, fill performance, or profitability was verified. The next check is an entitled session smoke test, comparing returned contract IDs, timestamps, and quotes against the provider and broker. Then evaluate the ranking out of sample against a fixed-delta baseline before relying on the scores.

### Provider references

- [REST authentication and Bearer headers](https://massive.com/docs/rest/quickstart)
- [Option chain snapshot](https://massive.com/docs/rest/options/snapshots/option-chain-snapshot)
- [Single stock snapshot](https://massive.com/docs/rest/stocks/snapshots/single-ticker-snapshot)
- [Contract reference list](https://massive.com/docs/rest/options/contracts/all-contracts) and [adjusted contracts](https://massive.com/knowledge-base/article/how-does-massive-handle-adjusted-options-contracts)
- [Stock daily aggregate fields](https://massive.com/docs/rest/stocks/aggregates/custom-bars)
