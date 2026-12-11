# Options Selling Ranker

Double-click **Setup-Ranker.cmd**, then **Start-Ranker.cmd** on Windows. The dashboard opens at `http://127.0.0.1:8767/`. Select **Use demo data** to try a scan offline. The demo uses synthetic quotes dated December 9, 2026. Use a ticker, strike, expiration and premium from the results to try the Positions tab.

## Connect Tradier

1. Create `.env` next to `Start-Ranker.cmd` if it does not exist. Add one `TRADIER_TOKEN=` line and put the token after the equals sign. The file is excluded from Git. Get a production token from **API Settings** in the live Tradier brokerage profile. [Tradier authentication](https://docs.tradier.com/brokerage-api/overview/authentication)
2. For a live check during the regular U.S. options session, clear **Use demo data**, enter `SPY, QQQ, AAPL, MSFT, NVDA`, and run a cash-secured-put scan. Repeat for covered calls. **Chain coverage** reports each ticker's call and put counts, even when the model finds zero qualifying trades.
3. Check the quote status. **CURRENT QUOTES · MODEL UNTESTED** requires a production feed, an open market clock and fresh quotes on both sides. **DELAYED** identifies a sandbox token. A closed session or incomplete quote clocks leave rankings **UNVERIFIED**.

The server sends authorized GET requests to the Tradier market clock, quotes, daily history, expirations and option chains. It reads the token locally and blocks redirects. It calculates IV and delta from current quote midpoints with the existing Black–Scholes model. Contract screening uses reported size and the OCC root. [Tradier market data](https://docs.tradier.com/brokerage-api/market-data)

## History and verification

For a selected ticker, `POST /api/history-audit` with a JSON body such as `{"symbol":"SPY"}` reports the first and last Tradier daily bars and counts missing sessions in an approximately 20-year window. To supply an older Stooq prefix when needed, save a daily CSV under `data/.cache/history/` using the ticker as its filename, such as `SPY.csv`. The adapter requires overlapping OHLC levels and returns on a common price basis before merging. Split, dividend and point-in-time treatment remain separate checks. Normalized Tradier chains are captured under `data/.cache/tradier/`.

Run offline checks with `.venv\Scripts\python.exe -m unittest discover` and `.venv\Scripts\python.exe wheel.py --test`. See [DATA_AUDIT.md](DATA_AUDIT.md) for provider coverage, [DECISIONS.md](DECISIONS.md) for modelling assumptions and [RESEARCH.md](RESEARCH.md) for validation status. A [local calendar](ranker_signals/README.md) can flag sourced earnings and dividend events.

The legacy worksheet (`python scanner.py`) retains end-of-day research, synthetic fixtures and replay diagnostics. The legacy workbench (`python -m strategy.workbench`) retains its research workflow. Use **Start-Ranker.cmd** for current ranked quotes.
