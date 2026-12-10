# Wheel Lab v2 development handoff

## Model ranking sources

The workbench has a separate model-ranking action. It uses Tradier production
quotes and daily history, Yahoo fundamentals and event data, and optionally
Alpaca paper contract metadata to verify deliverables. Tradier production
documents consolidated real-time data; timestamps are checked independently.
Set `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` in the server environment to
enable Alpaca paper metadata. These credentials must never be committed.
Actual Alpaca access and a complete live model scan remain untested. Yahoo may
return an estimated or unavailable earnings date; such contracts remain
excluded by the existing model gate. Tradier daily history may be unadjusted.
The user's FactSet Financial Highlights access remains separate and unintegrated.

## Tradier contract explorer

The local workbench now offers a provisional contract explorer for
cash-secured puts and covered calls. It uses Tradier's listed expirations,
underlying quotes and option chain, with explicit account, spread, size,
session and quote-age checks. Premium and put collateral calculations assume
100 shares and a $0.10 fee per contract. The assumptions, missing checks and
rejection reasons are displayed with the results. These are contract previews,
not model-ranked recommendations. The strict model-ranking endpoint and its
verification checks remain available separately.

The owner tested their Tradier token for AAPL expirations, a stock quote and
162 option contracts with both bid and ask timestamp fields. End-to-end
prototype operation with their account and timestamp freshness remain untested.
The owner's FactSet Financial Highlights endpoint returned HTTP 200. Key Stats,
corporate actions, historical prices and event-calendar categories returned
HTTP 403. Financial Highlights has not been connected because its returned
table content, units and permissions for this use are not yet verified.

The workbench defaults to the Tradier production API. Set `TRADIER_API_TOKEN`
in the shell that starts the server. The key must remain local and must never
be committed or included in logs. Check the connection and load expirations to
test authentication. The adapter can retrieve the underlying quote and option
chain, but live ranking remains disabled while quote entitlement, physical
deliverables, and a confirmed earnings and dividend calendar are unverified.
There is no evidence yet that a complete Tradier-backed scan works.

Tradier describes its data as supporting trading in a Tradier brokerage
account. Confirm whether the intended manual trading workflow is permitted.
Historical option data for expired contracts needs a separate source.

The remainder of this handoff describes the previous Futu milestone.

Wheel Lab is a local, read-only scanner for cash-secured puts and covered calls.
The user places trades manually. The v2 screen uses a monochrome theme and
defaults to a listed weekly expiration, with an override for any listed date.
The user chose a $0 data budget, is willing to sign in to Futu or Moomoo OpenD,
and wants an explicit error when live data cannot be verified. The project
lives in the public [options-trading-app repository](https://github.com/elias-pond/options-trading-app).

## Run the first milestone

```sh
python -m pip install -r requirements-v2.txt -r requirements-futu.txt
python -m strategy.workbench
```

Open http://127.0.0.1:8766/ and select **Check OpenD connection** to see
whether the SDK, local listener, or quote-server sign-in needs attention.
Select **Try offline example** to see synthetic results immediately. Blank
ticker and cash fields use sample values for that action. The example runs
without OpenD.
Use the account inputs for settled cash and unencumbered shares.
When OpenD is available, load the provider's listed dates
and select a put or covered call. The existing v1 app remains accessible
through `python scanner.py`.

For cash-secured puts, enter up to 10 comma-separated symbols and load dates.
The first ticker provides the dates in the selector. Each ticker must have
the selected expiration to qualify, and its result displays the coverage
status separately. Each put is an alternative sized against the same cash
balance. Covered calls use the shares available for one symbol.

| Area | Current implementation |
| --- | --- |
| Local UI | `strategy/workbench.html` and `strategy/workbench.py`. Listed dates, live coverage errors, result metrics, and rejection reasons. |
| Engine | `engine.scan` accepts an injected provider and UTC valuation cutoff. The workbench supplies a clock to establish the cutoff after live quote acquisition. The engine checks session, coverage, per-contract quotes and deliverable evidence before invoking the existing SVI/HAR-RV and physical-distribution models. |
| Futu/OpenD | `data/futu.py` reads listed expirations. It can show the v1 diagnostic for the selected side and expiry. Its `chain` currently returns an explicit unavailable error, so the production Futu path does not rank contracts. |
| Backtesting | `backtest.walk_forward` produces deterministic, purged chronological folds. A historical fill simulator and an out-of-sample model evaluation are still needed. |

## Verify the data before enabling live ranking

1. Have the owner sign in privately to OpenD on the trading computer and keep
   its listener on `127.0.0.1:11111`. Check actual U.S. stock and option quote
   rights. Keep the integration quote-only and free.
2. Run the workbench during the regular session. Confirm the provider's
   documented coverage and bid/ask event clocks on an entitled sample. A stock
   quote timestamp, last trade, server receipt timestamp, or polling time
   cannot substitute for the option bid and ask event times. Verify standard
   physical 100-share deliverables independently of lot size.
3. Once those claims can be supported, implement normalized chain data with
   quote sizes, timestamps, deliverables, and source/delay information. Capture
   the valuation cutoff after acquiring the live quote snapshot. Attach
   point-in-time price history and calendar inputs with provenance. Retain an
   explicit coverage error for any unavailable live scan.

Use the existing model as the benchmark. Run `test_engine_models.py` with
SciPy and the exchange calendar installed to verify the deterministic put and
covered-call fixture. The current model logic uses
completed daily bars and zero rate and carry by default. Covered-call results
show incremental option risk and the stock-plus-call loss at a zero stock
price. Whole-position scenario risk still needs validation. For the custom
model, test a calibrated combination of the independent distributions against
do-nothing and fixed-delta baselines. Use later unseen weeks, realistic quote
fills, assignment and fees. Do not claim returns from synthetic fixtures.

## Verification at handoff

```sh
python -m unittest test_engine test_engine_models data.test_futu strategy.test_workbench backtest.test_walk_forward -v
python -m unittest discover -s . -p "test_*.py"
```

GitHub Actions installed the model dependencies and passed all 251 tests,
including both synthetic numerical tests. The workbench showed OpenD setup
errors and simulated connection success at desktop and mobile widths.
The owner's Futu OpenD later connected, and its quote-rights screen showed
no permission for U.S. options. Listed expiration checks for AAL and AAPL
failed. The owner reported that moomoo also required payment for the
needed options data. A free live source meeting the account constraints
remains unverified. [Baseline test run](https://github.com/elias-pond/options-trading-app/actions/runs/48484693388)
