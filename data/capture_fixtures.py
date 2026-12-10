"""Record small, real response fixtures for ``data/test_feeds.py``.

Run manually from the project root when Yahoo's response shape changes::

    python -m data.capture_fixtures AAPL

Fixtures are trimmed (a handful of strikes, a few dozen bars) but otherwise
verbatim provider JSON, so the offline tests parse exactly what the live API
returns.  Unit tests never call this module.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from data.feeds import (
    NASDAQ_CHAIN_URL,
    YAHOO_CHART_URL,
    YAHOO_CRUMB_URL,
    YAHOO_OPTIONS_URL,
    YAHOO_SUMMARY_URL,
    FUNDAMENTAL_MODULES,
    _YahooSession,
    _epoch_for_date,
    _http_get,
    _norm_symbol,
    _parse_json,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
UTC = timezone.utc


def _write(name: str, payload: Any) -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXTURE_DIR / name
    path.write_text(json.dumps(payload, indent=1, sort_keys=False), encoding="utf-8")
    print(f"wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")


def _trim_chain(payload: Mapping[str, Any], keep: int = 14) -> Any:
    """Keep the full quote block and the ``keep`` strikes nearest spot."""
    result = payload["optionChain"]["result"][0]
    spot = float(result["quote"]["regularMarketPrice"])
    trimmed = dict(result)
    trimmed["expirationDates"] = result["expirationDates"][:8]
    trimmed.pop("strikes", None)
    block = dict(result["options"][0])
    for side in ("calls", "puts"):
        rows = sorted(result["options"][0][side], key=lambda r: abs(r["strike"] - spot))
        block[side] = sorted(rows[:keep], key=lambda r: r["strike"])
    trimmed["options"] = [block]
    return {"optionChain": {"result": [trimmed], "error": None}}


def _trim_chart(payload: Mapping[str, Any], keep: int) -> Any:
    result = payload["chart"]["result"][0]
    total = len(result["timestamp"])
    start = max(0, total - keep)
    trimmed = dict(result)
    trimmed["timestamp"] = result["timestamp"][start:]
    indicators = {"quote": [dict(result["indicators"]["quote"][0])]}
    for key, values in indicators["quote"][0].items():
        indicators["quote"][0][key] = values[start:]
    if "adjclose" in result["indicators"]:
        adj = result["indicators"]["adjclose"][0]["adjclose"][start:]
        indicators["adjclose"] = [{"adjclose": adj}]
    trimmed["indicators"] = indicators
    return {"chart": {"result": [trimmed], "error": None}}


def _trim_summary(payload: Mapping[str, Any]) -> Any:
    """Drop the bulky narrative/insider blobs; keep every numeric field."""
    result = dict(payload["quoteSummary"]["result"][0])
    profile = dict(result.get("assetProfile", {}))
    profile.pop("longBusinessSummary", None)
    profile.pop("companyOfficers", None)
    profile.pop("executiveTeam", None)
    result["assetProfile"] = profile
    result["insiderTransactions"] = {"maxAge": 1, "transactions": []}
    result["earnings"] = {"maxAge": 1, "earningsChart": {"quarterly": []}}
    return {"quoteSummary": {"result": [result], "error": None}}


def _trim_nasdaq(payload: Mapping[str, Any], keep: int = 12) -> Any:
    data = dict(payload["data"])
    rows = payload["data"]["table"]["rows"]
    header = [r for r in rows if r.get("strike") is None or r.get("expirygroup")]
    body = [r for r in rows if r.get("strike") is not None and not r.get("expirygroup")]
    table = dict(payload["data"]["table"])
    table["rows"] = header + body[:keep]
    data["table"] = table
    return {"data": data, "message": payload.get("message"), "status": payload.get("status")}


def capture(symbol: str = "AAPL") -> None:
    sym = _norm_symbol(symbol)
    session = _YahooSession()

    # 1. Chain with no date: nearest expiry plus the expirationDates list.
    payload = session.get_json(YAHOO_OPTIONS_URL.format(symbol=sym))
    _write(f"yahoo_options_{sym.lower()}_nodate.json", _trim_chain(payload))
    nearest = _epoch_for_date(
        datetime.fromtimestamp(payload["optionChain"]["result"][0]["expirationDates"][0], UTC).date()
    )
    expiry = datetime.fromtimestamp(nearest, UTC).date()

    # 2. Chain for an explicit expiry a week further out.
    later = datetime.fromtimestamp(
        payload["optionChain"]["result"][0]["expirationDates"][3], UTC
    ).date()
    payload = session.get_json(
        YAHOO_OPTIONS_URL.format(symbol=sym), {"date": _epoch_for_date(later)}
    )
    _write(f"yahoo_options_{sym.lower()}_dated.json", _trim_chain(payload))

    # 3. Daily and 5m bars (no crumb needed).
    now = int(time.time())
    payload = session.get_json(
        YAHOO_CHART_URL.format(symbol=sym),
        {"period1": now - 800 * 86400, "period2": now, "interval": "1d"},
        needs_crumb=False,
    )
    _write(f"yahoo_chart_{sym.lower()}_1d.json", _trim_chart(payload, 40))
    payload = session.get_json(
        YAHOO_CHART_URL.format(symbol=sym),
        {"period1": now - 59 * 86400, "period2": now, "interval": "5m"},
        needs_crumb=False,
    )
    _write(f"yahoo_chart_{sym.lower()}_5m.json", _trim_chart(payload, 40))

    # 4. Fundamentals and the underlying quote modules.
    payload = session.get_json(
        YAHOO_SUMMARY_URL.format(symbol=sym), {"modules": ",".join(FUNDAMENTAL_MODULES)}
    )
    _write(f"yahoo_quoteSummary_{sym.lower()}.json", _trim_summary(payload))
    payload = session.get_json(
        YAHOO_SUMMARY_URL.format(symbol=sym), {"modules": "price,summaryDetail"}
    )
    _write(f"yahoo_quote_{sym.lower()}.json", payload)

    # 5. Error bodies, so the offline tests exercise the real failure shapes.
    status, body = _http_get(f"{YAHOO_OPTIONS_URL.format(symbol=sym)}?crumb=BOGUSCRUMB")
    _write("yahoo_error_invalid_crumb.json", {"status": status, "body": _parse_json(body, "x")})
    status, body = _http_get(f"{YAHOO_CHART_URL.format(symbol='ZZZZZZZZ')}?range=1mo&interval=1d")
    _write("yahoo_error_not_found.json", {"status": status, "body": _parse_json(body, "x")})

    # 6. Nasdaq cross-check chain for the same dated expiry.
    url = (
        f"{NASDAQ_CHAIN_URL.format(symbol=sym)}?assetclass=stocks"
        f"&fromdate={later.isoformat()}&todate={later.isoformat()}&limit=200"
    )
    status, body = _http_get(
        url, headers={"Accept": "application/json", "Referer": "https://www.nasdaq.com/"}
    )
    _write(f"nasdaq_options_{sym.lower()}.json", _trim_nasdaq(_parse_json(body, url)))

    _write(
        "MANIFEST.json",
        {
            "captured_at": datetime.now(UTC).isoformat(),
            "symbol": sym,
            "dated_expiry": later.isoformat(),
            "nearest_expiry": expiry.isoformat(),
            "sources": {
                "yahoo_chain": YAHOO_OPTIONS_URL.format(symbol=sym),
                "yahoo_chart": YAHOO_CHART_URL.format(symbol=sym),
                "yahoo_summary": YAHOO_SUMMARY_URL.format(symbol=sym),
                "yahoo_crumb": YAHOO_CRUMB_URL,
                "nasdaq_chain": NASDAQ_CHAIN_URL.format(symbol=sym),
            },
            "note": "trimmed but otherwise verbatim provider JSON",
        },
    )


if __name__ == "__main__":
    capture(sys.argv[1] if len(sys.argv) > 1 else "AAPL")
