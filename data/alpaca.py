"""Alpaca indicative option-chain snapshots for research."""
from __future__ import annotations

from datetime import date
import json
import math
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from data.feeds import DataUnavailable, RateLimited

_OCC = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")


def indicative_chain(symbol: str, expiry: date, *, opener=urlopen) -> dict:
    """Fetch all pages for a single symbol and expiration, with indicative quotes."""
    key = os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise DataUnavailable("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY in the server's environment.")
    if not re.fullmatch(r"[A-Z]{1,6}", symbol):
        raise ValueError("Enter a valid U.S. stock or ETF symbol.")

    rows = []
    seen = set()
    page_token = None
    tokens = set()
    for _ in range(20):
        params = {"feed": "indicative", "expiration_date": expiry.isoformat(), "limit": 1000}
        if page_token:
            params["page_token"] = page_token
        url = f"https://data.alpaca.markets/v1beta1/options/snapshots/{symbol}?{urlencode(params)}"
        request = Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        try:
            with opener(request, timeout=10) as response:
                body = response.read(5_000_001)
            if len(body) > 5_000_000:
                raise DataUnavailable("Alpaca returned an oversized page.")
            data = json.loads(body)
        except HTTPError as exc:
            if exc.code == 429:
                raise RateLimited("Alpaca rate limit reached. Try again later.") from None
            if exc.code in (401, 403):
                raise DataUnavailable("Alpaca credentials or indicative-feed access were rejected.") from None
            raise DataUnavailable(f"Alpaca returned HTTP {exc.code}.") from None
        except (URLError, TimeoutError, json.JSONDecodeError, UnicodeError):
            raise DataUnavailable("Alpaca's indicative feed could not be read.") from None
        if not isinstance(data, dict) or not isinstance(data.get("snapshots"), dict):
            raise DataUnavailable("Alpaca returned an invalid snapshot page.")
        for contract, snapshot in data["snapshots"].items():
            match = _OCC.fullmatch(contract)
            if (not match or match.group(1) != symbol
                    or match.group(2) != expiry.strftime("%y%m%d")
                    or contract in seen or not isinstance(snapshot, dict)):
                raise DataUnavailable("Alpaca returned inconsistent or duplicate contracts.")
            seen.add(contract)
            quote = snapshot.get("latestQuote") or {}
            if not isinstance(quote, dict):
                raise DataUnavailable("Alpaca returned an invalid quote.")
            def number(value):
                return value if type(value) in (int, float) and math.isfinite(value) else None
            rows.append({
                "contract": contract, "kind": match.group(3),
                "strike": int(match.group(4)) / 1000,
                "bid": number(quote.get("bp")), "ask": number(quote.get("ap")),
                "bid_size": number(quote.get("bs")), "ask_size": number(quote.get("as")),
                "quote_asof": quote.get("t") if isinstance(quote.get("t"), str) else None,
            })
        page_token = data.get("next_page_token")
        if not page_token:
            break
        if not isinstance(page_token, str) or page_token in tokens:
            raise DataUnavailable("Alpaca pagination was inconsistent.")
        tokens.add(page_token)
    else:
        raise DataUnavailable("Alpaca pagination limit reached; the chain may be incomplete.")
    if not rows:
        raise DataUnavailable("Alpaca returned no snapshots for this symbol and expiration.")
    rows.sort(key=lambda row: (row["strike"], row["kind"], row["contract"]))
    return {"status": "ok", "source": "Alpaca indicative", "symbol": symbol,
            "expiry": expiry.isoformat(), "contracts": rows,
            "message": "Indicative research data. Quotes are modified and are not executable OPRA quotes."}
