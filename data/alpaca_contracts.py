"""Read-only Alpaca paper contract metadata for deliverable verification."""
from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from data.feeds import DataUnavailable


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(request, timeout):
    return build_opener(_NoRedirect()).open(request, timeout=timeout)


def _equals_100(value):
    try:
        return Decimal(str(value)) == Decimal(100)
    except (InvalidOperation, ValueError):
        return False


def standard_deliverables(symbol: str, expiry: date, *, opener=_open) -> dict[str, bool | None]:
    """Map contract symbols to verified standard deliverable status.

    Unknown or malformed deliverables are represented by None. The query uses
    paper account credentials and never accesses accounts, positions or orders.
    """
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z]{1,6}", symbol):
        raise ValueError("Enter a valid U.S. symbol.")
    if type(expiry) is not date:
        raise ValueError("Enter a valid expiration.")
    key = os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise DataUnavailable("Alpaca paper credentials are unavailable.")
    records = {}
    page_token = None
    seen_tokens = set()
    for _ in range(20):
        params = {"underlying_symbols": symbol, "expiration_date": expiry.isoformat(),
                  "show_deliverables": "true", "limit": 1000}
        if page_token:
            params["page_token"] = page_token
        request = Request("https://paper-api.alpaca.markets/v2/options/contracts?" + urlencode(params),
                          headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
                                   "Accept": "application/json"})
        try:
            with opener(request, timeout=10) as response:
                body = response.read(5_000_001)
            if len(body) > 5_000_000:
                raise DataUnavailable("Alpaca returned an oversized contract response.")
            payload = json.loads(body)
        except HTTPError as error:
            raise DataUnavailable(f"Alpaca contract lookup returned HTTP {error.code}.") from None
        except (URLError, TimeoutError, OSError, ValueError, UnicodeError):
            raise DataUnavailable("Alpaca contract lookup is unavailable.") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("option_contracts"), list):
            raise DataUnavailable("Alpaca returned an invalid contract response.")
        for contract in payload["option_contracts"]:
            if not isinstance(contract, dict):
                raise DataUnavailable("Alpaca returned invalid contract metadata.")
            option = contract.get("symbol")
            if (not isinstance(option, str) or option in records
                    or contract.get("underlying_symbol") != symbol
                    or contract.get("expiration_date") != expiry.isoformat()):
                raise DataUnavailable("Alpaca returned inconsistent contract metadata.")
            deliverables = contract.get("deliverables")
            if not isinstance(deliverables, list) or not deliverables or any(not isinstance(d, dict) for d in deliverables):
                records[option] = None
                continue
            if len(deliverables) != 1:
                records[option] = False
                continue
            delivery = deliverables[0]
            required = ("type", "symbol", "amount", "delayed_settlement", "asset_id")
            if any(field not in delivery for field in required) or not contract.get("underlying_asset_id"):
                records[option] = None
                continue
            records[option] = (delivery["type"] == "equity" and delivery["symbol"] == symbol
                               and _equals_100(delivery["amount"]) and _equals_100(contract.get("multiplier"))
                               and delivery["delayed_settlement"] is False
                               and delivery["asset_id"] == contract["underlying_asset_id"])
        page_token = payload.get("next_page_token")
        if not page_token:
            return records
        if not isinstance(page_token, str) or page_token in seen_tokens:
            raise DataUnavailable("Alpaca contract pagination was inconsistent.")
        seen_tokens.add(page_token)
    raise DataUnavailable("Alpaca contract pagination limit reached.")
