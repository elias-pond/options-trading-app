"""Local HTTP interface for the v2 options scanner."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from datetime import date, datetime, time, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

from data.feeds import MarketDataError, is_trading_session
from data.futu import FutuMarketData
from data.tradier import TradierMarketData, connection_status

_HOST = "127.0.0.1"
_SOURCE = TradierMarketData.source
_ET = ZoneInfo("America/New_York")
_HTML = Path(__file__).with_suffix(".html")
_LOG = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _symbol(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z]{1,6}", value.strip().upper()):
        raise ValueError("Enter one U.S. stock or ETF symbol, such as AAPL.")
    return value.strip().upper()


def _number(payload: dict, key: str, *, minimum: float) -> float:
    value = payload.get(key)
    if type(value) not in (int, float):
        raise ValueError(f"Enter a numeric {key} value.")
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(f"Enter a finite {key} value.") from None
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"Enter a finite {key} value of at least {minimum:g}.")
    return value


def _listed_expirations(expirations: list[date], asof: datetime) -> dict:
    local_asof = asof.astimezone(_ET)
    future = sorted({
        expiry for expiry in expirations
        if datetime.combine(expiry, time(16), _ET) > local_asof
    })
    if not future:
        raise ValueError("The provider returned no upcoming expirations for this symbol.")

    weekly = None
    for expiry in future:
        days = (expiry - local_asof.date()).days
        if days == 0:
            continue
        if days > 7:
            break
        weekday = expiry.weekday()
        if weekday == 4:
            weekly = expiry
            break
        if weekday == 3:
            friday = expiry + timedelta(days=1)
            if is_trading_session(friday) is False:
                weekly = expiry
                break
    return {
        "expirations": [expiry.isoformat() for expiry in future],
        "default_expiry": weekly.isoformat() if weekly else None,
    }


def _scan(provider, payload: dict, asof: datetime, *, clock=_now, diagnostics=True) -> dict:
    # Delaying model imports lets the workbench report provider setup problems
    # independently of whether the numerical dependencies have been installed.
    from engine import scan

    result = scan(provider, asof=asof, clock=clock, **payload).to_dict()
    if diagnostics and result["error_code"] == "LIVE_DATA_UNAVAILABLE" and isinstance(provider, FutuMarketData):
        diagnostics = provider.coverage(payload["symbol"], payload["expiry"], payload["kind"])
        result["warnings"] = [*result["warnings"], *diagnostics]
    return result


def _scan_input(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Send the scan settings as a JSON object.")
    symbol = _symbol(payload.get("symbol"))
    try:
        raw_expiry = payload["expiry"]
        expiry = date.fromisoformat(raw_expiry)
        if expiry.isoformat() != raw_expiry:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("Choose a listed expiration date.") from None
    kind = payload.get("kind")
    if kind not in ("P", "C"):
        raise ValueError("Choose a cash-secured put or a covered call.")
    nav = _number(payload, "nav", minimum=0.01)
    cash = _number(payload, "cash", minimum=0.0)
    shares = _number(payload, "shares", minimum=0.0)
    if not shares.is_integer():
        raise ValueError("Enter a whole number of shares.")
    return dict(symbol=symbol, expiry=expiry, kind=kind, nav=nav, cash=cash, shares=shares)


def _batch_input(payload: object) -> tuple[list[str], dict]:
    if not isinstance(payload, dict):
        raise ValueError("Send the scan settings as a JSON object.")
    values = payload.get("symbols")
    if not isinstance(values, list) or not 1 <= len(values) <= 10:
        raise ValueError("Enter 1 to 10 ticker symbols.")
    symbols = [_symbol(value) for value in values]
    if len(set(symbols)) != len(symbols):
        raise ValueError("Enter each ticker only once.")
    settings = _scan_input({**payload, "symbol": symbols[0]})
    if len(symbols) > 1 and settings["kind"] != "P":
        raise ValueError("Covered-call scans require one ticker and its unencumbered shares.")
    del settings["symbol"]
    return symbols, settings


def create_server(port: int = 8766, *, provider_factory=TradierMarketData, clock=_now,
                  run_scan=None, check_connection=connection_status, run_prototype=None):
    """Create a loopback-only server with injectable data and valuation time."""
    html = _HTML.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            _LOG.debug(format, *args)

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", (
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
            ))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: HTTPStatus, payload: dict) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _error(self, status: HTTPStatus, code: str, message: str) -> None:
            self._json(status, {"status": "error", "code": code, "message": message, "source": _SOURCE})

        def _local_request(self) -> bool:
            authority = f"{_HOST}:{self.server.server_port}"
            origin = self.headers.get("Origin")
            if (self.headers.get("Host") != authority
                    or origin not in (None, f"http://{authority}")
                    or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                self._error(HTTPStatus.FORBIDDEN, "LOCAL_ORIGIN_REQUIRED", "Use the workbench loopback address.")
                return False
            return True

        def do_GET(self) -> None:
            if not self._local_request():
                return
            url = urlsplit(self.path)
            if url.path == "/":
                self._send(HTTPStatus.OK, html, "text/html; charset=utf-8")
                return
            if url.path == "/api/connection":
                result = check_connection()
                code = HTTPStatus.OK if result["status"] == "ok" else HTTPStatus.SERVICE_UNAVAILABLE
                self._json(code, result)
                return
            if url.path == "/api/indicative":
                from data.alpaca import indicative_chain

                try:
                    values = parse_qs(url.query, max_num_fields=8)
                    symbol = _symbol(values.get("symbol", [None])[0])
                    expiry = date.fromisoformat(values.get("expiry", [""])[0])
                    result = indicative_chain(symbol, expiry)
                except MarketDataError as exc:
                    self._json(HTTPStatus.SERVICE_UNAVAILABLE, {
                        "status": "error", "source": "Alpaca indicative", "message": str(exc),
                    })
                except ValueError:
                    self._json(HTTPStatus.BAD_REQUEST, {
                        "status": "error", "source": "Alpaca indicative", "message": "Enter a valid symbol and date.",
                    })
                else:
                    self._json(HTTPStatus.OK, result)
                return
            if url.path != "/api/expirations":
                self._error(HTTPStatus.NOT_FOUND, "NOT_FOUND", "This workbench route does not exist.")
                return
            try:
                values = parse_qs(url.query, max_num_fields=8)
                symbol = _symbol(values.get("symbol", [None])[0])
                provider = provider_factory()
                dates = _listed_expirations(provider.expirations(symbol), clock())
            except MarketDataError as exc:
                self._error(HTTPStatus.SERVICE_UNAVAILABLE, getattr(exc, "code", "LIVE_DATA_UNAVAILABLE"),
                            getattr(exc, "public_message", None) or "Market data is unavailable.")
            except ValueError as exc:
                self._error(HTTPStatus.BAD_REQUEST, "EXPIRATIONS_UNAVAILABLE", str(exc))
            else:
                self._json(HTTPStatus.OK, {"status": "ok", "symbol": symbol, "source": getattr(provider, "source", _SOURCE), **dates})

        def do_POST(self) -> None:
            if not self._local_request():
                return
            if self.path not in ("/api/scan", "/api/scans", "/api/sandbox", "/api/prototype", "/api/prototypes"):
                self._error(HTTPStatus.NOT_FOUND, "NOT_FOUND", "This workbench route does not exist.")
                return
            if self.headers.get_content_type() != "application/json":
                self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "JSON_REQUIRED", "Send JSON scan settings.")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Scan settings must be a JSON body under 4 KiB.")
                self.connection.settimeout(5)
                try:
                    payload = json.loads(self.rfile.read(size))
                except (UnicodeError, ValueError, TimeoutError):
                    raise ValueError("Could not read the JSON scan settings.") from None
                if self.path == "/api/sandbox":
                    from strategy.sandbox import preview

                    symbols, settings = _batch_input(payload)
                    self._json(HTTPStatus.OK, preview(symbols, **settings))
                    return
                if self.path == "/api/prototypes":
                    symbols, settings = _batch_input(payload)
                    results = []
                    for symbol in symbols:
                        try:
                            result = self._run_prototype({"symbol": symbol, **settings})
                        except MarketDataError as exc:
                            result = {"status": "error", "source": _SOURCE,
                                      "message": getattr(exc, "public_message", None) or "Market data is unavailable.",
                                      "error_code": getattr(exc, "code", "LIVE_DATA_UNAVAILABLE")}
                        results.append({**result, "symbol": symbol})
                    failed = sum(result["status"] == "error" for result in results)
                    status = "error" if failed == len(results) else "partial" if failed else "research"
                    self._json(HTTPStatus.OK, {"status": status, "results": results})
                    return
                if self.path == "/api/prototype":
                    result = self._run_prototype(_scan_input(payload))
                    status = HTTPStatus.SERVICE_UNAVAILABLE if result["status"] == "error" else HTTPStatus.OK
                    self._json(status, result)
                    return
                if self.path == "/api/scans":
                    symbols, settings = _batch_input(payload)
                    self._json(HTTPStatus.OK, self._batch_scan(symbols, settings))
                    return
                result = self._run_scan(_scan_input(payload))
                status = HTTPStatus.SERVICE_UNAVAILABLE if result["status"] == "error" else HTTPStatus.OK
                self._json(status, result)
            except MarketDataError as exc:
                self._error(HTTPStatus.SERVICE_UNAVAILABLE, getattr(exc, "code", "LIVE_DATA_UNAVAILABLE"),
                            getattr(exc, "public_message", None) or "Market data is unavailable.")
            except ImportError:
                self._error(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    "MODEL_DEPENDENCIES_UNAVAILABLE",
                    "Install the model dependencies with python -m pip install -r requirements-v2.txt.",
                )
            except ValueError as exc:
                self._error(HTTPStatus.BAD_REQUEST, "INVALID_SCAN_REQUEST", str(exc))

        def _run_scan(self, settings: dict, *, diagnostics=True) -> dict:
            provider = provider_factory()
            asof = clock()
            if run_scan is not None:
                return run_scan(provider, settings, asof)
            if isinstance(provider, TradierMarketData):
                from data.enriched import EnrichedMarketData
                provider = EnrichedMarketData(primary=provider)
            return _scan(provider, settings, asof, clock=clock, diagnostics=diagnostics)

        def _run_prototype(self, settings: dict) -> dict:
            provider = provider_factory()
            asof = clock()
            if run_prototype is not None:
                return run_prototype(provider, settings, asof)
            from strategy.prototype import scan
            return scan(provider, asof=asof, clock=clock, **settings)

        def _batch_scan(self, symbols: list[str], settings: dict) -> dict:
            results = []
            for symbol in symbols:
                try:
                    result = self._run_scan({"symbol": symbol, **settings}, diagnostics=False)
                except MarketDataError as exc:
                    result = {
                        "status": "error", "source": _SOURCE,
                        "error_code": getattr(exc, "code", "LIVE_DATA_UNAVAILABLE"),
                        "message": getattr(exc, "public_message", None) or "Market data is unavailable.",
                    }
                results.append({**result, "symbol": symbol})
            failed = sum(result["status"] == "error" for result in results)
            status = "error" if failed == len(results) else "partial" if failed else "ok"
            return {"status": status, "results": results}

    return ThreadingHTTPServer((_HOST, port), Handler)


def main() -> None:
    """Start the v2 workbench on this computer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766, help="Loopback port (default: 8766)")
    args = parser.parse_args()
    with create_server(args.port) as server:
        print(f"Optionism.ai is listening at http://{_HOST}:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
