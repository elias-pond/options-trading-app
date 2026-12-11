"""Loopback-only options research HTTP entry point."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, Timer
import webbrowser

from ranker_demo import DEMO_NOW, DemoFeed
from ranker_engine import ET, review_position, scan
from ranker_types import FeedUnavailable, ticker


ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "dashboard"
ROUTES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/styles.css": ("styles.css", "text/css")}
SCAN_LOCK = Lock()
LOG = logging.getLogger(__name__)


def _read_tradier_token():
    path = ROOT / ".env"
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        raise FeedUnavailable("Open the local .env file and set TRADIER_TOKEN.") from None
    values = [value.strip() for line in lines for key, delimiter, value in [line.partition("=")]
              if delimiter and key.strip() == "TRADIER_TOKEN"]
    if len(values) != 1:
        raise FeedUnavailable("Use a single TRADIER_TOKEN line in the local .env file.")
    token = values[0]
    if len(token) >= 2 and token[0] in "\"'" and token[-1] == token[0]:
        token = token[1:-1]
    if not token or not all(33 <= ord(character) <= 126 for character in token):
        raise FeedUnavailable("Set TRADIER_TOKEN to your Tradier key in the local .env file.")
    return token


def _history_audit(feed, request, *, clock):
    from ranker_data.stock_history import audit_history

    symbol = ticker(str(request.get("symbol", "")))
    path = ROOT / "data" / ".cache" / "history" / f"{symbol}.csv"
    return audit_history(feed.provider, symbol, clock(), stooq_csv=path if path.is_file() else None).report()


ANALYSIS = {"/api/scan": scan, "/api/position": review_position, "/api/history-audit": _history_audit}


@lru_cache(maxsize=1)
def _provider_for(token):
    from ranker_data.tradier import TradierFeed

    return TradierFeed(token)


def _record_chain(chain):
    directory = ROOT / "data" / ".cache" / "tradier"
    temporary = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, prefix="chain-",
                                suffix=".tmp", delete=False) as capture:
            temporary = Path(capture.name)
            json.dump(asdict(chain), capture, default=lambda value: value.isoformat(), allow_nan=False)
        temporary.replace(temporary.with_suffix(".json"))
    except OSError:
        raise FeedUnavailable("The local Tradier chain capture could not be saved.") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class LiveFeed:
    def __init__(self):
        self.provider = _provider_for(_read_tradier_token())
        self.environment = self.provider.credentials()

    def fetch(self, symbol, start, end):
        chain = self.provider.fetch(symbol, start, end)
        _record_chain(chain)
        path = ROOT / "data" / ".cache" / "events.json"
        if not path.is_file():
            return chain
        from ranker_signals.calendar import calendar_at, load_calendar

        try:
            result = calendar_at(load_calendar(path), symbol, chain.observed_at,
                                 chain.observed_at.astimezone(ET).date(), end)
        except (OSError, ValueError, TypeError, KeyError):
            return replace(chain, warnings=(*chain.warnings, "Local event calendar could not be read."))
        # Keep available event evidence even if one type has incomplete coverage.
        return replace(chain, events=result.events, warnings=(*chain.warnings, *result.warnings))

    def history(self, symbol, asof):
        fallback = ROOT / "data" / ".cache" / "history" / f"{ticker(symbol)}.csv"
        if fallback.is_file():
            from ranker_data.stock_history import audit_history

            return audit_history(self.provider, symbol, asof, stooq_csv=fallback).bars
        return self.provider.history(symbol, asof)


class Handler(BaseHTTPRequestHandler):
    def _reply(self, status, payload, content_type):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status, payload):
        self._reply(status, json.dumps(payload, allow_nan=False).encode(), "application/json")

    def _allowed(self):
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return (host in allowed and origin in (None, f"http://{host}")
                and self.headers.get("Sec-Fetch-Site") != "cross-site")

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def do_GET(self):
        if not self._allowed():
            return self._json(403, {"error": "Open the dashboard at its local address."})
        if self.path not in ROUTES:
            return self._json(404, {"error": "Unknown route."})
        filename, mime = ROUTES[self.path]
        self._reply(200, (DASHBOARD / filename).read_bytes(), mime)

    def do_POST(self):
        if not self._allowed():
            return self._json(403, {"error": "Open the dashboard at its local address."})
        if self.path not in ANALYSIS:
            return self._json(404, {"error": "Unknown route."})
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"error": "Request must be JSON."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 16384:
                raise ValueError("Request is empty or too large.")
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError("Request must be a JSON object.")
        except (ValueError, OSError):
            return self._json(400, {"error": "Invalid request."})

        if not SCAN_LOCK.acquire(blocking=False):
            return self._json(409, {"error": "A scan is already running."})
        try:
            if request.get("demo") is True and self.path != "/api/history-audit":
                feed = DemoFeed()
                clock = lambda: DEMO_NOW
            else:
                feed = LiveFeed()
                clock = lambda: datetime.now(timezone.utc)
            result = ANALYSIS[self.path](feed, request, clock=clock)
            if isinstance(feed, LiveFeed):
                result["environment"] = feed.environment
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except FeedUnavailable as exc:
            return self._json(503, {"error": str(exc)})
        except Exception:
            LOG.exception("Research request failed")
            return self._json(500, {"error": "The local request failed. See the dashboard window for details."})
        finally:
            SCAN_LOCK.release()
        self._json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Options Selling Ranker · {url}", flush=True)
        if args.open:
            Timer(.3, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
