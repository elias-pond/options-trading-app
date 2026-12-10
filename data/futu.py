"""Read-only OpenD expiration lookup and quote qualification."""
from datetime import date
import re
import socket

from data.feeds import DataUnavailable, MarketDataError

_SOURCE = "Futu / Moomoo OpenD"
_ADDRESS = ("127.0.0.1", 11111)


def connection_status() -> dict:
    """Check the local quote session without inferring market-data rights."""
    try:
        import futu
    except ImportError:
        return _connection_error("OPEND_SDK_MISSING", "Futu SDK unavailable. Install requirements-futu.txt.")
    try:
        with socket.create_connection(_ADDRESS, timeout=1):
            pass
    except OSError:
        return _connection_error("OPEND_UNREACHABLE", "Start OpenD on this computer at 127.0.0.1:11111.")
    try:
        context = futu.OpenQuoteContext(host=_ADDRESS[0], port=_ADDRESS[1])
        try:
            result, state = context.get_global_state()
        finally:
            context.close()
    except Exception:
        return _connection_error("OPEND_QUOTE_SESSION_UNAVAILABLE", "Could not read the OpenD quote session.")
    if result != futu.RET_OK or not isinstance(state, dict):
        return _connection_error("OPEND_QUOTE_SESSION_UNAVAILABLE", "Could not read the OpenD quote session.")
    if state.get("qot_logined") is not True:
        return _connection_error("OPEND_SIGN_IN_REQUIRED", "Sign in privately in the OpenD app.")
    return {
        "status": "ok",
        "message": "Connected to the OpenD quote server. Live quote rights remain unverified.",
        "source": _SOURCE,
    }


def _connection_error(code: str, message: str) -> dict:
    return {"status": "error", "code": code, "message": message, "source": _SOURCE}


class FutuUnavailable(DataUnavailable):
    """OpenD setup or qualification failure with a user-facing explanation."""

    def __init__(self, message: str, *, code: str = "OPEND_DATA_UNAVAILABLE"):
        super().__init__(message)
        self.code = code

    @property
    def public_message(self) -> str:
        return str(self)


class FutuMarketData:
    """Access local OpenD using its quote context.

    Live ranking remains unavailable until quote coverage, clocks and contract
    deliverables can be verified independently.
    """

    source = _SOURCE

    def __init__(self, sdk=None):
        self._injected_sdk = sdk is not None
        if sdk is None:
            try:
                import futu as sdk
            except ImportError as exc:
                raise FutuUnavailable(
                    "Futu SDK unavailable. Install requirements-futu.txt."
                ) from exc
        self.sdk = sdk

    def expirations(self, symbol: str) -> list[date]:
        """Return dates listed by the provider without asserting live rights."""
        symbol = symbol.strip().upper()
        if not re.fullmatch(r"[A-Z]{1,6}", symbol):
            raise ValueError("Enter a valid US equity ticker.")
        context = None
        try:
            if not self._injected_sdk:
                with socket.create_connection(_ADDRESS, timeout=1):
                    pass
            context = self.sdk.OpenQuoteContext(host=_ADDRESS[0], port=_ADDRESS[1])
            status, state = context.get_global_state()
            if status != self.sdk.RET_OK or not isinstance(state, dict) or state.get("qot_logined") is not True:
                raise FutuUnavailable("OpenD quote server is unavailable or not signed in.")
            status, rows = context.get_option_expiration_date("US." + symbol)
            if status != self.sdk.RET_OK:
                detail = rows.casefold() if isinstance(rows, str) else ""
                if any(term in detail for term in ("no permission", "no authority", "not entitled",
                                                     "permission denied", "no quote right")):
                    raise FutuUnavailable(
                        "OpenD reports insufficient permission for this request. Check U.S. options quote rights.",
                        code="OPEND_PERMISSION_DENIED",
                    )
                raise FutuUnavailable(
                    "OpenD could not retrieve listed expirations. Check the symbol and quote session.",
                    code="OPEND_EXPIRATIONS_UNAVAILABLE",
                )
            if not hasattr(rows, "to_dict"):
                raise FutuUnavailable(
                    "OpenD returned an invalid expiration response.",
                    code="OPEND_INVALID_RESPONSE",
                )
            dates = []
            for row in rows.to_dict("records"):
                raw = row.get("strike_time")
                try:
                    dates.append(date.fromisoformat(str(raw)))
                except ValueError:
                    continue
            if not dates:
                raise FutuUnavailable("OpenD returned no listed expirations.")
            return sorted(set(dates))
        except MarketDataError:
            raise
        except Exception as exc:
            raise FutuUnavailable(
                "OpenD could not be reached at 127.0.0.1:11111. Open it and sign in on this computer."
            ) from exc
        finally:
            if context is not None:
                context.close()

    def chain(self, symbol: str, expiry: date):
        """Reject live ranking until the provider's data has been qualified."""
        raise FutuUnavailable(
            "Live Futu option quote coverage, timestamps and contract deliverables "
            "have not yet been verified. Ranking is unavailable."
        )

    def coverage(self, symbol: str, expiry: date, kind: str) -> tuple[str, ...]:
        """Return bounded quote-only diagnostics for near-term contracts."""
        from futu_probe import probe

        try:
            report = probe({
                "symbols": [symbol],
                "expiry": expiry.isoformat(),
                "portfolio": {"position": kind == "C"},
            })
        except ValueError as exc:
            return (str(exc),)
        return tuple(f"{key.title()}: {report[key]}" for key in ("session", "stock", "option"))
