"""Sample DoltHub's public options history using bounded read-only SQL."""
from datetime import date, timedelta
import json
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen


ENDPOINT = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"
WATCHLIST = ("SPY", "QQQ", "AAPL", "MSFT", "NVDA")
STRESS_WEEKS = (date(2020, 3, 16), date(2022, 10, 10))


def query(sql):
    url = ENDPOINT + "?" + urlencode({"q": sql})
    with urlopen(url, timeout=15) as response:
        result = json.load(response)
    if result.get("query_execution_status") != "Success" or not isinstance(result.get("rows"), list):
        raise ValueError("DoltHub did not complete the SQL query.")
    return result["rows"]


def survey(fetch=query):
    symbols = ", ".join(f"'{symbol}'" for symbol in WATCHLIST)
    first = fetch("SELECT date FROM option_chain ORDER BY date ASC LIMIT 1")
    last = fetch("SELECT date FROM option_chain ORDER BY date DESC LIMIT 1")
    if not first or not last:
        raise ValueError("DoltHub supplied no coverage bounds.")
    latest = date.fromisoformat(last[0]["date"])
    sample_weeks = (*STRESS_WEEKS, latest - timedelta(days=6))
    samples = []
    for start in sample_weeks:
        end = start + timedelta(days=6)
        rows = fetch(f"""
            SELECT date, act_symbol, expiration, DATEDIFF(expiration, date) AS dte,
                   COUNT(*) AS quotes, COUNT(DISTINCT strike) AS strikes,
                   MIN(strike) AS min_strike, MAX(strike) AS max_strike,
                   SUM(CASE WHEN bid > 0 AND ask >= bid THEN 1 ELSE 0 END) AS positive_two_sided
            FROM option_chain
            WHERE date BETWEEN '{start}' AND '{end}' AND act_symbol IN ({symbols})
            GROUP BY date, act_symbol, expiration
            ORDER BY date, act_symbol, expiration
            LIMIT 1000
        """)
        samples.append({"start": str(start), "end": str(end), "returned_groups": len(rows),
                        "may_be_truncated": len(rows) == 1000, "groups": rows})
    return {"first_snapshot_date": first[0]["date"], "last_snapshot_date": last[0]["date"],
            "samples": samples, "source": ENDPOINT, "status": "UNTESTED",
            "limits": "Date-only coverage sample. Intraday execution and open interest are unavailable."}


def main():
    try:
        result = survey()
    except (URLError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "UNTESTED", "source": ENDPOINT, "error": str(exc)}))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
