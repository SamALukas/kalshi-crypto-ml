"""Build market_metadata.csv from Kalshi's public, read-only market data API.

    python fetch_outcomes.py --db /path/to/kalshi_data.db

For every contract in the database this saves the official strike, close time, settlement value and
YES/NO result. No account, API key or order access is used. The database is opened read-only.
"""
import argparse
import json
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from modeling import TABLES

API = "https://api.elections.kalshi.com/trade-api/v2"
MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
TICKER_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})(\d{2})(\d{2})(?=-|$)")
COLUMNS = ["ticker", "asset", "strike_price", "expiration_time", "settlement_price", "outcome_yes"]


def connect_ro(db_path):
    return sqlite3.connect(Path(db_path).expanduser().resolve().as_uri() + "?mode=ro", uri=True, timeout=60)


def list_tickers(con, table):
    """Distinct tickers by hopping along the (ticker, timestamp) index instead of scanning the table."""
    q = (f'WITH RECURSIVE x(k) AS (SELECT MIN(ticker) FROM "{table}" UNION ALL '
         f'SELECT (SELECT MIN(ticker) FROM "{table}" WHERE ticker > k) FROM x WHERE k IS NOT NULL) '
         "SELECT k FROM x WHERE k IS NOT NULL")
    return [r[0] for r in con.execute(q)]


def ticker_close(ticker):
    """Close time encoded in the ticker (US Eastern), as a UTC timestamp. NaT if it does not parse."""
    m = TICKER_RE.search(str(ticker))
    if not m or m.group(2) not in MONTHS:
        return pd.NaT
    yy, mon, dd, hh, mm = m.groups()
    return pd.Timestamp(2000 + int(yy), MONTHS[mon], int(dd), int(hh), int(mm),
                        tz="America/New_York").tz_convert("UTC")


def get_json(path, params, tries=6):
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 ** i / 2)
    raise RuntimeError(f"Kalshi API did not answer: {url}")


def fetch_series(series, start, end):
    """All settled markets of one series closing in [start, end], from the live and archived endpoints."""
    out = {}
    for path, params in [
        ("markets", {"series_ticker": series, "status": "settled", "limit": 1000,
                     "min_close_ts": int(start.timestamp()), "max_close_ts": int(end.timestamp())}),
        ("historical/markets", {"series_ticker": series, "limit": 1000}),
    ]:
        cursor = None
        while True:
            page = get_json(path, {**params, **({"cursor": cursor} if cursor else {})})
            markets = page.get("markets") or []
            out.update({m["ticker"]: m for m in markets})
            cursor = page.get("cursor")
            # The archive is newest-first and has no date filter, so stop once it is older than we need.
            if not cursor or not markets or min(pd.Timestamp(m["close_time"]) for m in markets) < start:
                break
    return out


def to_row(m, asset):
    if m.get("result") not in ("yes", "no") or m.get("floor_strike") is None:
        return None
    return {"ticker": m["ticker"], "asset": asset, "strike_price": float(m["floor_strike"]),
            "expiration_time": m["close_time"], "settlement_price": m.get("expiration_value"),
            "outcome_yes": int(m["result"] == "yes")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default="market_metadata.csv")
    a = ap.parse_args()
    with connect_ro(a.db) as con:
        present = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        wanted = {t: list_tickers(con, t) for t in TABLES if t in present}

    def work(item):
        table, tickers = item
        closes = pd.Series([ticker_close(t) for t in tickers]).dropna()
        pad = pd.Timedelta(hours=1)
        got = fetch_series(tickers[0].split("-")[0], closes.min() - pad, closes.max() + pad)
        rows = [to_row(got[t], table.upper()) for t in tickers if t in got]
        return table, len(tickers), [r for r in rows if r]

    rows = []
    with ThreadPoolExecutor(3) as ex:
        for table, n, r in ex.map(work, [(t, k) for t, k in wanted.items() if k]):
            print(f"{table}: official result for {len(r):,} of {n:,} contracts")
            rows += r
    pd.DataFrame(rows, columns=COLUMNS).to_csv(a.out, index=False)
    print(f"Saved {len(rows):,} rows to {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
