"""Compress raw quotes to one bar per second per contract (the last quote seen in that second).

    python extract_bars.py --db /path/to/kalshi_data.db [--tables btc eth] [--workers 4]

Each bar keeps the true timestamp of its last quote, so later steps can require quote time <= decision time.
Contracts are read one at a time through the (ticker, timestamp) index, so memory use stays small.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from fetch_outcomes import connect_ro
from modeling import load_metadata

SQL = ('SELECT MAX(timestamp) AS timestamp, yes_ask, no_ask, coin_price FROM "{}" WHERE ticker = ? '
       "AND yes_ask IS NOT NULL AND no_ask IS NOT NULL GROUP BY SUBSTR(timestamp, 1, 19)")


def extract_part(db, table, tickers, out):
    parts = []
    with connect_ro(db) as con:
        for t in tickers:
            d = pd.read_sql_query(SQL.format(table), con, params=(t,))
            if len(d):
                # ISO8601 handles both stored formats: with "+00:00" and without (both are UTC).
                d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, format="ISO8601")
                d.insert(0, "ticker", t)
                parts.append(d)
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    return out.name, sum(map(len, parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--metadata", default="market_metadata.csv")
    ap.add_argument("--out", default="model_results/bars")
    ap.add_argument("--tables", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(a.metadata).sort_values("expiration_time")
    jobs = []
    for asset, g in meta.groupby("asset"):
        table = asset.lower()
        if a.tables and table not in a.tables:
            continue
        for i in range(0, len(g), 100):
            f = out / f"{table}_{i // 100:03d}.parquet"
            if not f.exists():          # finished parts are kept, so an interrupted run can resume
                jobs.append((a.db, table, g.ticker.tolist()[i:i + 100], f))
    with ProcessPoolExecutor(a.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(extract_part, *j) for j in jobs]), 1):
            print(f"[{i}/{len(jobs)}]", *f.result(), flush=True)


if __name__ == "__main__":
    main()
