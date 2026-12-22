import argparse
import asyncio
import json
import logging
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import websockets
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("DB_PATH", "").strip()
WS_URL = os.getenv("COINBASE_WS_URL", "wss://advanced-trade-ws.coinbase.com")
PRODUCTS = [
    item.strip()
    for item in os.getenv(
        "COINBASE_PRODUCTS", "BTC-USD,ETH-USD,SOL-USD,XRP-USD"
    ).split(",")
    if item.strip()
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("coinbase_research")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def connect_db():
    if not DB_PATH:
        raise SystemExit("Set DB_PATH in your .env file before running.")
    path = Path(DB_PATH).expanduser()
    if not path.exists():
        raise SystemExit(f"Database file does not exist: {path}")
    conn = sqlite3.connect(str(path), timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    with connect_db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS research_crypto_ticks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            product_id TEXT NOT NULL,
            event_time TEXT NOT NULL,
            received_at TEXT NOT NULL,
            price REAL,
            best_bid REAL,
            best_ask REAL,
            raw_json TEXT NOT NULL,
            UNIQUE(source, product_id, event_time, price, best_bid, best_ask)
        );

        CREATE INDEX IF NOT EXISTS idx_research_crypto_product_time
        ON research_crypto_ticks(product_id, event_time);

        CREATE TABLE IF NOT EXISTS research_collector_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_time TEXT NOT NULL,
            component TEXT NOT NULL,
            level TEXT NOT NULL,
            message TEXT NOT NULL
        );
        """)
    log.info("Research tables initialized. Existing tables were not modified.")


def log_event(level, message):
    try:
        with connect_db() as conn:
            conn.execute(
                """INSERT INTO research_collector_events
                   (event_time, component, level, message)
                   VALUES (?, 'coinbase', ?, ?)""",
                (utc_now(), level, message[:2000]),
            )
    except Exception:
        log.exception("Could not write collector event")


def to_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def save_ticker_message(message, received_at):
    inserted = 0
    message_timestamp = message.get("timestamp") or received_at

    for event in message.get("events") or []:
        for ticker in event.get("tickers") or []:
            product = ticker.get("product_id")
            if product not in PRODUCTS:
                continue

            event_time = ticker.get("time") or message_timestamp
            price = to_float(ticker.get("price"))
            bid = to_float(ticker.get("best_bid"))
            ask = to_float(ticker.get("best_ask"))

            raw = json.dumps(
                {
                    "channel": message.get("channel"),
                    "timestamp": message.get("timestamp"),
                    "sequence_num": message.get("sequence_num"),
                    "event": event,
                    "ticker": ticker,
                },
                separators=(",", ":"),
                sort_keys=True,
            )

            with connect_db() as conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO research_crypto_ticks
                    (source, product_id, event_time, received_at,
                     price, best_bid, best_ask, raw_json)
                    VALUES ('coinbase', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (product, event_time, received_at, price, bid, ask, raw),
                )
                inserted += cur.rowcount

    return inserted


async def collector_loop():
    backoff = 2

    while True:
        try:
            log.info("Connecting to Coinbase public market-data WebSocket.")
            async with websockets.connect(
                WS_URL,
                ping_interval=20,
                ping_timeout=20,
                close_timeout=10,
                max_size=2**22,
            ) as ws:
                await ws.send(json.dumps({
                    "type": "subscribe",
                    "channel": "ticker",
                    "product_ids": PRODUCTS,
                }))
                await ws.send(json.dumps({
                    "type": "subscribe",
                    "channel": "heartbeats",
                }))

                log.info("Subscribed to ticker updates for: %s", ", ".join(PRODUCTS))
                backoff = 2

                async for raw in ws:
                    received_at = utc_now()
                    try:
                        message = json.loads(raw)
                        if message.get("type") == "error":
                            detail = json.dumps(message)
                            log.warning("Coinbase reported an error: %s", detail)
                            log_event("WARNING", detail)
                            continue

                        if message.get("channel") == "ticker":
                            count = save_ticker_message(message, received_at)
                            if count:
                                log.info("Inserted %d new ticker observation(s).", count)

                    except Exception as exc:
                        log.exception("Could not process Coinbase message.")
                        log_event("ERROR", str(exc))

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Connection interrupted: %s. Reconnecting in %s seconds.", exc, backoff)
            log_event("WARNING", str(exc))
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


def show_status():
    with connect_db() as conn:
        for table, time_column in [
            ("research_crypto_ticks", "event_time"),
            ("research_collector_events", "event_time"),
        ]:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            newest = conn.execute(
                f"SELECT MAX({time_column}) FROM {table}"
            ).fetchone()[0]
            print(f"{table}: {count:,} rows | newest: {newest}")

        print("\nRows by Coinbase product:")
        rows = conn.execute("""
            SELECT product_id, COUNT(*), MAX(event_time)
            FROM research_crypto_ticks
            GROUP BY product_id
            ORDER BY product_id
        """).fetchall()
        for row in rows:
            print(f"{row[0]}: {row[1]:,} rows | newest: {row[2]}")

    print("\nExisting legacy tables were not modified.")


def main():
    parser = argparse.ArgumentParser(
        description="Read-only Coinbase cryptocurrency price collector"
    )
    parser.add_argument("command", choices=["init", "collect", "status"])
    command = parser.parse_args().command

    if command == "init":
        init_db()
    elif command == "status":
        show_status()
    elif command == "collect":
        init_db()
        try:
            asyncio.run(collector_loop())
        except KeyboardInterrupt:
            print("\nCollector stopped.")


if __name__ == "__main__":
    main()
