import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

TABLES = ["btc", "eth", "sol", "xrp", "doge", "zec", "bnb", "hype", "near"]
LEVELS = [0.96, 0.97, 0.98, 0.99]
PAIRS = [
    ("yes_volatility", "max_drawdown"),
    ("yes_volatility", "distance_from_strike"),
    ("yes_volatility", "time_to_expiry"),
    ("max_drawdown", "distance_from_strike"),
    ("max_drawdown", "time_to_expiry"),
    ("distance_from_strike", "time_to_expiry"),
]

def load_data(db_path):
    path = Path(db_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    frames = []
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=60) as con:
        present = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in TABLES:
            if table in present:
                f = pd.read_sql_query(
                    f'SELECT ticker,timestamp,yes_ask,no_ask,coin_price FROM "{table}" '
                    'WHERE ticker IS NOT NULL', con)
                f["asset"] = table.upper()
                frames.append(f)
    if not frames:
        raise ValueError("No supported legacy tables found.")
    d = pd.concat(frames, ignore_index=True)
    # The database mixes "...+00:00" and offset-free UTC strings. Without format="ISO8601" pandas locks on
    # to the first format it sees and silently turns every other row into NaT.
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, errors="coerce", format="ISO8601")
    for c in ["yes_ask", "no_ask", "coin_price"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["ticker", "timestamp", "yes_ask", "no_ask", "coin_price"])
    d = d[d.yes_ask.between(0, 1) & d.no_ask.between(0, 1) & (d.coin_price > 0)]
    return d.drop_duplicates(["ticker", "timestamp", "yes_ask", "no_ask", "coin_price"]).sort_values(
        ["ticker", "timestamp"]).reset_index(drop=True)

def load_metadata(path):
    m = pd.read_csv(path)
    required = ["ticker", "asset", "strike_price", "expiration_time",
                "settlement_price", "outcome_yes"]
    missing = [c for c in required if c not in m]
    if missing:
        raise ValueError(f"Metadata missing columns: {missing}")
    m = m[required].copy()
    m["ticker"] = m.ticker.astype(str)
    m["expiration_time"] = pd.to_datetime(m.expiration_time, utc=True, errors="coerce")
    for c in ["strike_price", "settlement_price", "outcome_yes"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    if m.ticker.duplicated().any() or m[required[2:]].isna().any().any():
        raise ValueError("Metadata must have one complete row per ticker.")
    if not m.outcome_yes.isin([0, 1]).all() or (m.strike_price <= 0).any():
        raise ValueError("outcome_yes must be 0/1 and strike_price must be positive.")
    return m

def sequence(group, t, seconds):
    start = t - pd.Timedelta(seconds=seconds)
    h = group[(group.timestamp > start) & (group.timestamp <= t)]
    if h.empty:
        return None
    h = h.set_index("timestamp")[["yes_ask", "no_ask", "coin_price"]].sort_index()
    h = h.resample("1s").last().interpolate(method="time").ffill().bfill()
    ix = pd.date_range(start + pd.Timedelta(seconds=1), t, freq="1s")
    h = h.reindex(ix).interpolate(method="time").ffill().bfill()
    if len(h) != seconds or h.isna().any().any():
        return None
    a = h.to_numpy(np.float32)
    cr = np.diff(np.log(np.maximum(a[:, 2], 1e-12)), prepend=np.log(max(a[0, 2], 1e-12)))
    yr = np.diff(a[:, 0], prepend=a[0, 0])
    nr = np.diff(a[:, 1], prepend=a[0, 1])
    return np.column_stack([a[:, 0], a[:, 1], cr, yr, nr]).astype(np.float32)

def build_samples(data, metadata, tolerance=0.01):
    d = data.merge(metadata.drop(columns=["asset"]), on="ticker", how="inner")
    if d.empty:
        raise ValueError("No ticker overlap. Populate metadata with exact SQLite tickers.")
    rows, cnn, lstm = [], [], []
    for ticker, g in d.groupby("ticker", sort=False):
        g = g.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        m = g.iloc[0]
        for level in LEVELS:
            c = g[(g.yes_ask - level).abs().le(tolerance) & (g.timestamp < m.expiration_time)]
            if c.empty:
                continue
            r = c.iloc[0]
            s300, s60 = sequence(g, r.timestamp, 300), sequence(g, r.timestamp, 60)
            if s300 is None or s60 is None:
                continue
            past = g[(g.timestamp > r.timestamp - pd.Timedelta(seconds=60)) &
                     (g.timestamp <= r.timestamp)].sort_values("timestamp")
            if len(past) < 2:
                continue
            y = past.yes_ask.to_numpy(float)
            dd = (y - np.maximum.accumulate(y)) / np.maximum(np.maximum.accumulate(y), 1e-9)
            rows.append({
                "ticker": ticker, "asset": str(m.asset).upper(), "entry_level": level,
                "entry_time": r.timestamp, "yes_volatility": float(np.std(np.diff(y), ddof=1)),
                "max_drawdown": float(abs(dd.min())), 
                "distance_from_strike": float((r.coin_price - m.strike_price) / m.strike_price),
                "time_to_expiry": float((m.expiration_time-r.timestamp).total_seconds()),
                "entry_yes_ask": float(r.yes_ask), "entry_no_ask": float(r.no_ask),
                "entry_coin_price": float(r.coin_price), "settlement_price": float(m.settlement_price),
                "outcome_yes": int(m.outcome_yes)
            })
            cnn.append(s300); lstm.append(s60)
    f = pd.DataFrame(rows)
    if f.empty:
        raise ValueError("No samples: each market needs 300 seconds of history before a threshold touch.")
    return f, {"cnn": np.stack(cnn), "lstm": np.stack(lstm)}

def split_markets(frame):
    times = frame.groupby("ticker").entry_time.min().sort_values()
    ids = list(times.index)
    if len(ids) < 10:
        raise ValueError(f"Only {len(ids)} usable markets; need at least 10 for grouped splits.")
    a, b = max(1, int(.70*len(ids))), max(2, int(.85*len(ids)))
    b = min(max(a+1, b), len(ids)-1)
    groups = [set(ids[:a]), set(ids[a:b]), set(ids[b:])]
    return [frame.index[frame.ticker.isin(g)].to_numpy() for g in groups]
