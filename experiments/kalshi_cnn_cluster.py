"""
Find recurring behaviour regimes in Kalshi yes_ask / no_ask price movement.

Three competing methods are run on identical windows and scored on a held-out
(later-in-time) slice of the data:

  features     hand-built per-window stats (volatility, drift, max up/down move ...) + KMeans
  autoencoder  1D conv autoencoder (learns window *shape*, no labels) + KMeans on its latent code
  cnn          1D CNN trained to predict next-move direction + KMeans on its embedding

Usage:
    python kalshi_cnn_cluster.py --db kalshi_data.db
    python kalshi_cnn_cluster.py --db kalshi_data.db --tables btc --method features
    python kalshi_cnn_cluster.py --db kalshi_data.db --tables btc --freq 10s 30s 1min --window 20 --horizon 4

From Python:
    from kalshi_cnn_cluster import train_and_cluster
    out = train_and_cluster("/path/to/kalshi_data.db", methods="all", freqs=["10s", "30s"])
"""
import argparse
import logging
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import f_oneway
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("kalshi_cnn_cluster")

REQUIRED_COLS = {"ticker", "timestamp", "yes_ask", "no_ask"}
FEATURES = ["yes_ask", "no_ask", "d_yes", "d_no", "ask_gap", "coin_ret"]   # CNN / autoencoder channels
HF_COLS = ["window_vol", "window_drift", "hf_max_up", "hf_max_down", "hf_range",
           "hf_active_frac", "hf_late_drift", "hf_gap", "hf_coin_move"]     # handcrafted (+ yes_ask level)
ALL_METHODS = ["features", "autoencoder", "cnn"]


# ======================================================================
# Data loading
# ======================================================================
def connect_ro(db_path: str) -> sqlite3.Connection:
    p = Path(db_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Database not found: {p}")
    return sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=30)


def discover_tables(conn, wanted=None) -> list:
    """Find tables containing the required columns (skips research_* tables etc.)."""
    names = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    found = []
    for t in names:
        cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')}
        if REQUIRED_COLS <= cols:
            found.append(t)
    if wanted:
        missing = set(wanted) - set(found)
        if missing:
            log.warning("Requested tables missing or lacking required columns: %s", missing)
        found = [t for t in found if t in wanted]
    return found


def read_raw_tables(db_path, tables=None) -> dict:
    """Read each coin table once (reused across every freq / method)."""
    raw = {}
    with connect_ro(db_path) as conn:
        tbls = discover_tables(conn, tables)
        log.info("Tables to use: %s", tbls)
        for t in tbls:
            df = pd.read_sql_query(
                f'SELECT ticker, timestamp, yes_ask, no_ask, coin_price FROM "{t}" '
                f'WHERE yes_ask IS NOT NULL AND no_ask IS NOT NULL', conn)
            if df.empty:
                log.warning("%s: empty, skipping", t)
                continue
            # Quotes may be stored in cents (1-99) or dollars (0-1): normalise to 0-1
            if df["yes_ask"].max() > 1.5:
                df[["yes_ask", "no_ask"]] /= 100.0
            raw[t] = df
    if not raw:
        raise RuntimeError("No usable tables found in the database.")
    return raw


def build_bar_frame(raw: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resample one ticker to fixed-size bars and compute movement features."""
    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
    for c in ["yes_ask", "no_ask", "coin_price"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=["timestamp", "yes_ask", "no_ask"])
    if raw.empty:
        return raw
    df = (raw.set_index("timestamp")[["yes_ask", "no_ask", "coin_price"]]
          .sort_index().resample(freq).last().ffill(limit=2).dropna(subset=["yes_ask", "no_ask"]))
    df["d_yes"] = df["yes_ask"].diff().fillna(0.0)
    df["d_no"] = df["no_ask"].diff().fillna(0.0)
    df["ask_gap"] = df["yes_ask"] + df["no_ask"] - 1.0          # ~ market spread / vig
    df["coin_ret"] = (df["coin_price"].pct_change() * 100.0).clip(-2, 2).fillna(0.0)
    return df


def make_windows(df, window, horizon, deadband, stride, meta, features, price_band):
    """Sliding windows within ONE ticker (never crosses ticker boundaries).
    Only windows whose ending yes_ask lies inside price_band are kept."""
    n = len(df)
    if n < window + horizon + 1:
        return None
    arr = df[features].to_numpy(np.float32)
    yes = df["yes_ask"].to_numpy(np.float32)
    starts = np.arange(0, n - window - horizon + 1, stride)
    end_idx = starts + window - 1
    keep = (yes[end_idx] >= price_band[0]) & (yes[end_idx] <= price_band[1])
    starts, end_idx = starts[keep], end_idx[keep]
    if len(starts) == 0:
        return None

    wins = sliding_window_view(arr, window, axis=0)[starts]                       # (N, F, W)
    yw = sliding_window_view(yes, window)[starts]                                 # (N, W)
    dw = sliding_window_view(df["d_yes"].to_numpy(np.float32), window)[starts]
    gw = sliding_window_view(df["ask_gap"].to_numpy(np.float32), window)[starts]
    cw = sliding_window_view(df["coin_ret"].to_numpy(np.float32), window)[starts]
    rel = yw - yw[:, :1]
    third = max(window // 3, 1)

    fut = yes[end_idx + horizon] - yes[end_idx]
    label = np.where(fut > deadband, 2, np.where(fut < -deadband, 0, 1)).astype(np.int64)
    return {
        "X": np.ascontiguousarray(wins),
        "y": label,
        "meta": pd.DataFrame({
            "table": meta[0], "ticker": meta[1],
            "end_time": df.index[end_idx],
            "yes_ask": yes[end_idx],
            "window_vol": dw.std(axis=1),                       # std of yes_ask bar-to-bar changes
            "window_drift": rel[:, -1],                         # net yes_ask change over window
            "hf_max_up": rel.max(axis=1),
            "hf_max_down": rel.min(axis=1),
            "hf_range": yw.max(axis=1) - yw.min(axis=1),
            "hf_active_frac": (np.abs(dw) > 1e-9).mean(axis=1),  # share of bars where price moved
            "hf_late_drift": yw[:, -1] - yw[:, -1 - third],      # momentum in last third of window
            "hf_gap": gw.mean(axis=1),
            "hf_coin_move": cw.sum(axis=1),
            "future_change": fut,
        }),
    }


def load_dataset(raw_tables, window, horizon, deadband, stride, max_windows_per_table,
                 min_rows, freq, features, price_band):
    chunks = []
    for t, raw_all in raw_tables.items():
        parts, bar_counts, too_few_rows = [], [], 0
        for tk, g in raw_all.groupby("ticker"):
            if len(g) < min_rows:
                too_few_rows += 1
                continue
            df = build_bar_frame(g, freq)
            bar_counts.append(len(df))
            w = make_windows(df, window, horizon, deadband, stride, (t, tk), features, price_band)
            if w is not None:
                parts.append(w)
        if not parts:
            log.warning(
                "%s @%s: no usable tickers | %d tickers, %d dropped for <%d raw rows, median bars/ticker = %s, "
                "need >= %d (window %d + horizon %d + 1). Lower --window/--horizon or use a finer --freq.",
                t, freq, raw_all["ticker"].nunique(), too_few_rows, min_rows,
                int(np.median(bar_counts)) if bar_counts else "n/a", window + horizon + 1, window, horizon)
            continue
        X = np.concatenate([p["X"] for p in parts])
        y = np.concatenate([p["y"] for p in parts])
        meta = pd.concat([p["meta"] for p in parts], ignore_index=True)
        if len(X) > max_windows_per_table:  # even subsample
            idx = np.linspace(0, len(X) - 1, max_windows_per_table).astype(int)
            X, y, meta = X[idx], y[idx], meta.iloc[idx].reset_index(drop=True)
        log.info("%s @%s: %d windows from %d tickers", t, freq, len(X), len(parts))
        chunks.append((X, y, meta))
    if not chunks:
        raise RuntimeError(f"No usable data at freq={freq}.")
    X = np.concatenate([c[0] for c in chunks])
    y = np.concatenate([c[1] for c in chunks])
    meta = pd.concat([c[2] for c in chunks], ignore_index=True)
    # Sort chronologically so "first 80% / last 20%" is a genuine out-of-time split
    order = np.argsort(meta["end_time"].values, kind="stable")
    return X[order], y[order], meta.iloc[order].reset_index(drop=True)


# ======================================================================
# Models
# ======================================================================
class MovementCNN(nn.Module):
    """Supervised: predicts down / flat / up. The 32-d layer before the head is the embedding."""
    def __init__(self, in_ch, emb_dim=32, n_classes=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.embed = nn.Sequential(nn.Dropout(0.25), nn.Linear(64, emb_dim), nn.ReLU())
        self.head = nn.Linear(emb_dim, n_classes)

    def embedding(self, x):
        return self.embed(self.conv(x))

    def forward(self, x):
        return self.head(self.embedding(x))


class ConvAutoencoder(nn.Module):
    """Unsupervised: compress each window to a small latent vector and rebuild it."""
    def __init__(self, in_ch, window, latent=16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(in_ch, 32, 5, padding=2, stride=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2, stride=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(256, latent),
        )
        self.dec_fc = nn.Sequential(nn.Linear(latent, 256), nn.ReLU())
        self.dec = nn.Sequential(
            nn.Upsample(size=window, mode="linear", align_corners=False),
            nn.Conv1d(64, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, in_ch, 5, padding=2),
        )

    def encode(self, x):
        return self.enc(x)

    def forward(self, x):
        return self.dec(self.dec_fc(self.enc(x)).view(-1, 64, 4))


def _standardize(X, split):
    mean = X[:split].mean(axis=(0, 2), keepdims=True)
    std = X[:split].std(axis=(0, 2), keepdims=True) + 1e-6
    return mean, std, torch.tensor(((X - mean) / std).astype(np.float32))


def train_cnn(X, y, split, epochs, batch_size, lr, device):
    mean, std, Xn = _standardize(X, split)
    yt = torch.tensor(y)
    counts = np.bincount(y[:split], minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), device=device)
    model = MovementCNN(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    loader = DataLoader(TensorDataset(Xn[:split], yt[:split]), batch_size=batch_size, shuffle=True)
    Xv, yv = Xn[split:].to(device), yt[split:].to(device)
    yv_np = y[split:]

    best, best_state, best_bal = float("inf"), None, float("nan")
    for ep in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            out = model(Xv)
            vl = loss_fn(out, yv).item()
            bal = balanced_accuracy_score(yv_np, out.argmax(1).cpu().numpy())
        log.info("[cnn] epoch %2d/%d | val loss %.4f | val balanced acc %.1f%%", ep + 1, epochs, vl, bal * 100)
        if vl < best:
            best, best_state, best_bal = vl, {k: v.clone() for k, v in model.state_dict().items()}, bal
    model.load_state_dict(best_state)
    log.info("[cnn] best val loss %.4f (pure guessing = ln3 = 1.0986) | balanced acc %.1f%% (guessing = 33.3%%)",
             best, best_bal * 100)
    return model, mean, std, Xn, {"cnn_val_loss": best, "cnn_val_bal_acc": best_bal}


def train_autoencoder(X, split, epochs, batch_size, lr, device):
    mean, std, Xn = _standardize(X, split)
    model = ConvAutoencoder(X.shape[1], X.shape[2]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(Xn[:split]), batch_size=batch_size, shuffle=True)
    Xv = Xn[split:].to(device)
    baseline = ((Xv - Xv.mean(dim=(0, 2), keepdim=True)) ** 2).mean().item()  # "predict the average" error

    best, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        for (bx,) in loader:
            bx = bx.to(device)
            opt.zero_grad()
            ((model(bx) - bx) ** 2).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = ((model(Xv) - Xv) ** 2).mean().item()
        log.info("[autoencoder] epoch %2d/%d | val recon MSE %.4f (predict-the-average = %.4f)",
                 ep + 1, epochs, vl, baseline)
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    r2 = 1 - best / max(baseline, 1e-9)
    log.info("[autoencoder] held-out reconstruction R^2 = %.3f (0 = no better than average, 1 = perfect)", r2)
    return model, mean, std, Xn, {"ae_recon_r2": r2}


def embed(fn, Xn, device, bs=2048):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xn), bs):
            outs.append(fn(Xn[i:i + bs].to(device)).cpu().numpy())
    return np.concatenate(outs)


# ======================================================================
# Clustering + held-out scorecard
# ======================================================================
def select_k(Z_train, k_range, seed):
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Z_train), size=min(5000, len(Z_train)), replace=False)
    best_k, best_s = k_range[0], -1.0
    for kk in range(k_range[0], k_range[1] + 1):
        labels = KMeans(kk, n_init=5, random_state=seed).fit_predict(Z_train[sub])
        s = silhouette_score(Z_train[sub], labels)
        log.info("   k=%d silhouette=%.3f", kk, s)
        if s > best_s:
            best_k, best_s = kk, s
    return best_k


def profile_clusters(m):
    g = m.groupby("cluster")
    prof = g.agg(
        n=("cluster", "size"),
        mean_yes_ask=("yes_ask", "mean"),
        mean_window_vol=("window_vol", "mean"),
        mean_window_drift=("window_drift", "mean"),
        mean_future_change=("future_change", "mean"),
        pct_up=("future_change", lambda s: (s > 0).mean()),
        pct_down=("future_change", lambda s: (s < 0).mean()),
        pct_flat=("future_change", lambda s: (s == 0).mean()),
    )
    prof["mean_future_change_cents"] = prof["mean_future_change"] * 100
    prof["share"] = prof["n"] / prof["n"].sum()
    return prof.round(4)


def eta_squared(df):
    """Share of future_change variance explained by cluster membership (0 = none)."""
    v = df["future_change"]
    ss_tot = ((v - v.mean()) ** 2).sum()
    if ss_tot == 0:
        return float("nan")
    ss_b = sum(len(gv) * (gv.mean() - v.mean()) ** 2 for _, gv in df.groupby("cluster")["future_change"])
    return float(ss_b / ss_tot)


def cluster_and_score(Z, meta, split, k, k_range, seed, thin, method, freq):
    """Fit scaler+KMeans on the first `split` rows only, assign the rest, score on the held-out part."""
    Z = np.nan_to_num(np.asarray(Z, dtype=np.float64))
    scaler = StandardScaler().fit(Z[:split])
    Zs = scaler.transform(Z)
    if k is None:
        log.info("[%s] choosing k on training slice", method)
        k = select_k(Zs[:split], k_range, seed)
    km = KMeans(k, n_init=10, random_state=seed).fit(Zs[:split])
    m = meta.copy()
    m["cluster"] = km.predict(Zs)
    train, test = m.iloc[:split], m.iloc[split:]

    prof_tr, prof_te = profile_clusters(train), profile_clusters(test)

    # significance on a thinned held-out sample (overlapping windows are not independent)
    t_thin = test.iloc[::max(thin, 1)]
    groups = [g["future_change"].values for _, g in t_thin.groupby("cluster") if len(g) >= 2]
    pval = float(f_oneway(*groups).pvalue) if len(groups) >= 2 else float("nan")

    sil = float("nan")
    if test["cluster"].nunique() >= 2:
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(test), size=min(5000, len(test)), replace=False)
        sil = float(silhouette_score(Zs[split:][sub], test["cluster"].values[sub]))

    common = prof_tr.index.intersection(prof_te.index)
    sg = np.sign(prof_tr.loc[common, "mean_future_change"]) == np.sign(prof_te.loc[common, "mean_future_change"])
    row = {
        "freq": freq, "method": method, "k": k, "n_train": split, "n_test": len(test),
        "silhouette_test": round(sil, 3),
        "eta2_test": round(eta_squared(test), 5),
        "f_pvalue_test": round(pval, 4),
        "cents_range_train": round(prof_tr["mean_future_change_cents"].max() - prof_tr["mean_future_change_cents"].min(), 3),
        "cents_range_test": round(prof_te["mean_future_change_cents"].max() - prof_te["mean_future_change_cents"].min(), 3),
        "sign_agree": round(float(sg.mean()), 2) if len(sg) else float("nan"),
        "min_cluster_share_test": round(float(prof_te["share"].min()), 3),
    }
    by_table = pd.crosstab(m["cluster"], m["table"], normalize="index").round(3)
    return m, prof_tr, prof_te, by_table, row


# ======================================================================
# Orchestration
# ======================================================================
def train_and_cluster(db_path, tables=None, methods="all", freqs=("10s",), window=30, horizon=6,
                      deadband=0.01, stride=2, max_windows_per_table=40000, min_rows=40,
                      use_levels=True, price_band=(0.05, 0.95), epochs=15, batch_size=256,
                      lr=5e-4, k=None, k_range=(3, 8), out_dir="cnn_output", seed=42):
    """
    db_path   : local SQLite db (opened read-only)
    tables    : list of table names, or None = every table with ticker/timestamp/yes_ask/no_ask
    methods   : "all" or a list from {"features", "autoencoder", "cnn"}
    freqs     : bar sizes to sweep, e.g. ["10s", "30s", "1min"]. window/horizon are counted in BARS.
    use_levels: False drops raw yes_ask/no_ask channels so clusters reflect movement shape only
    price_band: keep only windows whose ending yes_ask is inside (lo, hi); (0, 1) keeps everything
    k         : fixed cluster count, or None to pick by silhouette on the training slice
    Train/held-out split is chronological: first 80% of windows fit everything, last 20% score it.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    methods = ALL_METHODS if methods == "all" else ([methods] if isinstance(methods, str) else list(methods))
    freqs = [freqs] if isinstance(freqs, str) else list(freqs)
    features = FEATURES if use_levels else [f for f in FEATURES if f not in ("yes_ask", "no_ask")]
    hf_cols = HF_COLS + (["yes_ask"] if use_levels else [])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw_tables = read_raw_tables(db_path, tables)
    rows, results = [], {}

    for freq in freqs:
        span = pd.Timedelta(freq) * window
        log.info("===== freq=%s | window=%d bars (%s) | horizon=%d bars (%s) =====",
                 freq, window, span, horizon, pd.Timedelta(freq) * horizon)
        try:
            X, y, meta = load_dataset(raw_tables, window, horizon, deadband, stride,
                                      max_windows_per_table, min_rows, freq, features, price_band)
        except RuntimeError as exc:
            log.warning("Skipping freq=%s: %s", freq, exc)
            continue
        split = int(len(X) * 0.8)
        thin = max(window // stride, 1)
        log.info("Windows: %d (train %d / held-out %d) | label counts down/flat/up: %s",
                 len(X), split, len(X) - split, np.bincount(y, minlength=3))

        # reference: how well does price level alone predict direction (balanced accuracy)?
        tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=200, class_weight="balanced", random_state=seed)
        tree.fit(meta[["yes_ask"]].iloc[:split], y[:split])
        tree_bal = balanced_accuracy_score(y[split:], tree.predict(meta[["yes_ask"]].iloc[split:]))
        log.info("Price-level-only reference balanced acc: %.1f%% (guessing = 33.3%%)", tree_bal * 100)

        for method in methods:
            log.info("----- method=%s freq=%s -----", method, freq)
            extra, state = {}, None
            if method == "features":
                Z = meta[hf_cols].to_numpy()
            elif method == "autoencoder":
                model, mean, std, Xn, extra = train_autoencoder(X, split, epochs, batch_size, lr, device)
                model.eval()
                Z = embed(model.encode, Xn, device)
                state = {"state_dict": model.state_dict(), "mean": mean, "std": std}
            elif method == "cnn":
                model, mean, std, Xn, extra = train_cnn(X, y, split, epochs, batch_size, lr, device)
                extra["level_tree_bal_acc"] = tree_bal
                model.eval()
                Z = embed(model.embedding, Xn, device)
                state = {"state_dict": model.state_dict(), "mean": mean, "std": std}
            else:
                raise ValueError(f"Unknown method: {method}")

            m, prof_tr, prof_te, by_table, row = cluster_and_score(
                Z, meta, split, k, k_range, seed, thin, method, freq)
            row.update({kk: round(float(v), 4) for kk, v in extra.items()})
            rows.append(row)

            d = out / f"freq_{freq}" / method
            d.mkdir(parents=True, exist_ok=True)
            m.to_csv(d / "window_clusters.csv", index=False)
            prof_tr.to_csv(d / "cluster_profile_train.csv")
            prof_te.to_csv(d / "cluster_profile_heldout.csv")
            by_table.to_csv(d / "cluster_by_table.csv")
            if state:
                state.update({"features": features, "window": window, "horizon": horizon, "freq": freq})
                torch.save(state, d / "model.pt")
            print(f"\n=== [{method} @ {freq}] cluster profile, HELD-OUT data ===\n{prof_te.to_string()}\n")
            results[(freq, method)] = {"meta": m, "profile_heldout": prof_te, "by_table": by_table}

    if not rows:
        raise RuntimeError("Nothing ran. See warnings above (window/horizon too long for the data?).")
    score = pd.DataFrame(rows)
    score.to_csv(out / "scorecard.csv", index=False)
    print("\n=== SCORECARD (all numbers on held-out, later-in-time data) ===")
    print(score.to_string(index=False))
    print(
        "\nHow to read it:\n"
        "  eta2_test        share of next-move variance explained by cluster (0 = clusters say nothing about the future)\n"
        "  f_pvalue_test    small (<0.01) = clusters really differ in future change; large = differences are noise\n"
        "  cents_range_*    gap in avg future change (cents) between best and worst cluster; compare train vs test\n"
        "  sign_agree       share of clusters whose direction of avg future change is the same in train and held-out\n"
        "  silhouette_test  how cleanly separated the clusters are (not whether they are useful)")
    log.info("Saved outputs to %s", out.resolve())
    return {"scorecard": score, "results": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compare clustering methods on Kalshi yes/no ask movement")
    ap.add_argument("--db", required=True, help="path to local SQLite db, e.g. kalshi_data.db")
    ap.add_argument("--tables", nargs="*", default=None, help="subset of tables (default: all)")
    ap.add_argument("--method", default="all", choices=["all"] + ALL_METHODS)
    ap.add_argument("--freq", nargs="+", default=["10s"], help="bar size(s): 5s 10s 30s 1min ... (several = sweep)")
    ap.add_argument("--window", type=int, default=30, help="bars of look-back")
    ap.add_argument("--horizon", type=int, default=6, help="bars ahead for the label / future change")
    ap.add_argument("--deadband", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--k", type=int, default=None, help="fixed cluster count (default: auto)")
    ap.add_argument("--no-levels", action="store_true", help="drop raw price channels; cluster on movement only")
    ap.add_argument("--price-lo", type=float, default=0.05)
    ap.add_argument("--price-hi", type=float, default=0.95)
    ap.add_argument("--max-windows", type=int, default=40000, help="cap on windows per table")
    ap.add_argument("--out", default="cnn_output")
    a = ap.parse_args()
    train_and_cluster(a.db, tables=a.tables, methods=a.method, freqs=a.freq, window=a.window,
                      horizon=a.horizon, deadband=a.deadband, epochs=a.epochs, k=a.k,
                      use_levels=not a.no_levels, price_band=(a.price_lo, a.price_hi),
                      max_windows_per_table=a.max_windows, out_dir=a.out)