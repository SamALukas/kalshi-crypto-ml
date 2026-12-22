"""
2D SVMs on four metrics per window:

    volatility          std dev of bar-to-bar yes_ask changes over the look-back (default 60s)
    max_drawdown        largest peak-to-trough fall of yes_ask over the look-back
    coin_vs_strike_pct  (coin_price now - strike) / strike * 100, where strike = the FIRST observed
                        coin_price for that ticker
    time_to_expiry_min  minutes from the end of the window until the contract expires

Trains one RBF SVM per pair of the four (6 SVMs) plus one on the first two principal components
of all four (7 total) to classify whether the recorded yes_ask is higher or lower `horizon` seconds later.
This is a price-direction research target, NOT a profitability or trading-return model.
Pair selection uses TRAIN-ONLY time-series CV; all reported accuracy is on later-in-time held-out data.

Expiry source (--expiry-source):
    last_obs  (default) the last timestamp the collector recorded for the ticker
    ticker    parse the expiry out of the ticker text (e.g. KXBTC15M-26DEC071530-30, Eastern time);
              falls back to last_obs for tickers that don't parse
The script always logs how well the two agree so you can check which one fits your data.

Usage:
    python kalshi_svm_risk4_visual.py --db kalshi_data.db --tables btc
    python kalshi_svm_risk4_visual.py --db kalshi_data.db --expiry-source ticker --plot-all

Needs kalshi_cnn_cluster.py, kalshi_svm_2d.py and kalshi_svm_risk6.py in the same folder.
"""
import argparse
import itertools
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from kalshi_cnn_cluster import build_bar_frame, read_raw_tables
from kalshi_svm_2d import plot_boundary
from kalshi_svm_risk6 import fit_and_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("kalshi_svm_risk4")

RISK4 = ["volatility", "coin_vs_strike_pct", "max_drawdown", "time_to_expiry_min"]
MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
_TICKER_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})(\d{2})(\d{2})?(?=-|$)")


def parse_ticker_expiry(ticker):
    """Expiry encoded in a Kalshi ticker like ...-26DEC071530-... (YYMONDDHH[MM], US Eastern). NaT if absent."""
    m = _TICKER_RE.search(str(ticker))
    if not m or m.group(2) not in MONTHS:
        return pd.NaT
    yy, mon, dd, hh, mm = m.groups()
    try:
        return pd.Timestamp(year=2000 + int(yy), month=MONTHS[mon], day=int(dd), hour=int(hh),
                            minute=int(mm or 0), tz="America/New_York").tz_convert("UTC")
    except Exception:
        return pd.NaT


def make_windows4(df, L, H, stride, meta, price_band, strike, expiry):
    n = len(df)
    if n < L + H + 1 or not np.isfinite(strike) or strike == 0:
        return None
    yes = df["yes_ask"].to_numpy(np.float64)
    d = df["d_yes"].to_numpy(np.float64)
    coin = df["coin_price"].ffill().to_numpy(np.float64)
    ends = np.arange(L, n - H, stride)
    ends = ends[(yes[ends] >= price_band[0]) & (yes[ends] <= price_band[1])]
    if len(ends) == 0:
        return None
    starts = ends - L
    yw = sliding_window_view(yes, L + 1)[starts]
    dw = sliding_window_view(d, L)[starts + 1]
    tte = np.asarray((expiry - df.index[ends]).total_seconds()) / 60.0
    return pd.DataFrame({
        "table": meta[0], "ticker": meta[1], "end_time": df.index[ends], "yes_ask": yes[ends],
        "strike": strike,
        "volatility": dw.std(axis=1),
        "max_drawdown": (np.maximum.accumulate(yw, axis=1) - yw).max(axis=1),
        "coin_vs_strike_pct": (coin[ends] - strike) / strike * 100.0,
        "time_to_expiry_min": tte,
        "future_change": yes[ends + H] - yes[ends],
    })


def load_dataset4(raw_tables, L, H, stride, max_windows_per_table, min_rows, freq, price_band, expiry_source):
    chunks = []
    for t, raw_all in raw_tables.items():
        parts, bars, short, no_strike = [], [], 0, 0
        diffs, parsed = [], 0
        n_tickers = raw_all["ticker"].nunique()
        for tk, g in raw_all.groupby("ticker"):
            if len(g) < min_rows:
                short += 1
                continue
            g = g.copy()
            g["timestamp"] = pd.to_datetime(g["timestamp"], utc=True, errors="coerce")
            g = g.dropna(subset=["timestamp"]).sort_values("timestamp")
            coin_obs = pd.to_numeric(g["coin_price"], errors="coerce").dropna()
            if coin_obs.empty or g.empty:
                no_strike += 1
                continue
            strike = float(coin_obs.iloc[0])                    # first observed coin_price = strike
            last_obs = g["timestamp"].max()
            tk_exp = parse_ticker_expiry(tk)
            if pd.notna(tk_exp):
                parsed += 1
                diffs.append((last_obs - tk_exp).total_seconds() / 60.0)
            expiry = tk_exp if (expiry_source == "ticker" and pd.notna(tk_exp)) else last_obs
            df = build_bar_frame(g, freq)
            bars.append(len(df))
            w = make_windows4(df, L, H, stride, (t, tk), price_band, strike, expiry)
            if w is not None:
                parts.append(w)
        if diffs:
            log.info("%s: ticker-parsed expiry for %d/%d tickers | last observation minus parsed expiry: "
                     "median %.1f min, 5th-95th pct %.1f to %.1f min (near 0 = both agree)",
                     t, parsed, n_tickers, np.median(diffs), np.percentile(diffs, 5), np.percentile(diffs, 95))
        else:
            log.info("%s: no tickers matched the expiry-in-ticker pattern; using last observation as expiry", t)
        if not parts:
            log.warning("%s @%s: no usable tickers | %d tickers, %d dropped for <%d raw rows, %d without coin_price, "
                        "median bars/ticker = %s, need >= %d. Use a finer --freq or shorter --lookback/--horizon.",
                        t, freq, n_tickers, short, min_rows, no_strike,
                        int(np.median(bars)) if bars else "n/a", L + H + 1)
            continue
        m = pd.concat(parts, ignore_index=True)
        if len(m) > max_windows_per_table:
            m = m.iloc[np.linspace(0, len(m) - 1, max_windows_per_table).astype(int)].reset_index(drop=True)
        log.info("%s @%s: %d windows from %d tickers", t, freq, len(m), len(parts))
        chunks.append(m)
    if not chunks:
        raise RuntimeError("No usable data. See warnings above.")
    meta = pd.concat(chunks, ignore_index=True)
    meta = meta.replace([np.inf, -np.inf], np.nan).dropna(subset=RISK4 + ["future_change"])
    neg = (meta["time_to_expiry_min"] < 0).sum()
    if neg:
        log.warning("Dropping %d windows with negative time-to-expiry (expiry parsed earlier than the data).", neg)
        meta = meta[meta["time_to_expiry_min"] >= 0]
    return meta.sort_values("end_time", kind="stable").reset_index(drop=True)



def save_evaluation_plots(score, train, test, corr, out_dir):
    """Save descriptive SVM research/evaluation charts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = score.copy()
    data["pair"] = data["pair"].astype(str)
    x = np.arange(len(data))
    width = 0.25

    # Training CV, held-out balanced accuracy, and baseline.
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, data["cv_bal_acc_train"], width, label="Training CV balanced accuracy")
    ax.bar(x, data["heldout_bal_acc"], width, label="Held-out balanced accuracy")
    ax.bar(x + width, data["majority_baseline"], width, label="Majority baseline")
    ax.axhline(0.5, linestyle="--", linewidth=1, label="0.50 reference")
    ax.set_xticks(x)
    ax.set_xticklabels(data["pair"], rotation=35, ha="right")
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("SVM performance: training CV vs. later held-out data")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "01_model_performance.png", dpi=160)
    plt.close(fig)

    # Held-out accuracy compared with the majority-class baseline.
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 0.18, data["heldout_acc"], 0.36, label="Held-out accuracy")
    ax.bar(x + 0.18, data["majority_baseline"], 0.36, label="Majority baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(data["pair"], rotation=35, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Held-out accuracy vs. simple baseline")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "02_accuracy_vs_baseline.png", dpi=160)
    plt.close(fig)

    # Feature correlation heatmap.
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Training-set feature correlations")
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(out_dir / "03_metric_correlations.png", dpi=160)
    plt.close(fig)

    # Class balance across chronological train/test split.
    up = np.array([train["target"].mean(), test["target"].mean()])
    down = 1 - up
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["Training", "Held-out"], down, label="Lower YES ask")
    ax.bar(["Training", "Held-out"], up, bottom=down, label="Higher YES ask")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of windows")
    ax.set_title("Class balance across the chronological split")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "04_class_balance.png", dpi=160)
    plt.close(fig)

    # Compare feature distributions between the two time periods.
    features = ["volatility", "coin_vs_strike_pct", "max_drawdown", "time_to_expiry_min"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, feature in zip(axes.flat, features):
        ax.hist(train[feature].dropna(), bins=35, alpha=0.6, density=True, label="Training")
        ax.hist(test[feature].dropna(), bins=35, alpha=0.6, density=True, label="Held-out")
        ax.set_title(feature)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle("Feature distributions: training vs. held-out data")
    fig.tight_layout()
    fig.savefig(out_dir / "05_feature_distributions.png", dpi=160)
    plt.close(fig)

    log.info("Saved evaluation plots to %s", out_dir.resolve())


def train_risk4_svm(db_path, tables=None, freq="10s", lookback_s=60, horizon_s=60, deadband=0.01,
                    stride=1, price_band=(0.05, 0.95), max_windows_per_table=40000, min_rows=40,
                    expiry_source="last_obs", kernel="rbf", max_train=6000, tune_samples=2000,
                    plot_all=False, out_dir="svm_risk4_output", seed=42):
    bar_s = pd.Timedelta(freq).total_seconds()
    L, H = lookback_s / bar_s, horizon_s / bar_s
    if L != int(L) or H != int(H) or L < 2 or H < 1:
        raise ValueError(f"lookback ({lookback_s}s) and horizon ({horizon_s}s) must be whole multiples of the "
                         f"bar size ({freq}), with at least 2 look-back bars.")
    L, H = int(L), int(H)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log.info("Look-back %ds = %d bars of %s | horizon %ds = %d bars | expiry source: %s",
             lookback_s, L, freq, horizon_s, H, expiry_source)

    raw = read_raw_tables(db_path, tables)
    meta = load_dataset4(raw, L, H, stride, max_windows_per_table, min_rows, freq, price_band, expiry_source)
    meta = meta[meta["future_change"].abs() > deadband].reset_index(drop=True)
    meta["target"] = (meta["future_change"] > 0).astype(int)
    # Chronological holdout with a purge gap. A row ending at t uses historical
    # inputs over [t-L, t] and a label over [t, t+H]. To prevent the final
    # training row from sharing raw time intervals with the first held-out row,
    # require their end times to be separated by at least L + H.
    split = int(len(meta) * 0.8)
    if split <= 0 or split >= len(meta):
        raise RuntimeError(f"Not enough windows for an 80/20 chronological split: {len(meta)}")
    test_start_time = meta.iloc[split]["end_time"]
    purge_seconds = lookback_s + horizon_s
    train_cutoff = test_start_time - pd.Timedelta(seconds=purge_seconds)
    train = meta.loc[meta["end_time"] < train_cutoff].copy()
    test = meta.loc[meta["end_time"] >= test_start_time].copy()
    purged = len(meta) - len(train) - len(test)
    if train.empty or test.empty:
        raise RuntimeError(
            f"Purged split left too little data (train={len(train)}, held-out={len(test)}). "
            "Collect more history or reduce the look-back/horizon for this research run."
        )
    log.info("Chronological split: test begins %s | purge gap %ds (%ds look-back + %ds horizon) | purged %d windows",
             test_start_time, purge_seconds, lookback_s, horizon_s, purged)
    log.info("Windows: %d total | train %d / held-out %d | up share train %.1f%%, held-out %.1f%%",
             len(meta), len(train), len(test), train["target"].mean() * 100, test["target"].mean() * 100)
    print("\n=== Metric summary (train) ===\n", train[RISK4].describe().round(3).to_string())
    corr = train[RISK4].corr().round(2)
    corr.to_csv(out / "metric_correlations.csv")
    print("\n=== Correlation of the four metrics (train) ===\n", corr.to_string())

    scaler = StandardScaler().fit(train[RISK4])
    pca = PCA(2, random_state=seed).fit(scaler.transform(train[RISK4]))
    for frame in (train, test):
        pcs = pca.transform(scaler.transform(frame[RISK4]))
        frame["pc1"], frame["pc2"] = pcs[:, 0], pcs[:, 1]
    loadings = pd.DataFrame(pca.components_.T, index=RISK4, columns=["pc1", "pc2"]).round(3)
    loadings.to_csv(out / "pca_loadings.csv")
    print(f"\n=== PCA loadings (explained variance: pc1 {pca.explained_variance_ratio_[0]:.0%}, "
          f"pc2 {pca.explained_variance_ratio_[1]:.0%}) ===\n", loadings.to_string())

    thin = max((L + H) // stride, 1)
    candidates = list(itertools.combinations(RISK4, 2)) + [("pc1", "pc2")]
    rows, models = [], {}
    for i, cols in enumerate(candidates, 1):
        cols = list(cols)
        log.info("[%d/%d] %s x %s", i, len(candidates), *cols)
        model, row = fit_and_score(train, test, cols, kernel, max_train, tune_samples, thin, seed)
        rows.append(row)
        models[row["pair"]] = (model, cols)
        if plot_all:
            plot_boundary(model, train, test, cols, out / f"boundary_{cols[0]}_{cols[1]}.html", seed)

    score = pd.DataFrame(rows)
    # Do not present helper-derived edge/profit-like columns as trading outcomes.
    # This experiment's target is only whether the recorded YES ask is higher
    # after the horizon; it does not model execution, fees, fills, or returns.
    score = score.drop(columns=[c for c in ("edge_cents", "profit", "pnl", "return") if c in score.columns])
    score["p_bonferroni"] = (score["p_vs_majority"] * len(score)).clip(upper=1.0).round(4)
    score = score.sort_values("cv_bal_acc_train", ascending=False).reset_index(drop=True)
    best_pair = score.loc[0, "pair"]
    score["selected_by_train_cv"] = score["pair"] == best_pair
    save_evaluation_plots(score, train, test, corr, out)
    score.to_csv(out / "pair_scorecard.csv", index=False)
    model, cols = models[best_pair]
    if not plot_all:
        plot_boundary(model, train, test, cols, out / f"boundary_{cols[0]}_{cols[1]}.html", seed)
    (out / "selected_pair.json").write_text(json.dumps(score.loc[0].to_dict(), indent=2, default=str))

    show = ["pair", "cv_bal_acc_train", "heldout_bal_acc", "majority_baseline",
            "heldout_acc", "p_vs_majority", "p_bonferroni", "selected_by_train_cv"]
    print(f"\n=== {len(score)} SVMs, sorted by TRAIN cross-validated balanced accuracy ===")
    print(score[show].to_string(index=False))
    print(
        f"\nSelected (by training CV only): {best_pair}\n"
        "How to read the evaluation:\n"
        "  heldout_bal_acc   Balanced accuracy on later-in-time observations; 0.50 is a reference level.\n"
        "  majority_baseline Accuracy from always choosing the most common training class.\n"
        "  p_bonferroni      Multiple-comparison-adjusted significance diagnostic.\n"
        "Target: whether recorded YES ask is higher after the horizon, not whether an action would be profitable.\n"
        "No execution, fill, fee, spread, or return model is included.\n"
        "These are historical research metrics, not a guarantee of future performance."
    )
    log.info("Saved outputs to %s", out.resolve())
    return {"scorecard": score, "selected": best_pair, "models": models, "train": train, "test": test}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="2D SVMs on volatility, coin-vs-strike, drawdown, time-to-expiry")
    ap.add_argument("--db", required=True)
    ap.add_argument("--tables", nargs="*", default=None)
    ap.add_argument("--freq", default="10s", help="bar size; must divide look-back and horizon (5s, 10s, 15s, 30s)")
    ap.add_argument("--lookback", type=int, default=60, help="look-back seconds for volatility / drawdown")
    ap.add_argument("--horizon", type=int, default=60, help="seconds ahead for the up/down target")
    ap.add_argument("--deadband", type=float, default=0.01)
    ap.add_argument("--expiry-source", default="last_obs", choices=["last_obs", "ticker"])
    ap.add_argument("--kernel", default="rbf", choices=["rbf", "linear"])
    ap.add_argument("--price-lo", type=float, default=0.05)
    ap.add_argument("--price-hi", type=float, default=0.95)
    ap.add_argument("--plot-all", action="store_true", help="save a boundary plot for every pair")
    ap.add_argument("--out", default="svm_risk4_output")
    a = ap.parse_args()
    train_risk4_svm(a.db, tables=a.tables, freq=a.freq, lookback_s=a.lookback, horizon_s=a.horizon,
                    deadband=a.deadband, expiry_source=a.expiry_source, kernel=a.kernel,
                    price_band=(a.price_lo, a.price_hi), plot_all=a.plot_all, out_dir=a.out)