"""
Six risk metrics over a 60-second look-back -> 2D SVMs (every pair + a PCA view).

For each window the six metrics are measured over the last `lookback` seconds:
    vol           std dev of bar-to-bar yes_ask changes             (how jumpy the price is)
    max_drawdown  largest peak-to-trough fall of yes_ask in window   (worst loss if you'd bought the peak)
    downside_dev  root-mean-square of the DOWN moves only            (volatility of losses)
    max_jump      largest single-bar |yes_ask change|                (gap / jump risk)
    spread_cost   mean (yes_ask + no_ask - 1)                        (cost of trading / market vig)
    coin_vol      std dev of the underlying coin's bar returns (%)   (risk in the underlying asset)

A 2D SVM can only use two inputs, so this script trains one for every pair of the six
(15 SVMs) plus one on the first two principal components of all six (a 2D "summary" of
everything), then compares them. Target: does yes_ask finish higher or lower `horizon` seconds
later (flat moves dropped)?  The pair to inspect is chosen by TRAIN-ONLY time-series CV,
never by looking at the held-out data. All reported accuracy is on later-in-time held-out windows.

Usage:
    python kalshi_svm_risk6.py --db kalshi_data.db --tables btc
    python kalshi_svm_risk6.py --db kalshi_data.db --freq 5s --plot-all

Needs kalshi_cnn_cluster.py and kalshi_svm_2d.py in the same folder.
"""
import argparse
import itertools
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from kalshi_cnn_cluster import build_bar_frame, read_raw_tables
from kalshi_svm_2d import _even_subsample, plot_boundary

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("kalshi_svm_risk6")

RISK_COLS = ["vol", "max_drawdown", "downside_dev", "max_jump", "spread_cost", "coin_vol"]


# ----------------------------------------------------------------------
# Window + risk-metric construction
# ----------------------------------------------------------------------
def make_risk_windows(df, L, H, stride, meta, price_band):
    """One ticker. L = look-back bars, H = horizon bars. Never crosses tickers."""
    n = len(df)
    if n < L + H + 1:
        return None
    yes = df["yes_ask"].to_numpy(np.float64)
    d = df["d_yes"].to_numpy(np.float64)
    gap = df["ask_gap"].to_numpy(np.float64)
    cret = df["coin_ret"].to_numpy(np.float64)

    ends = np.arange(L, n - H, stride)
    ends = ends[(yes[ends] >= price_band[0]) & (yes[ends] <= price_band[1])]
    if len(ends) == 0:
        return None
    starts = ends - L
    yw = sliding_window_view(yes, L + 1)[starts]            # L+1 prices spanning exactly L bars
    dw = sliding_window_view(d, L)[starts + 1]              # the L changes inside that span
    gw = sliding_window_view(gap, L + 1)[starts]
    cw = sliding_window_view(cret, L)[starts + 1]

    return pd.DataFrame({
        "table": meta[0], "ticker": meta[1], "end_time": df.index[ends], "yes_ask": yes[ends],
        "vol": dw.std(axis=1),
        "max_drawdown": (np.maximum.accumulate(yw, axis=1) - yw).max(axis=1),
        "downside_dev": np.sqrt((np.minimum(dw, 0.0) ** 2).mean(axis=1)),
        "max_jump": np.abs(dw).max(axis=1),
        "spread_cost": gw.mean(axis=1),
        "coin_vol": cw.std(axis=1),
        "future_change": yes[ends + H] - yes[ends],
    })


def load_risk_dataset(raw_tables, L, H, stride, max_windows_per_table, min_rows, freq, price_band):
    chunks = []
    for t, raw_all in raw_tables.items():
        parts, bars, short = [], [], 0
        for tk, g in raw_all.groupby("ticker"):
            if len(g) < min_rows:
                short += 1
                continue
            df = build_bar_frame(g, freq)
            bars.append(len(df))
            w = make_risk_windows(df, L, H, stride, (t, tk), price_band)
            if w is not None:
                parts.append(w)
        if not parts:
            log.warning("%s @%s: no usable tickers | %d tickers, %d dropped for <%d raw rows, median bars/ticker = %s, "
                        "need >= %d. Use a finer --freq or shorter --lookback/--horizon.",
                        t, freq, raw_all["ticker"].nunique(), short, min_rows,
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
    return meta.sort_values("end_time", kind="stable").reset_index(drop=True)   # chronological


# ----------------------------------------------------------------------
# SVM fitting / scoring for one candidate pair
# ----------------------------------------------------------------------
def fit_and_score(train, test, cols, kernel, max_train, tune_samples, thin, seed):
    def mk(**kw):
        return make_pipeline(StandardScaler(), SVC(kernel=kernel, class_weight="balanced", random_state=seed, **kw))
    sub = train.iloc[_even_subsample(len(train), tune_samples)]
    grid = {"svc__C": [1, 3]}
    if kernel == "rbf":
        grid["svc__gamma"] = ["scale", 0.5]
    gs = GridSearchCV(mk(), grid, cv=TimeSeriesSplit(3), scoring="balanced_accuracy", n_jobs=-1)
    gs.fit(sub[cols], sub["target"])
    best = {k.replace("svc__", ""): v for k, v in gs.best_params_.items()}
    fit_df = train.iloc[_even_subsample(len(train), max_train)]
    model = mk(**best).fit(fit_df[cols], fit_df["target"])

    pred = model.predict(test[cols])
    maj = max(test["target"].mean(), 1 - test["target"].mean())
    tt = test.iloc[::thin]
    hits = int((model.predict(tt[cols]) == tt["target"]).sum())
    tmaj = max(tt["target"].mean(), 1 - tt["target"].mean())
    p = binomtest(hits, len(tt), p=tmaj, alternative="greater").pvalue
    up = test.loc[pred == 1, "future_change"].mean() * 100
    dn = test.loc[pred == 0, "future_change"].mean() * 100
    row = {
        "pair": f"{cols[0]} x {cols[1]}",
        "cv_bal_acc_train": round(gs.best_score_, 4),
        "heldout_bal_acc": round(balanced_accuracy_score(test["target"], pred), 4),
        "heldout_acc": round(float((pred == test["target"]).mean()), 4),
        "majority_baseline": round(float(maj), 4),
        "p_vs_majority": round(float(p), 4),
        "avg_chg_cents_pred_up": round(float(up), 3),
        "avg_chg_cents_pred_down": round(float(dn), 3),
        "edge_cents": round(float(up - dn), 3),
        "params": str(best),
    }
    return model, row


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------
def train_risk_svm(db_path, tables=None, freq="10s", lookback_s=60, horizon_s=60, deadband=0.01,
                   stride=1, price_band=(0.05, 0.95), max_windows_per_table=40000, min_rows=40,
                   kernel="rbf", max_train=6000, tune_samples=2000, plot_all=False,
                   out_dir="svm_risk6_output", seed=42):
    bar_s = pd.Timedelta(freq).total_seconds()
    L, H = lookback_s / bar_s, horizon_s / bar_s
    if L != int(L) or H != int(H) or L < 2 or H < 1:
        raise ValueError(f"lookback ({lookback_s}s) and horizon ({horizon_s}s) must be whole multiples of the "
                         f"bar size ({freq}), with at least 2 look-back bars.")
    L, H = int(L), int(H)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log.info("Look-back %ds = %d bars of %s | horizon %ds = %d bars", lookback_s, L, freq, horizon_s, H)

    raw = read_raw_tables(db_path, tables)
    meta = load_risk_dataset(raw, L, H, stride, max_windows_per_table, min_rows, freq, price_band)
    meta = meta[meta["future_change"].abs() > deadband].reset_index(drop=True)      # drop flat
    meta["target"] = (meta["future_change"] > 0).astype(int)
    split = int(len(meta) * 0.8)
    train, test = meta.iloc[:split].copy(), meta.iloc[split:].copy()
    log.info("Windows: %d (train %d / held-out %d) | up share train %.1f%%, held-out %.1f%%",
             len(meta), len(train), len(test), train["target"].mean() * 100, test["target"].mean() * 100)

    # how redundant are the six metrics?
    corr = train[RISK_COLS].corr().round(2)
    corr.to_csv(out / "risk_metric_correlations.csv")
    print("\n=== Correlation of the six risk metrics (train) ===\n", corr.to_string())

    # PCA(2) of all six, fitted on train only
    scaler = StandardScaler().fit(train[RISK_COLS])
    pca = PCA(2, random_state=seed).fit(scaler.transform(train[RISK_COLS]))
    for frame in (train, test):
        pcs = pca.transform(scaler.transform(frame[RISK_COLS]))
        frame["pc1"], frame["pc2"] = pcs[:, 0], pcs[:, 1]
    loadings = pd.DataFrame(pca.components_.T, index=RISK_COLS, columns=["pc1", "pc2"]).round(3)
    loadings.to_csv(out / "pca_loadings.csv")
    print(f"\n=== PCA loadings (explained variance: pc1 {pca.explained_variance_ratio_[0]:.0%}, "
          f"pc2 {pca.explained_variance_ratio_[1]:.0%}) ===\n", loadings.to_string())

    thin = max((L + H) // stride, 1)
    candidates = list(itertools.combinations(RISK_COLS, 2)) + [("pc1", "pc2")]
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
    score["p_bonferroni"] = (score["p_vs_majority"] * len(score)).clip(upper=1.0).round(4)
    best_pair = score.sort_values("cv_bal_acc_train", ascending=False).iloc[0]["pair"]
    score["selected_by_train_cv"] = score["pair"] == best_pair
    score = score.sort_values("cv_bal_acc_train", ascending=False).reset_index(drop=True)
    score.to_csv(out / "pair_scorecard.csv", index=False)

    model, cols = models[best_pair]
    if not plot_all:
        plot_boundary(model, train, test, cols, out / f"boundary_{cols[0]}_{cols[1]}.html", seed)
    sel = score[score["selected_by_train_cv"]].iloc[0].to_dict()
    (out / "selected_pair.json").write_text(json.dumps(sel, indent=2, default=str))

    show = ["pair", "cv_bal_acc_train", "heldout_bal_acc", "majority_baseline", "heldout_acc",
            "p_vs_majority", "p_bonferroni", "edge_cents", "selected_by_train_cv"]
    print(f"\n=== {len(score)} SVMs, sorted by TRAIN cross-validated balanced accuracy ===")
    print(score[show].to_string(index=False))
    print(
        f"\nSelected (by train CV only): {best_pair}\n"
        "How to read it:\n"
        "  heldout_bal_acc   0.50 = coin flip.  Must clearly beat 0.50 AND accuracy must beat majority_baseline.\n"
        f"  p_bonferroni      p_vs_majority x {len(score)} (you tried {len(score)} models, so one lucky pair is expected);\n"
        "                    only trust a pair if this is still < 0.05.\n"
        "  edge_cents        avg future change when SVM says UP minus when it says DOWN (cents). Must exceed the\n"
        "                    spread_cost you'd pay to trade. Negative = predictions point the wrong way.")
    log.info("Saved outputs to %s", out.resolve())
    return {"scorecard": score, "selected": best_pair, "models": models, "train": train, "test": test}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="2D SVMs on six 60-second risk metrics")
    ap.add_argument("--db", required=True)
    ap.add_argument("--tables", nargs="*", default=None)
    ap.add_argument("--freq", default="10s", help="bar size; must divide the look-back and horizon (5s, 10s, 15s, 30s)")
    ap.add_argument("--lookback", type=int, default=60, help="look-back seconds for the risk metrics")
    ap.add_argument("--horizon", type=int, default=60, help="seconds ahead for the up/down target")
    ap.add_argument("--deadband", type=float, default=0.01)
    ap.add_argument("--kernel", default="rbf", choices=["rbf", "linear"])
    ap.add_argument("--price-lo", type=float, default=0.05)
    ap.add_argument("--price-hi", type=float, default=0.95)
    ap.add_argument("--plot-all", action="store_true", help="save a boundary plot for every pair, not just the selected one")
    ap.add_argument("--out", default="svm_risk6_output")
    a = ap.parse_args()
    train_risk_svm(a.db, tables=a.tables, freq=a.freq, lookback_s=a.lookback, horizon_s=a.horizon,
                   deadband=a.deadband, kernel=a.kernel, price_band=(a.price_lo, a.price_hi),
                   plot_all=a.plot_all, out_dir=a.out)