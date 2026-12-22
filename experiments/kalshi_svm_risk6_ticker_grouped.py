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
never by looking at held-out tickers. The primary evaluation tests generalization to unseen ticker contracts.

Usage:
    python kalshi_svm_risk6_ticker_grouped.py --db kalshi_data.db --tables btc
    python kalshi_svm_risk6_ticker_grouped.py --db kalshi_data.db --freq 5s --plot-all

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
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score

from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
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
def non_overlapping_rows(frame, horizon_s):
    """Choose evaluation rows at least one forecast horizon apart within each ticker."""
    chosen = []
    delta = pd.Timedelta(seconds=horizon_s)
    for _, group in frame.groupby("group_id", sort=False):
        group = group.sort_values("end_time")
        last_time = None
        for idx, row in group.iterrows():
            ts = row["end_time"]
            if last_time is None or ts - last_time >= delta:
                chosen.append(idx)
                last_time = ts
    return frame.loc[chosen].sort_values(["end_time", "group_id"]).copy()


def grouped_bootstrap_ci(per_group, metric, n_boot=2000, seed=42):
    """Percentile CI from resampling ticker groups, not individual overlapping rows."""
    values = per_group[metric].dropna().to_numpy(dtype=float)
    if len(values) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def fit_and_score(train, test, cols, kernel, max_train, tune_samples, seed, horizon_s):
    """Fit using ticker-grouped CV; score a non-overlapping sample of unseen tickers."""
    def mk(**kw):
        return make_pipeline(StandardScaler(), SVC(kernel=kernel, class_weight="balanced", random_state=seed, **kw))

    # Subsample rows for tuning, but retain their ticker-group labels.
    sub_idx = _even_subsample(len(train), tune_samples)
    sub = train.iloc[sub_idx]
    sub_groups = sub["group_id"].to_numpy()
    n_groups = pd.Series(sub_groups).nunique()
    if n_groups < 3:
        raise ValueError(f"Need at least 3 distinct ticker groups for grouped CV; found {n_groups}.")

    grid = {"svc__C": [0.3, 1, 3, 10]}
    if kernel == "rbf":
        grid["svc__gamma"] = ["scale", 0.1, 0.5, 1.0]
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    gs = GridSearchCV(mk(), grid, cv=cv, scoring="balanced_accuracy", n_jobs=-1,
                      error_score="raise")
    gs.fit(sub[cols], sub["target"], groups=sub_groups)
    best = {k.replace("svc__", ""): v for k, v in gs.best_params_.items()}

    fit_idx = _even_subsample(len(train), max_train)
    fit_df = train.iloc[fit_idx]
    model = mk(**best).fit(fit_df[cols], fit_df["target"])
    # The full held-out set has heavily overlapping windows. For the primary
    # descriptive score, retain at most one row per ticker per forecast horizon.
    eval_df = non_overlapping_rows(test, horizon_s)
    pred = model.predict(eval_df[cols])

    # Majority baseline is determined from training labels, not the test set.
    majority_class = int(train["target"].mean() >= 0.5)
    baseline_pred = np.full(len(eval_df), majority_class, dtype=int)
    row = {
        "pair": f"{cols[0]} x {cols[1]}",
        "cv_bal_acc_train_grouped": round(float(gs.best_score_), 4),
        "heldout_bal_acc_nonoverlap": round(float(balanced_accuracy_score(eval_df["target"], pred)), 4),
        "heldout_accuracy_nonoverlap": round(float(accuracy_score(eval_df["target"], pred)), 4),
        "majority_baseline_accuracy_nonoverlap": round(float(accuracy_score(eval_df["target"], baseline_pred)), 4),
        "heldout_f1_nonoverlap": round(float(f1_score(eval_df["target"], pred, zero_division=0)), 4),
        "heldout_eval_windows_nonoverlap": int(len(eval_df)),
        "train_ticker_groups": int(train["group_id"].nunique()),
        "test_ticker_groups": int(test["group_id"].nunique()),
        "params": str(best),
    }
    return model, row, pred, eval_df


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
    # The database is only the storage layer. Each example is built inside one ticker,
    # and this split holds out entire (table, ticker) groups so no contract appears on
    # both sides of evaluation.
    meta["group_id"] = meta["table"].astype(str) + "::" + meta["ticker"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(meta, meta["target"], groups=meta["group_id"]))
    train, test = meta.iloc[train_idx].copy(), meta.iloc[test_idx].copy()
    overlap = set(train["group_id"]) & set(test["group_id"])
    if overlap:
        raise RuntimeError(f"Ticker leakage detected: {len(overlap)} groups occur in train and test")
    log.info("Ticker-group split: %d windows | train %d windows / %d tickers | held-out %d windows / %d unseen tickers",
             len(meta), len(train), train["group_id"].nunique(), len(test), test["group_id"].nunique())
    log.info("Up share train %.1f%%, held-out %.1f%% | train/test ticker overlap: %d",
             train["target"].mean() * 100, test["target"].mean() * 100, len(overlap))

    # how redundant are the six metrics?
    group_summary = meta.groupby(["table", "ticker"]).size().rename("windows").reset_index()
    group_summary.to_csv(out / "ticker_window_counts.csv", index=False)
    corr = train[RISK_COLS].corr()
    corr.round(3).to_csv(out / "risk_metric_correlations.csv")
    print("\n=== Correlation of the six risk metrics (train) ===\n", corr.round(2).to_string())

    # Avoid spending model-selection capacity on pairs that are near-duplicates.
    # Correlations are computed on training groups only; PCA still uses all six.
    corr_cutoff = 0.90
    all_pairs = list(itertools.combinations(RISK_COLS, 2))
    pair_audit = []
    candidates = []
    for a, b in all_pairs:
        pair_corr = float(corr.loc[a, b])
        keep = abs(pair_corr) < corr_cutoff
        pair_audit.append({"feature_1": a, "feature_2": b,
                           "train_correlation": pair_corr, "included": keep,
                           "reason": "included" if keep else f"excluded: |corr| >= {corr_cutoff:.2f}"})
        if keep:
            candidates.append((a, b))
    pd.DataFrame(pair_audit).to_csv(out / "feature_pair_redundancy_audit.csv", index=False)
    excluded = [f"{x['feature_1']} x {x['feature_2']}" for x in pair_audit if not x["included"]]
    if excluded:
        log.info("Excluded highly redundant feature pairs (train |r| >= %.2f): %s",
                 corr_cutoff, ", ".join(excluded))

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

    candidates = candidates + [("pc1", "pc2")]
    rows, models, predictions = [], {}, {}
    for i, cols in enumerate(candidates, 1):
        cols = list(cols)
        log.info("[%d/%d] %s x %s", i, len(candidates), *cols)
        model, row, pred, eval_df = fit_and_score(
            train, test, cols, kernel, max_train, tune_samples, seed, horizon_s
        )
        rows.append(row)
        models[row["pair"]] = (model, cols)
        predictions[row["pair"]] = (pred, eval_df)
        if plot_all:
            plot_boundary(model, train, test, cols, out / f"boundary_{cols[0]}_{cols[1]}.html", seed)

    score = pd.DataFrame(rows)
    best_pair = score.sort_values("cv_bal_acc_train_grouped", ascending=False).iloc[0]["pair"]
    score["selected_by_train_cv"] = score["pair"] == best_pair
    score = score.sort_values("cv_bal_acc_train_grouped", ascending=False).reset_index(drop=True)
    score.to_csv(out / "pair_scorecard.csv", index=False)

    model, cols = models[best_pair]
    if not plot_all:
        plot_boundary(model, train, test, cols, out / f"boundary_{cols[0]}_{cols[1]}.html", seed)
    sel = score[score["selected_by_train_cv"]].iloc[0].to_dict()
    (out / "selected_pair.json").write_text(json.dumps(sel, indent=2, default=str))

    show = ["pair", "cv_bal_acc_train_grouped", "heldout_bal_acc_nonoverlap",
            "heldout_accuracy_nonoverlap", "majority_baseline_accuracy_nonoverlap",
            "heldout_f1_nonoverlap", "heldout_eval_windows_nonoverlap",
            "train_ticker_groups", "test_ticker_groups", "selected_by_train_cv"]
    print(f"\n=== {len(score)} SVMs, sorted by TRAIN grouped-CV balanced accuracy ===")
    print(score[show].to_string(index=False))
    print(
        f"\nSelected using training ticker groups only: {best_pair}\n"
        "Evaluation: held-out ticker contracts are absent from training and CV.\n"
        "Primary held-out scores use at most one observation per ticker per forecast horizon.\n"
        "The target is the direction of recorded YES ask after the horizon, not profitability.\n"
        "This is an offline research evaluation, not evidence of live-market performance.")

    # Per-ticker metrics and group-bootstrap intervals prevent long contracts from
    # dominating the summary and avoid treating every overlapping row as independent.
    best_pred, scored_test = predictions[best_pair]
    ticker_rows = []
    scored_test = scored_test[["table", "ticker", "group_id", "target"]].copy()
    scored_test["prediction"] = best_pred
    for (table_name, ticker), g in scored_test.groupby(["table", "ticker"]):
        ticker_rows.append({
            "table": table_name, "ticker": ticker, "windows": len(g),
            "accuracy": round(float(accuracy_score(g["target"], g["prediction"])), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(g["target"], g["prediction"])), 4)
                if g["target"].nunique() == 2 else np.nan,
            "up_share": round(float(g["target"].mean()), 4),
        })
    per_ticker = pd.DataFrame(ticker_rows)
    per_ticker.to_csv(out / "heldout_per_ticker.csv", index=False)
    acc_ci = grouped_bootstrap_ci(per_ticker, "accuracy", seed=seed)
    bacc_ci = grouped_bootstrap_ci(per_ticker, "balanced_accuracy", seed=seed)
    summary = pd.DataFrame([{
        "selected_pair": best_pair,
        "ticker_macro_accuracy": per_ticker["accuracy"].mean(),
        "ticker_macro_accuracy_ci_low": acc_ci[0],
        "ticker_macro_accuracy_ci_high": acc_ci[1],
        "ticker_macro_balanced_accuracy": per_ticker["balanced_accuracy"].mean(),
        "ticker_macro_balanced_accuracy_ci_low": bacc_ci[0],
        "ticker_macro_balanced_accuracy_ci_high": bacc_ci[1],
        "ticker_groups": len(per_ticker),
        "nonoverlap_windows": len(scored_test),
    }])
    summary.to_csv(out / "heldout_group_bootstrap_summary.csv", index=False)
    pd.DataFrame({"group_id": scored_test["group_id"], "target": scored_test["target"], "prediction": best_pred}).to_csv(
        out / "heldout_predictions.csv", index=False)
    print("\n=== Selected model: ticker-macro held-out summary (group bootstrap 95% CI) ===")
    print(summary.to_string(index=False))
    log.info("Saved outputs to %s", out.resolve())
    return {"scorecard": score, "selected": best_pair, "models": models, "train": train, "test": test}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ticker-grouped offline SVM research on six market-risk metrics")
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