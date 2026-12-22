"""
2-feature RBF SVM on Kalshi window risk metrics, with a plottable decision boundary.

Question it answers: using just TWO risk metrics of the recent window (e.g. volatility and
worst drawdown), can an SVM tell whether yes_ask will be higher or lower `horizon` bars later?
Everything is scored on a later-in-time held-out slice.

Reuses the window builder from kalshi_cnn_cluster.py (keep both files in the same folder).

Usage:
    python kalshi_svm_2d.py --db kalshi_data.db --tables btc
    python kalshi_svm_2d.py --db kalshi_data.db --x window_vol --y hf_gap --kernel linear

Risk-metric columns you can pick for --x / --y:
    window_vol      std dev of bar-to-bar yes_ask changes (volatility)
    hf_max_down     worst fall from window start (max drawdown, <= 0)
    hf_max_up       best rise from window start
    hf_range        high minus low of yes_ask in the window
    hf_active_frac  share of bars where the price actually moved (illiquidity proxy)
    hf_gap          average yes_ask + no_ask - 1 (spread / vig = cost of trading)
    window_drift    net yes_ask change over the window
    hf_late_drift   change over the last third of the window
    hf_coin_move    summed underlying coin % return over the window
    yes_ask         ending price level
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from kalshi_cnn_cluster import FEATURES, HF_COLS, load_dataset, read_raw_tables

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("kalshi_svm_2d")

VALID_COLS = HF_COLS + ["yes_ask"]


def _even_subsample(n, cap):
    """Evenly spaced indices (keeps chronological order)."""
    return np.arange(n) if n <= cap else np.linspace(0, n - 1, cap).astype(int)


def train_svm_2d(db_path, tables=None, x_col="window_vol", y_col="hf_max_down", freq="10s",
                 window=30, horizon=6, deadband=0.01, stride=2, price_band=(0.05, 0.95),
                 max_windows_per_table=40000, min_rows=40, kernel="rbf", tune=True,
                 C=1.0, gamma="scale", max_train=8000, tune_samples=3000,
                 out_dir="svm_output", seed=42):
    """
    db_path : local SQLite db (read-only)
    x_col, y_col : the two risk metrics (see module docstring)
    Target  : 1 if yes_ask is > deadband higher `horizon` bars later, 0 if > deadband lower
              (flat windows are dropped).
    Split   : first 80% of windows (by time) train/tune, last 20% held-out for scoring.
    """
    for c in (x_col, y_col):
        if c not in VALID_COLS:
            raise ValueError(f"{c!r} is not available. Choose from: {VALID_COLS}")
    if x_col == y_col:
        raise ValueError("x and y must be different columns.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = read_raw_tables(db_path, tables)
    _, _, meta = load_dataset(raw, window, horizon, deadband, stride, max_windows_per_table,
                              min_rows, freq, FEATURES, price_band)
    meta = meta[abs(meta["future_change"]) > deadband].reset_index(drop=True)   # drop flat
    meta["target"] = (meta["future_change"] > 0).astype(int)
    split = int(len(meta) * 0.8)
    train, test = meta.iloc[:split], meta.iloc[split:]
    cols = [x_col, y_col]
    log.info("Windows after dropping flat: %d (train %d / held-out %d) | up share train %.1f%%, held-out %.1f%%",
             len(meta), len(train), len(test), train["target"].mean() * 100, test["target"].mean() * 100)

    # ---- fit -------------------------------------------------------------
    def make_model(**kw):
        return make_pipeline(StandardScaler(), SVC(kernel=kernel, class_weight="balanced",
                                                   random_state=seed, **kw))
    if tune:
        sub = train.iloc[_even_subsample(len(train), tune_samples)]
        grid = {"svc__C": [0.3, 1, 3, 10]}
        if kernel == "rbf":
            grid["svc__gamma"] = [0.05, 0.2, 1.0, "scale"]
        gs = GridSearchCV(make_model(), grid, cv=TimeSeriesSplit(3),
                          scoring="balanced_accuracy", n_jobs=-1)
        gs.fit(sub[cols], sub["target"])
        best = {k.replace("svc__", ""): v for k, v in gs.best_params_.items()}
        log.info("Tuned params %s | time-series CV balanced acc %.3f", best, gs.best_score_)
    else:
        best = {"C": C} | ({"gamma": gamma} if kernel == "rbf" else {})
    fit_df = train.iloc[_even_subsample(len(train), max_train)]
    model = make_model(**best).fit(fit_df[cols], fit_df["target"])

    # ---- score on held-out -----------------------------------------------
    pred = model.predict(test[cols])
    bal = balanced_accuracy_score(test["target"], pred)
    acc = float((pred == test["target"]).mean())
    majority = max(test["target"].mean(), 1 - test["target"].mean())
    thin = test.iloc[::max(window // stride, 1)]                      # de-overlap windows for the test
    thin_acc = (model.predict(thin[cols]) == thin["target"]).sum()
    p_acc = binomtest(int(thin_acc), len(thin), p=max(thin["target"].mean(), 1 - thin["target"].mean()),
                      alternative="greater").pvalue
    up = test.loc[pred == 1, "future_change"].mean() * 100
    down = test.loc[pred == 0, "future_change"].mean() * 100
    cm = confusion_matrix(test["target"], pred, labels=[0, 1])
    metrics = {
        "x": x_col, "y": y_col, "kernel": kernel, "params": {k: str(v) for k, v in best.items()},
        "n_train_fit": len(fit_df), "n_heldout": len(test),
        "heldout_accuracy": round(acc, 4), "majority_baseline": round(float(majority), 4),
        "heldout_balanced_accuracy": round(bal, 4),
        "binomial_p_vs_majority_thinned": round(float(p_acc), 4),
        "avg_future_change_cents_when_pred_up": round(float(up), 3),
        "avg_future_change_cents_when_pred_down": round(float(down), 3),
        "confusion_matrix_[rows=true down/up, cols=pred down/up]": cm.tolist(),
    }
    (out / "svm_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n=== 2D SVM held-out results ===")
    print(json.dumps(metrics, indent=2))
    print(
        "\nHow to read it:\n"
        "  balanced accuracy 0.50 = coin flip. Accuracy must beat the majority baseline to matter.\n"
        "  binomial p < 0.01 = accuracy beats the majority baseline by more than chance (thinned sample).\n"
        "  avg_future_change when pred up vs down: if SVM works, 'up' should be clearly higher than 'down'\n"
        "  and the gap should exceed your trading cost (the spread, hf_gap).")

    # ---- decision-boundary plot -------------------------------------------
    plot_boundary(model, train, test, cols, out / "svm_2d_boundary.html", seed)
    test.assign(pred=pred).to_csv(out / "heldout_predictions.csv", index=False)
    log.info("Saved outputs to %s", out.resolve())
    return {"model": model, "metrics": metrics, "heldout": test.assign(pred=pred)}


def plot_boundary(model, train, test, cols, path, seed):
    import plotly.graph_objects as go
    xc, yc = cols
    both = pd.concat([train, test])
    xlo, xhi = np.percentile(both[xc], [1, 99])           # clip outliers so the plot is readable
    ylo, yhi = np.percentile(both[yc], [1, 99])
    gx = np.linspace(xlo, xhi, 200)
    gy = np.linspace(ylo, yhi, 200)
    xx, yy = np.meshgrid(gx, gy)
    grid = pd.DataFrame({xc: xx.ravel(), yc: yy.ravel()})
    z = model.decision_function(grid).reshape(xx.shape)
    zmax = np.abs(z).max()
    fig = go.Figure()
    fig.add_trace(go.Contour(x=gx, y=gy, z=z, zmin=-zmax, zmax=zmax, colorscale="RdBu",
                             reversescale=False, opacity=0.55, showscale=True, ncontours=25,
                             contours=dict(showlines=False), colorbar=dict(title="SVM score<br>(+ = up)")))
    fig.add_trace(go.Contour(x=gx, y=gy, z=z, showscale=False, contours=dict(start=0, end=0, size=1,
                             coloring="none"), line=dict(color="black", width=3), name="decision boundary"))
    rng = np.random.default_rng(seed)
    pts = test.iloc[rng.choice(len(test), size=min(1500, len(test)), replace=False)]
    for lab, name, color in [(1, "held-out: went UP", "#1f77b4"), (0, "held-out: went DOWN", "#d62728")]:
        s = pts[pts["target"] == lab]
        fig.add_trace(go.Scattergl(x=s[xc], y=s[yc], mode="markers", name=name,
                                   marker=dict(size=4, color=color, opacity=0.6,
                                               line=dict(width=0.5, color="white"))))
    fig.update_layout(title=f"2D SVM decision boundary: {xc} vs {yc} (points = held-out windows)",
                      xaxis_title=xc, yaxis_title=yc, xaxis_range=[xlo, xhi], yaxis_range=[ylo, yhi],
                      height=720)
    fig.write_html(str(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="2-feature SVM on Kalshi window risk metrics")
    ap.add_argument("--db", required=True)
    ap.add_argument("--tables", nargs="*", default=None)
    ap.add_argument("--x", default="window_vol", choices=VALID_COLS)
    ap.add_argument("--y", default="hf_max_down", choices=VALID_COLS)
    ap.add_argument("--freq", default="10s")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--deadband", type=float, default=0.01)
    ap.add_argument("--kernel", default="rbf", choices=["rbf", "linear"])
    ap.add_argument("--no-tune", action="store_true", help="skip grid search; use --C / default gamma")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--price-lo", type=float, default=0.05)
    ap.add_argument("--price-hi", type=float, default=0.95)
    ap.add_argument("--out", default="svm_output")
    a = ap.parse_args()
    train_svm_2d(a.db, tables=a.tables, x_col=a.x, y_col=a.y, freq=a.freq, window=a.window,
                 horizon=a.horizon, deadband=a.deadband, kernel=a.kernel, tune=not a.no_tune, C=a.C,
                 price_band=(a.price_lo, a.price_hi), out_dir=a.out)