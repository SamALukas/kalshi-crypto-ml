"""Offline historical research evaluation for six risk features.

This script is for retrospective model validation only. It does not connect to
Kalshi, place orders, or estimate executable returns.

It evaluates two distinct questions:
  1) unseen-contract generalization (nested, ticker-grouped CV + held-out groups)
  2) later-period generalization (purged rolling-origin CV + final chronological holdout)

Feature weights/ablations are selected inside training CV only. The held-out
sets are not used to select features, weights, or hyperparameters.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from kalshi_cnn_cluster import build_bar_frame, read_raw_tables
from kalshi_svm_risk6_ticker_grouped import make_risk_windows, load_risk_dataset, non_overlapping_rows, RISK_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("risk6_research_v3")


class FeatureMultiplier(BaseEstimator, TransformerMixin):
    """Apply candidate feature weights after standardization."""
    def __init__(self, weights=None):
        self.weights = weights
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        w = np.asarray(self.weights if self.weights is not None else np.ones(X.shape[1]), dtype=float)
        return np.asarray(X) * w


class PurgedRollingSplit:
    """Expanding-window CV. Validation blocks are later than training; purge label horizon."""
    def __init__(self, timestamps, horizon_seconds, n_splits=3):
        self.timestamps = pd.to_datetime(pd.Series(timestamps)).reset_index(drop=True)
        self.horizon = pd.Timedelta(seconds=horizon_seconds)
        self.n_splits = n_splits
    def split(self, X, y=None, groups=None):
        ts = self.timestamps
        unique = np.array(sorted(ts.unique()))
        # Reserve an initial history block; split the remaining timeline into folds.
        if len(unique) < self.n_splits + 2:
            raise ValueError("Not enough distinct timestamps for purged rolling CV")
        blocks = np.array_split(unique[1:], self.n_splits + 1)[1:]
        for block in blocks:
            if len(block) == 0:
                continue
            start, end = pd.Timestamp(block[0]), pd.Timestamp(block[-1])
            train_idx = np.flatnonzero((ts + self.horizon < start).to_numpy())
            valid_idx = np.flatnonzero(((ts >= start) & (ts <= end)).to_numpy())
            if len(train_idx) and len(valid_idx):
                yield train_idx, valid_idx
    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


WEIGHT_CANDIDATES = {
    "equal_all": (1, 1, 1, 1, 1, 1),
    "downweight_correlated_cluster": (.5, .5, .5, .5, 1, 1),
    "emphasize_coin_vol": (1, 1, 1, 1, 1, 2),
    "emphasize_spread_cost": (1, 1, 1, 1, 2, 1),
    "drop_vol": (0, 1, 1, 1, 1, 1),
    "drop_max_drawdown": (1, 0, 1, 1, 1, 1),
    "drop_downside_dev": (1, 1, 0, 1, 1, 1),
    "drop_max_jump": (1, 1, 1, 0, 1, 1),
    "drop_spread_cost": (1, 1, 1, 1, 0, 1),
    "drop_coin_vol": (1, 1, 1, 1, 1, 0),
}


def make_pipeline():
    return Pipeline([
        ("scale", StandardScaler()),
        ("weight", FeatureMultiplier()),
        ("svc", SVC(kernel="rbf", class_weight="balanced")),
    ])


def make_grid():
    return {
        "weight__weights": list(WEIGHT_CANDIDATES.values()),
        "svc__C": [0.3, 1, 3, 10],
        "svc__gamma": ["scale", 0.1, 0.5],
    }


def grouped_search(frame, seed, horizon_s, n_splits=3):
    # Use horizon-spaced observations for both tuning and scoring so a fold is not
    # dominated by near-duplicate adjacent windows.
    frame = non_overlapping_rows(frame, horizon_s).reset_index(drop=True)
    groups = frame.group_id.to_numpy()
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(make_pipeline(), make_grid(), scoring="balanced_accuracy", cv=cv, n_jobs=-1, error_score="raise")
    search.fit(frame[RISK_COLS], frame.target, groups=groups)
    return search


def purged_search(frame, horizon_s, n_splits=3):
    # Same horizon-spaced sampling for chronological tuning and validation.
    frame = non_overlapping_rows(frame, horizon_s).sort_values("end_time").reset_index(drop=True)
    cv = PurgedRollingSplit(frame.end_time, horizon_s, n_splits=n_splits)
    search = GridSearchCV(make_pipeline(), make_grid(), scoring="balanced_accuracy", cv=cv, n_jobs=-1, error_score="raise")
    search.fit(frame[RISK_COLS], frame.target)
    return search


def nested_group_cv(frame, seed, horizon_s, outer_splits=4):
    frame = non_overlapping_rows(frame, horizon_s).reset_index(drop=True)
    outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=seed + 100)
    results = []
    for fold, (tr, va) in enumerate(outer.split(frame, frame.target, groups=frame.group_id), 1):
        trf, vaf = frame.iloc[tr], frame.iloc[va]
        inner = grouped_search(trf, seed + fold, horizon_s, n_splits=3)
        pred = inner.predict(vaf[RISK_COLS])
        results.append({"fold": fold, "balanced_accuracy": balanced_accuracy_score(vaf.target, pred),
                        "accuracy": accuracy_score(vaf.target, pred), "ticker_groups": vaf.group_id.nunique(),
                        "selected_weights": str(inner.best_params_["weight__weights"]),
                        "selected_C": inner.best_params_["svc__C"], "selected_gamma": str(inner.best_params_["svc__gamma"])})
    return pd.DataFrame(results)


def nested_time_cv(frame, horizon_s, outer_splits=3):
    frame = non_overlapping_rows(frame, horizon_s).sort_values("end_time").reset_index(drop=True)
    splitter = PurgedRollingSplit(frame.end_time, horizon_s, n_splits=outer_splits)
    results = []
    for fold, (tr, va) in enumerate(splitter.split(frame), 1):
        trf, vaf = frame.iloc[tr].copy(), frame.iloc[va].copy()
        # Inner rolling-origin search on training history only.
        inner = purged_search(trf, horizon_s, n_splits=2)
        pred = inner.predict(vaf[RISK_COLS])
        results.append({"fold": fold, "train_rows": len(trf), "validation_rows": len(vaf),
                        "balanced_accuracy": balanced_accuracy_score(vaf.target, pred),
                        "accuracy": accuracy_score(vaf.target, pred),
                        "selected_weights": str(inner.best_params_["weight__weights"]),
                        "selected_C": inner.best_params_["svc__C"], "selected_gamma": str(inner.best_params_["svc__gamma"])})
    return pd.DataFrame(results)


def nonoverlap_metrics(model, frame, horizon_s, label):
    ev = non_overlapping_rows(frame, horizon_s)
    pred = model.predict(ev[RISK_COLS])
    return {"evaluation": label, "rows": len(ev), "ticker_groups": ev.group_id.nunique(),
            "accuracy": accuracy_score(ev.target, pred),
            "balanced_accuracy": balanced_accuracy_score(ev.target, pred),
            "f1": f1_score(ev.target, pred, zero_division=0)}, ev, pred


def regime_report(model, train, test, horizon_s, out):
    # Define regimes using TRAIN-only coin-volatility quartiles.
    cuts = train.coin_vol.quantile([.25, .5, .75]).to_numpy()
    labels = ["low", "lower_mid", "upper_mid", "high"]
    ev = non_overlapping_rows(test, horizon_s).copy()
    ev["volatility_regime"] = pd.cut(ev.coin_vol, [-np.inf, *cuts, np.inf], labels=labels, include_lowest=True)
    pred = model.predict(ev[RISK_COLS])
    ev["prediction"] = pred
    rows = []
    for regime, g in ev.groupby("volatility_regime", observed=False):
        if len(g):
            p = g.prediction.to_numpy()
            rows.append({"regime": str(regime), "rows": len(g), "tickers": g.group_id.nunique(),
                         "accuracy": accuracy_score(g.target, p), "balanced_accuracy": balanced_accuracy_score(g.target, p)})
    pd.DataFrame(rows).to_csv(out / "chronological_volatility_regimes.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description="Offline historical model validation; no live execution")
    ap.add_argument("--db", required=True)
    ap.add_argument("--tables", nargs="*", default=None)
    ap.add_argument("--freq", default="10s")
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--deadband", type=float, default=.01)
    ap.add_argument("--out", default="svm_risk6_research_v3")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    bar_s = pd.Timedelta(args.freq).total_seconds()
    if args.lookback % bar_s or args.horizon % bar_s:
        raise ValueError("lookback and horizon must be multiples of bar size")
    L, H = int(args.lookback / bar_s), int(args.horizon / bar_s)
    raw = read_raw_tables(args.db, args.tables)
    data = load_risk_dataset(raw, L, H, 1, 40000, 40, args.freq, (.05, .95))
    data = data[data.future_change.abs() > args.deadband].copy()
    data["target"] = (data.future_change > 0).astype(int)
    data["group_id"] = data.table.astype(str) + "::" + data.ticker.astype(str)
    data["end_time"] = pd.to_datetime(data.end_time)
    if data.target.nunique() < 2:
        raise ValueError("Dataset contains only one target class after deadband filtering")

    # A) Unseen-contract split, with nested group CV inside training only.
    group_split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    tr_i, te_i = next(group_split.split(data, data.target, groups=data.group_id))
    gtrain, gtest = data.iloc[tr_i].copy(), data.iloc[te_i].copy()
    if set(gtrain.group_id) & set(gtest.group_id):
        raise RuntimeError("Ticker leakage in unseen-contract split")
    log.info("Unseen-contract split: train %d rows/%d groups; test %d rows/%d groups",
             len(gtrain), gtrain.group_id.nunique(), len(gtest), gtest.group_id.nunique())
    nested_g = nested_group_cv(gtrain, args.seed, args.horizon)
    nested_g.to_csv(out / "nested_group_cv.csv", index=False)
    gsearch = grouped_search(gtrain, args.seed, args.horizon)
    gmetrics, gev, gpred = nonoverlap_metrics(gsearch.best_estimator_, gtest, args.horizon, "unseen_tickers")
    gmetrics["selected_weights"] = str(gsearch.best_params_["weight__weights"])
    gmetrics["selected_C"] = gsearch.best_params_["svc__C"]
    gmetrics["selected_gamma"] = str(gsearch.best_params_["svc__gamma"])
    pd.DataFrame([gmetrics]).to_csv(out / "unseen_ticker_holdout_summary.csv", index=False)
    pd.DataFrame({"table": gev.table, "ticker": gev.ticker, "end_time": gev.end_time,
                  "target": gev.target, "prediction": gpred}).to_csv(out / "unseen_ticker_predictions.csv", index=False)

    # B) Chronological split; purge any training label whose horizon reaches cutoff.
    cutoff = data.end_time.quantile(.80)
    ttrain = data[data.end_time + pd.Timedelta(seconds=args.horizon) < cutoff].copy()
    ttest = data[data.end_time >= cutoff].copy()
    if len(ttrain) < 100 or len(ttest) < 50 or ttrain.target.nunique() < 2 or ttest.target.nunique() < 2:
        raise ValueError("Insufficient class coverage for chronological split; inspect timestamp distribution and deadband")
    log.info("Chronological split cutoff %s: train %d rows, test %d rows; purged boundary rows by construction",
             cutoff, len(ttrain), len(ttest))
    nested_t = nested_time_cv(ttrain, args.horizon)
    nested_t.to_csv(out / "nested_chronological_cv.csv", index=False)
    tsearch = purged_search(ttrain, args.horizon, n_splits=3)
    tmetrics, tev, tpred = nonoverlap_metrics(tsearch.best_estimator_, ttest, args.horizon, "future_period")
    tmetrics["cutoff"] = str(cutoff)
    tmetrics["selected_weights"] = str(tsearch.best_params_["weight__weights"])
    tmetrics["selected_C"] = tsearch.best_params_["svc__C"]
    tmetrics["selected_gamma"] = tsearch.best_params_["svc__gamma"]
    pd.DataFrame([tmetrics]).to_csv(out / "chronological_holdout_summary.csv", index=False)
    pd.DataFrame({"table": tev.table, "ticker": tev.ticker, "end_time": tev.end_time,
                  "target": tev.target, "prediction": tpred}).to_csv(out / "chronological_predictions.csv", index=False)
    regime_report(tsearch.best_estimator_, ttrain, ttest, args.horizon, out)

    weight_names = {str(v): k for k, v in WEIGHT_CANDIDATES.items()}
    selection = pd.DataFrame([
        {"evaluation": "unseen_tickers", "selected_weight_profile": weight_names.get(str(gsearch.best_params_["weight__weights"]), "custom"),
         "weights": str(gsearch.best_params_["weight__weights"]), "C": gsearch.best_params_["svc__C"], "gamma": str(gsearch.best_params_["svc__gamma"])},
        {"evaluation": "future_period", "selected_weight_profile": weight_names.get(str(tsearch.best_params_["weight__weights"]), "custom"),
         "weights": str(tsearch.best_params_["weight__weights"]), "C": tsearch.best_params_["svc__C"], "gamma": str(tsearch.best_params_["svc__gamma"])},
    ])
    selection.to_csv(out / "selected_feature_weights.csv", index=False)
    print("\n=== Nested CV: unseen ticker groups ===\n", nested_g.to_string(index=False))
    print("\n=== Nested CV: chronological folds ===\n", nested_t.to_string(index=False))
    print("\n=== Independent holdout summaries ===\n", pd.DataFrame([gmetrics, tmetrics]).to_string(index=False))
    print("\nFeature weights are selected inside training CV only. A zero weight is an ablation, not a permanent feature deletion.")
    print("All results are retrospective research metrics; no execution, transaction-cost, or profitability claim is made.")
    log.info("Saved research outputs to %s", out.resolve())


if __name__ == "__main__":
    main()
